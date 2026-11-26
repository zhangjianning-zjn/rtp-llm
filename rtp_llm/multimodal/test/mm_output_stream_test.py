import concurrent.futures
import threading
import time
import unittest
from concurrent.futures import CancelledError
from unittest import mock

import torch

from rtp_llm.multimodal.mm_embedding_cache import (
    MMEmbeddingCacheEntry,
    _record_cuda_events,
)
from rtp_llm.multimodal.mm_output_stream import (
    in_multimodal_result_consumer,
    multimodal_output_stream,
    multimodal_result_consumer,
)
from rtp_llm.multimodal.mm_process_engine import (
    MMEmbeddingRes,
    _feature_hashes_from_result,
)
from rtp_llm.multimodal.transport.grpc.backend import GrpcInlineOutputBackend
from rtp_llm.ops import get_multimodal_feature_hash
from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate
from rtp_llm.utils.grpc_util import trans_from_tensor


class MMOutputStreamTest(unittest.TestCase):
    def test_gpu_readiness_poll_honors_timeout_cancellation_and_capture(self):
        entry = MMEmbeddingCacheEntry()
        ready = threading.Event()
        entry.ready_events = [mock.Mock(query=ready.is_set)]
        entry.complete(torch.ones(1))
        with self.assertRaises(TimeoutError):
            entry.wait(timeout=0.01)
        cancel = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pending = pool.submit(entry.wait, timeout=2, cancellation_event=cancel)
            time.sleep(0.01)
            # Polling must release the graph gate between queries.
            with cuda_graph_gate.capture():
                cancel.set()
            with self.assertRaises(CancelledError):
                pending.result(timeout=1)
        ready.set()
        self.assertTrue(torch.equal(entry.wait(timeout=1), torch.ones(1)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP required")
    def test_ready_output_bypasses_an_unready_consumer(self):
        value = torch.ones((434, 2048), dtype=torch.bfloat16, device="cuda")
        older = MMEmbeddingCacheEntry()
        older.ready_events = _record_cuda_events((value, None))
        older.complete((value, None))
        older.ready_events[0].synchronize()
        torch.cuda._sleep(1_000_000_000)
        newer = MMEmbeddingCacheEntry()
        newer.ready_events = _record_cuda_events((value, None))
        newer.complete((value, None))
        started = threading.Event()

        def consume_newer():
            torch.cuda.set_device(0)
            with multimodal_result_consumer("cuda:0"):
                started.set()
                return newer.wait(
                    timeout=5,
                    wait_on_current_stream=not in_multimodal_result_consumer(),
                )

        try:
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                pending = pool.submit(consume_newer)
                self.assertTrue(started.wait(2))
                with multimodal_result_consumer("cuda:0"):
                    result = older.wait(
                        timeout=5,
                        wait_on_current_stream=not in_multimodal_result_consumer(),
                    )
                    actual = _feature_hashes_from_result(result)[0]
                    self.assertFalse(newer.ready_events[0].query())
                expected = get_multimodal_feature_hash(
                    torch.ones((434, 2048), dtype=torch.bfloat16)
                )
                self.assertTrue(torch.equal(actual, expected))
                pending.result(timeout=5)
            self.assertFalse(in_multimodal_result_consumer())
        finally:
            newer.ready_events[0].synchronize()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP required")
    def test_packing_does_not_wait_for_newer_compute_after_hashing(self):
        producer = torch.cuda.current_stream()
        reference = torch.ones((434, 2048), dtype=torch.bfloat16)
        value = torch.empty_like(reference, device="cuda")
        torch.cuda._sleep(5_000_000)
        value.fill_(1)
        entry = MMEmbeddingCacheEntry()
        entry.producer_streams = [producer]
        entry.ready_events = _record_cuda_events((value, None))
        entry.complete((value, None))
        torch.cuda._sleep(1_000_000_000)
        newer = torch.cuda.Event()
        newer.record()
        backend = GrpcInlineOutputBackend()
        expected = backend._build_receipt(MMEmbeddingRes([reference]))
        with multimodal_result_consumer(value.device):
            result = entry.wait(wait_on_current_stream=True)
            hashes = _feature_hashes_from_result(result)
            self.assertFalse(newer.query(), "hashing joined newer compute")
            with torch.cuda.stream(producer):
                torch.cuda._sleep(1_000_000_000)
                later = torch.cuda.Event()
                later.record()
            try:
                actual = backend._build_receipt(
                    MMEmbeddingRes([value], feature_hashes=hashes)
                )
                self.assertFalse(later.query(), "packing joined newer compute")
                self.assertEqual(
                    actual.SerializeToString(), expected.SerializeToString()
                )
                # A consumer may wait for a producer that needs graph capture.
                with concurrent.futures.ThreadPoolExecutor(1) as pool:

                    def capture():
                        with cuda_graph_gate.capture():
                            return True

                    self.assertTrue(pool.submit(capture).result(timeout=5))
            finally:
                later.synchronize()
        self.assertEqual(torch.cuda.current_stream(), producer)

    def test_cpu_output_does_not_initialize_cuda(self):
        tensor = torch.arange(12, dtype=torch.int32)
        with mock.patch.object(torch.cuda, "Stream", side_effect=AssertionError):
            with multimodal_output_stream([None, tensor]):
                self.assertEqual(
                    trans_from_tensor(tensor).int32_data, tensor.numpy().tobytes()
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP required")
    def test_concurrent_hashes_and_receipts_wait_for_producers(self):
        def consume(index):
            device = torch.device("cuda", 0)
            torch.cuda.set_device(device)
            producer = torch.cuda.Stream(device=device)
            reference = torch.full((434, 2048), index, dtype=torch.bfloat16)
            positions = torch.arange(434 * 3, dtype=torch.int32).reshape(3, 434)
            pinned_positions = positions.pin_memory()
            extra = torch.full((32,), index + 1, dtype=torch.float32)
            expected_hashes = get_multimodal_feature_hash(reference)
            backend = GrpcInlineOutputBackend()
            expected = backend._build_receipt(
                MMEmbeddingRes([reference], [positions], [extra])
            )
            with torch.cuda.stream(producer):
                value = torch.empty_like(reference, device=device)
                pos = torch.empty_like(positions, device=device)
                aux = torch.empty_like(extra, device=device)
                torch.cuda._sleep(5_000_000)
                value.fill_(index)
                pos.copy_(pinned_positions, non_blocking=True)
                aux.fill_(index + 1)
                with multimodal_output_stream([value]):
                    output_stream = torch.cuda.current_stream(device)
                    self.assertNotEqual(producer, output_stream)
                hashes = _feature_hashes_from_result(([value], [pos]))
                receipt = backend._build_receipt(MMEmbeddingRes([value], [pos], [aux]))
                self.assertEqual(torch.cuda.current_stream(device), producer)
                self.assertTrue(torch.equal(hashes[0], expected_hashes))
                self.assertEqual(
                    receipt.SerializeToString(), expected.SerializeToString()
                )
            return output_stream.cuda_stream

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            streams = list(pool.map(consume, range(12)))
        self.assertEqual(len(set(streams)), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP required")
    def test_exception_restores_current_stream_and_keeps_storage_alive(self):
        producer = torch.cuda.current_stream()
        value = torch.ones(1024 * 1024, device="cuda")
        with self.assertRaisesRegex(RuntimeError, "after submission"):
            with multimodal_output_stream([value]):
                torch.cuda._sleep(5_000_000)
                copied = value.clone()
                output = torch.cuda.current_stream()
                raise RuntimeError("after submission")
        self.assertEqual(torch.cuda.current_stream(), producer)
        del value
        pressure = [torch.zeros(1024 * 1024, device="cuda") for _ in range(8)]
        output.synchronize()
        self.assertTrue(torch.equal(copied.cpu(), torch.ones(1024 * 1024)))
        del pressure


if __name__ == "__main__":
    unittest.main()
