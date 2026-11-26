"""Isolate blocking output copies from the ViT compute stream."""

import threading
from contextlib import ExitStack, contextmanager
from typing import Dict, Iterable, Optional

import torch

from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

_streams: Dict[torch.device, torch.cuda.Stream] = {}
_streams_lock = threading.Lock()
_consumer_state = threading.local()


def in_multimodal_result_consumer() -> bool:
    """Whether this thread is retrieving results for the shared output stream."""
    return getattr(_consumer_state, "active", False)


def _output_stream(device: torch.device) -> torch.cuda.Stream:
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    with _streams_lock:
        stream = _streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _streams[device] = stream
    return stream


@contextmanager
def multimodal_result_consumer(device):
    """Keep async result retrieval and packing on the same output stream.

    The cache reader establishes producer dependencies after its CPU wait. Do
    not hold the graph gate while waiting for a result: its producer may capture.
    """
    if device is None:
        yield
        return
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        yield
        return
    with cuda_graph_gate.operation():
        stream = _output_stream(device)
    with torch.cuda.stream(stream):
        previous = in_multimodal_result_consumer()
        _consumer_state.active = True
        try:
            yield
        finally:
            _consumer_state.active = previous


@contextmanager
def multimodal_output_stream(tensors: Iterable[Optional[torch.Tensor]]):
    """Consume ready tensors on one shared output stream per CUDA/HIP device.

    Callers must first join the tensors' producer dependencies onto their current
    streams (as the embedding cache reader does). CPU reads still wait for D2H
    completion; only the stream used for output work changes. Record allocator
    usage so source storage also survives an exception after an asynchronous op.
    """
    by_device = {}
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            by_device.setdefault(tensor.device, []).append(tensor)
    if not by_device:
        yield
        return

    with cuda_graph_gate.operation(), ExitStack() as stack:
        for device, values in by_device.items():
            stream = _output_stream(device)
            producer = torch.cuda.current_stream(device)
            if producer != stream:
                stream.wait_stream(producer)
            stack.enter_context(torch.cuda.stream(stream))
            for tensor in values:
                tensor.record_stream(stream)
        yield
