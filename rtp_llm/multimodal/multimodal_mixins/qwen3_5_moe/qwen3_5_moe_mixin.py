import json
import logging
import os
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLImageProcessor

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseVitWeights,
    VitParameters,
)
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_vit import (
    Qwen3_5MoeVisionConfig,
    Qwen3_5MoeVisionModel,
)
from rtp_llm.multimodal.multimodal_mixins.qwen3_vl_mixin import (
    Qwen3_VLImageEmbedding,
    Qwen3_VLMixin,
)
from rtp_llm.multimodal.multimodal_util import get_bytes_io_from_url
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.flash_attn_utils import can_use_flash_attn

default_attn_impl = "sdpa"
try:
    if can_use_flash_attn():
        from flash_attn import flash_attn_varlen_func  # noqa: F401

        default_attn_impl = "flash_attention_2"
except Exception as e:
    logging.info(
        f"initialize flash_attn failed, exception {e}, using sdpa attention in qwen3_5 vl vit"
    )


class Qwen3_5MoeImageEmbedding(Qwen3_VLImageEmbedding):
    def __init__(self, mm_related_params: VitParameters):
        self.mm_processor = AutoProcessor.from_pretrained(
            mm_related_params.config["ckpt_path"]
        )
        self.mm_processor.image_processor = Qwen2VLImageProcessor.from_pretrained(
            mm_related_params.config["ckpt_path"]
        )
        config_hf = Qwen3_5MoeVisionConfig.from_pretrained(
            mm_related_params.config["ckpt_path"]
        )
        config_hf._attn_implementation = default_attn_impl
        self.visual = Qwen3_5MoeVisionModel._from_config(config_hf)

    @property
    def _data_type(self):
        return self.visual.dtype

    @property
    def _device(self):
        return self.visual.device

    def get_preprocess_params(self):
        return {
            "processor": self.mm_processor,
            "factor": self.visual.spatial_merge_size * self.visual.patch_size,
        }

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        pixel_values = data[0]
        if (
            pixel_values.device.type == "cpu"
            and torch.device(self._device).type == "cuda"
        ):
            pixel_values = pixel_values.pin_memory()
        grid_thw = data[1].cpu()
        prepared_pos_embed = self.visual.prepare_pos_embed_interpolation(grid_thw)
        pixel_values = pixel_values.to(self._device, non_blocking=True).to(
            self._data_type
        )
        vision_output = self.visual(
            pixel_values,
            grid_thw=grid_thw,
            prepared_pos_embed=prepared_pos_embed,
            return_dict=True,
            **kwargs,
        )
        image_embeds = vision_output.pooler_output
        split_sizes = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        pos_id = self.get_position_ids(grid_thw, device=self._device)[0]
        return image_embeds[0].to(self._data_type), pos_id

    @torch.inference_mode()
    def prepare_batched_embedding(self, data_list, mm_types):
        if not all(mm_type == MMUrlType.IMAGE for mm_type in mm_types):
            return None
        # Direct callers may supply device tensors. Keep that legacy path in
        # forward; the scheduler's preparation hook must never submit GPU work.
        if not all(
            data[0].device.type == "cpu" and data[1].device.type == "cpu"
            for data in data_list
        ):
            return None
        return self._prepare_image_batch(data_list)

    @torch.inference_mode()
    def _prepare_image_batch(self, data_list):
        pixel_values_list = []
        grid_thw_list = []
        for data in data_list:
            pixel_values_list.append(data[0])
            grid_thw_list.append(data[1])
        pin_input = (
            all(t.device.type == "cpu" for t in pixel_values_list)
            and torch.device(self._device).type == "cuda"
        )
        if (
            pixel_values_list
            and pin_input
            and all(t.dtype == pixel_values_list[0].dtype for t in pixel_values_list)
        ):
            first = pixel_values_list[0]
            host_pixels = torch.empty(
                (sum(t.shape[0] for t in pixel_values_list), *first.shape[1:]),
                dtype=first.dtype,
                device="cpu",
                pin_memory=True,
            )
            # Fill pinned storage directly, avoiding a second CPU copy merely
            # to pin an already-concatenated pageable tensor.
            torch.cat(pixel_values_list, dim=0, out=host_pixels)
        else:
            host_pixels = torch.cat(pixel_values_list, dim=0)
            if pin_input:
                host_pixels = host_pixels.pin_memory()
        # The pinned allocator tracks the copy's stream event before reusing
        # host storage. Keep the dtype conversion on the device as before.
        grid_thw = torch.concat(grid_thw_list, dim=0).cpu()
        # H2D submission can wait behind output processing on this stream.
        # Prepare CPU metadata first, while preceding GPU work can still run.
        prepared_pos_embed = self.visual.prepare_pos_embed_interpolation(grid_thw)
        return host_pixels, grid_thw, prepared_pos_embed

    @torch.inference_mode()
    def batched_embedding(
        self, data_list: List[Any], mm_types: List[MMUrlType], **kwargs
    ):
        if not all(mm_type == MMUrlType.IMAGE for mm_type in mm_types):
            return super().batched_embedding(data_list, mm_types, **kwargs)
        prepared = kwargs.pop("prepared", None)
        if prepared is None:
            prepared = self._prepare_image_batch(data_list)
        host_pixels, grid_thw, prepared_pos_embed = prepared
        res_list = []
        pixel_values = host_pixels.to(self._device, non_blocking=True).to(
            self._data_type
        )
        vision_output = self.visual(
            pixel_values,
            grid_thw=grid_thw,
            prepared_pos_embed=prepared_pos_embed,
            return_dict=True,
            **kwargs,
        )
        image_embeds = vision_output.pooler_output
        split_sizes = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        pos_id = self.get_position_ids(grid_thw, device=self._device)
        for e, p in zip(image_embeds, pos_id):
            res_list.append((e.to(self._data_type), p))
        return res_list

    def get_position_ids(
        self, grid_thw: torch.Tensor = None, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        spatial_merge_size = self.visual.spatial_merge_size
        device = grid_thw.device if device is None else device
        dtype = torch.int32

        grid_thw = grid_thw.cpu()
        t_all = grid_thw[:, 0].to(dtype)
        h_all = (grid_thw[:, 1] // spatial_merge_size).to(dtype)
        w_all = (grid_thw[:, 2] // spatial_merge_size).to(dtype)

        pos_list = []
        for t, h, w in zip(t_all.tolist(), h_all.tolist(), w_all.tolist()):
            if t == 0 or h == 0 or w == 0:
                pos_list.append(torch.empty((0, 3), device=device, dtype=dtype))
                continue

            t_grid = (
                torch.arange(t, device=device, dtype=dtype)
                .view(t, 1, 1)
                .expand(-1, h, w)
            )
            h_grid = (
                torch.arange(h, device=device, dtype=dtype)
                .view(1, h, 1)
                .expand(t, -1, w)
            )
            w_grid = (
                torch.arange(w, device=device, dtype=dtype)
                .view(1, 1, w)
                .expand(t, h, -1)
            )

            pos = torch.stack(
                (t_grid.reshape(-1), h_grid.reshape(-1), w_grid.reshape(-1)), dim=1
            )
            pos_list.append(pos)

        return pos_list


class Qwen3_5MoeVitWeight(BaseVitWeights):
    def _set_weight_prefix(self):
        self._ckpt_prefix = "model.visual."
        self._ft_prefix = "self.mm_part.visual."

    def detect_ckpt_prefix(self, tensor_names: List[str]):
        suffix = "blocks.0.norm1.weight"
        suffix_with_visual = "visual." + suffix
        for name in tensor_names:
            if name.endswith(suffix_with_visual):
                # Extract the prefix ending at the visual module closest to the anchor.
                self._ckpt_prefix = name[: -len(suffix)]
                break
        else:
            raise ValueError(
                f"Qwen3_5MoeVitWeight: cannot determine visual prefix, no key ending "
                f"with {suffix_with_visual!r} in {len(tensor_names)} ckpt keys"
            )


class Qwen3_5MoeMixin(Qwen3_VLMixin):
    def _init_multimodal(self):
        self.mm_part = Qwen3_5MoeImageEmbedding(self.mm_related_params)
        self.mm_related_params.vit_weights = Qwen3_5MoeVitWeight(
            {"vit": self.mm_part.visual}
        )

    def _prepare_vit_weights(self, database: CkptDatabase) -> None:
        vit_weights = self.mm_related_params.vit_weights
        if isinstance(vit_weights, Qwen3_5MoeVitWeight):
            vit_weights.detect_ckpt_prefix(database.get_pretrain_tensor_names())

    @classmethod
    def _get_mm_module(cls, mm_related_params: VitParameters, vit_config: VitConfig):
        # Inherits from Qwen3_VLMixin but uses Qwen3_5MoeImageEmbedding for the ViT;
        # without this override, eval_mm_model_size would instantiate the wrong class
        # and underreport / mis-shape the ViT parameter count.
        return Qwen3_5MoeImageEmbedding(mm_related_params).visual


register_multimodal_mixin(["qwen35_moe"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_dense"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_dense_mtp"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_moe_mtp"], Qwen3_5MoeMixin)
