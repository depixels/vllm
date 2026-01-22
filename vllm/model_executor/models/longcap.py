# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
LLaVA-style SigLIP(2) + Qwen3 glue used by the LongCap project.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Literal

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoImageProcessor, BatchFeature, Siglip2VisionConfig, SiglipVisionConfig

from vllm.config import VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.interfaces import SupportsLoRA, SupportsMultiModal, SupportsPP
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.siglip import SiglipVisionModel
from vllm.model_executor.models.siglip2 import Siglip2Model
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, init_vllm_registered_model, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalDataDict, MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageProcessorItems, ImageSize, MultiModalDataItems
from vllm.multimodal.processing import BaseDummyInputsBuilder, BaseMultiModalProcessor, BaseProcessingInfo, PromptReplacement, PromptUpdate
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import TokenizerLike, cached_tokenizer_from_config
from vllm.transformers_utils.configs.longcap import LongCapConfig
from vllm.transformers_utils.processor import cached_get_image_processor
from vllm.utils.tensor_schema import TensorSchema, TensorShape

logger = init_logger(__name__)


class LongCapImagePixelInputs(TensorSchema):
    type: Literal["pixel_values"]
    pixel_values: Annotated[torch.Tensor, TensorShape("bn", 3, "h", "w")]


class LongCapImagePatchInputs(TensorSchema):
    type: Literal["patch_values"]
    pixel_values: Annotated[torch.Tensor, TensorShape("bn", "np", "fd")]
    spatial_shapes: Annotated[torch.Tensor, TensorShape("bn", 2)]
    pixel_attention_mask: Annotated[torch.Tensor, TensorShape("bn", "np")]


LongCapImageInputs = LongCapImagePixelInputs | LongCapImagePatchInputs


class LongCapProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> LongCapConfig:
        return self.ctx.get_hf_config(LongCapConfig)

    def get_tokenizer(self) -> TokenizerLike:
        return cached_tokenizer_from_config(self.ctx.model_config)

    def get_image_processor(self, **kwargs: object):
        cfg = self.get_hf_config()
        # Prefer the vision tower path since the main repo may not bundle a processor
        return cached_get_image_processor(
            cfg.vision_model_name_or_path,
            revision=self.ctx.model_config.revision,
            trust_remote_code=self.ctx.model_config.trust_remote_code,
            **kwargs,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_image_size_with_most_features(self) -> ImageSize:
        processor = self.get_image_processor()
        size = getattr(processor, "size", None)
        if isinstance(size, dict):
            height = size.get("height") or size.get("shortest_edge") or size.get("longest_edge") or 0
            width = size.get("width") or size.get("shortest_edge") or size.get("longest_edge") or 0
        else:
            height = width = getattr(processor, "crop_size", 0) or getattr(processor, "image_size", 0) or 0
            if isinstance(height, dict):
                width = height.get("width", 0)
                height = height.get("height", 0)
        height = int(height) or 224
        width = int(width) or 224
        return ImageSize(width=width, height=height)

    def get_num_image_tokens(self) -> int:
        cfg = self.get_hf_config()
        num_tokens = cfg.num_image_tokens
        if cfg.select_vision_tokens > 0 and num_tokens > 0:
            num_tokens = min(num_tokens, cfg.select_vision_tokens)
        # account for cls if requested
        if isinstance(cfg.vision_config, SiglipVisionConfig) and cfg.vision_feature_select_strategy == "cls_patch":
            num_tokens += 1
        return num_tokens


class LongCapDummyInputsBuilder(BaseDummyInputsBuilder[LongCapProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        image_token = self.info.get_hf_config().image_token
        return image_token * num_images

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        num_images = mm_counts.get("image", 0)
        if num_images == 0:
            return {}

        img_size = self.info.get_image_size_with_most_features()
        dummy_image = Image.new("RGB", (img_size.width, img_size.height), (0, 0, 0))
        return {"image": [dummy_image for _ in range(num_images)]}


class LongCapMultiModalProcessor(BaseMultiModalProcessor[LongCapProcessingInfo]):
    def _tokenize_with_images(self, prompt: str) -> tuple[list[int], list[int]]:
        cfg = self.info.get_hf_config()
        tokenizer = self.info.get_tokenizer()
        pieces = prompt.split(cfg.image_token)
        input_ids: list[int] = []
        for idx, chunk in enumerate(pieces):
            chunk_ids = tokenizer.encode(chunk, add_special_tokens=False)
            input_ids.extend(chunk_ids)
            if idx != len(pieces) - 1:
                input_ids.append(cfg.image_token_index)

        if tokenizer.bos_token_id is not None and (
            len(input_ids) == 0 or input_ids[0] != tokenizer.bos_token_id
        ):
            input_ids = [tokenizer.bos_token_id] + input_ids

        attention_mask = [1] * len(input_ids)
        return input_ids, attention_mask

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        input_ids, attention_mask = self._tokenize_with_images(prompt)
        data: dict[str, object] = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long),
            "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
        }

        images = mm_data.get("image")
        if images is not None:
            processor = self.info.get_image_processor()
            processed = processor(images=images, return_tensors="pt")
            data.update(processed.data)

        return BatchFeature(data=data, tensor_type="pt")

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            "pixel_values": MultiModalFieldConfig.batched("image"),
            "pixel_attention_mask": MultiModalFieldConfig.batched("image"),
            "spatial_shapes": MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        cfg = self.info.get_hf_config()
        num_tokens_default = self.info.get_num_image_tokens()

        def get_replacement(item_idx: int):
            if "image" not in out_mm_kwargs:
                return [cfg.image_token_index]

            item = out_mm_kwargs["image"][item_idx]
            if item is None:
                return [cfg.image_token_index]

            pixel_values = item.get("pixel_values")
            spatial_shapes = item.get("spatial_shapes")

            if spatial_shapes is not None and spatial_shapes.data is not None:
                h, w = spatial_shapes.data[item_idx] if isinstance(spatial_shapes.data, torch.Tensor) else spatial_shapes.data
                num_tokens = int(h) * int(w)
            elif pixel_values is not None and isinstance(pixel_values.data, torch.Tensor):
                # Assume square grid without CLS
                _, _, height, width = pixel_values.data.shape
                # SigLIP uses patch_size from vision config; divide to get tokens
                if isinstance(cfg.vision_config, SiglipVisionConfig):
                    patch = cfg.vision_config.patch_size
                    num_tokens = (height // patch) * (width // patch)
                else:
                    num_tokens = num_tokens_default
            else:
                num_tokens = num_tokens_default

            if cfg.select_vision_tokens > 0:
                num_tokens = min(num_tokens, cfg.select_vision_tokens)

            if (
                isinstance(cfg.vision_config, SiglipVisionConfig)
                and cfg.vision_feature_select_strategy == "cls_patch"
            ):
                num_tokens += 1
            return [cfg.image_token_index] * num_tokens

        return [
            PromptReplacement(
                modality="image",
                target=[cfg.image_token_index],
                replacement=get_replacement,
            )
        ]


class LongCapProjector(nn.Module):
    def __init__(
        self,
        vision_hidden_size: int,
        text_hidden_size: int,
        projector_dim: int,
        projector_hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        hidden = projector_dim if projector_dim and projector_dim > 0 else text_hidden_size
        self.linear_1 = ColumnParallelLinear(
            vision_hidden_size,
            hidden,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.linear_1",
        )
        self.act = get_act_fn(projector_hidden_act)
        self.linear_2 = RowParallelLinear(
            hidden,
            text_hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.linear_2",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.linear_1(x)
        x = self.act(x)
        x, _ = self.linear_2(x)
        return x


@MULTIMODAL_REGISTRY.register_processor(
    LongCapMultiModalProcessor,
    info=LongCapProcessingInfo,
    dummy_inputs=LongCapDummyInputsBuilder,
)
class LongCapForConditionalGeneration(nn.Module, SupportsLoRA, SupportsMultiModal, SupportsPP):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.": "language_model.",
            "vision_tower.": "vision_tower.",
            "projector.net.0.": "multi_modal_projector.linear_1.",
            "projector.net.2.": "multi_modal_projector.linear_2.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<image>"
        raise ValueError("Only image modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: LongCapConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.vllm_config = vllm_config
        self.multimodal_config = multimodal_config

        with self._mark_tower_model(vllm_config, "image"):
            if isinstance(config.vision_config, Siglip2VisionConfig):
                self.vision_tower = Siglip2Model(
                    config=config.vision_config,
                    quant_config=quant_config,
                    multimodal_config=multimodal_config,
                    prefix=maybe_prefix(prefix, "vision_tower"),
                )
                vision_hidden = config.vision_config.hidden_size
            elif isinstance(config.vision_config, SiglipVisionConfig):
                self.vision_tower = SiglipVisionModel(
                    config.vision_config,
                    quant_config=quant_config,
                    multimodal_config=multimodal_config,
                    prefix=maybe_prefix(prefix, "vision_tower"),
                )
                vision_hidden = config.vision_config.hidden_size
            else:
                raise ValueError(f"Unsupported vision config: {type(config.vision_config)}")

            self.multi_modal_projector = LongCapProjector(
                vision_hidden_size=vision_hidden,
                text_hidden_size=config.text_config.hidden_size,
                projector_dim=config.projector_dim,
                projector_hidden_act=config.projector_hidden_act,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "multi_modal_projector"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> LongCapImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        pixel_attention_mask = kwargs.pop("pixel_attention_mask", None)
        spatial_shapes = kwargs.pop("spatial_shapes", None)

        if pixel_values is None:
            return None

        if pixel_attention_mask is not None and spatial_shapes is not None:
            return LongCapImagePatchInputs(
                type="patch_values",
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                spatial_shapes=spatial_shapes,
            )

        return LongCapImagePixelInputs(
            type="pixel_values", pixel_values=pixel_values
        )

    def _process_siglip2_input(
        self, image_input: LongCapImagePatchInputs
    ) -> list[torch.Tensor]:
        pixel_values = image_input["pixel_values"]
        spatial_shapes = image_input["spatial_shapes"]

        pixel_values = pixel_values.to(
            dtype=self.vision_tower.vision_model.embeddings.patch_embedding.weight.dtype
        )
        lengths_cpu = (spatial_shapes[:, 0] * spatial_shapes[:, 1]).to(torch.int32)
        max_seq_len = pixel_values.shape[1]
        lengths = lengths_cpu.to(device=pixel_values.device)

        packed_mask = (
            torch.arange(max_seq_len, device=pixel_values.device)[None, :]
            < lengths[:, None]
        )
        cu_seqlens = torch.zeros(
            lengths.shape[0] + 1, dtype=torch.int32, device=lengths.device
        )
        cu_seqlens[1:] = torch.cumsum(lengths, dim=0)

        max_seqlen = (
            lengths.max().reshape(1)
            if lengths.numel()
            else torch.tensor([0], dtype=torch.int32, device=lengths.device)
        )
        max_seqlen = max_seqlen.to(device=pixel_values.device)

        with set_forward_context(None, self.vllm_config):
            vision_outputs = self.vision_tower(
                pixel_values=pixel_values,
                spatial_shapes=spatial_shapes,
                packed_mask=packed_mask,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
        image_outputs = getattr(vision_outputs, "last_hidden_state", vision_outputs)

        features: list[torch.Tensor] = []
        for img_idx, (feature_h, feature_w) in enumerate(spatial_shapes.tolist()):
            feature_len = feature_h * feature_w
            feature = image_outputs[img_idx, :feature_len]
            features.append(feature)
        return features

    def _process_siglip_input(
        self, image_input: LongCapImagePixelInputs
    ) -> torch.Tensor | list[torch.Tensor]:
        outputs = self.vision_tower(
            pixel_values=image_input["pixel_values"],
            interpolate_pos_encoding=False,
            select_layers=[self.config.vision_feature_layer],
            feature_select_strategy=self.config.vision_feature_select_strategy,
        )
        if isinstance(outputs, torch.Tensor):
            hidden_states = outputs
        else:
            hidden_states = getattr(outputs, "last_hidden_state", outputs)

        if self.config.vision_feature_select_strategy == "patch":
            hidden_states = hidden_states[:, 1:]  # drop CLS

        if (
            self.config.select_vision_tokens > 0
            and hidden_states.shape[1] > self.config.select_vision_tokens
        ):
            hidden_states = hidden_states[:, : self.config.select_vision_tokens]
        return hidden_states

    def _process_image_input(
        self, image_input: LongCapImageInputs
    ) -> torch.Tensor | list[torch.Tensor]:
        if image_input["type"] == "patch_values":
            features = self._process_siglip2_input(image_input)
            projected = []
            for feat in features:
                if (
                    self.config.select_vision_tokens > 0
                    and feat.shape[0] > self.config.select_vision_tokens
                ):
                    feat = feat[: self.config.select_vision_tokens]
                projected.append(self.multi_modal_projector(feat))
            return projected

        image_features = self._process_siglip_input(image_input)
        if isinstance(image_features, torch.Tensor):
            return self.multi_modal_projector(image_features)

        feature_sizes = [feat.shape[0] for feat in image_features]
        projected = self.multi_modal_projector(torch.cat(image_features))
        projected = torch.split(projected, feature_sizes)
        return projected

    def embed_multimodal(self, **kwargs: object) -> Sequence[torch.Tensor]:
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return []
        return self._process_image_input(image_input)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None

        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="multi_modal_projector",
            tower_model="vision_tower",
        )
