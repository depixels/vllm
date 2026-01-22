# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for the LongCap multimodal model.

The training repo defines a lightweight config that stores the underlying
vision / text model paths. vLLM expands it into full HF configs so the model
can be instantiated without relying on `trust_remote_code`.
"""

from __future__ import annotations

from typing import Any

from transformers import AutoConfig, PretrainedConfig, Siglip2VisionConfig, SiglipVisionConfig


def _load_sub_config(config: Any, default_path: str) -> PretrainedConfig:
    """Normalize dict / path / config objects into HF config instances."""
    if isinstance(config, PretrainedConfig):
        return config
    if isinstance(config, dict):
        return AutoConfig.for_model(config.get("model_type"), **config)
    return AutoConfig.from_pretrained(default_path)


class LongCapConfig(PretrainedConfig):
    model_type = "longcap"

    def __init__(
        self,
        vision_model_name_or_path: str = "google/siglip2-base-patch16-224",
        vision_tower_type: str = "siglip2",
        llm_model_name_or_path: str = "Qwen/Qwen3-8B",
        vision_config: dict | PretrainedConfig | None = None,
        text_config: dict | PretrainedConfig | None = None,
        projector_dim: int = 0,
        projector_hidden_act: str = "gelu",
        select_vision_tokens: int = -1,
        image_token_index: int = -200,
        image_token: str = "<image>",
        vision_feature_layer: int = -2,
        vision_feature_select_strategy: str = "patch",
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        self.vision_model_name_or_path = vision_model_name_or_path
        self.vision_tower_type = vision_tower_type
        self.llm_model_name_or_path = llm_model_name_or_path

        # Load nested configs from dict / path so the model code can rely on
        # standard HF config objects.
        self.vision_config = _load_sub_config(
            vision_config, vision_model_name_or_path
        )
        self.text_config = _load_sub_config(text_config, llm_model_name_or_path)

        # Projector + feature selection knobs
        self.projector_dim = projector_dim
        self.projector_hidden_act = projector_hidden_act
        self.select_vision_tokens = select_vision_tokens
        self.image_token_index = image_token_index
        self.image_token = image_token
        self.vision_feature_layer = vision_feature_layer
        self.vision_feature_select_strategy = vision_feature_select_strategy

    @property
    def hidden_size(self) -> int:
        return getattr(self.text_config, "hidden_size", None) or getattr(
            self.text_config, "n_embd", None
        )

    @property
    def num_image_tokens(self) -> int:
        """Default number of visual tokens emitted by the vision tower."""
        if isinstance(self.vision_config, SiglipVisionConfig):
            side = self.vision_config.image_size // self.vision_config.patch_size
            return side * side
        if isinstance(self.vision_config, Siglip2VisionConfig):
            return self.vision_config.num_patches
        # Fallback: assume square grid based on patch size if available.
        if hasattr(self.vision_config, "image_size") and hasattr(
            self.vision_config, "patch_size"
        ):
            side = (
                int(self.vision_config.image_size)
                // int(self.vision_config.patch_size)
            )
            return side * side
        return 0
