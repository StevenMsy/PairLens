"""Frozen embedding and first dense decoder of GLM-4.7."""

from transformers.models.glm4_moe.configuration_glm4_moe import Glm4MoeConfig
from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeModel

from PairLens.BottomModel.deepseekv31_bottom_original import load_dense_first_decoder


def load_bottom(model_path, *, dtype, device):
    return load_dense_first_decoder(model_path, Glm4MoeConfig, Glm4MoeModel, dtype=dtype, device=device)
