"""Frozen first decoder for dense Qwen3 checkpoints."""

from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from PairLens.BottomModel.deepseekv31_bottom_original import load_dense_first_decoder


def load_bottom(model_path, *, dtype, device):
    return load_dense_first_decoder(
        model_path, Qwen3Config, Qwen3Model, dtype=dtype, device=device,
        attn_implementation="sdpa",
    )
