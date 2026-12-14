"""Frozen first decoder for Qwen2.5 checkpoints."""

from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

from PairLens.BottomModel.deepseekv31_bottom_original import load_dense_first_decoder


def load_bottom(model_path, *, dtype, device):
    return load_dense_first_decoder(
        model_path, Qwen2Config, Qwen2Model, dtype=dtype, device=device,
        attn_implementation="sdpa",
    )
