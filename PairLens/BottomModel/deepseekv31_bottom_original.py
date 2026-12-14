"""Frozen embedding and first dense decoder of DeepSeek-V3.1."""

from contextlib import contextmanager, ExitStack
import json
from math import ceil
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn


class FirstDecoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.norm = nn.Identity()
        self.config = model.config

    def forward(self, input_ids, attention_mask=None):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
        ).last_hidden_state


def dequantize_blocks(weight, scales, block_size, dtype, device):
    rows, cols = weight.shape
    height, width = block_size
    if scales.shape != (ceil(rows / height), ceil(cols / width)):
        raise ValueError(f"Invalid FP8 scale grid {scales.shape} for weight {weight.shape}")
    scales = scales.to(device)
    if scales.dtype == torch.uint8:
        scales = torch.exp2(scales.float() - 127)
    else:
        scales = scales.float()
    output = torch.empty((rows, cols), device=device, dtype=dtype)
    for start in range(0, rows, height * 8):
        end = min(start + height * 8, rows)
        grid = scales[start // height : ceil(end / height)]
        factors = grid.repeat_interleave(height, 0).repeat_interleave(width, 1)
        output[start:end] = weight[start:end].to(device, torch.float32) * factors[:end-start, :cols]
    return output


@contextmanager
def open_checkpoint(root):
    root = Path(root)
    index = root / "model.safetensors.index.json"
    with ExitStack() as stack:
        handles = {}
        if index.is_file():
            shards = json.loads(index.read_text())["weight_map"]
        else:
            name = "model.safetensors"
            handles[name] = stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
            shards = dict.fromkeys(handles[name].keys(), name)

        def read(key):
            shard = shards[key]
            if shard not in handles:
                handles[shard] = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
            return handles[shard].get_tensor(key)

        yield shards, read


def load_dense_first_decoder(model_path, config_cls, model_cls, *, dtype, device, attn_implementation="eager"):
    root = Path(model_path).expanduser()
    settings = json.loads((root / "config.json").read_text())
    if settings.get("model_type") != config_cls.model_type:
        raise ValueError(f"Expected a {config_cls.model_type} checkpoint in {root}")
    block_size = settings.pop("quantization_config", {}).get("weight_block_size", [128, 128])
    config = config_cls.from_dict(settings)
    if getattr(config, "first_k_dense_replace", 1) < 1:
        raise ValueError("Expected a dense first decoder")
    config.num_hidden_layers = 1
    if getattr(config, "layer_types", None) is not None:
        config.layer_types = config.layer_types[:1]
    config.use_cache = False
    config._attn_implementation = attn_implementation
    with torch.device("meta"):
        bottom = FirstDecoder(model_cls(config))

    weights = {}
    quantized = []
    opened = set()
    with open_checkpoint(root) as (shards, read):
        for name in bottom.state_dict():
            opened.add(shards[name])
            weight = read(name)
            if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                scale_name = name.removesuffix(".weight") + ".weight_scale_inv"
                opened.add(shards[scale_name])
                weights[name] = dequantize_blocks(weight, read(scale_name), block_size, dtype, device)
                quantized.append(name)
            else:
                weights[name] = weight.to(device=device, dtype=dtype)
    bottom.load_state_dict(weights, assign=True)
    bottom.model.rotary_emb = type(bottom.model.rotary_emb)(config, device=device)
    bottom.load_audit = {
        "model_path": str(root), "bottom_num_layers": 1, "routing_mode": "dense_first_layer",
        "attention_implementation": attn_implementation,
        "output_before_final_norm": True, "dequantized_weights": quantized,
        "opened_shards": sorted(opened),
    }
    return bottom.eval().requires_grad_(False)


def load_bottom(model_path, *, dtype, device):
    from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Model

    return load_dense_first_decoder(model_path, DeepseekV3Config, DeepseekV3Model, dtype=dtype, device=device)
