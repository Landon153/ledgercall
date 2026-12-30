"""Weight-only INT8 storage with portable, floating-point matrix multiplies."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .model import Router, load_base


class RowInt8(nn.Module):
    """Keep one scale per output channel. Materialize just the current matrix."""

    def __init__(self, layer: nn.Linear):
        super().__init__()
        if layer.bias is not None:
            raise ValueError("Expected bias-free SmolLM2 projections")
        weight = layer.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        self.register_buffer("scale", scale)
        self.register_buffer("packed", (weight / scale).round().clamp(-127, 127).to(torch.int8))

    def forward(self, x):
        return nn.functional.linear(x, self.packed * self.scale)


def convert(model):
    for name, child in model.named_children():
        if isinstance(child, nn.Linear):
            setattr(model, name, RowInt8(child))
        else:
            convert(child)
    return model


def export(merged: Path, out: Path):
    router = load_base(merged)
    model = convert(router.model)
    out.mkdir(parents=True, exist_ok=False)
    model.config.save_pretrained(out)
    router.tokenizer.save_pretrained(out)
    save_file(model.state_dict(), out / "int8.safetensors")
    info = {
        "scheme": "int8-per-output-channel",
        "torch": torch.__version__,
        "fp32_bytes": (merged / "model.safetensors").stat().st_size,
        "int8_bytes": (out / "int8.safetensors").stat().st_size,
    }
    (out / "export.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


def load_router(path: Path):
    if not (path / "int8.safetensors").is_file():
        return load_base(path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    model = convert(AutoModel.from_config(config))
    weights = load_file(path / "int8.safetensors")
    model.load_state_dict(weights, strict=True)
    return Router(model.eval(), AutoTokenizer.from_pretrained(path, local_files_only=True))
