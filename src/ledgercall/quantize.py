"""Build a CPU deployment artifact. Linear layers use dynamic INT8 kernels."""

import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .model import Router, load_base


def convert(model):
    if torch.backends.quantized.engine == "none":
        if "qnnpack" not in torch.backends.quantized.supported_engines:
            raise RuntimeError("This PyTorch build has no CPU quantization engine")
        torch.backends.quantized.engine = "qnnpack"
    return torch.ao.quantization.quantize_dynamic(
        model.cpu().eval(), {torch.nn.Linear}, dtype=torch.qint8, inplace=True
    )


def export(merged: Path, out: Path):
    router = load_base(merged)
    model = convert(router.model)
    out.mkdir(parents=True, exist_ok=False)
    model.config.save_pretrained(out)
    router.tokenizer.save_pretrained(out)
    torch.save(model.state_dict(), out / "weights.pt")
    info = {
        "engine": torch.backends.quantized.engine,
        "torch": torch.__version__,
        "fp32_bytes": (merged / "model.safetensors").stat().st_size,
        "int8_bytes": (out / "weights.pt").stat().st_size,
    }
    (out / "export.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


def load_router(path: Path):
    if not (path / "weights.pt").is_file():
        return load_base(path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    model = convert(AutoModel.from_config(config))
    weights = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return Router(model.eval(), AutoTokenizer.from_pretrained(path, local_files_only=True))
