"""Command line entry point. Load model dependencies only when needed."""

import argparse
import json
from pathlib import Path

from .benchmark import evaluate
from .cases import examples
from .ledger import answer


def main():
    parser = argparse.ArgumentParser(prog="ledgercall")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU thread count")
    commands = parser.add_subparsers(dest="cmd", required=True)
    samples = commands.add_parser("data", help="Print generated JSONL")
    samples.add_argument("split", choices=["train", "holdout", "challenge"])
    fit = commands.add_parser("train", help="Fit LoRA and save merged FP32 weights")
    fit.add_argument("out", type=Path)
    fit.add_argument("--local", type=Path, help="Offline copy of the base checkpoint")
    fit.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--batch-size", type=int, default=8)
    pack = commands.add_parser("quantize", help="Convert merged weights to weight-only INT8")
    pack.add_argument("merged", type=Path)
    pack.add_argument("out", type=Path)
    for name in ("ask", "eval", "serve"):
        command = commands.add_parser(name)
        command.add_argument("model", help="Checkpoint directory or 'base' for pinned SmolLM2")
        if name == "ask":
            command.add_argument("question")
        elif name == "eval":
            command.add_argument("--split", choices=["holdout", "challenge"], default="holdout")
        elif name == "serve":
            command.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.cmd == "data":
        for row in examples(args.split):
            print(json.dumps(row))
        return

    import torch

    from .model import load_base, train
    from .quantize import export, load_router

    torch.set_num_threads(args.threads)
    if args.cmd == "train":
        train(args.out, args.local, args.device, args.epochs, args.batch_size)
        return
    if args.cmd == "quantize":
        export(args.merged, args.out)
        return

    router = load_base() if args.model == "base" else load_router(Path(args.model))
    if args.cmd == "eval":
        print(json.dumps(evaluate(router, split=args.split), indent=2))
    elif args.cmd == "ask":
        print(json.dumps(answer(args.question, router), indent=2))
    else:
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(router), host="127.0.0.1", port=args.port)
