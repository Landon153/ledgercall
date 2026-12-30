"""Score four candidate continuations using SmolLM2's tied output embeddings."""

import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoTokenizer

from .cases import examples, fingerprint
from .ledger import TOOLS

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PROMPT = """Choose one ledger operation.
A: total spending
B: refunds received
C: number of purchases
D: unsupported request
Question: {}
Answer:"""


def load_base(local=None):
    source = local or BASE
    opts = {"local_files_only": True} if local else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **opts)
    model = AutoModel.from_pretrained(source, use_safetensors=True, **opts)
    if not model.config.tie_word_embeddings:
        raise ValueError("The routing head requires tied input and output embeddings")
    return Router(model, tokenizer)


class Router:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token
        labels = [tokenizer.encode(" " + s, add_special_tokens=False) for s in "ABCD"]
        if any(len(ids) != 1 for ids in labels) or len({ids[0] for ids in labels}) != 4:
            raise ValueError("Each choice must map to one distinct token")
        self.tokens = [ids[0] for ids in labels]

    def logits(self, questions):
        batch = self.tokenizer(
            [PROMPT.format(q) for q in questions],
            padding=True,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)
        hidden = self.model(**batch, use_cache=False).last_hidden_state[:, -1]
        head = self.model.get_input_embeddings().weight[self.tokens]
        return hidden @ head.T

    @torch.inference_mode()
    def __call__(self, question):
        probs = self.logits([question])[0].softmax(dim=0)
        score, index = probs.max(0)
        return TOOLS[index.item()], score.item()


def train(out: Path, local=None, device="cpu", epochs=3, batch_size=8, seed=17):
    if min(epochs, batch_size) < 1:
        raise ValueError("Epochs and batch size must be positive")
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    router = load_base(local)
    config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=["q_proj", "v_proj"],
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
    )
    model = get_peft_model(router.model, config).to(device)
    router.model = model
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0003)
    rows = examples("train")
    metadata = {
        "base": BASE if not local else Path(local).name,
        "revision": REVISION if not local else None,
        "train_sha256": fingerprint(rows),
        "seed": seed,
        "batch_size": batch_size,
        "epochs": epochs,
        "device": device,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "loss": [],
    }
    for epoch in range(epochs):
        rng.shuffle(rows)
        total = 0.0
        for i in range(0, len(rows), batch_size):
            group = rows[i : i + batch_size]
            y = torch.tensor([TOOLS.index(r["tool"]) for r in group], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                router.logits([r["question"] for r in group]), y
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(group)
        metadata["loss"].append(total / len(rows))
        print(f"Epoch {epoch + 1} | training loss {total / len(rows):.4f}", flush=True)
    model.save_pretrained(out / "adapter")
    merged = model.eval().cpu().merge_and_unload(safe_merge=True)
    merged.save_pretrained(out / "merged")
    router.tokenizer.save_pretrained(out / "merged")
    (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
