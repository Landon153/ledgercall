# LedgerCall

[![Checks](https://github.com/Landon153/ledgercall/actions/workflows/checks.yml/badge.svg)](https://github.com/Landon153/ledgercall/actions/workflows/checks.yml)

A local lab for teaching a small language model when to call a finance tool and when to decline. Train a LoRA adapter on a laptop, export a smaller checkpoint, and inspect each decision in a browser.

> **How much did I spend on travel in January?**  
> `total_spent(month="January", category="travel")` → **$63.25**  
> Two charges of $18.00 and $45.25 count toward gross spending. A separate $7.25 credit appears under refunds.

The [synthetic ledger](src/ledgercall/ledger.csv) covers January through March and four categories — travel, groceries, software and meals. The application has no bank connection or write operations.

## Run locally

Use Python 3.11–3.13. The first training run downloads a pinned [SmolLM2-135M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Allow space for PyTorch and roughly 1 GB of model files.

```bash
git clone https://github.com/Landon153/ledgercall.git
cd ledgercall
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model,dev]'

ledgercall train runs/q1
ledgercall quantize runs/q1/merged runs/q1/int8
ledgercall ask runs/q1/int8 "How much did I spend on travel in January?"
ledgercall serve runs/q1/int8
```

Open [the query lab](http://127.0.0.1:8000/) or [the API explorer](http://127.0.0.1:8000/docs). For faster training on Apple Silicon, add `--device mps` to the training command. CUDA users can pass `--device cuda`. Training defaults to CPU. Each run needs a fresh output directory.

```bash
curl -s http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What were my groceries refunds in February?"}'
```

The response includes the chosen call, its score and the result in integer USD cents or purchases. A missing category returns a null call and a reason.

## How the model makes a decision

1. [Generate examples](src/ledgercall/cases.py) from 44 training patterns across 12 month and category pairs. The four labels have equal support.
2. [Fit rank-8 LoRA](src/ledgercall/model.py) to query and value projections. Score four possible next tokens with the model's tied embedding matrix. Cross-entropy trains only the choice among spending, refunds, purchase count and abstention.
3. [Merge and compress](src/ledgercall/quantize.py) the adapter into FP32 weights and store each linear projection in signed INT8 with one scale per output row. Embeddings stay in FP32. The portable implementation expands one matrix at a time for floating-point arithmetic.
4. [Validate and execute](src/ledgercall/ledger.py) a single read-only call. Python extracts one recognized month and category, enforces the tool allowlist and skips low-scoring choices below 0.65. The score is a four-way softmax, not a calibrated probability of correctness.

## What changed after training?

One Apple M1 Pro run used MPS for three epochs, then CPU inference with four threads and one request at a time. Latency includes routing and any local ledger lookup, excluding model loading and HTTP. Each JSON report links every error to its input.

| Model | Template cases | Hand-written cases | Template p50 / p95 | Weight file |
| --- | ---: | ---: | ---: | ---: |
| Base | [30/96](reports/base-holdout.json) | [5/24](reports/base-challenge.json) | 58 / 66 ms | 257 MiB (BF16 source) |
| Merged LoRA | [96/96](reports/merged-holdout.json) | [15/24](reports/merged-challenge.json) | 138 / 176 ms | 513 MiB |
| Weight-only INT8 | [96/96](reports/int8-holdout.json) | [16/24](reports/int8-challenge.json) | 256 / 310 ms | 210 MiB |

**The hand-written set is the more useful generalization check.** The 96 cases use eight new sentence patterns, but they informed development. The [24 additional questions](src/ledgercall/challenge.csv) were written after training. Scoring requires the correct tool and both arguments or a correct abstention. A one-question difference on this small set is inconclusive.

The [INT8 export](reports/export.json) saved 59% of the merged weight file size. It was slower on this CPU. An earlier dynamic quantization experiment also compressed activations and matched only 41 of 96 template cases. The final export keeps activations in floating point.

### Reproduce the comparison

```bash
ledgercall data train > runs/train.jsonl
for model in base runs/q1/merged runs/q1/int8; do
  ledgercall eval "$model"
  ledgercall eval "$model" --split challenge
done
```

The [training record](reports/training.json) comes from a local snapshot named `smol-base` of the pinned revision above. To train offline, pass `--local /path/to/snapshot`. The model file SHA-256 for this run was `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`. Only source, synthetic fixtures and measurement reports are committed. Metrics can vary across devices and library versions.

## Limitations and tests

The model handles a single query at a time. It can confuse money in with money out or answer an unsupported request. For example, it treated a question about the most expensive January travel purchase as a request for the total. The parser only recognizes explicit supported words and can miss unsupported qualifiers. Use the included fictitious data for experiments.

```bash
ruff check .
ruff format --check .
pytest -q
```

The tests cover amounts, scope checks, split overlap, API validation and a complete train → merge → pack → reload cycle with a tiny offline transformer. For a lightweight run, install only `.[dev]` and run `pytest tests/test_ledger.py`.

## Acknowledgment

Hemanth Teja Yanambaka's [finance function-calling project](https://github.com/HemanthTejaY/LLM-FineTuning-Quantization-Deployment-Finance) inspired the experiment. LedgerCall uses independently written code, synthetic data and local measurements. The [reference license](https://github.com/HemanthTejaY/LLM-FineTuning-Quantization-Deployment-Finance/blob/69d118f9bd97536cab86247422fd5d90aaa2b56e/LICENSE) limits reuse and redistribution.
