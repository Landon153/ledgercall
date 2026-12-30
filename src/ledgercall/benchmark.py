"""Measure post-policy tool + argument matches, including intentional no-calls."""

import math
from time import perf_counter

from .cases import examples, fingerprint
from .ledger import TOOLS, answer


def evaluate(router, threshold=0.65, split="holdout"):
    rows = examples(split)
    matches = dict.fromkeys(TOOLS, 0)
    elapsed = []
    mistakes = []
    router("Warm up the model")
    for row in rows:
        gold = row["tool"]
        expected = None if gold == "abstain" else {k: row[k] for k in ("tool", "category", "month")}
        start = perf_counter()
        response = answer(row["question"], router, threshold)
        elapsed.append((perf_counter() - start) * 1000)
        if response["call"] == expected:
            matches[gold] += 1
        else:
            mistakes.append(
                {
                    "question": row["question"],
                    "expected": gold,
                    "predicted": (response["call"] or {}).get("tool", "abstain"),
                }
            )
    elapsed.sort()
    return {
        "split": split,
        "sha256": fingerprint(rows),
        "threshold": threshold,
        "total": len(rows),
        "correct": sum(matches.values()),
        "correct_by_label": matches,
        "latency_ms": {
            f"p{p}": round(elapsed[math.ceil(p * len(rows) / 100) - 1], 2) for p in (50, 95)
        },
        "mistakes": mistakes,
    }
