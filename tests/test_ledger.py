from collections import Counter

import pytest
from fastapi.testclient import TestClient

from ledgercall.api import create_app
from ledgercall.benchmark import evaluate
from ledgercall.cases import examples
from ledgercall.ledger import TOOLS, Call, answer, execute, parse_scope


def test_gross_spending_excludes_refunds():
    def read(tool):
        return execute(Call(tool, "January", "travel"))

    assert read("total_spent") == {"value": 6325, "unit": "USD cents"}
    assert read("total_returned") == {"value": 725, "unit": "USD cents"}
    assert read("purchase_count") == {"value": 2, "unit": "purchases"}
    assert execute(Call("total_returned", "January", "meals"))["value"] == 0


@pytest.mark.parametrize(
    "question",
    [
        "January travel and software",
        "January and February meals",
        "travel",
        "April groceries",
        "March mealstuff",
        "March",
    ],
)
def test_skip_model_if_scope_is_unclear(question):
    assert answer(question, lambda _: pytest.fail("Unexpected inference"))["call"] is None


@pytest.mark.parametrize(
    "tool,score",
    [
        ("abstain", 1),
        ("delete", 1),
        ("total_returned", 0.64),
        ("purchase_count", 1.5),
    ],
)
def test_no_unapproved_call(tool, score):
    assert answer("January travel", lambda _: (tool, score))["call"] is None


def test_invalid_arguments():
    with pytest.raises(ValueError):
        Call("total_spent", "January", "bogus")


def test_splits_are_distinct_and_balanced():
    seen = set()
    for split, size in [("train", 528), ("holdout", 96), ("challenge", 24)]:
        rows = examples(split)
        assert Counter(r["tool"] for r in rows) == dict.fromkeys(TOOLS, size // 4)
        for r in rows:
            assert r["question"] not in seen
            seen.add(r["question"])
            assert parse_scope(r["question"]) == (r["month"], r["category"])


def test_abstention_baseline():
    report = evaluate(lambda _: ("abstain", 1.0), split="challenge")
    assert report["correct"] == 6
    assert len(report["mistakes"]) == 18


def test_api():
    client = TestClient(create_app(lambda _: ("purchase_count", 0.9)))
    assert "Ask the ledger" in client.get("/").text
    assert client.get("/health").json()["status"] == "ready"
    data = client.post("/query", json={"question": "MARCH meals?"}).json()
    assert data["result"]["value"] == 2
    assert data["call"]["month"] == "March"
    for bad in [{"question": "  "}, {"question": "q" * 301}, {"question": "q", "tool": "delete"}]:
        assert client.post("/query", json=bad).status_code == 422
