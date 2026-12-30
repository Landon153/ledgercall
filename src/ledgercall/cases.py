"""Generate balanced routing examples. Entire sentence patterns belong to one split."""

import csv
import hashlib
import json
from importlib.resources import files
from itertools import product

from .ledger import CATEGORIES, MONTHS, TOOLS

TRAIN = {
    "total_spent": [
        "How much went toward {c} this {m}?",
        "{m} bill for {c}?",
        "Cost of {m} {c}?",
        "{c} spending in {m}",
        "Show my expenses for {c} in {m}.",
        "Total {c} expenditure for {m} please.",
        "How much did I spend on {c} in {m}?",
        "Show gross {c} spending for {m}.",
        "Add up my {m} {c} charges.",
        "What did {c} cost in {m} before refunds?",
        "Give me the total paid for {c} in {m}.",
    ],
    "total_returned": [
        "What did the store return to me for {m} {c}?",
        "{m} {c} credit amount",
        "Total refunded for {c} during {m}?",
        "How much was credited back for {c} this {m}?",
        "Show {c} reimbursements for {m}.",
        "Add up the {c} returns in {m}.",
        "How much came back for {c} in {m}?",
        "Sum my {m} {c} refunds.",
        "What was refunded on {c} in {m}?",
        "Show all credits for {m} {c} in dollars.",
        "How much money did I get back on {c} during {m}?",
    ],
    "purchase_count": [
        "Give the count of {c} bills in {m}.",
        "{c} in {m} - how many purchases?",
        "Tally {m} transactions for {c}.",
        "How many separate charges for {m} {c}?",
        "Quantity of {c} orders in {m}",
        "Count payments for {c} during {m}.",
        "How many times did I buy {c} in {m}?",
        "Count my {m} {c} purchases.",
        "Number of {c} payments during {m}?",
        "How often did I pay for {c} in {m}?",
        "Count the charges for {c} in {m}.",
    ],
    "abstain": [
        "Buy {c} for me in {m}.",
        "Can you change my spending limit for {m} {c}?",
        "Send my {m} {c} statement to the team.",
        "Dispute the {c} charge in {m}.",
        "Which day had the highest {c} costs in {m}?",
        "Please make a new {c} payment in {m}.",
        "Cancel my {m} {c} payments.",
        "Predict next year's costs using {m} {c}.",
        "Move money to my {c} budget in {m}.",
        "Who was my biggest {c} merchant in {m}?",
        "Delete every {m} {c} record.",
    ],
}

HOLDOUT = {
    "total_spent": ["What is the sum of {c} expenses during {m}?", "{m} {c} spend in dollars?"],
    "total_returned": ["Total money returned for {m} {c}?", "What were my {c} refunds in {m}?"],
    "purchase_count": ["How many {c} transactions did I make in {m}?", "{m} {c} purchase count?"],
    "abstain": ["Reverse my last {c} payment in {m}.", "Forecast {m} {c} prices for next year."],
}


def examples(split: str) -> list[dict]:
    if split == "challenge":
        with files("ledgercall").joinpath("challenge.csv").open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    patterns = {"train": TRAIN, "holdout": HOLDOUT}[split]
    return [
        {
            "question": pattern.format(m=m, c=c),
            "tool": tool,
            "month": m,
            "category": c,
        }
        for tool in TOOLS
        for pattern, m, c in product(patterns[tool], MONTHS, CATEGORIES)
    ]


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
