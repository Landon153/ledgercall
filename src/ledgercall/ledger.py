"""Only this module can construct and run calls. All amounts are integer USD cents."""

import csv
import re
from dataclasses import asdict, dataclass
from importlib.resources import files

MONTHS = ("January", "February", "March")
CATEGORIES = ("travel", "groceries", "software", "meals")
TOOLS = ("total_spent", "total_returned", "purchase_count", "abstain")


@dataclass(frozen=True)
class Call:
    tool: str
    month: str
    category: str

    def __post_init__(self):
        if (
            self.tool not in TOOLS[:-1]
            or self.month not in MONTHS
            or self.category not in CATEGORIES
        ):
            raise ValueError("Unknown tool or argument")


def parse_scope(question: str) -> tuple[str, str] | None:
    words = set(re.findall(r"[a-z]+", question.lower()))
    months = [m for m in MONTHS if m.lower() in words]
    categories = [c for c in CATEGORIES if c in words]
    if len(months) == len(categories) == 1:
        return months[0], categories[0]
    return None


def execute(call: Call) -> dict:
    with files("ledgercall").joinpath("ledger.csv").open(encoding="utf-8") as stream:
        amounts = [
            int(row["cents"])
            for row in csv.DictReader(stream)
            if row["month"] == call.month and row["category"] == call.category
        ]
    if call.tool == "purchase_count":
        return {"value": sum(x < 0 for x in amounts), "unit": "purchases"}
    if call.tool == "total_spent":
        return {"value": -sum(x for x in amounts if x < 0), "unit": "USD cents"}
    return {"value": sum(x for x in amounts if x > 0), "unit": "USD cents"}


def answer(question, router, threshold=0.65):
    scope = parse_scope(question)
    if not scope:
        return {"call": None, "reason": "Specify one supported month and one category."}
    tool, score = router(question)
    if tool not in TOOLS[:-1] or not threshold <= score <= 1:
        return {"call": None, "reason": "No confident read-only match.", "score": score}
    call = Call(tool, *scope)
    return {"call": asdict(call), "result": execute(call), "score": score}
