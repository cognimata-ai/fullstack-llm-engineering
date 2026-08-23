"""Generate `router_eval.json` — the eval log the whole part analyses.

**This log is synthetic, and saying so is the point.**

Part 03 is about deciding whether a measured difference is real. That argument
has to be checkable: the chapter, the slides, the notebook and the exercise all
quote the same p-values and intervals, and a reader must be able to re-derive
every one of them without a key, without a GPU and without waiting on 300 model
calls. A committed recording of a real run cannot do that -- it is only as
reproducible as the provider's weights on the day it was taken, and this
repository has no key with which to take it.

So the *model* here is fabricated and the *arithmetic* is not. Each case is
assigned a five-repeat outcome pattern per prompt variant, chosen so that the
log reproduces a failure mode that is extremely common in practice and that the
source notebook this part adapts walks straight into: a single pass over 30
cases shows 73.3% -> 93.3%, and the improvement does not survive repeats.

Regenerate with:

    uv run python parts/part-03-empirical-prompting/data/make_eval_log.py

The output is deterministic -- there is no randomness in here at all -- so the
file it writes is byte-identical every time and safe to commit.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent

BASELINE = "sp-001"
CANDIDATE = "sp-002"
REPEATS = 5

# Outcome patterns over five repeats, per prompt variant. Bit 0 is repeat 1.
# The group names are the story each row tells; `docs` explains why a real
# router would behave that way, so the fixture is arguable rather than magic.
GROUPS: dict[str, tuple[str, str, str]] = {
    "solid": (
        "11111",
        "11111",
        "unambiguous cases; both prompts get them every time",
    ),
    "regressed": (
        "11111",
        "10100",
        "sp-002's explicit rules over-trigger and pull these out of BILLING; "
        "the run-1 outcome was the lucky one",
    ),
    "baseline-wobble": (
        "11011",
        "11111",
        "sp-001 is unstable here, sp-002 is not",
    ),
    "candidate-wobble": (
        "11111",
        "11011",
        "sp-002 is unstable here, sp-001 is not",
    ),
    "candidate-unlucky": (
        "11111",
        "01111",
        "sp-002 is right four times in five and missed the one run we scored",
    ),
    "fixed": (
        "00000",
        "11111",
        "the genuine wins: sp-002's disambiguation rules address exactly these",
    ),
    "baseline-unlucky": (
        "01111",
        "11111",
        "sp-001 is right four times in five and missed the one run we scored",
    ),
    "coin-flip": (
        "00000",
        "10100",
        "genuinely ambiguous; sp-002 is wrong more often than not and happened "
        "to be right on run 1",
    ),
}

ASSIGNMENT: dict[str, list[str]] = {
    "solid": [
        "TC001",
        "TC003",
        "TC004",
        "TC006",
        "TC009",
        "TC016",
        "TC017",
        "TC019",
        "TC023",
        "TC027",
        "TC028",
        "TC030",
    ],
    "regressed": ["TC013", "TC014", "TC026"],
    "baseline-wobble": ["TC012", "TC025"],
    "candidate-wobble": ["TC002", "TC011", "TC015"],
    "candidate-unlucky": ["TC007", "TC010"],
    "fixed": ["TC008", "TC018", "TC020", "TC024"],
    "baseline-unlucky": ["TC005", "TC029"],
    "coin-flip": ["TC021", "TC022"],
}

# Where each case lands when it lands wrong. A log of booleans cannot support
# error analysis, and error analysis is what turns a p-value into a next step.
WRONG_LABEL: dict[str, str] = {
    "TC002": "RETURNS",
    "TC005": "ACCOUNT_MANAGEMENT",
    "TC007": "TECHNICAL_SUPPORT",
    "TC008": "RETURNS",
    "TC010": "PRODUCT_INQUIRY",
    "TC011": "ORDER_STATUS",
    "TC012": "TECHNICAL_SUPPORT",
    "TC013": "BILLING",
    "TC014": "ACCOUNT_MANAGEMENT",
    "TC015": "BILLING",
    "TC018": "ACCOUNT_MANAGEMENT",
    "TC020": "BILLING",
    "TC021": "ACCOUNT_MANAGEMENT",
    "TC022": "ESCALATION",
    "TC024": "BILLING",
    "TC025": "PRODUCT_INQUIRY",
    "TC026": "ACCOUNT_MANAGEMENT",
    "TC029": "ACCOUNT_MANAGEMENT",
}


def group_of(case_id: str) -> str:
    for group, ids in ASSIGNMENT.items():
        if case_id in ids:
            return group
    raise KeyError(f"{case_id} is in no group")


def main() -> None:
    with (HERE / "v1_test_cases.csv").open(newline="", encoding="utf-8") as handle:
        cases = list(csv.DictReader(handle))

    assigned = [case_id for ids in ASSIGNMENT.values() for case_id in ids]
    assert len(assigned) == len(set(assigned)) == len(cases), "every case exactly once"

    outcomes = []
    for case in cases:
        case_id = case["test_id"]
        group = group_of(case_id)
        expected = case["expected_department"]
        wrong = WRONG_LABEL.get(case_id, "ESCALATION")
        for variant, bits in ((BASELINE, GROUPS[group][0]), (CANDIDATE, GROUPS[group][1])):
            for repeat, bit in enumerate(bits, start=1):
                outcomes.append(
                    {
                        "case_id": case_id,
                        "variant": variant,
                        "repeat": repeat,
                        "expected": expected,
                        "predicted": expected if bit == "1" else wrong,
                    }
                )

    payload = {
        "meta": {
            "synthetic": True,
            "why": (
                "Generated by make_eval_log.py so every p-value in Part 03 is "
                "re-derivable offline. The model is fabricated; the arithmetic "
                "downstream of it is not."
            ),
            "task": "customer-support routing, 7 departments",
            "cases": len(cases),
            "variants": [BASELINE, CANDIDATE],
            "repeats": REPEATS,
            "calls": len(outcomes),
            "groups": {
                name: {"baseline": a, "candidate": b, "why": why}
                for name, (a, b, why) in GROUPS.items()
            },
        },
        "cases": [
            {
                "case_id": c["test_id"],
                "message": c["customer_message"],
                "expected": c["expected_department"],
                "category": c["category"],
                "group": group_of(c["test_id"]),
            }
            for c in cases
        ],
        "outcomes": outcomes,
    }

    out = HERE / "router_eval.json"
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    print(
        f"wrote {out.relative_to(HERE.parent.parent.parent)} "
        f"({len(outcomes)} outcomes, {len(cases)} cases)"
    )


if __name__ == "__main__":
    main()
