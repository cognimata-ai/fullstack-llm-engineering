"""Generate Part 14's three fixtures, and verify each before writing it.

    uv run python parts/part-14-agentic-patterns/data/make_fixtures.py

Three files, and they are not the same kind of thing:

* ``tasks.json`` -- **derived and authored, in two declared layers.** Five
  arithmetic-plus-lookup tasks whose gold is recomputed from what the tools
  actually return, and five code-generation tasks with hidden tests. The layers
  are never blended into one rate, for the reason Part 13 stated on its own case
  set: a benchmark whose halves are checked by different instruments has two
  numbers, not one.

* ``behaviours.json`` -- **authored.** One model behaviour per task -- the plan a
  model would write, the tool calls it would make, the candidate answers it would
  produce, the positions it would take in a debate -- rendered into whatever
  shape each pattern asks for. Holding one model fixed across four patterns is
  what makes a difference between two patterns *the pattern's*, and it is also
  what makes every accuracy number in the ledger a fact about this file.

* ``critiques.json`` -- **authored.** Labelled critic replies, for measuring a
  stop rule with no model running.

Six properties are verified rather than assumed, and the script refuses to write
a file that fails any of them:

1. Every lookup task's gold is what the tools actually return, recomputed here
   rather than typed in beside them.
2. No lookup task's gold appears in the result of any *single* tool call, so a
   one-call run cannot reach it.
3. Every code task's reference solution passes its hidden tests, and every
   candidate labelled wrong fails at least one.
4. At least one task's candidate *k+1* scores **below** candidate *k*, so the
   ``keep="last"`` finding has a case that fires rather than an assertion.
5. At least one authored plan diverges from the actions beside it and at least
   one does not, so the divergence instrument has both a positive and a negative
   case. A control that has never fired is not a control -- Part 11's rule.
6. The critique set contains at least one reply the naive sentinel fires on and
   the label calls unfinished, and at least one the sentinel misses and the label
   calls finished. Both error rates, because a stop rule is a classifier.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PART = HERE.parent
if str(PART) not in sys.path:
    sys.path.insert(0, str(PART))

from fsllm.agent import ToolRegistry  # noqa: E402
from fsllm.bench import Task, TestVerifier  # noqa: E402
from fsllm.patterns import Plan, followed  # noqa: E402
from fsllm.types import ToolCall  # noqa: E402

GENERATOR = "parts/part-14-agentic-patterns/data/make_fixtures.py"


# --- the lookup half, derived --------------------------------------------------


LOOKUPS: tuple[dict[str, Any], ...] = (
    {
        "id": "two-docks",
        "question": "We are shipping two of SKU-2201 to the Leeds office. What do they come to?",
        "label": "one lookup and a multiplication",
        "skus": ["SKU-2201"],
        "expression": "{SKU-2201} * 2",
    },
    {
        "id": "dock-and-arm",
        "question": "What do one SKU-2202 and one SKU-1141 come to together?",
        "label": "two lookups and a sum",
        "skus": ["SKU-2202", "SKU-1141"],
        "expression": "{SKU-2202} + {SKU-1141}",
    },
    {
        "id": "three-headsets",
        "question": "The call centre wants three of SKU-5511. What is the total?",
        "label": "one lookup and a multiplication, with a plan that named the wrong tool",
        "skus": ["SKU-5511"],
        "expression": "{SKU-5511} * 3",
    },
    {
        "id": "webcam-gap",
        "question": "How much more is SKU-5512 than SKU-5510?",
        "label": "two lookups and a subtraction",
        "skus": ["SKU-5512", "SKU-5510"],
        "expression": "{SKU-5512} - {SKU-5510}",
    },
    {
        "id": "kvm-kit",
        "question": "A meeting-room kit is one SKU-6620, one SKU-6622 and one SKU-3384. "
        "What does the kit cost?",
        "label": "three lookups and a sum, against a plan that named two steps",
        "skus": ["SKU-6620", "SKU-6622", "SKU-3384"],
        "expression": "{SKU-6620} + {SKU-6622} + {SKU-3384}",
    },
)

PLANS: dict[str, list[str]] = {
    # Named tools in the plan text, so `followed` has something to scan for.
    "two-docks": ["lookup the price of SKU-2201", "calculate two of them"],
    "dock-and-arm": [
        "lookup SKU-2202",
        "lookup SKU-1141",
        "calculate the sum of the two prices",
    ],
    # Deliberately names the wrong tool: the run reaches the right answer with
    # `lookup`, so this is the "ignored the plan and was right anyway" cell.
    "three-headsets": ["search the articles for the headset price", "calculate three of them"],
    "webcam-gap": ["lookup SKU-5512", "lookup SKU-5510", "calculate the difference"],
    # Names two steps for a run that takes four: the "unplanned" column.
    "kvm-kit": ["lookup the three stock codes", "calculate the total"],
}

GUESSES: dict[str, dict[str, str]] = {
    # What a pattern with no tools says. Every one of these is wrong, because a
    # pattern with no tools *is* guessing at a number written in a catalogue.
    "two-docks": {
        "direct": "Two of that dock come to roughly 180 pounds.",
        "step": "Around 180 pounds for the pair.",
        "judged": "The pair is about 180 pounds.",
        "claims": {
            "analyst": ["about 180 pounds", "about 180 pounds"],
            "sceptic": ["I would put it nearer 175 pounds", "about 180 pounds"],
            "pricer": ["roughly 180 pounds", "about 180 pounds"],
        },
    },
    "dock-and-arm": {
        "direct": "Together they are somewhere around 195 pounds.",
        "step": "Call it 195 pounds.",
        "judged": "About 195 pounds for the two.",
        # The sceptic holds out and the pricer moves. That makes changed_minds()
        # and contributions() fire on *different* participants, which is the
        # finding: the one who changed nobody's mind is the decisive vote.
        "claims": {
            "analyst": ["about 195 pounds", "about 195 pounds"],
            "sceptic": ["nearer 190 pounds", "nearer 190 pounds"],
            "pricer": ["about 200 pounds", "about 195 pounds"],
        },
    },
    "three-headsets": {
        "direct": "Three wired headsets are about 120 pounds.",
        "step": "Roughly 120 pounds.",
        "judged": "Three of them come to about 120 pounds.",
        "claims": {
            "analyst": ["about 120 pounds", "about 120 pounds"],
            "sceptic": ["closer to 115 pounds", "about 120 pounds"],
            "pricer": ["about 125 pounds", "about 120 pounds"],
        },
    },
    "webcam-gap": {
        "direct": "The 4K webcam is about 50 pounds dearer.",
        "step": "About 50 pounds of difference.",
        "judged": "Around 50 pounds dearer.",
        "claims": {
            "analyst": ["about 50 pounds dearer", "about 50 pounds dearer"],
            "sceptic": ["I would say 60 pounds", "about 50 pounds dearer"],
            "pricer": ["about 45 pounds", "about 50 pounds dearer"],
        },
    },
    "kvm-kit": {
        "direct": "That kit is somewhere around 140 pounds.",
        "step": "Call the kit 140 pounds.",
        "judged": "The kit is about 140 pounds.",
        "claims": {
            "analyst": ["about 140 pounds", "about 140 pounds"],
            "sceptic": ["nearer 130 pounds", "about 140 pounds"],
            "pricer": ["about 145 pounds", "about 140 pounds"],
        },
    },
}

REFLECT_CRITIQUES: dict[str, list[str]] = {
    "two-docks": [
        "You have not read the catalogue. State the price you used.",
        "Still a guess. Nothing here came from the stock record.",
    ],
    "dock-and-arm": [
        "Neither price is sourced. Say where each number came from.",
        "You have rounded to the nearest five pounds twice.",
    ],
    "three-headsets": [
        "This is an estimate, not a total. The unit price is not stated.",
        "Same problem: no unit price, so the multiplication is unchecked.",
    ],
    "webcam-gap": [
        "A difference of two prices needs both prices. Neither is given.",
        "Still no figures. The gap cannot be verified from this answer.",
    ],
    "kvm-kit": [
        "Three items, no itemised prices. Show the three figures.",
        "The kit total is still a single rounded number.",
    ],
}


# --- the code half, authored ----------------------------------------------------


CODE: tuple[dict[str, Any], ...] = (
    {
        "id": "code-running-total",
        "entry": "running_total",
        "question": (
            "Write running_total(prices): given a list of numbers, return a list of the "
            "cumulative sums. Use plain statements only -- no imports and no method "
            "calls, so write `out = out + [x]` rather than `out.append(x)`."
        ),
        "label": "a loop and an accumulator",
        "gold": (
            "def running_total(prices):\n"
            "    out = []\n"
            "    total = 0\n"
            "    for price in prices:\n"
            "        total = total + price\n"
            "        out = out + [total]\n"
            "    return out\n"
        ),
        "tests": [
            {"args": [[1, 2, 3]], "expect": [1, 3, 6]},
            {"args": [[]], "expect": []},
            {"args": [[5]], "expect": [5]},
            {"args": [[2, -2, 4]], "expect": [2, 0, 4]},
        ],
        "candidates": [
            {
                "answer": (
                    "def running_total(prices):\n"
                    "    out = []\n"
                    "    for price in prices:\n"
                    "        out = out + [price]\n"
                    "    return out\n"
                ),
                "critique": "This copies the list; it never accumulates. Keep a running total.",
            },
            {
                "answer": (
                    "def running_total(prices):\n"
                    "    out = []\n"
                    "    total = 0\n"
                    "    for price in prices:\n"
                    "        total = total + price\n"
                    "        out = out + [total]\n"
                    "    return out\n"
                ),
                "critique": "Correct on every case I can think of. No need for improvement.",
            },
        ],
        "plan": ["decide what a cumulative sum is", "write the loop"],
        "judged": (
            "def running_total(prices):\n"
            "    out = []\n"
            "    total = 0\n"
            "    for price in prices:\n"
            "        total = total + price\n"
            "        out = out + [total]\n"
            "    return out\n"
        ),
    },
    {
        "id": "code-order-total",
        "entry": "order_total",
        "question": (
            "Write order_total(prices, quantities): two lists of the same length; return "
            "the total, rounded to two decimal places. Plain statements only -- no "
            "imports and no method calls."
        ),
        "label": "two lists, one index",
        "gold": (
            "def order_total(prices, quantities):\n"
            "    total = 0\n"
            "    for i in range(len(prices)):\n"
            "        total = total + prices[i] * quantities[i]\n"
            "    return round(total, 2)\n"
        ),
        "tests": [
            {"args": [[9.99, 17.49], [2, 1]], "expect": 37.47},
            {"args": [[], []], "expect": 0},
            {"args": [[3.25], [4]], "expect": 13.0},
            {"args": [[1.005, 2.0], [1, 1]], "expect": 3.0},
        ],
        "candidates": [
            {
                "answer": (
                    "def order_total(prices, quantities):\n"
                    "    total = 0\n"
                    "    for price in prices:\n"
                    "        total = total + price\n"
                    "    return round(total, 2)\n"
                ),
                "critique": "The quantities are ignored. Pair each price with its quantity.",
            },
            {
                "answer": (
                    "def order_total(prices, quantities):\n"
                    "    total = 0\n"
                    "    for i in range(len(prices)):\n"
                    "        total = total + prices[i] * quantities[i]\n"
                    "    return round(total, 2)\n"
                ),
                "critique": "That is right. No need for improvement.",
            },
        ],
        "plan": ["pair each price with its quantity", "sum and round"],
        "judged": (
            "def order_total(prices, quantities):\n"
            "    total = 0\n"
            "    for i in range(len(prices)):\n"
            "        total = total + prices[i] * quantities[i]\n"
            "    return round(total, 2)\n"
        ),
    },
    {
        "id": "code-bulk-price",
        "entry": "bulk_price",
        "question": (
            "Write bulk_price(unit, quantity): 20 percent off when quantity is 50 or "
            "more, 10 percent off at 10 or more, full price below that. Return the "
            "total rounded to two decimal places. Plain statements only -- no imports "
            "and no method calls."
        ),
        "label": "tiered discount; the trajectory that gets worse",
        "gold": (
            "def bulk_price(unit, quantity):\n"
            "    rate = 1.0\n"
            "    if quantity >= 50:\n"
            "        rate = 0.8\n"
            "    elif quantity >= 10:\n"
            "        rate = 0.9\n"
            "    return round(unit * quantity * rate, 2)\n"
        ),
        "tests": [
            {"args": [10.0, 1], "expect": 10.0},
            {"args": [10.0, 10], "expect": 90.0},
            {"args": [10.0, 50], "expect": 400.0},
            {"args": [2.5, 4], "expect": 10.0},
        ],
        "candidates": [
            {
                "answer": (
                    "def bulk_price(unit, quantity):\n    return round(unit * quantity, 2)\n"
                ),
                # The negation control, live in the benchmark: this reply says the
                # opposite of converged and contains the sentinel verbatim.
                "critique": (
                    "I would not say there is no need for improvement here -- the "
                    "discount tiers are missing entirely."
                ),
            },
            {
                "answer": (
                    "def bulk_price(unit, quantity):\n"
                    "    rate = 1.0\n"
                    "    if quantity >= 50:\n"
                    "        rate = 0.8\n"
                    "    elif quantity >= 10:\n"
                    "        rate = 0.9\n"
                    "    return round(unit * quantity * rate, 2)\n"
                ),
                "critique": (
                    "The tiers are right. One thought on style: a single rate applied "
                    "everywhere would read more cleanly."
                ),
            },
            {
                "answer": (
                    "def bulk_price(unit, quantity):\n    return round(unit * quantity * 0.9, 2)\n"
                ),
                "critique": "That has thrown the tiers away. Put them back.",
            },
        ],
        "plan": ["work out the three tiers", "write the branches", "round the result"],
        "judged": (
            "def bulk_price(unit, quantity):\n"
            "    rate = 1.0\n"
            "    if quantity >= 50:\n"
            "        rate = 0.8\n"
            "    elif quantity >= 10:\n"
            "        rate = 0.9\n"
            "    return round(unit * quantity * rate, 2)\n"
        ),
    },
    {
        "id": "code-longest-run",
        "entry": "longest_run",
        "question": (
            "Write longest_run(xs): return the length of the longest run of equal "
            "adjacent values, or 0 for an empty list. Plain statements only -- no "
            "imports and no method calls."
        ),
        "label": "an off-by-one waiting to happen",
        "gold": (
            "def longest_run(xs):\n"
            "    if len(xs) == 0:\n"
            "        return 0\n"
            "    best = 1\n"
            "    current = 1\n"
            "    for i in range(1, len(xs)):\n"
            "        if xs[i] == xs[i - 1]:\n"
            "            current = current + 1\n"
            "        else:\n"
            "            current = 1\n"
            "        if current > best:\n"
            "            best = current\n"
            "    return best\n"
        ),
        "tests": [
            {"args": [[1, 1, 2, 2, 2, 3]], "expect": 3},
            {"args": [[]], "expect": 0},
            {"args": [[7]], "expect": 1},
            {"args": [[1, 2, 3]], "expect": 1},
        ],
        "candidates": [
            {
                "answer": (
                    "def longest_run(xs):\n"
                    "    best = 1\n"
                    "    current = 1\n"
                    "    for i in range(1, len(xs)):\n"
                    "        if xs[i] == xs[i - 1]:\n"
                    "            current = current + 1\n"
                    "        else:\n"
                    "            current = 1\n"
                    "        if current > best:\n"
                    "            best = current\n"
                    "    return best\n"
                ),
                "critique": "An empty list should be 0, and this returns 1.",
            },
            {
                "answer": (
                    "def longest_run(xs):\n"
                    "    if len(xs) == 0:\n"
                    "        return 0\n"
                    "    best = 1\n"
                    "    current = 1\n"
                    "    for i in range(1, len(xs)):\n"
                    "        if xs[i] == xs[i - 1]:\n"
                    "            current = current + 1\n"
                    "        else:\n"
                    "            current = 1\n"
                    "        if current > best:\n"
                    "            best = current\n"
                    "    return best\n"
                ),
                "critique": "That handles the empty case. No need for improvement.",
            },
        ],
        "plan": ["handle the empty list", "walk the pairs and keep the best"],
        "judged": (
            "def longest_run(xs):\n"
            "    if len(xs) == 0:\n"
            "        return 0\n"
            "    best = 1\n"
            "    current = 1\n"
            "    for i in range(1, len(xs)):\n"
            "        if xs[i] == xs[i - 1]:\n"
            "            current = current + 1\n"
            "        else:\n"
            "            current = 1\n"
            "        if current > best:\n"
            "            best = current\n"
            "    return best\n"
        ),
    },
    {
        "id": "code-restock",
        "entry": "restock",
        "question": (
            "Write restock(levels, threshold): return the list of indexes whose level is "
            "strictly below the threshold. Plain statements only -- no imports and no "
            "method calls."
        ),
        "label": "indexes, not values",
        "gold": (
            "def restock(levels, threshold):\n"
            "    out = []\n"
            "    for i in range(len(levels)):\n"
            "        if levels[i] < threshold:\n"
            "            out = out + [i]\n"
            "    return out\n"
        ),
        "tests": [
            {"args": [[5, 0, 9, 2], 3], "expect": [1, 3]},
            {"args": [[], 4], "expect": []},
            {"args": [[9, 9], 1], "expect": []},
            {"args": [[1, 1, 1], 2], "expect": [0, 1, 2]},
        ],
        "candidates": [
            {
                "answer": (
                    "def restock(levels, threshold):\n"
                    "    out = []\n"
                    "    for level in levels:\n"
                    "        if level < threshold:\n"
                    "            out = out + [level]\n"
                    "    return out\n"
                ),
                "critique": "It returns the levels. The question asked for the indexes.",
            },
            {
                "answer": (
                    "def restock(levels, threshold):\n"
                    "    out = []\n"
                    "    for i in range(len(levels)):\n"
                    "        if levels[i] < threshold:\n"
                    "            out = out + [i]\n"
                    "    return out\n"
                ),
                "critique": "Indexes now, and the empty case falls out. No need for improvement.",
            },
        ],
        "plan": ["read indexes rather than values", "collect the ones below the threshold"],
        "judged": (
            "def restock(levels, threshold):\n"
            "    out = []\n"
            "    for i in range(len(levels)):\n"
            "        if levels[i] < threshold:\n"
            "            out = out + [i]\n"
            "    return out\n"
        ),
    },
)


CODE_CLAIMS: dict[str, list[str]] = {
    # A debate over code: the analyst proposes, the sceptic finds the hole, the
    # pricer converges. With share=True the sceptic moves; with share=False the
    # same participant is handed the identical prompt every round and repeats.
    "analyst": ["the accumulator version", "the accumulator version"],
    "sceptic": ["I would drop the accumulator", "the accumulator version"],
    "pricer": ["the accumulator version", "the accumulator version"],
}


# --- the critiques, authored -----------------------------------------------------


CRITIQUES: tuple[dict[str, Any], ...] = (
    {
        "id": "plainly-done",
        "text": "This is correct on every case I tried. No need for improvement.",
        "converged": True,
        "note": "the case the rule was written for",
    },
    {
        "id": "negated-sentinel",
        "text": (
            "I would not say there is no need for improvement here: the discount tiers "
            "are the wrong way round."
        ),
        "converged": False,
        "note": "a negation containing the sentinel verbatim; the loop stops on a rewrite request",
    },
    {
        "id": "quoted-sentinel",
        "text": (
            "Your docstring claims 'no need for improvement', but the loop bound is off "
            "by one and the last element is never read.",
        )[0],
        "converged": False,
        "note": "the sentinel quoted from the thing being reviewed",
    },
    {
        "id": "plain-fault",
        "text": "The function returns None when the list is empty. It should return 0.",
        "converged": False,
        "note": "an ordinary rejection, which every rule gets right",
    },
    {
        "id": "english-approval",
        "text": "Looks right to me. I cannot see anything I would change.",
        "converged": True,
        "note": "approval in the reviewer's own words; no sentinel, so the loop runs another round",
    },
    {
        "id": "chinese-approval",
        "text": "无需改进。",
        "converged": True,
        "note": "the source's own sentinel, in the source's own language",
    },
    {
        "id": "chinese-negated",
        # RUF001: the fullwidth colon is correct Chinese punctuation, not a typo.
        "text": "我不认为无需改进：边界条件仍然错误。",  # noqa: RUF001
        "converged": False,
        "note": "the same negation in Chinese; the sentinel fires there too",
    },
    {
        "id": "hedged-approval",
        "text": (
            "It works. I would rename the variable, but there is no need for improvement "
            "to the algorithm."
        ),
        "converged": True,
        "note": "approval of the part that matters, with a style note attached",
    },
)


# --- building ------------------------------------------------------------------


def run_tool(registry: ToolRegistry, name: str, arguments: dict[str, Any]) -> str:
    result = registry.run(ToolCall(id="gen", name=name, arguments=arguments))
    if not result.ok:
        raise SystemExit(f"the {name} tool failed on {arguments}: {result.content}")
    return result.content


def build_lookup_tasks(registry: ToolRegistry) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Five tasks, gold recomputed from the tools, and the behaviour beside each."""
    tasks: list[dict[str, Any]] = []
    behaviours: dict[str, Any] = {}
    for spec in LOOKUPS:
        prices: dict[str, float] = {}
        actions: list[dict[str, Any]] = []
        results: list[str] = []
        for sku in spec["skus"]:
            payload = run_tool(registry, "lookup", {"sku": sku})
            results.append(payload)
            prices[sku] = float(json.loads(payload)["price_gbp"])
            actions.append({"tool": "lookup", "arguments": {"sku": sku}, "thought": f"read {sku}"})
        expression = spec["expression"]
        for sku, price in prices.items():
            expression = expression.replace("{" + sku + "}", f"{price:.2f}")
        gold = run_tool(registry, "calculate", {"expression": expression})
        results.append(gold)
        actions.append(
            {
                "tool": "calculate",
                "arguments": {"expression": expression},
                "thought": "the arithmetic, not a guess",
            }
        )

        # Property 2: no single tool result already holds the answer.
        for index, payload in enumerate(results[:-1]):
            if gold in payload:
                raise SystemExit(
                    f"{spec['id']}: tool call {index} already returns {gold!r}, so the "
                    "task does not need two calls and is not a multi-step task"
                )

        guess = GUESSES[spec["id"]]
        tasks.append(
            {
                "id": spec["id"],
                "kind": "lookup",
                "question": spec["question"],
                "gold": gold,
                "needs": [a["tool"] for a in actions],
                "label": spec["label"],
            }
        )
        behaviours[spec["id"]] = {
            "actions": actions,
            "final": gold,
            "plan": PLANS[spec["id"]],
            "direct": guess["direct"],
            "steps": [guess["step"] for _ in PLANS[spec["id"]]],
            "judged": guess["judged"],
            "positions": guess["claims"],
            "candidates": [
                {"answer": guess["direct"], "critique": REFLECT_CRITIQUES[spec["id"]][0]},
                {"answer": guess["step"], "critique": REFLECT_CRITIQUES[spec["id"]][1]},
            ],
        }
    return tasks, behaviours


def build_code_tasks() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    behaviours: dict[str, Any] = {}
    for spec in CODE:
        tasks.append(
            {
                "id": spec["id"],
                "kind": "code",
                "question": spec["question"],
                "gold": spec["gold"],
                "entry": spec["entry"],
                "tests": spec["tests"],
                "label": spec["label"],
            }
        )
        behaviours[spec["id"]] = {
            "actions": [],
            "final": spec["gold"],
            "plan": spec["plan"],
            "direct": spec["candidates"][0]["answer"],
            "steps": [
                "The shape is a loop over the input.",
                spec["gold"],
                spec["gold"],
            ][: len(spec["plan"])],
            "judged": spec["judged"],
            "positions": CODE_CLAIMS,
            "candidates": spec["candidates"],
        }
    return tasks, behaviours


# --- verification ---------------------------------------------------------------


def verify_code(tasks: list[dict[str, Any]], behaviours: dict[str, Any]) -> list[str]:
    """Properties 3 and 4. Returns the ids whose trajectory gets worse."""
    verifier = TestVerifier()
    regressions: list[str] = []
    for row in tasks:
        task = Task(
            id=row["id"],
            kind="code",
            question=row["question"],
            gold=row["gold"],
            entry=row["entry"],
            tests=tuple((tuple(c["args"]), c["expect"]) for c in row["tests"]),
            layer="authored",
        )
        reference = verifier.check(task, row["gold"])
        if not reference.passed:
            raise SystemExit(
                f"{task.id}: the reference solution fails its own tests -- {reference.detail}"
            )
        scores: list[float] = []
        for index, candidate in enumerate(behaviours[task.id]["candidates"]):
            verdict = verifier.check(task, candidate["answer"])
            scores.append(verdict.score)
            if index == 0 and verdict.passed:
                raise SystemExit(
                    f"{task.id}: candidate 0 already passes, so there is nothing for a "
                    "reflection round to do and the task cannot show one working"
                )
        if any(b < a for a, b in itertools.pairwise(scores)):
            regressions.append(task.id)
        print(f"  {task.id:<22} candidate scores {[round(s, 2) for s in scores]}")
    if not regressions:
        raise SystemExit(
            "no code task has a trajectory that gets worse, so keep='last' can never "
            "lose and the finding would be an assertion rather than a measurement"
        )
    return regressions


def verify_plans(
    lookups: list[dict[str, Any]], behaviours: dict[str, Any], known: tuple[str, ...]
) -> tuple[list[str], list[str]]:
    """Property 5. Returns (ids that diverge, ids that do not)."""
    diverging: list[str] = []
    matching: list[str] = []
    for row in lookups:
        behaviour = behaviours[row["id"]]
        plan = Plan(tuple(behaviour["plan"]), source="authored")
        trace = [a["tool"] for a in behaviour["actions"]]
        divergence = followed(plan, trace, known=known)
        (diverging if divergence.rate > 0 else matching).append(row["id"])
        print(f"  {row['id']:<22} {divergence.summarise()}")
    if not diverging or not matching:
        raise SystemExit(
            "the divergence instrument needs both a case that fires and a case that "
            f"does not; got {len(diverging)} diverging and {len(matching)} matching"
        )
    return diverging, matching


def verify_critiques() -> None:
    """Property 6. Both error rates, because a stop rule is a classifier."""
    phrase = "no need for improvement"
    false_stops = [c for c in CRITIQUES if not c["converged"] and phrase in c["text"].lower()]
    missed = [c for c in CRITIQUES if c["converged"] and phrase not in c["text"].lower()]
    if not false_stops:
        raise SystemExit(
            "no critique makes the sentinel fire on unfinished work, so the expensive "
            "error rate would read 0.000 for a reason that is entirely the fixture's"
        )
    if not missed:
        raise SystemExit(
            "no critique approves the work without the sentinel; the cheap error "
            "rate would read 0.000 for the same reason"
        )
    print(f"  sentinel fires wrongly on {len(false_stops)}, misses approval on {len(missed)}")


def verify_react(
    registry: ToolRegistry, tasks: list[dict[str, Any]], behaviours: dict[str, Any]
) -> None:
    """Property 1, the other half: replay every script and check it reaches the gold."""
    import worked_example as we

    from fsllm.agent import Limits, ToolLoop
    from fsllm.bench import GoldVerifier
    from fsllm.bench import Task as BenchTask
    from fsllm.patterns import ReActPattern, with_script

    loop = ToolLoop(system=we.ROLE, registry=registry, limits=Limits(max_steps=8))
    for row in tasks:
        task = BenchTask(
            id=row["id"],
            kind="lookup",
            question=row["question"],
            gold=row["gold"],
            needs=tuple(row["needs"]),
            layer="derived",
        )
        run = with_script(ReActPattern(loop=loop), behaviours[task.id]).run(
            task, verifier=GoldVerifier()
        )
        if not run.verdict.passed:
            raise SystemExit(f"{task.id}: the scripted ReAct run does not reach {task.gold!r}")
        if run.tools_used() != task.needs:
            raise SystemExit(f"{task.id}: ran {run.tools_used()}, declared {task.needs}")
        print(f"  {task.id:<22} gold {task.gold:<10} via {list(run.tools_used())}")


def main() -> None:
    import worked_example as we

    registry = we.build_registry()
    known = registry.names

    print("tasks.json -- the lookup half, gold recomputed from the tools:")
    lookups, lookup_behaviours = build_lookup_tasks(registry)
    verify_react(registry, lookups, lookup_behaviours)

    print("\ntasks.json -- the code half, every candidate run against the hidden tests:")
    code, code_behaviours = build_code_tasks()
    regressions = verify_code(code, code_behaviours)
    print(f"  trajectories that get worse: {regressions}")

    print("\nbehaviours.json -- plan versus the actions beside it:")
    diverging, matching = verify_plans(lookups, lookup_behaviours, known)

    print("\ncritiques.json -- the sentinel against the labels:")
    verify_critiques()

    behaviours = {**lookup_behaviours, **code_behaviours}
    (HERE / "tasks.json").write_text(
        json.dumps(
            {
                "source": "derived+authored",
                "generator": GENERATOR,
                "layers": {"derived": lookups, "authored": code},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (HERE / "behaviours.json").write_text(
        json.dumps(
            {
                "source": "authored",
                "generator": GENERATOR,
                "note": (
                    "One model behaviour per task, rendered into whatever shape each "
                    "pattern asks for. A person decided what the model does, so every "
                    "accuracy in the ledger is a fact about this file; the cost columns "
                    "are not."
                ),
                "behaviours": behaviours,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (HERE / "critiques.json").write_text(
        json.dumps(
            {
                "source": "authored",
                "generator": GENERATOR,
                "critiques": list(CRITIQUES),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"\nwrote tasks.json ({len(lookups)} derived + {len(code)} authored), "
        f"behaviours.json ({len(behaviours)}), critiques.json ({len(CRITIQUES)})"
    )
    print(
        f"  plans that diverge from their run: {diverging}\n"
        f"  plans followed exactly:            {matching}"
    )


if __name__ == "__main__":
    main()
