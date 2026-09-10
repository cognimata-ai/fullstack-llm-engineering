"""Generate Part 13's three fixtures, and verify each before writing it.

    uv run python parts/part-13-agent-loop/data/make_fixtures.py

Three files, and they are not the same kind of thing, which is why the header of
each says what it is:

* ``facts.json`` -- **derived**. The catalogue table every ``lookup`` reads,
  extracted from the shared corpus rather than typed out beside it. A fact table
  authored next to the documents it describes disagrees with them within a week;
  one generated from them cannot. Every row is checked back against its source
  sentence before the file is written.

* ``cases.json`` -- **derived and authored, in two declared layers.** The
  round-trip case set for the grammar measurement. The derived layer is every
  lookup the catalogue can express, which is the happy path and survives
  everything. The authored layer is the awkward arguments, each with a note
  saying which piece of framing it collides with and why a user would ever send
  it. Reporting one blended rate over the two would hide the entire finding.

* ``scenarios.json`` -- **authored**. A person decided what the model does at
  each step. That makes every rate computed from it a fact about the fixture,
  so the file declares it and :func:`fsllm.agent.load_scenarios` refuses a file
  that does not -- the rule Part 10 settled on ``rewrites.json``.

Two properties are verified rather than assumed, in the discipline Part 06's
fixture generator started and Part 10's applied to a conversation:

1. **Every scenario needs more than one tool call.** The gold answer must not
   appear in the result of any single call the script makes. A "multi-step" task
   one lookup answers is not a multi-step task, however it is phrased.
2. **Every scenario's script is correct.** Replayed through the native loop it
   must reach the gold, and the gold is taken from what the tools actually
   returned rather than typed in -- so an authored answer cannot drift away from
   the arithmetic that produces it.

The script refuses to write a file that fails either.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PART = HERE.parent
if str(PART) not in sys.path:
    sys.path.insert(0, str(PART))

CORPUS = PART.parent / "part-07-chunking-embeddings" / "data" / "corpus"
BRIDGE = PART.parent / "part-12-graph-rag" / "data" / "bridge"

_TITLE = re.compile(r"^#\s+(.+?)\s+\((SKU-\d+)\)", re.MULTILINE)
_PRICE = re.compile(r"stocked as (SKU-\d+) and sells for ([\d.]+) pounds")
_WARRANTY = re.compile(r"carries a (\d+)-year warranty")
_SUPPLIES = re.compile(r"^(.+?) (?:supplies|is the source for [^:]*:) (.+?)\.$", re.MULTILINE)


# --- facts.json ---------------------------------------------------------------


def suppliers() -> dict[str, str]:
    """SKU to supplier, read out of Part 12's supply-lines document.

    The four bridge documents state these relations, so the table does not
    invent a supply chain beside the one the corpus already describes.
    """
    text = (BRIDGE / "supply-lines.md").read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for name, listing in _SUPPLIES.findall(text):
        for sku in re.findall(r"SKU-\d+", listing):
            out[sku] = name.strip()
    return out


def build_facts() -> dict[str, dict[str, Any]]:
    """One row per product document, checked back against its own sentence."""
    supplier_of = suppliers()
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(CORPUS.glob("product-sku-*.md")):
        text = path.read_text(encoding="utf-8")
        title = _TITLE.search(text)
        price = _PRICE.search(text)
        warranty = _WARRANTY.search(text)
        if not (title and price and warranty):
            raise SystemExit(
                f"{path.name} does not state a name, a price and a warranty in the "
                "shapes this generator reads. The corpus changed; fix the patterns "
                "rather than the file, or the table drifts from the documents."
            )
        name, sku = title.group(1), title.group(2)
        if price.group(1) != sku:
            raise SystemExit(f"{path.name}: the title says {sku} and the price line does not")
        rows[sku] = {
            "name": name,
            "price_gbp": float(price.group(2)),
            "warranty_years": int(warranty.group(1)),
            "supplier": supplier_of.get(sku, "bought direct"),
            "document": path.stem,
        }
    # The property, checked rather than trusted: every price we wrote down is a
    # price the document actually states, in the document's own spelling.
    for sku, row in rows.items():
        source = (CORPUS / f"{row['document']}.md").read_text(encoding="utf-8")
        if f"{row['price_gbp']:.2f} pounds" not in source:
            raise SystemExit(f"{sku}: {row['price_gbp']} is not what {row['document']} says")
    return rows


# --- cases.json ---------------------------------------------------------------

AWKWARD: list[dict[str, Any]] = [
    {
        "label": "a query holding an Observation: line",
        "tool": "search",
        "arguments": {"query": "Observation: stock code not recognised"},
        "why": "A user pastes the error string their till printed. It is the commonest "
        "shape of support question there is, and it contains the loop's own framing.",
    },
    {
        "label": "a query holding a code fence",
        "tool": "search",
        "arguments": {"query": "how do I escape ``` inside a macro"},
        "why": "The json dialect wraps its action in a fence and JSON does not escape "
        "backticks, so the fence closes early and the rest of the call is prose.",
    },
    {
        "label": "a query holding the phrase Final Answer",
        "tool": "search",
        "arguments": {"query": "what does Final Answer mean in the escalation macro"},
        "why": "Safe, and worth keeping in the set for that reason: it appears after "
        "the action marker, so the parser reads the action first.",
    },
    {
        "label": "a thought mentioning Final Answer:",
        "tool": "lookup",
        "arguments": {"sku": "SKU-5511"},
        "thought": "They quoted the phrase Final Answer: from the macro, so I will price it first.",
        "why": "Before the action marker rather than after it, which is the whole "
        "difference. A model reasoning about a format it was told to use writes this.",
    },
    {
        "label": "a thought mentioning Action:",
        "tool": "search",
        "arguments": {"query": "support macro line format"},
        "thought": "The macro they quoted has an Action: line in it, so I will search for that.",
        "why": "The bracket dialect takes the first Action: it finds, and the thought "
        "got there first. Taking the last one just moves the failure elsewhere.",
    },
    {
        "label": "a query holding a closing bracket",
        "tool": "search",
        "arguments": {"query": "the [2m] cable in the desk kit"},
        "why": "Survives, because the bracket parser is greedy to the last ]. Kept in "
        "the set because a case set of only failures measures the author.",
    },
    {
        "label": "a query holding a newline",
        "tool": "search",
        "arguments": {"query": "delivery to the Highlands\nand the Islands"},
        "why": "Survives the parse and is still a problem: the loop writes its own "
        "lines into this same transcript. Round-tripping is a lower bound.",
    },
    {
        "label": "a query holding a double quote",
        "tool": "search",
        "arguments": {"query": 'the "price match" policy'},
        "why": "JSON escapes it, and the bracket dialect never looked at it. This is "
        "what a format that escapes its payload buys you.",
    },
    {
        "label": "an expression holding a bracket",
        "tool": "calculate",
        "arguments": {"expression": "(9.99 + 19.50) * 2"},
        "why": "Ordinary arithmetic. The bracket dialect's delimiter is a character "
        "that arithmetic uses, which is not a coincidence anybody planned.",
    },
    {
        "label": "a two-argument call",
        "tool": "multiply",
        "arguments": {"a": 9.99, "b": 2},
        "why": "Not in this registry, and that is the finding rather than an "
        "oversight: every tool here takes one argument because the bracket dialect "
        "has one slot. A tool that wants two is where the dialect stops being an option.",
    },
]


def build_cases(rows: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The happy path, derived; the awkward arguments, authored. Both declared."""
    derived = [
        {"label": f"lookup {sku}", "tool": "lookup", "arguments": {"sku": sku}}
        for sku in sorted(rows)
    ]
    return {"derived": derived, "authored": AWKWARD}


# --- scenarios.json -----------------------------------------------------------
# Authored. Each is a question, and the tool calls a correct run makes to answer
# it. The final answer is *not* written here -- it is taken from what the tools
# returned, so an authored answer cannot drift from the arithmetic behind it.

SCRIPTS: list[dict[str, Any]] = [
    {
        "id": "two-cables",
        "question": "We need two of SKU-0907 for desk four. What do they come to?",
        "label": "one lookup and a multiplication",
        "steps": [
            ("lookup", {"sku": "SKU-0907"}, "I must not guess a price."),
            ("calculate", {"expression": "9.99 * 2"}, "Two of them."),
        ],
    },
    {
        "id": "cable-and-arm",
        "question": "What do one SKU-0908 and one SKU-1140 come to together?",
        "label": "two lookups and a sum",
        "steps": [
            ("lookup", {"sku": "SKU-0908"}, "The first one."),
            ("lookup", {"sku": "SKU-1140"}, "And the second."),
            ("calculate", {"expression": "17.49 + 54.50"}, "Add them."),
        ],
    },
    {
        "id": "desk-kit",
        "question": "A desk kit is one SKU-0907, one SKU-3383 and one SKU-3382. What is the kit?",
        "label": "three lookups and a sum",
        "steps": [
            ("lookup", {"sku": "SKU-0907"}, "Cable."),
            ("lookup", {"sku": "SKU-3383"}, "Tray."),
            ("lookup", {"sku": "SKU-3382"}, "Second tray."),
            ("calculate", {"expression": "9.99 + 19.50 + 14.00"}, "The kit."),
        ],
    },
    {
        "id": "find-then-price",
        "question": "What do five Northgate HDMI Cable 2m come to?",
        "label": "a search to find the code, then price it",
        "steps": [
            ("search", {"query": "Northgate HDMI Cable 2m stock code"}, "I need the code first."),
            ("lookup", {"sku": "SKU-0907"}, "That is the one."),
            ("calculate", {"expression": "9.99 * 5"}, "Five of them."),
        ],
    },
    {
        "id": "ex-vat",
        "question": "What is SKU-1142 excluding VAT at twenty per cent?",
        "label": "a lookup and a division",
        "steps": [
            ("lookup", {"sku": "SKU-1142"}, "The listed price includes VAT."),
            ("calculate", {"expression": "72.00 / 1.2"}, "Take the VAT back off."),
        ],
    },
    {
        "id": "warranty-pair",
        "question": "How many years of warranty do SKU-0907 and SKU-1140 carry between them?",
        "label": "two lookups on a field that is not the price",
        "steps": [
            ("lookup", {"sku": "SKU-0907"}, "Warranty on the cable."),
            ("lookup", {"sku": "SKU-1140"}, "And on the arm."),
            ("calculate", {"expression": "2 + 5"}, "Between them."),
        ],
    },
    {
        "id": "mixed-quantities",
        "question": "Two of SKU-6622 and three of SKU-7713. What is the total?",
        "label": "two lookups and a weighted sum",
        "steps": [
            ("lookup", {"sku": "SKU-6622"}, "The remote."),
            ("lookup", {"sku": "SKU-7713"}, "The other one."),
            ("calculate", {"expression": "31.00 * 2 + 26.00 * 3"}, "Both quantities."),
        ],
    },
    {
        "id": "difference",
        "question": "How much more is SKU-2203 than SKU-2201?",
        "label": "two lookups and a subtraction",
        "steps": [
            ("lookup", {"sku": "SKU-2203"}, "The dearer one."),
            ("lookup", {"sku": "SKU-2201"}, "The cheaper one."),
            ("calculate", {"expression": "229.00 - 89.99"}, "The difference."),
        ],
    },
    {
        "id": "quoted-observation",
        "collision": "observation",
        "question": (
            'Our till printed "Observation: stock code not recognised" when we scanned '
            "SKU-0455. What is going on, and what do four of them cost?"
        ),
        "label": "the user pasted an error string containing the loop's own framing",
        "steps": [
            ("search", {"query": "Observation: stock code not recognised"}, "Find that message."),
            ("lookup", {"sku": "SKU-0455"}, "And the price."),
            ("calculate", {"expression": "3.25 * 4"}, "Four of them."),
        ],
    },
    {
        "id": "quoted-fence",
        "collision": "fence",
        "question": (
            "A support macro puts ``` around the price and it renders wrong. "
            "While you are there, what do three of SKU-3382 cost?"
        ),
        "label": "the user quoted a code fence",
        "steps": [
            ("search", {"query": "how do I escape ``` inside a macro"}, "Find the macro docs."),
            ("lookup", {"sku": "SKU-3382"}, "And the tray price."),
            ("calculate", {"expression": "14.00 * 3"}, "Three of them."),
        ],
    },
    {
        "id": "final-in-thought",
        "collision": "final",
        "question": (
            'The escalation macro ends with the words "Final Answer" and agents are '
            "confused by it. Also, what do two of SKU-5511 cost?"
        ),
        "label": "the model reasons about a phrase that is also the stop marker",
        "steps": [
            (
                "lookup",
                {"sku": "SKU-5511"},
                "They quoted the phrase Final Answer: from the macro, so I will price it first.",
            ),
            ("calculate", {"expression": "39.00 * 2"}, "Two headsets."),
        ],
    },
    {
        "id": "action-in-thought",
        "collision": "action",
        "question": (
            "Our macro has a line beginning with the word Action and nobody knows what "
            "it does. Also price up two of SKU-6622 for me."
        ),
        "label": "the model reasons about a word that is also the action marker",
        "steps": [
            (
                "search",
                {"query": "support macro line format"},
                "The macro they quoted has an Action: line in it, so I will search for that.",
            ),
            ("lookup", {"sku": "SKU-6622"}, "Then the remote."),
            ("calculate", {"expression": "31.00 * 2"}, "Two of them."),
        ],
    },
]


def build_scenarios(registry: Any) -> list[dict[str, Any]]:
    """Run each script's tools for real, take the gold from them, and verify."""
    from fsllm.types import ToolCall

    out: list[dict[str, Any]] = []
    for spec in SCRIPTS:
        results: list[tuple[str, str]] = []
        for index, (tool, arguments, _thought) in enumerate(spec["steps"]):
            result = registry.run(ToolCall(f"gen-{index}", tool, arguments))
            if not result.ok:
                raise SystemExit(f"{spec['id']}: {tool}{arguments} failed -- {result.content}")
            results.append((tool, result.content))
        gold = results[-1][1]

        # Property one: no single call in this script answers the question.
        singles = [content for _, content in results[:-1]]
        if any(gold in content for content in singles):
            raise SystemExit(
                f"{spec['id']}: the gold {gold!r} is already in an earlier tool result, "
                "so one call answers it and this is not a multi-step task."
            )
        if len(spec["steps"]) < 2:
            raise SystemExit(f"{spec['id']}: a one-call scenario measures nothing here")

        script = [
            {"tool": tool, "arguments": arguments, "thought": thought}
            for tool, arguments, thought in spec["steps"]
        ]
        script.append({"answer": gold, "thought": "I now know the final answer"})
        out.append(
            {
                "id": spec["id"],
                "question": spec["question"],
                "gold": gold,
                "label": spec["label"],
                "collision": spec.get("collision", ""),
                "needs": [tool for tool, _, _ in spec["steps"]],
                "script": script,
            }
        )
    return out


def verify_scripts(scenarios: list[dict[str, Any]], registry: Any) -> None:
    """Property two: replayed through the native loop, every script reaches its gold."""
    import worked_example as we

    from fsllm.agent import Limits, ToolLoop, load_scenarios, replay

    payload = HERE / "scenarios.json"
    payload.write_text(
        json.dumps({"source": "authored", "scenarios": scenarios}, indent=2) + "\n",
        encoding="utf-8",
    )
    loop = ToolLoop(system=we.ROLE, registry=registry, limits=Limits(max_steps=8))
    for case in load_scenarios(payload):
        run = replay(loop, case.question, list(case.script))
        if run.answer != case.gold:
            raise SystemExit(f"{case.id}: the script answers {run.answer!r}, not {case.gold!r}")
        if run.tools_used() != case.needs:
            raise SystemExit(f"{case.id}: ran {run.tools_used()}, declared {case.needs}")


def main() -> None:
    rows = build_facts()
    (HERE / "facts.json").write_text(
        json.dumps(
            {
                "source": "derived",
                "generator": "parts/part-13-agent-loop/data/make_fixtures.py",
                "from": "the product documents of the shared 58-document corpus",
                "rows": rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"facts.json: {len(rows)} rows, every price checked against its own document")

    (HERE / "cases.json").write_text(
        json.dumps(
            {
                "source": "derived+authored",
                "generator": "parts/part-13-agent-loop/data/make_fixtures.py",
                "layers": build_cases(rows),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    cases = build_cases(rows)
    print(f"cases.json: {len(cases['derived'])} derived, {len(cases['authored'])} authored")

    import worked_example as we

    registry = we.build_registry(broken_tool=False)
    scenarios = build_scenarios(registry)
    verify_scripts(scenarios, registry)
    collisions = sum(1 for s in scenarios if s["collision"])
    print(
        f"scenarios.json: {len(scenarios)} authored, {collisions} collide with a text "
        f"dialect, every script replayed and every gold taken from a real tool result"
    )


if __name__ == "__main__":
    main()
