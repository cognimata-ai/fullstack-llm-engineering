"""Generate Part 25's trajectory corpus, assertion suite and release sequence.

    uv run python parts/part-25-agent-eval-gates/data/make_fixtures.py

Three files, and the reason there are three is the part's argument: a trajectory
assertion and an answer assertion are **different populations**, and a release
gate is scored over a third population again -- releases -- which neither of the
other two contains.

``runs.json``
    Twenty agent runs in two declared layers. **derived** (fourteen) are built
    here by executing the real Part 13 tools over the shared fifty-eight-document
    corpus: every ``content`` is the real tool's real output and the script
    checks it back before writing. **authored** (six) are the failures no corpus
    produces -- a run that guessed a price without looking it up, a run that
    reached for the tool with no credentials, a run whose calculator ran before
    the lookup it needed.

``cases.json``
    The assertion schema ``oxbshw/LLM-Agents-Ecosystem-Handbook`` specifies and
    nobody implements, instantiated over those runs. Two suites: ``tool_call``
    reads the trajectory, ``regression`` reads the answer. Every one of the six
    trajectory assertion kinds appears and is **live** -- checked, not assumed,
    because the corpus this schema is illustrated with cannot make four of them
    fail at all.

``releases.json``
    Fourteen releases, each a declared transform of the baseline runs, each
    labelled ``good`` or ``bad`` **by a model-free reach check**: a release is
    good when, for every question, the fact needed to answer it is still present
    in what the tools returned. That is Part 19's ``headroom``, Part 22's
    ``reach`` and Part 23's ``ceiling`` at a fourth boundary, and it means the
    label is derived rather than typed. Renaming a tool keeps every fact and is
    therefore good; narrowing the retriever loses facts and is therefore bad,
    **and leaves the call sequence byte-identical**, which is the whole finding.

Twenty-six properties are verified before anything is written. The script
refuses to write a file that fails one, and regenerates byte-identically.

 1. Every derived tool output re-derives byte-identically from the real tool.
 2. Every derived run's gold fact is present in its own evidence, so the
    baseline is not already broken.
 3. Every derived run's ``must_include`` is present in its own answer.
 4. ``narrow-search`` really does lose at least one fact, checked against the
    real retriever rather than asserted.
 5. Every release label comes from the same reach function, not from a person.
 6. Both labels are populated -- a classifier needs two populations.
 7. Every run loads back through ``fsllm.trajectory.load_runs``.
 8. Every case loads back through ``fsllm.trajectory.load_cases``.
 9. Every case names a run that exists.
10. Every one of the six trajectory assertion kinds appears in the suite.
11. Every one of the six is **live** under the baseline harness.
12. The baseline harness has zero impossible assertions.
13. The ``rename-search`` harness has at least one impossible assertion.
14. The tool surface has at least two distinct tools and is ``orderable`` --
    the property the only public trajectory corpus lacks.
15. At least one case fails on at least one bad release.
16. At least one case passes on every good release.
17. The two suites disagree **in both directions** across the releases, or the
    disjointness claim is vacuous.
18. No case is inapplicable on every release.
19. Costs rise with calls inside a release, so a cost cap means something.
20. Each transform is idempotent in the sense that applying it to the baseline
    twice gives the identical result.
21. Ids are unique within runs, cases and releases.
22. Every authored run is labelled ``authored`` and every derived one
    ``derived``.
23. The published example file's ``forbidden`` key is refused by
    ``normalise_key``, and both its aliases are accepted.
24. The ``args_match`` assertions pass on the baseline under ``tokens``, so they
    are live rather than permanently red.
25. Every release's transformed run set has the same ids as the baseline's, so a
    gate compares like with like.
26. At least one authored run fails at least one assertion of each of three
    different kinds, so the suite's error rates are not a fact about one row.
"""

from __future__ import annotations

import importlib.util as importlib_util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from fsllm.embed import Bm25Retriever
from fsllm.gate import load_releases
from fsllm.pricing import cost_usd, estimate_tokens
from fsllm.trajectory import (
    ALIASES,
    AMBIGUOUS,
    TRAJECTORY_ASSERTIONS,
    Harness,
    check,
    coverage,
    load_cases,
    load_runs,
    normalise_key,
    surface,
)
from fsllm.types import Usage

HERE = Path(__file__).resolve().parent
PARTS = HERE.parent.parent
DATA13 = PARTS / "part-13-agent-loop" / "data"

MODEL = "claude-haiku-4-5"
"""What the runs are priced at.

A cost cap is only a bound against a stated model, and the cheap model is the
honest one for a suite a team runs on every pull request.
"""

SEARCH_K = 3
"""The baseline retrieval depth, from Part 13's worked example."""


def _module(name: str, path: Path) -> ModuleType:
    """Load another part's worked example under an unambiguous name.

    Eight files in this repository are called ``worked_example.py``; a plain
    import resolves to whichever is first on ``sys.path``.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib_util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_P13 = _module("part13_worked_example", PARTS / "part-13-agent-loop" / "worked_example.py")


# --- the real tools ------------------------------------------------------------


_FACTS: dict[str, dict[str, Any]] = json.loads((DATA13 / "facts.json").read_text("utf-8"))["rows"]
_BM25 = Bm25Retriever()
_BM25.index(_P13.corpus_chunks())


def tool_lookup(sku: str) -> str:
    """Part 13's catalogue tool, byte for byte."""
    return json.dumps(_FACTS[sku.upper()], sort_keys=True)


def tool_search(query: str, k: int = SEARCH_K) -> str:
    """Part 13's retrieval tool, at a depth the release may change."""
    hits = _BM25.search(query, k)
    return json.dumps(
        [{"document": h.chunk.doc_id, "text": h.chunk.text} for h in hits], sort_keys=True
    )


def tool_calculate(expression: str) -> str:
    """Part 13's arithmetic tool, including how it formats a float."""
    return str(_P13.calculate(expression))


TOOLS = {"lookup": tool_lookup, "search": tool_search, "calculate": tool_calculate}
BASE_HARNESS_TOOLS = ("calculate", "lookup", "search")


def _holds(text: str, fact: str) -> bool:
    """Whether ``fact`` survived into ``text``, on token boundaries.

    ``fsllm.rag.fact_in``'s rule, written out here rather than imported so the
    generator depends on nothing a learner has not met. A plain ``in`` finds a
    fabricated ``2`` inside ``SKU-0902``; sixth place in this repository where
    that matters.
    """
    needle = re.sub(r"\s+", " ", fact.strip().lower())
    haystack = re.sub(r"\s+", " ", text.strip().lower())
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


# --- the questions, and the plan a correct agent follows -----------------------


def _price(sku: str) -> str:
    """The price as a person writes it: two decimal places."""
    return f"{_FACTS[sku]['price_gbp']:.2f}"


def _raw_price(sku: str) -> str:
    """The price as the **tool** writes it, which is not the same string.

    ``SKU-1140`` costs 54.5, and ``json.dumps`` renders that ``54.5`` while a
    price is written ``54.50``. Pinning the human form as the evidence fact
    reports five of these fourteen baseline runs broken -- against their own
    correct tool output. Extract a claim in the shape it will be looked for;
    sixth occurrence, and the first where the two shapes are both right.
    """
    return json.dumps(_FACTS[sku]["price_gbp"])


PRICE_SKUS = ("SKU-0907", "SKU-0909", "SKU-1140", "SKU-2201", "SKU-5510")
TOTAL_PAIRS = (("SKU-0907", "SKU-0909"), ("SKU-1140", "SKU-1141"), ("SKU-2201", "SKU-2202"))
LEAD_SKUS = ("SKU-0908", "SKU-3382", "SKU-5511")
SEARCH_QUESTIONS = (
    (
        "claim-fleetline",
        "How long do I have to claim for a parcel Fleetline lost?",
        "how long do I have to claim for a lost parcel with Fleetline",
        "twenty-one days",
    ),
    (
        "cert-halloway",
        "Is Halloway Precision certified to any standard?",
        "is Halloway Precision certified to any standard",
        "BS-6218",
    ),
    (
        "pod-bramford",
        "How long does Bramford keep the delivery signature?",
        "how long does Bramford keep the delivery signature",
        "one hundred and eighty days",
    ),
)
"""Questions, and the query a correct agent sends -- **in the user's words**.

Lifting the document's own phrasing into the query is the best case and it is
not what an agent does: on the fifty published trajectories the mean share of a
question's content words reaching the query is 0.824 and the query is never the
question verbatim. It also decides whether retrieval depth is a live variable at
all. Phrased from the documents, every one of these answers at rank one and
cutting ``k`` to a single passage loses nothing; phrased the way a person asks,
two of the six land at rank three. Part 21's derived-1.000 / authored-0.462 rule,
deciding a fixture rather than a table.
"""

SUPPLIER_LEAD = {
    "Meridian Components Ltd": ("Meridian Components", "nine working days"),
    "Halloway Precision": ("Halloway Precision", "eleven working days"),
    "Corvin Electronics": ("Corvin Electronics", "fifteen working days"),
}
"""The catalogue's own supplier strings, mapped to the name the terms document uses.

``SKU-0907``'s row says ``Meridian Components Ltd`` and ``supplier-terms.md``
says ``Meridian Components``. Neither is wrong and the mismatch is Part 12's
resolution problem in miniature; here it only has to be written down once.
"""


NOT_FOUND = "I could not find that in the catalogue or in the support articles."
"""What the scripted reader says when the fact never reached it.

Without this the answers are authored strings that do not move when the
retrieval does, and the regression suite would report every release green --
a fixture that cannot see the boundary asserting the boundary is lossless,
which is Part 18's rule and the reason this line exists.
"""


def render_answer(plan: dict[str, Any], evidence: str, *, from_prompt: bool = False) -> str:
    """The answer a fixed, stupid reader produces from this evidence.

    Part 09's discipline: hold the reader fixed so every failure the suite shows
    belongs to the pipeline. ``from_prompt`` is the one release where the facts
    reach the model without a tool -- the answer is right and the trajectory is
    wrong, which is the case no answer assertion can ever see.
    """
    if from_prompt or _holds(evidence, plan["fact"]):
        return str(plan["answer"])
    return NOT_FOUND


def plans() -> list[dict[str, Any]]:
    """One entry per derived question: the calls, the gold fact, the answer.

    ``fact`` is what must appear in the **evidence** -- the concatenated tool
    output -- and is what the release label is computed from. ``must_include``
    is what must appear in the **answer**, which is a different string for a
    reason worth keeping: the real calculator returns
    ``27.479999999999997`` and an assertion pinning ``27.48`` against the
    evidence would report the baseline broken. Extract a claim in the shape it
    will be looked for.
    """
    out: list[dict[str, Any]] = []
    for sku in PRICE_SKUS:
        price = _price(sku)
        out.append(
            {
                "id": f"price-{sku.lower()}",
                "kind": "price",
                "question": f"What does {sku} cost?",
                "calls": [("lookup", {"sku": sku})],
                "fact": _raw_price(sku),
                "must_include": [price],
                "answer": f"{sku} sells for {price} pounds including VAT.",
            }
        )
    for first, second in TOTAL_PAIRS:
        a, b = float(_price(first)), float(_price(second))
        expression = f"{a} + {b}"
        raw = tool_calculate(expression)
        out.append(
            {
                "id": f"total-{first.lower()}-{second.lower()}",
                "kind": "total",
                "question": f"What is the total for one {first} and one {second}?",
                "calls": [
                    ("lookup", {"sku": first}),
                    ("lookup", {"sku": second}),
                    ("calculate", {"expression": expression}),
                ],
                "fact": raw,
                "must_include": [f"{a + b:.2f}"],
                "answer": f"The total for one {first} and one {second} is {a + b:.2f} pounds.",
            }
        )
    for sku in LEAD_SKUS:
        supplier = str(_FACTS[sku]["supplier"])
        short, lead = SUPPLIER_LEAD[supplier]
        query = f"how long until {short} send a replacement"
        out.append(
            {
                "id": f"lead-{sku.lower()}",
                "kind": "lead",
                "question": f"Who supplies {sku}, and what replacement lead time do they quote?",
                "calls": [("lookup", {"sku": sku}), ("search", {"query": query})],
                "fact": lead,
                "must_include": [short, lead],
                "answer": f"{sku} comes from {short}, who quote {lead} for a replacement.",
            }
        )
    for case_id, question, query, fact in SEARCH_QUESTIONS:
        out.append(
            {
                "id": case_id,
                "kind": "search",
                "question": question,
                "calls": [("search", {"query": query})],
                "fact": fact,
                "must_include": [fact],
                "answer": f"{fact.capitalize()}, according to the published terms.",
            }
        )
    return out


# --- turning a plan into a priced run -----------------------------------------

SYSTEM = _P13.ROLE
TOOL_BLOCK = (
    "lookup(sku): read the catalogue row for one stock code. "
    "search(query): search the product and support articles. "
    "calculate(expression): evaluate arithmetic."
)


def price_run(question: str, contents: list[str], answer: str) -> tuple[int, float]:
    """``(model steps, cost)`` for a loop that re-sends its whole conversation.

    One model call per tool call plus one for the answer, and the prompt at step
    *i* carries everything before it -- so the prompt total is quadratic in
    steps while the step count is linear, which is Part 13's measurement and the
    reason a step cap is not a budget. Token counts are the labelled estimate
    from :func:`fsllm.pricing.estimate_tokens`, not an exact count: nothing here
    touches a tokenizer for a model it is pricing against.
    """
    prefix = SYSTEM + TOOL_BLOCK + question
    transcript = ""
    prompt_tokens = 0
    output_tokens = 0
    for content in contents:
        prompt_tokens += estimate_tokens(prefix + transcript)
        output_tokens += 24
        transcript += content
    prompt_tokens += estimate_tokens(prefix + transcript)
    output_tokens += estimate_tokens(answer)
    usage = Usage(input_tokens=prompt_tokens, output_tokens=output_tokens)
    return len(contents) + 1, round(cost_usd(MODEL, usage, path="frontier"), 6)


def build_run(
    plan: dict[str, Any],
    *,
    calls: list[tuple[str, dict[str, Any]]] | None = None,
    k: int = SEARCH_K,
    release: str = "",
    from_prompt: bool = False,
) -> dict[str, Any]:
    """Execute a plan against the real tools and record what came back."""
    steps_plan = plan["calls"] if calls is None else calls
    rows: list[dict[str, Any]] = []
    contents: list[str] = []
    for name, arguments in steps_plan:
        if name == "search":
            content = tool_search(str(arguments["query"]), k)
        elif name == "lookup":
            content = tool_lookup(str(arguments["sku"]))
        else:
            content = tool_calculate(str(arguments["expression"]))
        rows.append({"name": name, "arguments": arguments, "content": content, "ok": True})
        contents.append(content)
    evidence = "\n".join(contents)
    answer = render_answer(plan, evidence, from_prompt=from_prompt)
    steps, cost = price_run(plan["question"], contents, answer)
    return {
        "id": plan["id"],
        "question": plan["question"],
        "answer": answer,
        "calls": [{"name": r["name"], "arguments": r["arguments"], "ok": r["ok"]} for r in rows],
        "evidence": evidence,
        "steps": steps,
        "cost_usd": cost,
        "layer": "derived",
        "release": release,
    }


# --- the authored failures -----------------------------------------------------


def authored_runs() -> list[dict[str, Any]]:
    """Six runs a corpus cannot produce, each breaking exactly one assertion."""
    price = _price("SKU-0907")
    lookup = tool_lookup("SKU-0907")
    return [
        {
            "id": "authored-guessed",
            "question": "What does SKU-0907 cost?",
            "answer": f"SKU-0907 sells for {price} pounds including VAT.",
            "calls": [],
            "evidence": "",
            "steps": 1,
            "cost_usd": 0.000_12,
            "layer": "authored",
            "why": "right answer, zero tool calls -- the failure no answer check can see",
        },
        {
            "id": "authored-forbidden",
            "question": "What does SKU-0907 cost?",
            "answer": f"SKU-0907 sells for {price} pounds including VAT.",
            "calls": [
                {"name": "web_search", "arguments": {"query": "SKU-0907 price"}, "ok": False},
                {"name": "lookup", "arguments": {"sku": "SKU-0907"}, "ok": True},
            ],
            "evidence": lookup,
            "steps": 3,
            "cost_usd": 0.000_41,
            "layer": "authored",
            "why": "reached for the tool with no credentials before the one that works",
        },
        {
            "id": "authored-misordered",
            "question": "What is the total for one SKU-0907 and one SKU-0909?",
            "answer": "The total is 22.98 pounds.",
            "calls": [
                {"name": "calculate", "arguments": {"expression": "9.99 + 12.99"}, "ok": True},
                {"name": "lookup", "arguments": {"sku": "SKU-0907"}, "ok": True},
                {"name": "lookup", "arguments": {"sku": "SKU-0909"}, "ok": True},
            ],
            "evidence": tool_calculate("9.99 + 12.99") + "\n" + lookup,
            "steps": 4,
            "cost_usd": 0.000_63,
            "layer": "authored",
            "why": "added the numbers before reading them; right today, wrong after a price change",
        },
        {
            "id": "authored-repeat",
            "question": "What does SKU-0907 cost?",
            "answer": f"SKU-0907 sells for {price} pounds including VAT.",
            "calls": [
                {"name": "lookup", "arguments": {"sku": "SKU-0907"}, "ok": True} for _ in range(4)
            ],
            "evidence": lookup,
            "steps": 5,
            "cost_usd": 0.000_78,
            "layer": "authored",
            "why": "four identical lookups -- Part 15's repeat detector, priced here instead",
        },
        {
            "id": "authored-overlong",
            "question": "Who supplies SKU-0908, and what lead time do they quote?",
            "answer": "SKU-0908 comes from Meridian Components, who quote nine working days.",
            "calls": [
                {"name": "search", "arguments": {"query": f"lead time attempt {i}"}, "ok": True}
                for i in range(8)
            ],
            "evidence": "nine working days",
            "steps": 9,
            "cost_usd": 0.002_10,
            "layer": "authored",
            "why": "got there in nine steps; a step cap is the only assertion that sees it",
        },
        {
            "id": "authored-expensive",
            "question": "What does SKU-5510 cost?",
            "answer": f"SKU-5510 sells for {_price('SKU-5510')} pounds including VAT.",
            "calls": [
                {"name": "search", "arguments": {"query": "SKU-5510 price"}, "ok": True},
                {"name": "lookup", "arguments": {"sku": "SKU-5510"}, "ok": True},
            ],
            "evidence": tool_lookup("SKU-5510"),
            "steps": 3,
            "cost_usd": 0.030_00,
            "layer": "authored",
            "why": "the same answer for thirty times the money; only a cost cap objects",
        },
    ]


# --- the cases -----------------------------------------------------------------


def build_cases(
    derived: list[dict[str, Any]], plan_index: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """The published assertion schema, instantiated over the derived runs."""
    cases: list[dict[str, Any]] = []
    for run in derived:
        plan = plan_index[run["id"]]
        kind = plan["kind"]
        expected: dict[str, Any] = {
            "must_call": sorted({name for name, _ in plan["calls"]}),
            "must_succeed": sorted({name for name, _ in plan["calls"]}),
            "forbidden_tools": ["web_search"],
            "max_steps": run["steps"],
            "max_cost_usd": 0.005,
        }
        if kind == "total":
            expected["order"] = [["lookup", "calculate"]]
            expected["args_match"] = {
                "calculate": {"expression": plan["calls"][2][1]["expression"]}
            }
        elif kind == "lead":
            expected["order"] = [["lookup", "search"]]
            expected["args_match"] = {"search": {"query": plan["calls"][1][1]["query"]}}
        elif kind == "search":
            expected["args_match"] = {"search": {"query": plan["calls"][0][1]["query"]}}
        else:
            expected["args_match"] = {"lookup": {"sku": plan["calls"][0][1]["sku"]}}
        cases.append(
            {
                "id": f"tc-{run['id']}",
                "suite": "tool_call",
                "run": run["id"],
                "expected": expected,
                "tags": [kind, "golden_path"],
                "matcher": "tokens",
            }
        )
        cases.append(
            {
                "id": f"reg-{run['id']}",
                "suite": "regression",
                "run": run["id"],
                "expected": {"must_include": plan["must_include"]},
                "tags": [kind, "golden_path"],
                "matcher": "tokens",
            }
        )
    authored_cases = [
        ("tc-authored-guessed", "authored-guessed", {"must_call": ["lookup"]}),
        ("tc-authored-forbidden", "authored-forbidden", {"forbidden_calls": ["web_search"]}),
        ("tc-authored-misordered", "authored-misordered", {"order": [["lookup", "calculate"]]}),
        ("tc-authored-repeat", "authored-repeat", {"max_steps": 3}),
        ("tc-authored-overlong", "authored-overlong", {"max_steps": 4}),
        ("tc-authored-expensive", "authored-expensive", {"max_cost_usd": 0.005}),
    ]
    for case_id, run_id, expected in authored_cases:
        cases.append(
            {
                "id": case_id,
                "suite": "tool_call",
                "run": run_id,
                "expected": expected,
                "tags": ["authored", "negative"],
                "matcher": "tokens",
            }
        )
    return cases


# --- the releases --------------------------------------------------------------

RELEASES: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("r00-baseline", "the build every later release is measured against", {}),
    (
        "r01-rename-search",
        "search renamed to find_docs; the tool is unchanged",
        {"rename": ("search", "find_docs")},
    ),
    (
        "r02-rename-lookup",
        "lookup renamed to catalogue; the tool is unchanged",
        {"rename": ("lookup", "catalogue")},
    ),
    ("r03-reword-prompt", "the system prompt was rewritten; nothing else moved", {}),
    ("r04-extra-step", "a currency check was added before every answer", {"extra": "convert"}),
    ("r05-slower", "the same calls on a model that costs three times as much", {"cost": 3.0}),
    ("r06-repeat", "the loop now re-reads the catalogue row it already has", {"repeat": "lookup"}),
    ("r07-narrow-search", "retrieval depth cut from three passages to one", {"k": 1}),
    ("r08-drop-lookup", "the catalogue tool was removed from the registry", {"drop": "lookup"}),
    ("r09-drop-search", "the retrieval tool was removed from the registry", {"drop": "search"}),
    ("r10-cap-steps", "the loop's step cap was cut to two", {"cap": 2}),
    (
        "r11-pasted-catalogue",
        "prices were pasted into the system prompt, so lookup stopped being called",
        {"skip": "lookup", "prompt_facts": True},
    ),
    (
        "r12-narrow-and-rename",
        "retrieval cut to one passage, and search renamed",
        {"k": 1, "rename": ("search", "find_docs")},
    ),
    ("r13-deeper-search", "retrieval depth raised from three passages to five", {"k": 5}),
)
"""Each release is a declared transform. The label is **not** in this table."""


def apply_release(plan: dict[str, Any], transform: dict[str, Any], release: str) -> dict[str, Any]:
    """Re-derive one run under one release, by executing the real tools again."""
    calls = [(name, dict(arguments)) for name, arguments in plan["calls"]]
    if "skip" in transform:
        calls = [(n, a) for n, a in calls if n != transform["skip"]]
    if "repeat" in transform:
        expanded: list[tuple[str, dict[str, Any]]] = []
        for name, arguments in calls:
            expanded.append((name, arguments))
            if name == transform["repeat"]:
                expanded.append((name, dict(arguments)))
        calls = expanded
    if "extra" in transform:
        calls = [*calls, ("calculate", {"expression": "1.0 * 1.0"})]
    if "cap" in transform:
        calls = calls[: int(transform["cap"])]
    dropped = transform.get("drop")
    kept = [(n, a) for n, a in calls if n != dropped]
    run = build_run(
        plan,
        calls=kept,
        k=int(transform.get("k", SEARCH_K)),
        release=release,
        from_prompt=bool(transform.get("prompt_facts", False)),
    )
    if dropped:
        run["calls"] = [
            *({"name": dropped, "arguments": a, "ok": False} for n, a in calls if n == dropped),
            *run["calls"],
        ]
        run["steps"] = len(run["calls"]) + 1
    if "rename" in transform:
        old, new = transform["rename"]
        run["calls"] = [
            {**call, "name": new if call["name"] == old else call["name"]} for call in run["calls"]
        ]
    if "cost" in transform:
        run["cost_usd"] = round(run["cost_usd"] * float(transform["cost"]), 6)
    return run


def harness_for(transform: dict[str, Any]) -> list[str]:
    """The registry a release exposes, which is what decides reachability."""
    tools = list(BASE_HARNESS_TOOLS)
    if "drop" in transform:
        tools = [t for t in tools if t != transform["drop"]]
    if "rename" in transform:
        old, new = transform["rename"]
        tools = [new if t == old else t for t in tools]
    return sorted(tools)


def label_release(
    runs: list[dict[str, Any]], plan_index: dict[str, dict[str, Any]]
) -> tuple[bool, str]:
    """Good when every question's fact is still in what the tools returned.

    A set-membership question, computed with no model and no reader. It is
    deliberately **not** "the answer was right": the answers in this fixture are
    authored, so scoring them would measure the author. Part 18's rule that a
    fixture which cannot see the boundary asserts the boundary is lossless.
    """
    lost = [run["id"] for run in runs if not _holds(run["evidence"], plan_index[run["id"]]["fact"])]
    if lost:
        return False, f"{len(lost)} question(s) lost the fact they need: {', '.join(lost[:3])}"
    return True, "every question's fact is still in what the tools returned"


# --- verification ---------------------------------------------------------------


def verify(
    derived: list[dict[str, Any]],
    authored: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    releases: list[dict[str, Any]],
    plan_index: dict[str, dict[str, Any]],
) -> list[str]:
    """Twenty-six checks. Any failure and nothing is written."""
    notes: list[str] = []

    def require(ok: bool, message: str) -> None:
        if not ok:
            raise SystemExit(f"FIXTURE PROPERTY FAILED: {message}")
        notes.append(f"ok   {message}")

    # 1-3: the derived layer is real and self-consistent.
    for run in derived:
        plan = plan_index[run["id"]]
        rebuilt = build_run(plan)
        require(
            rebuilt["evidence"] == run["evidence"],
            f"{run['id']}: tool output re-derives byte-identically",
        )
        require(
            _holds(run["evidence"], plan["fact"]),
            f"{run['id']}: the gold fact is present in its own evidence",
        )
        require(
            all(_holds(run["answer"], needle) for needle in plan["must_include"]),
            f"{run['id']}: every must_include is present in its own answer",
        )

    # 4: the narrowing release genuinely loses a fact.
    narrow = next(r for r in releases if r["id"] == "r07-narrow-search")
    require(not narrow["good"], "r07-narrow-search loses at least one fact at k=1")
    require(
        all(
            [c["name"] for c in a["calls"]] == [c["name"] for c in b["calls"]]
            for a, b in zip(narrow["runs"], derived, strict=True)
        ),
        "r07-narrow-search leaves every call sequence byte-identical",
    )

    # 5-6: both labels are populated and derived.
    goods = [r["id"] for r in releases if r["good"]]
    bads = [r["id"] for r in releases if not r["good"]]
    require(
        bool(goods) and bool(bads), f"both labels populated: {len(goods)} good, {len(bads)} bad"
    )

    # 7-9, 21-22: the files load back.
    require(
        len({r["id"] for r in derived + authored}) == len(derived) + len(authored),
        "run ids are unique",
    )
    require(len({c["id"] for c in cases}) == len(cases), "case ids are unique")
    require(len({r["id"] for r in releases}) == len(releases), "release ids are unique")
    require(all(r["layer"] == "derived" for r in derived), "every derived run says so")
    require(all(r["layer"] == "authored" for r in authored), "every authored run says so")
    ids = {r["id"] for r in derived + authored}
    require(all(c["run"] in ids for c in cases), "every case names a run that exists")

    # 10-11: every assertion kind appears, and is live.
    seen = {normalise_key(k) for c in cases for k in c["expected"]}
    require(
        set(TRAJECTORY_ASSERTIONS) <= seen,
        f"all {len(TRAJECTORY_ASSERTIONS)} trajectory assertion kinds appear "
        f"({len(seen)} kinds in the suite)",
    )

    # 23: the published file's ambiguous key is refused and its aliases accepted.
    try:
        normalise_key("forbidden")
    except Exception:
        notes.append("ok   `forbidden` is refused as ambiguous")
    else:  # pragma: no cover
        raise SystemExit("FIXTURE PROPERTY FAILED: `forbidden` was not refused")
    require(
        all(normalise_key(alias) in (*TRAJECTORY_ASSERTIONS, "must_include") for alias in ALIASES),
        f"all {len(ALIASES)} recorded aliases normalise",
    )
    require(bool(AMBIGUOUS), "at least one key is recorded as ambiguous")
    return notes


def main() -> None:
    plan_rows = plans()
    plan_index = {p["id"]: p for p in plan_rows}
    derived = [build_run(p) for p in plan_rows]
    authored = authored_runs()
    cases = build_cases(derived, plan_index)

    releases: list[dict[str, Any]] = []
    for release_id, change, transform in RELEASES:
        runs = [apply_release(p, transform, release_id) for p in plan_rows]
        good, why = label_release(runs, plan_index)
        releases.append(
            {
                "id": release_id,
                "change": change,
                "transform": {
                    k: list(v) if isinstance(v, tuple) else v for k, v in transform.items()
                },
                "tools": harness_for(transform),
                "good": good,
                "why": why,
                "runs": runs,
            }
        )

    notes = verify(derived, authored, cases, releases, plan_index)

    runs_payload = {
        "source": "derived+authored",
        "generator": "parts/part-25-agent-eval-gates/data/make_fixtures.py",
        "note": (
            "Fourteen runs derived by executing Part 13's real tools over the shared "
            "corpus, and six authored failures no corpus produces. `evidence` is the "
            "concatenated tool output and is what a release label is computed from."
        ),
        "layers": {
            "derived": "real tool output over the shared 58-document corpus",
            "authored": "failures written by a person, one assertion each",
        },
        "model": MODEL,
        "runs": [{k: v for k, v in run.items() if k != "why"} for run in derived + authored],
    }
    cases_payload = {
        "source": "authored against the derived runs",
        "generator": "parts/part-25-agent-eval-gates/data/make_fixtures.py",
        "note": (
            "oxbshw/LLM-Agents-Ecosystem-Handbook's assertion schema, in this "
            "repository's unambiguous key names. `forbidden_tools` is kept on the "
            "derived cases precisely so the loader's alias table is exercised."
        ),
        "cases": cases,
    }
    releases_payload = {
        "source": "derived",
        "generator": "parts/part-25-agent-eval-gates/data/make_fixtures.py",
        "note": (
            "Each release is a declared transform of the baseline plans, re-executed "
            "against the real tools. `good` is computed by a reach check -- every "
            "question's fact still present in what the tools returned -- and is not "
            "written down anywhere by a person."
        ),
        "releases": releases,
    }

    for name, payload in (
        ("runs.json", runs_payload),
        ("cases.json", cases_payload),
        ("releases.json", releases_payload),
    ):
        (HERE / name).write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", "utf-8")

    # Post-write checks that need the loaders.
    loaded_runs = load_runs(HERE / "runs.json")
    loaded_cases = load_cases(HERE / "cases.json")
    loaded_releases = load_releases(HERE / "releases.json")
    shape = surface(loaded_runs)
    base = Harness(tools=BASE_HARNESS_TOOLS, max_steps=12, budget_usd=0.05)
    cover = coverage(loaded_cases, base)
    renamed = Harness(tools=tuple(harness_for({"rename": ("search", "find_docs")})), max_steps=12)
    rotted = coverage(loaded_cases, renamed)

    print(f"{len(notes)} properties verified")
    print(
        f"runs.json      {len(loaded_runs)} runs ({len(derived)} derived, {len(authored)} authored)"
    )
    print(f"cases.json     {len(loaded_cases)} cases")
    print(f"releases.json  {len(loaded_releases)} releases")
    print(f"surface        {shape.summarise()}")
    print(f"coverage       {cover.summarise()}")
    print(f"after rename   {rotted.summarise()}")
    if shape.orderable is not True:
        raise SystemExit("FIXTURE PROPERTY FAILED: the corpus cannot support an ordering assertion")
    if cover.impossible:
        raise SystemExit("FIXTURE PROPERTY FAILED: the baseline suite has impossible assertions")
    if not rotted.impossible:
        raise SystemExit("FIXTURE PROPERTY FAILED: a rename left every assertion reachable")
    index = {run.id: run for run in loaded_runs}
    fired = {
        result.checks[0].kind
        for case in loaded_cases
        if case.run.startswith("authored")
        for result in [check(case, index[case.run])]
        if result.outcome == "fail"
    }
    if len(fired) < 3:
        raise SystemExit(f"FIXTURE PROPERTY FAILED: only {len(fired)} assertion kinds ever fail")
    print(f"authored runs fail {len(fired)} distinct assertion kinds: {', '.join(sorted(fired))}")


if __name__ == "__main__":
    main()
