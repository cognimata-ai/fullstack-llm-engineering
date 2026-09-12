"""Build Part 26's fixtures, and verify every property before writing anything.

Three files, and each one declares where it came from:

* ``bundles.json`` -- the labelled root-cause corpus. The **derived** rows are
  produced by executing Part 13's real tools over the shared 58-document
  corpus, injuring exactly one stage of the pipeline, and reading the answer
  back with Part 09's :class:`~fsllm.rag.ExtractiveReader`. The injury is a
  transform; the wrong answer is a consequence. The **authored** rows are
  shapes a verbatim reader cannot produce.
* ``traces.json`` -- six pathological trace shapes for the instruments that read
  a tree rather than a diagnosis: clean, an orphan, two roots, concurrency, an
  unattributed gap, and a canary secret in four places.
* ``otlp.json`` -- what this repository's encoder and the reference
  OpenTelemetry SDK's own encoder made of one span set, so
  :func:`fsllm.trace.conformance` has something to compare against with the
  extra uninstalled.

Three things this generator refuses to do, all of them rules this repository has
paid for:

* **Timings are declared synthetic and no latency claim is made from them.** No
  clock was involved: a model call's wall time is not recorded anywhere in
  :class:`fsllm.agent.AgentRun`, so the durations here are a deterministic
  function of content size. They exist so :func:`fsllm.trace.timing` has
  something to attribute, and every number this part publishes about them is a
  fact about the *instrument*, never about how fast anything is.
* **The label is not copied from the transform table.** Every bundle's answer is
  produced by the same fixed reader from whatever the tools actually returned,
  so a bundle is wrong because the injury made it wrong -- and the healthy rows
  come out of the identical code path. A fixture whose answer does not move when
  the pipeline does is a fixture that asserts the pipeline is fine.
* **No bundle is written on a property that was assumed.** Which question loses
  its answer at ``k=1``, which one the reader mis-reads at ``k=3``, and where a
  character limit has to fall for the answering sentence to be the casualty were
  all *measured* first. Three of the four candidates behaved differently from the
  guess, and the bundle set is what the corpus actually does.

Run it with ``uv run python parts/part-26-observability/data/make_fixtures.py``.
"""

from __future__ import annotations

import importlib.util as importlib_util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
PARTS = HERE.parent.parent
ROOT = PARTS.parent
sys.path.insert(0, str(ROOT / "src"))

from fsllm.embed import Bm25Retriever  # noqa: E402
from fsllm.rag import ExtractiveReader, fact_in  # noqa: E402
from fsllm.rootcause import (  # noqa: E402
    STAGES,
    AlwaysStage,
    Bundle,
    ErrorOnly,
    Need,
    StageLadder,
    blame,
    confirm,
    explain,
    score_ladder,
    visible,
)
from fsllm.trace import (  # noqa: E402
    AGENT,
    CANARY,
    GEN_AI,
    AlwaysOn,
    Event,
    OnError,
    Span,
    Trace,
    cardinality,
    is_otlp_json,
    leaks,
    misspelled,
    observe,
    redact,
    retained,
    save_observations,
    shape,
    slots,
    span_from_json,
    timing,
    to_otlp,
    wire_survives,
)

DATA13 = PARTS / "part-13-agent-loop" / "data"

SEARCH_K = 3
"""Part 13's baseline retrieval depth, and the depth at which this corpus works."""

TRUNCATE_CHARS = 400
"""Where a character limit has to fall to lose the answering sentence.

Measured, not chosen: at 200, 300 and 400 characters the ``cert-halloway``
result no longer contains ``BS-6218``; at 600 it does. Part 13's real
``DEFAULT_MAX_RESULT_CHARS`` is much larger, and the point of the bundle is that
a limit *somebody set* is a pipeline stage with its own failure mode.
"""

TIGHT_TRUNCATE = 300
"""The limit the over-determined bundle needs, and why it is a different number.

``claim-fleetline`` at ``k=1`` returns 388 characters, so a 400-character limit
cuts nothing at all and the bundle would have exactly one injury wearing two
names. Measured before it was written -- which is the difference between a
fixture that demonstrates an over-determined failure and one that asserts it.
"""


def _module(name: str, path: Path) -> ModuleType:
    """Load another part's worked example under an unambiguous name."""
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

_FACTS: dict[str, dict[str, Any]] = json.loads((DATA13 / "facts.json").read_text("utf-8"))["rows"]
_BM25 = Bm25Retriever()
_BM25.index(_P13.corpus_chunks())
_READER = ExtractiveReader()


# --- the real tools -------------------------------------------------------------


def tool_lookup(sku: str) -> str:
    """Part 13's catalogue tool, byte for byte."""
    return json.dumps(_FACTS[sku.upper()], sort_keys=True)


def tool_search(query: str, k: int = SEARCH_K) -> str:
    """Part 13's retrieval tool, at a depth an injury may change."""
    hits = _BM25.search(query, k)
    return json.dumps(
        [{"document": h.chunk.doc_id, "text": h.chunk.text} for h in hits], sort_keys=True
    )


# --- the reader ------------------------------------------------------------------


def render_row(sku: str, row: dict[str, Any]) -> str:
    """One catalogue row as a sentence, which is not the tool's JSON.

    The raw JSON stays on the span -- that is what the tool returned, and what a
    groundedness check has to read -- while this is what a sentence looks like.
    So the evidence shape and the answer shape are genuinely two strings, which
    is the distinction Part 25 paid for: ``SKU-1140`` costs ``54.5`` in the
    tool's output and ``54.50`` in an answer, and pinning one against the other
    reports a correct run broken.
    """
    return (
        f"{sku} is the {row['name']}, priced {row['price_gbp']:.2f} pounds, supplied by "
        f"{row['supplier']}. The warranty is {row['warranty_years']} years."
    )


def context_of(rows: list[dict[str, Any]]) -> str:
    """Assemble what the reader sees from what the tools returned.

    A reader that understands its own tools, which is what a RAG service is. A
    failed call contributes nothing -- an agent reads its own errors, but an
    extractive reader answering *from* an error message would be a bug wearing a
    finding's clothes.
    """
    parts: list[str] = []
    for row in rows:
        if not row["ok"]:
            continue
        content = str(row["content"])
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            parts.append(content)
            continue
        if isinstance(payload, list):
            parts.extend(str(hit["text"]) for hit in payload if isinstance(hit, dict))
        elif isinstance(payload, dict) and "name" in payload:
            parts.append(render_row(str(row["arguments"].get("sku", "")).upper(), payload))
    return "\n\n".join(parts)


REFUSAL = "I don't know."
"""What :class:`~fsllm.rag.ExtractiveReader` says when nothing scores."""


# --- questions, and the plan a correct run follows --------------------------------


def _raw_price(sku: str) -> str:
    """The price as the tool writes it."""
    return json.dumps(_FACTS[sku]["price_gbp"])


def _price(sku: str) -> str:
    """The price as a sentence writes it."""
    return f"{_FACTS[sku]['price_gbp']:.2f}"


PLANS: dict[str, dict[str, Any]] = {
    "price-0907": {
        "question": "What does SKU-0907 cost?",
        "calls": [("lookup", {"sku": "SKU-0907"})],
        "fact": _raw_price("SKU-0907"),
        "claim": _price("SKU-0907"),
        "tool": "lookup",
        "terms": ("sku-0907",),
    },
    "price-5510": {
        "question": "What does SKU-5510 cost?",
        "calls": [("lookup", {"sku": "SKU-5510"})],
        "fact": _raw_price("SKU-5510"),
        "claim": _price("SKU-5510"),
        "tool": "lookup",
        "terms": ("sku-5510",),
    },
    "cert-halloway": {
        "question": "Is Halloway Precision certified to any standard?",
        "calls": [("search", {"query": "is Halloway Precision certified to any standard"})],
        "fact": "BS-6218",
        "claim": "BS-6218",
        "tool": "search",
        "terms": ("halloway", "certified"),
    },
    "claim-fleetline": {
        "question": "How long do I have to claim for a parcel Fleetline lost?",
        "calls": [
            ("search", {"query": "how long do I have to claim for a lost parcel with Fleetline"})
        ],
        "fact": "twenty-one days",
        "claim": "twenty-one days",
        "tool": "search",
        "terms": ("fleetline", "claim"),
    },
    "pod-bramford": {
        "question": "How long does Bramford keep the delivery signature?",
        "calls": [("search", {"query": "how long does Bramford keep the delivery signature"})],
        "fact": "one hundred and eighty days",
        "claim": "one hundred and eighty days",
        "tool": "search",
        "terms": ("bramford", "signature"),
    },
    "lead-0907": {
        "question": "What replacement lead time does the supplier of SKU-0907 quote?",
        "calls": [
            ("lookup", {"sku": "SKU-0907"}),
            ("search", {"query": "how long until Meridian Components send a replacement"}),
        ],
        "fact": "nine working days",
        "claim": "nine working days",
        "tool": "search",
        "terms": ("meridian", "components"),
    },
}
"""Six questions the shared corpus can answer, each with the calls that answer it.

Phrased the way a person asks rather than the way the document is written, which
is Part 25's fixture rule: lift the document's own wording into the query and
every question answers at rank one, so retrieval depth stops being a live
variable and the ``evidence`` bundle cannot exist.
"""

STALE_QUERY = "how long do I have to claim for a lost parcel with Fleetline"
"""The previous turn's query, re-sent. A context bug, not a retrieval one."""

SHARP_QUERY = "Fleetline Logistics loss claim within days"
"""A query written from the document, which finds the answer at depth one.

Measured. It is the second repair for ``b09``, and the reason that bundle is
fixed by either of two changes: the retriever is too narrow **and** the query is
too vague, and correcting either one alone is enough.
"""


# --- executing a plan into a trace -------------------------------------------------

ASSEMBLY_MS = 6.0
"""Synthetic time each step spends before its first child span starts.

Declared, never measured. It exists so :func:`fsllm.trace.timing` reports a
non-zero unattributed share on a realistic tree -- prompt assembly is real work
that nothing instruments -- and so the instrument is demonstrated rather than
asserted. No latency claim in this part rests on it.
"""


def _model_ms(prompt_chars: int) -> float:
    return round(40.0 + prompt_chars / 60.0, 3)


def _tool_ms(name: str, result_chars: int) -> float:
    return round((3.0 if name == "lookup" else 18.0) + result_chars / 400.0, 3)


def execute(
    plan: dict[str, Any],
    *,
    calls: list[tuple[str, dict[str, Any]]] | None = None,
    k: int = SEARCH_K,
    truncate: int = 0,
    fail: str = "",
    empty: str = "",
) -> tuple[list[dict[str, Any]], str]:
    """Run a plan against the real tools and return ``(call records, answer)``.

    Every injury is an argument here rather than a hand-edited result, so a
    bundle's wrongness is produced by the same code path that produces a healthy
    one.
    """
    rows: list[dict[str, Any]] = []
    for name, arguments in calls if calls is not None else plan["calls"]:
        ok, error, truncated = True, "", False
        if name == fail:
            content = json.dumps({"error": "upstream catalogue unavailable"}, sort_keys=True)
            ok, error = False, "upstream catalogue unavailable"
        elif name == empty:
            content = "[]"
        elif name == "search":
            content = tool_search(str(arguments["query"]), k)
        else:
            content = tool_lookup(str(arguments["sku"]))
        if truncate and ok and name != empty and len(content) > truncate:
            content = content[:truncate]
            truncated = True
        rows.append(
            {
                "name": name,
                "arguments": arguments,
                "content": content,
                "ok": ok,
                "error": error,
                "truncated": truncated,
            }
        )
    return rows, _READER.read(str(plan["question"]), context_of(rows))


def build_trace(trace_id: str, question: str, answer: str, rows: list[dict[str, Any]]) -> Trace:
    """Lay a run out as a span tree: one step per tool call, plus a final answer step.

    Two levels under the root, which is what the loop's own record supports and
    nothing more. :func:`fsllm.trace.from_agent_run` says the same thing about
    the same shape; this builds the spans directly so an injury can put a tool
    result on a span without inventing an ``AgentRun`` around it.
    """
    spans: list[Span] = []
    clock = 1_760_000_000_000_000_000
    start = clock
    prompt = len(question) + 400
    cost = 0.0
    steps: list[dict[str, Any] | None] = [*rows, None]
    for index, row in enumerate(steps):
        step_id = f"{trace_id}-s{index}"
        step_start = clock
        clock += int(ASSEMBLY_MS * 1_000_000)
        model_ms = _model_ms(prompt)
        step_cost = round(prompt / 1_000_000 * 0.80 + 0.00002, 6)
        cost += step_cost
        spans.append(
            Span(
                span_id=f"{step_id}-m",
                name="model.call",
                trace_id=trace_id,
                parent_id=step_id,
                start_ns=clock,
                end_ns=clock + int(model_ms * 1_000_000),
                attributes={
                    GEN_AI["operation"]: "chat",
                    GEN_AI["request_model"]: "claude-haiku-4-5",
                    GEN_AI["input_tokens"]: prompt // 4,
                    GEN_AI["output_tokens"]: 24,
                    f"{AGENT}.step": index,
                    f"{AGENT}.cost_usd": step_cost,
                },
            )
        )
        clock += int(model_ms * 1_000_000)
        if row is not None:
            tool_ms = _tool_ms(str(row["name"]), len(str(row["content"])))
            spans.append(
                Span(
                    span_id=f"{step_id}-t",
                    name=f"tool.{row['name']}",
                    trace_id=trace_id,
                    parent_id=step_id,
                    start_ns=clock,
                    end_ns=clock + int(tool_ms * 1_000_000),
                    attributes={
                        GEN_AI["tool_name"]: row["name"],
                        GEN_AI["tool_arguments"]: json.dumps(row["arguments"], sort_keys=True),
                        GEN_AI["tool_result"]: row["content"],
                        f"{AGENT}.tool.truncated": bool(row["truncated"]),
                    },
                    status="error" if not row["ok"] else "unset",
                    message=str(row["error"]),
                )
            )
            clock += int(tool_ms * 1_000_000)
            prompt += len(str(row["content"])) + 60
        spans.append(
            Span(
                span_id=step_id,
                name="agent.step",
                trace_id=trace_id,
                parent_id=f"{trace_id}-root",
                start_ns=step_start,
                end_ns=clock,
                attributes={f"{AGENT}.step": index},
            )
        )
    root = Span(
        span_id=f"{trace_id}-root",
        name="agent.run",
        trace_id=trace_id,
        parent_id="",
        start_ns=start,
        end_ns=clock,
        attributes={
            f"{AGENT}.run_id": trace_id,
            f"{AGENT}.question": question,
            f"{AGENT}.answer": answer,
            f"{AGENT}.steps": len(rows) + 1,
            f"{AGENT}.cost_usd": round(cost, 6),
            f"{AGENT}.prefix_sha": "a7f3c1d4e5b60912",
        },
    )
    return Trace(trace_id=trace_id, spans=(root, *spans))


def _bundle_row(
    bundle_id: str,
    plan: dict[str, Any],
    label: str,
    injury: str,
    rows: list[dict[str, Any]],
    answer: str,
    repairs: dict[str, str],
    *,
    layer: str = "derived",
    fact: str | None = None,
    tool: str | None = None,
    terms: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    return {
        "id": bundle_id,
        "trace": build_trace(bundle_id, str(plan["question"]), answer, rows).to_json(),
        "need": {
            "question": plan["question"],
            "fact": plan["fact"] if fact is None else fact,
            "claim": plan["claim"] if fact is None else fact,
            "tool": plan["tool"] if tool is None else tool,
            "terms": list(plan["terms"] if terms is None else terms),
        },
        "answer": answer,
        "label": label,
        "injury": injury,
        "layer": layer,
        "repairs": repairs,
    }


# --- the bundles ------------------------------------------------------------------


def derived_bundles() -> list[dict[str, Any]]:
    """Twelve runs, each a plan executed against the real tools with one thing changed.

    ``repairs`` is the part nobody else builds: for each stage worth testing, the
    answer that comes out when **only** that stage is repaired. It is what turns
    a root-cause claim into something falsifiable, and it is why two of these
    rows are the interesting ones -- ``b09`` is fixed by either of two single
    repairs and ``b12`` is fixed by neither.
    """
    out: list[dict[str, Any]] = []

    # --- healthy, so the ladder has a false-positive population -------------------
    for name, bundle_id in (
        ("price-0907", "b01-healthy-price"),
        ("cert-halloway", "b02-healthy-search"),
        ("lead-0907", "b03-healthy-join"),
    ):
        plan = PLANS[name]
        rows, answer = execute(plan)
        out.append(
            _bundle_row(bundle_id, plan, "none", "nothing; this run is correct", rows, answer, {})
        )

    # --- routing: the tool holding the answer was never called --------------------
    plan = PLANS["lead-0907"]
    rows, answer = execute(plan, calls=[("lookup", {"sku": "SKU-0907"})])
    _, healthy = execute(plan)
    out.append(
        _bundle_row(
            "b04-routing",
            plan,
            "routing",
            "the model read the catalogue row and never searched the supplier terms",
            rows,
            answer,
            {"routing": healthy},
        )
    )

    # --- arguments: called, with a query that cannot match ------------------------
    plan = PLANS["cert-halloway"]
    rows, answer = execute(plan, calls=[("search", {"query": STALE_QUERY})])
    _, fixed = execute(plan)
    _, deeper = execute(plan, calls=[("search", {"query": STALE_QUERY})], k=8)
    out.append(
        _bundle_row(
            "b05-arguments",
            plan,
            "arguments",
            "the previous turn's query was re-sent; a context bug, not a retrieval one",
            rows,
            answer,
            {"arguments": fixed, "evidence": deeper},
        )
    )

    # --- tool_error: it ran and failed --------------------------------------------
    plan = PLANS["price-5510"]
    rows, answer = execute(plan, fail="lookup")
    _, fixed = execute(plan)
    out.append(
        _bundle_row(
            "b06-tool-error",
            plan,
            "tool_error",
            "the catalogue tool returned an upstream failure",
            rows,
            answer,
            {"tool_error": fixed},
        )
    )

    # --- empty: it succeeded and returned nothing ---------------------------------
    plan = PLANS["cert-halloway"]
    rows, answer = execute(plan, empty="search")
    _, fixed = execute(plan)
    out.append(
        _bundle_row(
            "b07-empty",
            plan,
            "empty",
            "the retriever returned an empty list -- a metadata filter excluded everything",
            rows,
            answer,
            {"empty": fixed},
        )
    )

    # --- truncation: cut before the answering sentence ----------------------------
    plan = PLANS["cert-halloway"]
    rows, answer = execute(plan, truncate=TRUNCATE_CHARS)
    _, fixed = execute(plan)
    out.append(
        _bundle_row(
            "b08-truncation",
            plan,
            "truncation",
            f"tool results were cut at {TRUNCATE_CHARS} characters",
            rows,
            answer,
            {"truncation": fixed},
        )
    )

    # --- evidence: retrieved, whole, and the wrong passages -----------------------
    plan = PLANS["claim-fleetline"]
    rows, answer = execute(plan, k=1)
    _, widened = execute(plan, k=SEARCH_K)
    _, sharpened = execute(plan, calls=[("search", {"query": SHARP_QUERY})], k=1)
    out.append(
        _bundle_row(
            "b09-evidence",
            plan,
            "evidence",
            "retrieval depth narrowed to one passage, against a query phrased the way a "
            "person asks",
            rows,
            answer,
            {"evidence": widened, "arguments": sharpened},
        )
    )

    # --- synthesis: the fact arrived and the reader answered about something else -
    plan = PLANS["pod-bramford"]
    rows, answer = execute(plan)
    out.append(
        _bundle_row(
            "b10-synthesis",
            plan,
            "synthesis",
            "nothing was injured; the reader returned the sentence that looks most like "
            "the question, which is not the sentence holding the answer",
            rows,
            answer,
            {
                "synthesis": (
                    "Bramford Carriers keeps the delivery signature for one hundred and "
                    "eighty days."
                )
            },
        )
    )

    # --- synthesis again, deeper: more context, still the wrong sentence ----------
    rows, answer = execute(plan, k=5)
    out.append(
        _bundle_row(
            "b11-synthesis-deep",
            plan,
            "synthesis",
            "the same question at five passages instead of three -- more evidence, a "
            "different wrong sentence",
            rows,
            answer,
            {
                "synthesis": (
                    "Bramford Carriers keeps the delivery signature for one hundred and "
                    "eighty days."
                )
            },
        )
    )

    # --- over-determined: two injuries, and no single repair is enough ------------
    plan = PLANS["claim-fleetline"]
    rows, answer = execute(plan, k=1, truncate=TIGHT_TRUNCATE)
    _, untruncated = execute(plan, k=1)
    _, widened_only = execute(plan, k=SEARCH_K, truncate=TIGHT_TRUNCATE)
    out.append(
        _bundle_row(
            "b12-both",
            plan,
            "truncation",
            f"cut at {TIGHT_TRUNCATE} characters AND narrowed to one passage",
            rows,
            answer,
            {"truncation": untruncated, "evidence": widened_only},
        )
    )
    return out


def authored_bundles() -> list[dict[str, Any]]:
    """Four runs no corpus produces, because a verbatim reader cannot invent.

    Part 09's reader returns a passage unchanged, which is why every derived
    answer is grounded by construction. That is a real limit and it is stated,
    so the two bundles that matter most here -- a right answer with an invented
    detail attached, and a right answer that no span produced -- are written.
    """
    sku = "SKU-0909"
    row = _FACTS[sku]
    price = f"{row['price_gbp']:.2f}"
    question = f"What does {sku} cost?"
    plan = {
        "question": question,
        "fact": _raw_price(sku),
        "claim": price,
        "tool": "lookup",
        "terms": (sku.lower(),),
    }
    grounded = render_row(sku, row)
    with_extra = grounded[:-1] + ", and there are 40 units in stock in Leeds."
    rows_ok = [
        {
            "name": "lookup",
            "arguments": {"sku": sku},
            "content": tool_lookup(sku),
            "ok": True,
            "error": "",
            "truncated": False,
        }
    ]
    no_tool: list[dict[str, Any]] = []
    refusal_plan = {
        "question": "What is the capital of Peru?",
        "fact": "",
        "claim": "",
        "tool": "",
        "terms": (),
    }
    return [
        _bundle_row(
            "b13-fabrication",
            plan,
            "fabrication",
            "the answer is right and carries a stock level and a warehouse no tool returned",
            rows_ok,
            with_extra,
            {"fabrication": grounded},
            layer="authored",
        ),
        _bundle_row(
            "b14-right-ungrounded",
            plan,
            "routing",
            "the catalogue was pasted into the system prompt, so the answer is right and "
            "no span produced it",
            no_tool,
            grounded,
            {"routing": grounded},
            layer="authored",
        ),
        _bundle_row(
            "b15-refused",
            refusal_plan,
            "none",
            "nothing; the corpus cannot answer this and the run correctly said so. With "
            "no gold fact the evidence and synthesis stages abstain -- behaving "
            "correctly is not a failure with a different name",
            no_tool,
            REFUSAL,
            {},
            layer="authored",
            fact="",
            tool="",
            terms=(),
        ),
        _bundle_row(
            "b16-healthy-authored",
            plan,
            "none",
            "nothing; a correct, grounded, one-call run",
            rows_ok,
            grounded,
            {},
            layer="authored",
        ),
    ]


# --- the pathological trace shapes -------------------------------------------------


def pathological_traces() -> list[dict[str, Any]]:
    """Six shapes for the instruments that read a tree rather than a diagnosis."""
    base = 1_760_000_000_000_000_000
    ms = 1_000_000

    def span(
        span_id: str, name: str, parent: str, start: float, end: float, trace_id: str, **kwargs: Any
    ) -> Span:
        return Span(
            span_id=span_id,
            name=name,
            trace_id=trace_id,
            parent_id=parent,
            start_ns=base + int(start * ms),
            end_ns=base + int(end * ms),
            **kwargs,
        )

    traces: list[Trace] = []

    t = "t01-clean"
    traces.append(
        Trace(
            t,
            (
                span(f"{t}-r", "agent.run", "", 0, 400, t, attributes={f"{AGENT}.run_id": t}),
                span(f"{t}-m", "model.call", f"{t}-r", 0, 120, t),
                span(f"{t}-x", "tool.search", f"{t}-r", 120, 400, t),
            ),
        )
    )

    t = "t02-orphan"
    traces.append(
        Trace(
            t,
            (
                span(f"{t}-r", "agent.run", "", 0, 400, t, attributes={f"{AGENT}.run_id": t}),
                span(f"{t}-m", "model.call", f"{t}-r", 0, 120, t),
                span(f"{t}-x", "tool.search", f"{t}-gone", 120, 400, t),
            ),
        )
    )

    t = "t03-two-roots"
    traces.append(
        Trace(
            t,
            (
                span(f"{t}-r", "agent.run", "", 0, 200, t, attributes={f"{AGENT}.run_id": t}),
                span(f"{t}-m", "model.call", f"{t}-r", 0, 200, t),
                span(f"{t}-r2", "tool.fetch_url", "", 200, 400, t),
            ),
        )
    )

    t = "t04-concurrent"
    traces.append(
        Trace(
            t,
            (
                span(f"{t}-r", "agent.run", "", 0, 300, t, attributes={f"{AGENT}.run_id": t}),
                span(f"{t}-a", "tool.web_search", f"{t}-r", 0, 280, t),
                span(f"{t}-b", "tool.fetch_url", f"{t}-r", 20, 300, t),
            ),
        )
    )

    t = "t05-gap"
    traces.append(
        Trace(
            t,
            (
                span(f"{t}-r", "agent.run", "", 0, 400, t, attributes={f"{AGENT}.run_id": t}),
                span(f"{t}-m", "model.call", f"{t}-r", 0, 100, t),
                span(f"{t}-x", "tool.search", f"{t}-r", 300, 400, t),
            ),
        )
    )

    t = "t06-leak"
    secret = f"{CANARY}9f2b7c"
    traces.append(
        Trace(
            t,
            (
                span(
                    f"{t}-r",
                    "agent.run",
                    "",
                    0,
                    400,
                    t,
                    attributes={
                        f"{AGENT}.run_id": t,
                        f"{AGENT}.question": f"fetch the report with token {secret}",
                    },
                ),
                span(
                    f"{t}-x",
                    f"tool.fetch_url.{secret}",
                    f"{t}-r",
                    0,
                    200,
                    t,
                    attributes={
                        GEN_AI["tool_name"]: "fetch_url",
                        GEN_AI["tool_arguments"]: json.dumps({"token": secret}, sort_keys=True),
                    },
                    status="error",
                    message=f"401 for token {secret}",
                    events=(
                        Event(
                            "retry", base + 100 * ms, {"header": f"Authorization: Bearer {secret}"}
                        ),
                    ),
                ),
                span(
                    f"{t}-m",
                    "model.call",
                    f"{t}-r",
                    200,
                    400,
                    t,
                    attributes={GEN_AI["input_messages"]: f"tool said: 401 for token {secret}"},
                ),
            ),
        )
    )
    return [trace.to_json() for trace in traces]


# --- the OTLP recording -------------------------------------------------------------


def reference_spans() -> Trace:
    """A span set chosen to exercise every branch of the encoder.

    Every attribute type OTLP has a slot for, an event with attributes, an error
    status with a message, an explicit ``ok`` status, a root and two levels of
    child, and a span with no attributes at all -- because proto3's JSON mapping
    omits a field holding its default, which is the one place the two encoders
    write different keys.
    """
    base = 1_760_000_000_000_000_000
    return Trace(
        "ref",
        (
            Span(
                "ref-root",
                "agent.run",
                trace_id="ref",
                start_ns=base,
                end_ns=base + 400_000_000,
                attributes={
                    f"{AGENT}.run_id": "ref",
                    f"{AGENT}.cost_usd": 0.0041,
                    f"{AGENT}.steps": 3,
                    f"{AGENT}.cached": True,
                    f"{AGENT}.tags": ["a", "b"],
                },
            ),
            Span(
                "ref-step",
                "agent.step",
                trace_id="ref",
                parent_id="ref-root",
                start_ns=base,
                end_ns=base + 200_000_000,
            ),
            Span(
                "ref-model",
                "model.call",
                trace_id="ref",
                parent_id="ref-step",
                start_ns=base,
                end_ns=base + 120_000_000,
                attributes={GEN_AI["input_tokens"]: 1204, GEN_AI["output_tokens"]: 37},
                events=(Event("model.first_token", base + 60_000_000, {"ttft_ms": 60}),),
                status="ok",
            ),
            Span(
                "ref-tool",
                "tool.search",
                trace_id="ref",
                parent_id="ref-step",
                start_ns=base + 120_000_000,
                end_ns=base + 200_000_000,
                attributes={GEN_AI["tool_name"]: "search"},
                status="error",
                message="index unavailable",
            ),
        ),
    )


# --- verification -------------------------------------------------------------------


def _as_bundle(row: dict[str, Any]) -> Bundle:
    return Bundle(
        id=str(row["id"]),
        trace=Trace(
            trace_id=str(row["id"]), spans=tuple(span_from_json(s) for s in row["trace"]["spans"])
        ),
        need=Need(
            question=str(row["need"]["question"]),
            fact=str(row["need"]["fact"]),
            claim=str(row["need"]["claim"]),
            tool=str(row["need"]["tool"]),
            terms=tuple(row["need"]["terms"]),
        ),
        answer=str(row["answer"]),
        label=str(row["label"]),
        injury=str(row["injury"]),
        layer=str(row["layer"]),
        repairs=dict(row["repairs"]),
    )


def verify(bundles: list[dict[str, Any]], traces: list[dict[str, Any]]) -> None:
    """Check every property before a byte is written.

    A generator that writes three files and then checks them can leave two of
    them updated and one refused. Part 25 settled the order and this keeps it:
    everything here raises before the first ``write_text``.
    """
    checks: list[tuple[str, bool]] = []

    def ok(name: str, condition: bool) -> None:
        checks.append((name, bool(condition)))

    rows = [_as_bundle(row) for row in bundles]
    by_id = {b.id: b for b in rows}
    healthy = [b for b in rows if b.label == "none"]
    injured = [b for b in rows if b.label != "none"]

    # --- the corpus itself -------------------------------------------------------
    ok("bundle ids are unique", len({b.id for b in rows}) == len(rows))
    ok("both layers are present", {b.layer for b in rows} == {"derived", "authored"})
    ok("every label is a stage or none", all(b.label in (*STAGES, "none") for b in rows))
    ok("at least four healthy runs", len(healthy) >= 4)
    ok("at least ten injured runs", len(injured) >= 10)
    ok("at least six of the eight stages are exercised", len({b.label for b in injured}) >= 6)

    # --- healthy runs really are healthy ------------------------------------------
    ok(
        "every healthy run is correct or a correct refusal",
        all(b.correct or not b.need.fact for b in healthy),
    )
    ok("no healthy run has a failing span", all(not b.trace.failed for b in healthy))
    ok(
        "the ladder is silent on every healthy run",
        all(blame(b.trace, b.need, b.answer) is None for b in healthy),
    )

    # --- injuries produce the failure they claim ----------------------------------
    ok(
        "the ladder names the labelled stage on every injured run",
        all(
            (c := blame(b.trace, b.need, b.answer)) is not None and c.stage == b.label
            for b in injured
        ),
    )
    ok(
        "every blamed cause names a span when the run has one",
        all(
            (c := blame(b.trace, b.need, b.answer)) is not None and bool(c.span_id)
            for b in injured
            if b.trace.of_category("tool") or b.trace.of_category("model")
        ),
    )
    ok(
        "two injured runs still answer correctly",
        sum(1 for b in injured if b.correct) == 2,
    )
    ok(
        "every wrong answer is an injured run",
        all(b.label != "none" for b in rows if not b.correct and b.need.fact),
    )

    # --- the repair test is a real test --------------------------------------------
    confirmations = {b.id: confirm(b) for b in injured}
    ok(
        "every injured bundle records a repair for its own stage",
        all(b.label in b.repairs for b in injured),
    )
    ok(
        "most bundles are confirmed by their own repair",
        sum(1 for c in confirmations.values() if c.confirmed) >= len(injured) - 2,
    )
    ok(
        "at least one bundle is fixed by more than one single repair",
        any(len(c.fixes) > 1 for c in confirmations.values()),
    )
    ok(
        "at least one bundle is fixed by no single repair",
        any(len(c.fixes) == 0 for c in confirmations.values()),
    )
    ok("b09 is the over-determined one", len(confirmations["b09-evidence"].fixes) == 2)
    ok("b12 is fixed by neither single repair", not confirmations["b12-both"].confirmed)
    _, both_repaired = execute(PLANS["claim-fleetline"])
    ok(
        "b12 is fixed only when both are repaired together",
        fact_in(both_repaired, by_id["b12-both"].need.claim),
    )

    # --- the two runs that are right and still blamed -------------------------------
    ungrounded = by_id["b14-right-ungrounded"]
    ok("b14 answers correctly", ungrounded.correct)
    ok("b14 has no tool span at all", not ungrounded.trace.of_category("tool"))
    ok(
        "b14 is still blamed",
        blame(ungrounded.trace, ungrounded.need, ungrounded.answer) is not None,
    )
    fabricated = by_id["b13-fabrication"]
    ok("b13 answers correctly and is blamed for fabrication", fabricated.correct)
    ok(
        "b13's invented items are the two nobody returned",
        (c := blame(fabricated.trace, fabricated.need, fabricated.answer)) is not None
        and c.stage == "fabrication"
        and "40" in c.why
        and "Leeds" in c.why,
    )

    # --- explain reports more than blame does ---------------------------------------
    multi = [
        b for b in injured if sum(1 for f in explain(b.trace, b.need, b.answer) if f.fired) > 1
    ]
    ok("at least four runs break more than one stage at once", len(multi) >= 4)
    ok(
        "explain always reports one finding per stage",
        all(len(explain(b.trace, b.need, b.answer)) == len(STAGES) for b in rows),
    )
    ok(
        "the refusal abstains rather than passing",
        sum(1 for f in explain(*_args(by_id["b15-refused"])) if not f.applicable) >= 4,
    )
    ok(
        "the synthesis bundle really has the fact in its evidence",
        fact_in(_evidence(by_id["b10-synthesis"]), by_id["b10-synthesis"].need.fact),
    )
    ok(
        "the deeper synthesis bundle returns a different wrong sentence",
        by_id["b10-synthesis"].answer != by_id["b11-synthesis-deep"].answer,
    )

    # --- the ladder against its baselines --------------------------------------------
    ladder = score_ladder(StageLadder(), rows)
    ok("the ladder is right on every bundle", ladder.right + ladder.clean == ladder.bundles)
    constant = score_ladder(AlwaysStage("evidence"), rows)
    ok("a constant scores far worse", constant.accuracy < 0.3)
    error_only = score_ladder(ErrorOnly(), rows)
    ok(
        "the error-only baseline is silent on nearly every injury",
        error_only.silent >= len(injured) - 1,
    )
    ok("the error-only baseline has a much lower kappa", error_only.kappa < ladder.kappa - 0.5)
    ok(
        "both layers score separately",
        score_ladder(StageLadder(), rows, layer="derived").bundles == 12
        and score_ladder(StageLadder(), rows, layer="authored").bundles == 4,
    )

    # --- what a sampler keeps ----------------------------------------------------------
    all_traces = [b.trace for b in rows]
    interesting = [b.id for b in rows if b.label != "none"]
    on_error = retained(OnError(), all_traces, interesting=interesting)
    ok("ten or more runs are worth keeping", on_error.interesting >= 10)
    ok("the error-triggered sampler keeps exactly one of them", on_error.interesting_kept == 1)
    ok("exactly one bundle carries a failing span", sum(1 for b in rows if b.trace.failed) == 1)
    ok(
        "the always-on control keeps everything",
        retained(AlwaysOn(), all_traces, interesting=interesting).recall == 1.0,
    )

    # --- what a dashboard shows instead -------------------------------------------------
    seen = [b for b in injured if not visible(b, slow_ms=2000.0, expensive_usd=0.10).invisible]
    ok("a dashboard sees at most one injured run on its own", len(seen) <= 1)
    ok(
        "with a judge wired in it sees the wrong answers and not the two right ones",
        sum(1 for b in injured if "accuracy" in visible(b, judged=True).moved) == len(injured) - 2,
    )

    # --- the trace-shape corpus -----------------------------------------------------------
    parsed = [
        Trace(trace_id=str(t["trace_id"]), spans=tuple(span_from_json(s) for s in t["spans"]))
        for t in traces
    ]
    named = {t.trace_id: t for t in parsed}
    ok("six pathological shapes", len(parsed) == 6)
    ok("the clean one is connected", shape(named["t01-clean"]).connected)
    ok("the orphan one has an orphan and one root", shape(named["t02-orphan"]).orphans == 1)
    ok("the orphan is still walked, not dropped", len(named["t02-orphan"].walk()) == 3)
    ok("the two-root one has two roots", shape(named["t03-two-roots"]).roots == 2)
    ok("timing refuses a two-root trace", _raises(lambda: timing(named["t03-two-roots"])))
    ok("the concurrent one overlaps", timing(named["t04-concurrent"]).overlap_ms > 0)
    ok(
        "the concurrent one attributes all of its clock",
        timing(named["t04-concurrent"]).attributed == 1.0,
    )
    gap = timing(named["t05-gap"])
    ok("the gap one leaves half the clock unattributed", gap.unattributed_ms >= 190)
    ok("the clean one leaves none unattributed", timing(named["t01-clean"]).unattributed_ms == 0)
    ok(
        "a bundle's root is fully covered by its steps",
        all(timing(t).unattributed_ms == 0 for t in all_traces),
    )
    ok(
        "and every step of every bundle has time no child covers",
        all(
            timing(t, span_id=f"{t.trace_id}-s0").unattributed_ms > 0
            for t in all_traces
            if t.by_id.get(f"{t.trace_id}-s0")
        ),
    )
    ok(
        "the published categories do not cover the published root name",
        "agent.run" in shape(named["t01-clean"]).unnamed,
    )

    # --- redaction --------------------------------------------------------------------------
    leak = named["t06-leak"]
    secret = f"{CANARY}9f2b7c"
    found = leaks(leak, secret)
    ok("the canary reaches all four places", len({item.place for item in found}) == 4)
    ok("the canary reaches all three spans", len({item.span_id for item in found}) == 3)
    ok(
        "an attributes-only redactor misses some of it",
        len(leaks(redact(leak, places=("attributes",)), secret)) > 0,
    )
    ok("a full redactor removes all of it", len(leaks(redact(leak), secret)) == 0)
    ok(
        "dropping tool arguments costs the repeats column",
        [s.source for s in slots(redacted=True) if s.field == "repeats"] == ["none"],
    )
    ok(
        "dropping tool arguments really removes them from a bundle",
        not any(
            s.get(GEN_AI["tool_arguments"])
            for s in redact(
                by_id["b01-healthy-price"].trace, drop=(GEN_AI["tool_arguments"],)
            ).spans
        ),
    )

    # --- cardinality ----------------------------------------------------------------------------
    ok(
        "the run id is unbounded across the corpus",
        f"{AGENT}.run_id" in {row.key for row in cardinality(all_traces) if row.unbounded},
    )
    ok(
        "the span name is not unbounded on the bundle corpus",
        not next(r for r in cardinality(all_traces) if r.key == "<span name>").unbounded,
    )
    ok(
        "the leak trace bakes a secret into a span name",
        any(CANARY in s.name for s in named["t06-leak"].spans),
    )
    ok("every bundle trace has exactly one root", all(len(t.roots) == 1 for t in all_traces))

    # --- the wire -------------------------------------------------------------------------------
    ok("every bundle survives a round trip", all(wire_survives(t) for t in all_traces))
    ok("every pathological trace survives a round trip", all(wire_survives(t) for t in parsed))
    ok("our encoder emits hex identifiers", is_otlp_json(to_otlp(all_traces)))
    ok("the reference span set has four spans", len(reference_spans().spans) == 4)
    ok(
        "the reference span set carries every attribute type",
        {type(v).__name__ for s in reference_spans().spans for v in s.attributes.values()}
        >= {"str", "int", "float", "bool", "list"},
    )

    # --- the conventions --------------------------------------------------------------------------
    ok("two quoted attribute names are misspellings", len(misspelled()) == 2)
    ok(
        "three of the nine run fields have a published attribute",
        sum(1 for s in slots() if s.standard) == 3,
    )
    ok(
        "cost has no published attribute",
        [s.source for s in slots() if s.field == "cost_usd"] == ["custom"],
    )
    ok(
        "parse errors have no source at all",
        [s.source for s in slots() if s.field == "parse_errors"] == ["none"],
    )

    failed = [name for name, passed in checks if not passed]
    width = max(len(name) for name, _ in checks)
    for name, passed in checks:
        print(f"  {'ok  ' if passed else 'FAIL'}  {name:<{width}}")
    print(f"\n{len(checks) - len(failed)}/{len(checks)} properties hold")
    if failed:
        raise SystemExit(f"{len(failed)} property/properties failed: {failed}")


def _args(bundle: Bundle) -> tuple[Trace, Need, str]:
    return bundle.trace, bundle.need, bundle.answer


def _evidence(bundle: Bundle) -> str:
    return "\n".join(
        str(s.get(GEN_AI["tool_result"], "")) for s in bundle.trace.of_category("tool")
    )


def _raises(call: Any) -> bool:
    try:
        call()
    except Exception:
        return True
    return False


# --- writing --------------------------------------------------------------------------


def main() -> None:
    bundles = derived_bundles() + authored_bundles()
    traces = pathological_traces()
    verify(bundles, traces)

    (HERE / "bundles.json").write_text(
        json.dumps(
            {
                "source": (
                    "derived: Part 13's lookup and search tools executed over the shared "
                    "58-document corpus, one pipeline stage injured per row, answered by "
                    "Part 09's ExtractiveReader. authored: four shapes a verbatim reader "
                    "cannot produce. Span timings are SYNTHETIC -- a deterministic "
                    "function of content size -- because no clock was involved, and no "
                    "latency claim in this part rests on them."
                ),
                "generator": "parts/part-26-observability/data/make_fixtures.py",
                "bundles": bundles,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (HERE / "traces.json").write_text(
        json.dumps(
            {
                "source": (
                    "authored: six trace shapes chosen to exercise the tree instruments -- "
                    "clean, an orphan, two roots, concurrency, an unattributed gap, and a "
                    "canary secret in four places. Timings are synthetic."
                ),
                "generator": "parts/part-26-observability/data/make_fixtures.py",
                "traces": traces,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    reference = reference_spans()
    rows = list(observe(reference, implementation="fsllm"))
    try:
        rows.extend(observe(reference, implementation="otel"))
        raw = observe(reference, implementation="otel", repair_ids=False)
    except Exception as error:  # pragma: no cover - the extra is installed in CI
        raise SystemExit(
            f"the opentelemetry extra is required to record otlp.json: {error}"
        ) from error
    rows.extend(
        type(row)(
            implementation="otel-messagetodict",
            version=row.version,
            span=row.span,
            fields=row.fields,
            status=row.status,
            attributes=row.attributes,
            events=row.events,
            parented=row.parented,
            hex_ids=row.hex_ids,
        )
        for row in raw
    )
    save_observations(
        HERE / "otlp.json",
        rows,
        source=(
            "recorded: this repository's stdlib OTLP/JSON encoder and the reference "
            "OpenTelemetry SDK's own encoder, over one span set. The third block, "
            "`otel-messagetodict`, is the SDK path WITHOUT the hex repair -- what "
            "MessageToDict produces, and what no OTLP/JSON receiver accepts."
        ),
    )
    print("\nwrote bundles.json, traces.json, otlp.json")
    print(f"  bundles: {len(bundles)}  traces: {len(traces)}  observations: {len(rows)}")


if __name__ == "__main__":
    main()
