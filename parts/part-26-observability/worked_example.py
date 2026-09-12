"""Find the lie in the trace: spans, a root cause, and the repair that proves it.

Six sections, none of which calls a model. Every number below is computed from
three committed files -- sixteen trace bundles (twelve executed against Part
13's real tools over the shared corpus with one pipeline stage injured, four
authored), six pathological trace shapes, and one span set encoded by both this
repository's OTLP writer and the reference OpenTelemetry SDK's.

1. **The tree, and what it cannot tell you.** Shape, orphans, and the two
   subtractions nobody computes.
2. **Walking a wrong answer back to a span.** Every stage, then the earliest.
3. **Proving it by repair.** A root cause is a claim with a consequence.
4. **What you would have seen instead.** Six dashboard panels and three
   sampling policies, against the runs that are quietly wrong.
5. **The conventions, checked rather than quoted.** Two misspellings, three
   slots of nine, and no attribute for money.
6. **The wire.** OTLP/JSON against the reference encoder, and the one field
   the obvious approach gets wrong.

Run it and read what it prints. This repository is eleven for eleven on defects
found that way rather than by the suite.
"""

from __future__ import annotations

from pathlib import Path

from fsllm.rootcause import (
    PANELS,
    STAGES,
    AlwaysStage,
    Bundle,
    ErrorOnly,
    StageLadder,
    blame,
    blind_spot,
    confirm,
    explain,
    load_bundles,
    score_ladder,
    visible,
)
from fsllm.trace import (
    AGENT,
    CANARY,
    GEN_AI,
    AlwaysOn,
    AnyOf,
    CostTail,
    HeadBased,
    OnError,
    available,
    cardinality,
    conformance,
    is_otlp_json,
    load_observations,
    load_traces,
    misspelled,
    observe,
    reach,
    redact,
    retained,
    shape,
    slots,
    timing,
    to_otlp,
    wire_survives,
)

DATA = Path(__file__).resolve().parent / "data"


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --- 1. the tree, and what it cannot tell you -----------------------------------


def the_tree(bundles: list[Bundle]) -> None:
    banner("1. The tree, and the two subtractions nobody computes")

    healthy = next(b for b in bundles if b.id == "b03-healthy-join")
    print(f"{healthy.id}: {healthy.need.question}\n")
    print(healthy.trace.render())

    measured = shape(healthy.trace)
    print(f"\n  {measured.describe()}")
    print(f"  categories present: {', '.join(measured.categories)}")
    print(f"  names breaking the published grammar: {list(measured.unnamed)}")
    print(
        "  -- two published conventions, one repository apart, and they disagree\n"
        "     about the root. One names it `run`, the other `agent.run`, and\n"
        "     `agent` is not in the other's category table."
    )

    print("\n  The tree is two levels deep by construction. AgentRun is a list of")
    print("  steps each holding a list of results, so there is no record of which")
    print("  tool result changed which later claim. Parent and child mean")
    print("  'happened during'. They never mean 'caused'.")

    print("\n  shapes the instruments are for:")
    for trace in load_traces(DATA / "traces.json"):
        measured = shape(trace)
        line = f"    {trace.trace_id:16s} {measured.describe()}"
        if measured.connected:
            clock = timing(trace)
            line += (
                f"  unattributed {clock.unattributed_ms:6.1f}ms  overlap {clock.overlap_ms:6.1f}ms"
            )
        print(line)
    print(
        "\n  t05-gap: half the run's wall clock is inside no child span at all --\n"
        "    prompt assembly, post-processing, a queue wait. It is the part of a\n"
        "    latency budget nobody can optimise because nobody measured it.\n"
        "  t04-concurrent: the children sum to more than the root, which reads as\n"
        "    an arithmetic error to anyone adding up a span list. It is two tools\n"
        "    running at once, and the union is the right denominator.\n"
        "  (These durations are synthetic and declared so. The instrument is the\n"
        "   finding here, never the latency.)"
    )

    root_clock = timing(healthy.trace)
    step_clock = timing(healthy.trace, span_id=f"{healthy.id}-s0")
    print(
        f"\n  and attribution is per span: the root of {healthy.id} leaves\n"
        f"    {root_clock.unattributed_ms:.1f}ms unattributed, while its first step leaves\n"
        f"    {step_clock.unattributed_ms:.1f}ms. You have to walk down to find the missing time."
    )


# --- 2. walking a wrong answer back to a span -----------------------------------


def walking_back(bundles: list[Bundle]) -> None:
    banner("2. Walking a wrong answer back to a span")

    broken = next(b for b in bundles if b.id == "b08-truncation")
    print(f"question: {broken.need.question}")
    print(f"answer:   {broken.answer}")
    print(f"needed:   {broken.need.fact!r} in the evidence\n")

    print("  every stage, in order -- this is what `explain` returns:")
    for finding in explain(broken.trace, broken.need, broken.answer):
        mark = "FIRED" if finding.fired else ("....." if finding.applicable else "abst.")
        print(f"    {mark}  {finding.stage:12s} {finding.why}")

    cause = blame(broken.trace, broken.need, broken.answer)
    assert cause is not None
    print(f"\n  blame -> {cause.describe()}")
    print(
        "\n  Two stages fired and the earliest is the cause. `truncation` sits\n"
        "  BEFORE `evidence` on purpose: a result cut at a character limit is a\n"
        "  result that lacks the fact, so a ladder checking the evidence first\n"
        "  reports the symptom and sends an engineer to a retriever that works."
    )

    print("\n  every injured bundle, and how many stages each one breaks:")
    for row in bundles:
        if row.label == "none":
            continue
        fired = [f.stage for f in explain(row.trace, row.need, row.answer) if f.fired]
        found = blame(row.trace, row.need, row.answer)
        print(
            f"    {row.id:22s} label {row.label:12s} blamed "
            f"{(found.stage if found else '-'):12s} fired {fired}"
        )
    multi = sum(
        1
        for row in bundles
        if row.label != "none"
        and sum(1 for f in explain(row.trace, row.need, row.answer) if f.fired) > 1
    )
    print(f"\n  {multi} of 11 injured runs break more than one stage at once.")

    right = [b for b in bundles if b.label != "none" and b.correct]
    print(f"\n  and {len(right)} runs answer CORRECTLY and are still blamed:")
    for row in right:
        found = blame(row.trace, row.need, row.answer)
        assert found is not None
        print(f"    {row.id:22s} {found.stage:12s} {found.why}")
    print(
        "\n  Neither is visible to any answer-level check. One is right with an\n"
        "  invented detail attached; the other is right because the catalogue was\n"
        "  pasted into the prompt, so no span produced the number it quotes. Next\n"
        "  release, when the paste is stale, it will be wrong the same way."
    )


# --- 3. proving it by repair ------------------------------------------------------


def proving_it(bundles: list[Bundle]) -> None:
    banner("3. Proving it by repair")
    print(
        "A cause is a claim with a consequence: repairing THAT stage alone should\n"
        "make the answer right. Nothing in the audited material tests it.\n"
    )
    injured = [b for b in bundles if b.label != "none"]
    for row in injured:
        result = confirm(row)
        print(f"  {result.describe()}")
        print(f"      tested {list(result.tested)}  fixed by {list(result.fixes)}")
    confirmed = sum(1 for b in injured if confirm(b).confirmed)
    sole = sum(1 for b in injured if confirm(b).sole)
    print(f"\n  {confirmed}/{len(injured)} confirmed, {sole} of them by a single repair.")
    print(
        "\n  b09 is fixed by EITHER of two single repairs: the retriever is too\n"
        "    narrow and the query is too vague, and correcting one is enough. The\n"
        "    ladder picked one of two true answers, which is worth saying in a\n"
        "    report rather than hiding.\n"
        "  b12 is fixed by NEITHER. It was cut at a character limit AND narrowed\n"
        "    to one passage, so the earliest broken stage is a real defect and\n"
        "    repairing it is not enough. That is the honest limit of Part 09's\n"
        "    blame-the-earliest rule, and only this test can tell you."
    )


# --- 4. what you would have seen instead ------------------------------------------


def what_you_would_have_seen(bundles: list[Bundle]) -> None:
    banner("4. What you would have seen instead")

    print("  the six panels a published dashboard tour lists:")
    for name, why in PANELS.items():
        print(f"    {name:18s} {why}")

    wrong, seen = blind_spot(bundles, slow_ms=2000.0, expensive_usd=0.10)
    print(f"\n  {wrong} of these runs return a wrong answer.")
    print(
        f"  {seen} moves a panel without a person or a judge supplying the verdict."
        if seen == 1
        else f"  {seen} move a panel without a person or a judge supplying the verdict."
    )
    judged = sum(
        1 for b in bundles if not b.correct and "accuracy" in visible(b, judged=True).moved
    )
    print(f"  With a judge wired in, {judged} become visible -- and Part 24 measured that")
    print("  judge at kappa +0.115 against a human reading of the same rubric.")

    print("\n  and what a sampler keeps, against the eleven runs you would want:")
    traces = [b.trace for b in bundles]
    interesting = [b.id for b in bundles if b.label != "none"]
    recipe = AnyOf((OnError(), CostTail(0.10), HeadBased(0.10)))
    for sampler in (
        AlwaysOn(),
        OnError(),
        CostTail(0.10),
        HeadBased(0.10),
        HeadBased(0.25),
        recipe,
    ):
        print(f"    {retained(sampler, traces, interesting=interesting).describe()}")
    print(
        "\n  The published recipe is 'always-on for errors, tail-based 100% on any\n"
        "  error span, head-based 10% for the rest'. It is good advice about\n"
        "  crashes and it keeps 2 of the 11 runs this part exists to debug,\n"
        "  because a confidently wrong answer raises nothing, costs the usual\n"
        "  money and takes the usual time. The trace that contains the lie is\n"
        "  indistinguishable from a healthy one by every signal the sampler reads."
    )

    print("\n  the ladder as a classifier, against its baselines:")
    for ladder in (StageLadder(), ErrorOnly(), AlwaysStage("evidence"), AlwaysStage("routing")):
        print(f"    {score_ladder(ladder, bundles).describe()}")
    print(
        "\n  The ladder's 1.000 is not a measurement of its accuracy on failures\n"
        "  nobody has met: these labels ARE the injuries, so what the row shows is\n"
        "  that the corpus exercises each stage and the earliest-first rule\n"
        "  recovers it. The measurement that is not circular is section 3's.\n"
        "  `error-only` is the honest baseline -- it is what every tool in the\n"
        "  pool can do without a labelled fact -- and it declines to diagnose 10\n"
        "  of the 11. Declining is counted separately from being wrong."
    )


# --- 5. the conventions, checked rather than quoted --------------------------------


def the_conventions() -> None:
    banner("5. The conventions, checked rather than quoted")

    print("  an audited chapter writes these, and the package publishes those:")
    for field, written, official in misspelled():
        print(f"    {field:20s} written {written}")
        print(f"    {'':20s} actual  {official}")
    print(
        "\n  A dot, not an underscore. An OpenTelemetry attribute key is a free-form\n"
        "  string: nothing validates it, nothing warns, the span exports cleanly,\n"
        "  and the backend renders a field it has never heard of beside the ones it\n"
        "  has. The chapter that writes them calls cache hit ratio 'critical --\n"
        "  every agent from day one' and 'too cheap to skip'."
    )

    print("\n  which of Part 13's nine run fields survive a move into a span tree:")
    for slot in slots():
        where = slot.attribute or slot.needs
        print(f"    {slot.field:14s} {slot.source:10s} {where}")
    print(
        "\n  Three carried by a published attribute, four recoverable from the tree,\n"
        "  one custom and one absent. There is no attribute for COST anywhere in\n"
        "  the gen_ai namespace -- four kinds of token and no money -- which is the\n"
        "  headline metric of every chapter that quotes the conventions."
    )

    print("\n  and the redaction rule takes two of the four back:")
    for slot in slots(redacted=True):
        if slot.field in ("tool_calls", "repeats"):
            print(f"    {slot.field:14s} {slot.source:10s} {slot.needs}")
    print(
        "\n  Part 25's `args_match` reads a tool call's arguments and `repeats`\n"
        "  compares them across calls. Both published span tables say not to put a\n"
        "  tool's payload on a span. The trace you are allowed to keep is not the\n"
        "  trace the assertion runner needs."
    )

    leak = next(t for t in load_traces(DATA / "traces.json") if t.trace_id == "t06-leak")
    secret = f"{CANARY}9f2b7c"
    found = reach(leak, secret)
    print("\n  one planted canary, one tool argument, and where it ended up:")
    for item in found.leaks:
        print(f"    {item.place:12s} {item.span_name:34s} {item.key}")
    print(f"    -> {found.describe()}")
    partial = reach(redact(leak, places=("attributes",)), secret)
    print(f"\n  after a redactor that walks `attributes` only: {partial.describe()}")
    print(
        f"  after one that walks all four places:          {reach(redact(leak), secret).describe()}"
    )

    print("\n  cardinality, which is a rule about WHERE a value goes:")
    traces = load_traces(DATA / "traces.json")
    for row in cardinality(traces):
        if row.present_in < 2:
            continue
        flag = "unbounded" if row.unbounded else "bounded  "
        print(f"    {flag}  {row.key:34s} {row.distinct} distinct, {row.shared} shared")
    print(
        "\n  An unbounded run_id ATTRIBUTE is correct and is the point of the field.\n"
        "  An unbounded span NAME is the cardinality explosion both sources warn\n"
        "  about. Same measurement, opposite verdicts, so nothing here calls\n"
        "  either one a violation."
    )


# --- 6. the wire --------------------------------------------------------------------


def the_wire(bundles: list[Bundle]) -> None:
    banner("6. The wire")

    trace = bundles[0].trace
    payload = to_otlp([trace])
    row = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    print("  one span on the wire, abridged:")
    for key in ("traceId", "spanId", "name", "startTimeUnixNano", "status"):
        if key in row:
            print(f"    {key:20s} {row[key]!r}")
    print(f"\n  ids are hex: {is_otlp_json(payload)}")
    print(f"  round trip changes nothing: {wire_survives(trace)}")

    recorded = load_observations(DATA / "otlp.json")
    ours = [o for o in recorded if o.implementation == "fsllm"]
    theirs = [o for o in recorded if o.implementation == "otel"]
    raw = [o for o in recorded if o.implementation == "otel-messagetodict"]
    print(f"\n  against the reference SDK {theirs[0].version}, on one span set:")
    print("   ", conformance(ours, theirs).describe().replace("\n", "\n    "))
    print("\n  and against the obvious way to get JSON out of that SDK:")
    print("   ", conformance(ours, raw).describe().splitlines()[0])
    print(
        "\n  The Python SDK ships no JSON exporter, so the obvious route is\n"
        "  MessageToDict over its protobuf. OTLP/JSON overrides the standard\n"
        "  protobuf JSON mapping at exactly one place -- ids are hex, 'not\n"
        "  base64-encoded as is defined in the standard Protobuf JSON Mapping' --\n"
        "  and MessageToDict produces base64. Accepted by nothing, and the SDK\n"
        "  does not tell you. That is what this check is for."
    )
    if available():
        live = observe(trace, implementation="otel")
        print(
            f"\n  live check against the installed SDK: {conformance(observe(trace), live).describe().splitlines()[0]}"
        )
    else:
        print("\n  (the opentelemetry extra is not installed; the recording stands in)")


def main() -> None:
    bundles = list(load_bundles(DATA / "bundles.json"))
    print(f"{len(bundles)} bundles, {sum(1 for b in bundles if b.label != 'none')} injured")
    print(f"stages: {', '.join(STAGES)}")
    print(f"attribute namespaces: gen_ai.* (published), {AGENT}.* (ours)")
    print(f"the tool-result attribute we read: {GEN_AI['tool_result']}")
    the_tree(bundles)
    walking_back(bundles)
    proving_it(bundles)
    what_you_would_have_seen(bundles)
    the_conventions()
    the_wire(bundles)


if __name__ == "__main__":
    main()
