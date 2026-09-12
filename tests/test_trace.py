"""Spans, the tree, the conventions and the wire."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.agent import AgentRun, Step, ToolResult
from fsllm.contract import RECORD_FIELDS
from fsllm.errors import ConfigError
from fsllm.trace import (
    AGENT,
    CANARY,
    CATEGORIES,
    GEN_AI,
    QUOTED,
    STATUSES,
    AlwaysOn,
    AnyOf,
    CostTail,
    Event,
    HeadBased,
    Never,
    Observation,
    OnError,
    Span,
    Trace,
    available,
    cardinality,
    category_of,
    conformance,
    dropped_over_wire,
    from_agent_run,
    from_otlp,
    is_otlp_json,
    leaks,
    load_observations,
    load_traces,
    misspelled,
    observe,
    reach,
    redact,
    retained,
    round_trip,
    save_observations,
    sdk_version,
    semconv_version,
    shape,
    slots,
    span_from_json,
    timing,
    to_otlp,
    unbounded,
    well_named,
    wire_survives,
)
from fsllm.types import Completion, Usage

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-26-observability" / "data"
MS = 1_000_000


def span(
    span_id: str,
    name: str,
    parent: str = "",
    start: float = 0.0,
    end: float = 1.0,
    **kwargs: object,
) -> Span:
    return Span(
        span_id=span_id,
        name=name,
        trace_id="t",
        parent_id=parent,
        start_ns=int(start * MS),
        end_ns=int(end * MS),
        **kwargs,  # type: ignore[arg-type]
    )


def simple() -> Trace:
    return Trace(
        "t",
        (
            span("r", "agent.run", "", 0, 400),
            span("m", "model.call", "r", 0, 120),
            span("x", "tool.search", "r", 120, 400),
        ),
    )


# --- naming -------------------------------------------------------------------


def test_category_reads_only_the_first_segment():
    assert category_of("tool.fetch_url") == "tool"
    assert category_of("tool.fetch_url.example.com") == "tool"


def test_a_bare_name_has_no_category():
    assert category_of("run") == ""
    assert category_of("") == ""


def test_well_named_reports_the_published_trees_own_violations():
    published = (
        "run",
        "plan",
        "skill.research-summarizer",
        "tool.web_search",
        "tool.fetch_url",
        "tool.fetch_url",
        "model.complete",
        "guardrail.output",
        "tool.write_file",
    )
    assert well_named(published) == ("run", "plan")


def test_the_other_published_convention_uses_categories_this_one_lacks():
    assert well_named(("agent.run", "subagent.run")) == ("agent.run", "subagent.run")
    assert "agent" not in CATEGORIES


def test_well_named_takes_the_category_list_as_an_argument():
    assert well_named(("agent.run",), categories=("agent",)) == ()


# --- spans --------------------------------------------------------------------


def test_duration_is_milliseconds():
    assert span("a", "tool.x", start=0, end=250).duration_ms == 250.0


def test_a_negative_duration_floors_at_zero_rather_than_going_backwards():
    assert Span("a", "tool.x", start_ns=100, end_ns=50).duration_ms == 0.0


def test_failed_and_succeeded_are_not_opposites():
    unset = span("a", "tool.x")
    assert not unset.failed
    assert not unset.succeeded


def test_every_status_is_representable():
    for status in STATUSES:
        assert Span("a", "n", status=status).status == status


def test_span_from_json_refuses_an_unknown_status():
    with pytest.raises(ConfigError, match="status"):
        span_from_json({"span_id": "a", "name": "n", "status": "fine"})


def test_span_round_trips_through_json():
    original = span(
        "a",
        "tool.x",
        attributes={"k": 1},
        events=(Event("e", 5, {"p": "q"}),),
        status="error",
        message="boom",
    )
    assert span_from_json(original.to_json()) == original


# --- the tree -----------------------------------------------------------------


def test_one_root_and_no_orphans_is_connected():
    assert shape(simple()).connected


def test_an_orphan_is_not_a_root():
    trace = Trace("t", (span("r", "agent.run"), span("x", "tool.a", "gone")))
    assert len(trace.roots) == 1
    assert [s.span_id for s in trace.orphans] == ["x"]


def test_two_roots_are_reported_separately_from_orphans():
    trace = Trace("t", (span("a", "agent.run"), span("b", "agent.run")))
    measured = shape(trace)
    assert (measured.roots, measured.orphans) == (2, 0)
    assert not measured.connected


def test_an_orphan_is_still_walked():
    trace = Trace("t", (span("r", "agent.run"), span("x", "tool.a", "gone")))
    assert len(trace.walk()) == 2


def test_children_come_back_in_start_order():
    trace = Trace(
        "t",
        (
            span("r", "agent.run", "", 0, 10),
            span("b", "tool.b", "r", 5, 6),
            span("a", "tool.a", "r", 1, 2),
        ),
    )
    assert [s.span_id for s in trace.children_of("r")] == ["a", "b"]


def test_the_exporter_order_does_not_decide_the_tree():
    """The reference SDK exports children before parents, because a child ends first."""
    forward = simple()
    backward = Trace("t", tuple(reversed(forward.spans)))
    assert shape(forward) == shape(backward)
    assert forward.render() == backward.render()


def test_depth_counts_a_root_as_one():
    assert shape(Trace("t", (span("r", "agent.run"),))).depth == 1
    assert shape(simple()).depth == 2


def test_render_marks_the_failing_span():
    trace = Trace("t", (span("r", "agent.run"), span("x", "tool.a", "r", status="error")))
    assert "! tool.a" in trace.render()


def test_shape_reports_names_breaking_the_grammar():
    assert shape(simple()).unnamed == ("agent.run",)


# --- timing -------------------------------------------------------------------


def test_a_fully_covered_root_leaves_nothing_unattributed():
    trace = Trace(
        "t",
        (span("r", "agent.run", "", 0, 100), span("a", "tool.a", "r", 0, 100)),
    )
    assert timing(trace).unattributed_ms == 0.0


def test_a_gap_is_time_no_child_covers():
    trace = Trace(
        "t",
        (
            span("r", "agent.run", "", 0, 400),
            span("a", "model.call", "r", 0, 100),
            span("b", "tool.a", "r", 300, 400),
        ),
    )
    measured = timing(trace)
    assert measured.unattributed_ms == 200.0
    assert measured.overlap_ms == 0.0
    assert measured.attributed == 0.5


def test_overlap_is_two_children_at_once():
    trace = Trace(
        "t",
        (
            span("r", "agent.run", "", 0, 300),
            span("a", "tool.a", "r", 0, 280),
            span("b", "tool.b", "r", 20, 300),
        ),
    )
    measured = timing(trace)
    assert measured.concurrent
    assert measured.children_ms == 560.0
    assert measured.covered_ms == 300.0
    assert measured.overlap_ms == 260.0
    assert measured.unattributed_ms == 0.0


def test_attribution_uses_direct_children_not_the_whole_subtree():
    """A grandchild's time is already inside its parent's; summing both double-counts."""
    trace = Trace(
        "t",
        (
            span("r", "agent.run", "", 0, 100),
            span("s", "agent.step", "r", 0, 100),
            span("m", "model.call", "s", 0, 100),
        ),
    )
    assert timing(trace).children_ms == 100.0


def test_timing_refuses_a_fragmented_trace():
    trace = Trace("t", (span("a", "agent.run"), span("b", "agent.run")))
    with pytest.raises(ConfigError, match="roots"):
        timing(trace)


def test_timing_can_be_pointed_at_any_span():
    trace = Trace(
        "t",
        (
            span("r", "agent.run", "", 0, 100),
            span("s", "agent.step", "r", 0, 100),
            span("m", "model.call", "s", 40, 100),
        ),
    )
    assert timing(trace, span_id="s").unattributed_ms == 40.0


def test_timing_refuses_a_span_that_is_not_there():
    with pytest.raises(ConfigError, match="no span"):
        timing(simple(), span_id="nope")


# --- the conventions ----------------------------------------------------------


def test_the_quoted_cache_attributes_are_misspellings():
    found = dict((field, (a, b)) for field, a, b in misspelled())
    assert set(found) == {"cache_read_tokens", "cache_write_tokens"}
    for written, official in found.values():
        assert written != official
        assert written.replace("_input_tokens", ".input_tokens") == official


def test_misspelled_ignores_a_field_the_convention_does_not_cover():
    assert misspelled({"made_up": "agent.made_up"}, GEN_AI) == ()


def test_misspelled_takes_both_tables_as_arguments():
    assert misspelled(QUOTED, {"cache_read_tokens": QUOTED["cache_read_tokens"]}) == ()


def test_slots_covers_every_run_field_in_order():
    assert tuple(s.field for s in slots()) == RECORD_FIELDS


def test_only_three_run_fields_have_a_published_attribute():
    assert sum(1 for s in slots() if s.standard) == 3


def test_cost_has_no_published_attribute_anywhere():
    cost = next(s for s in slots() if s.field == "cost_usd")
    assert cost.source == "custom"
    assert not any("cost" in name for name in GEN_AI.values())


def test_a_parse_error_produces_no_span_so_it_has_no_source():
    assert next(s for s in slots() if s.field == "parse_errors").source == "none"


def test_redaction_costs_the_repeats_column():
    assert next(s for s in slots() if s.field == "repeats").source == "tree"
    assert next(s for s in slots(redacted=True) if s.field == "repeats").source == "none"


def test_the_stop_slot_is_narrower_than_the_field():
    stop = next(s for s in slots() if s.field == "stop")
    assert stop.standard
    assert "stuck" in stop.needs


# --- the bridge from a run ----------------------------------------------------


def completion(usage: Usage | None = None) -> Completion:
    return Completion(
        text="",
        model="claude-haiku-4-5",
        provider="fake",
        path="fake",
        usage=usage or Usage(),
        cost_usd=0.0,
        latency_s=0.0,
    )


def run_with_two_steps() -> AgentRun:
    reply = completion(Usage(input_tokens=100, output_tokens=10))
    return AgentRun(
        answer="done",
        stop="answer",
        question="what?",
        steps=(
            Step(
                index=0,
                completion=reply,
                results=(ToolResult(name="search", arguments={"q": "x"}, content="hits"),),
            ),
            Step(index=1, completion=reply),
        ),
        usage=Usage(input_tokens=200, output_tokens=20),
        prefix_sha="abc",
    )


def test_from_agent_run_is_two_levels_deep():
    trace = from_agent_run(run_with_two_steps(), trace_id="t")
    measured = shape(trace)
    assert measured.connected
    assert measured.depth == 3  # run -> step -> model/tool


def test_from_agent_run_keeps_the_tool_result_on_the_span():
    trace = from_agent_run(run_with_two_steps(), trace_id="t")
    tool = trace.of_category("tool")[0]
    assert tool.get(GEN_AI["tool_result"]) == "hits"
    assert tool.get(GEN_AI["tool_name"]) == "search"


def test_from_agent_run_puts_the_prefix_fingerprint_on_the_root():
    trace = from_agent_run(run_with_two_steps(), trace_id="t")
    assert trace.roots[0].get(f"{AGENT}.prefix_sha") == "abc"


def test_a_failed_tool_becomes_an_error_span():
    run = AgentRun(
        answer="",
        stop="tool_errors",
        steps=(
            Step(
                index=0,
                completion=completion(),
                results=(ToolResult(name="x", ok=False, error="nope"),),
            ),
        ),
    )
    trace = from_agent_run(run, trace_id="t")
    assert [s.name for s in trace.failed] == ["agent.run", "tool.x"]


# --- cardinality --------------------------------------------------------------


def two_traces() -> list[Trace]:
    return [
        Trace(
            name,
            (
                Span(f"{name}-r", "agent.run", trace_id=name, attributes={f"{AGENT}.run_id": name}),
                Span(f"{name}-x", "tool.search", trace_id=name, parent_id=f"{name}-r"),
            ),
        )
        for name in ("t1", "t2")
    ]


def test_a_run_id_is_unbounded():
    assert f"{AGENT}.run_id" in unbounded(two_traces())


def test_a_span_name_is_not_unbounded_when_it_repeats():
    assert "<span name>" not in unbounded(two_traces())


def test_an_id_baked_into_a_name_makes_the_name_unbounded():
    traces = [
        Trace(name, (Span(f"{name}-r", f"tool.fetch.{name}", trace_id=name),))
        for name in ("t1", "t2")
    ]
    assert "<span name>" in unbounded(traces)


def test_a_single_trace_cannot_show_cardinality_growth():
    """The honest limit: one trace has nothing to keep pace with."""
    assert unbounded(two_traces()[:1]) == ()


def test_cardinality_reports_the_span_name_alongside_attributes():
    keys = {row.key for row in cardinality(two_traces())}
    assert "<span name>" in keys and f"{AGENT}.run_id" in keys


# --- redaction ----------------------------------------------------------------


def leaky() -> Trace:
    secret = f"{CANARY}abc123"
    return Trace(
        "t",
        (
            span("r", "agent.run", attributes={f"{AGENT}.question": f"use {secret}"}),
            span(
                "x",
                f"tool.fetch.{secret}",
                "r",
                attributes={GEN_AI["tool_arguments"]: json.dumps({"token": secret})},
                status="error",
                message=f"401 for {secret}",
                events=(Event("retry", 1, {"header": f"Bearer {secret}"}),),
            ),
        ),
    )


def test_one_secret_reaches_four_kinds_of_place():
    found = reach(leaky(), f"{CANARY}abc123")
    assert found.places == ("attributes", "events", "message", "name")
    assert found.spans == 2
    assert not found.clean


def test_an_attributes_only_redactor_leaves_three_of_them():
    secret = f"{CANARY}abc123"
    cleaned = redact(leaky(), places=("attributes",))
    assert {leak.place for leak in leaks(cleaned, secret)} == {"events", "message", "name"}


def test_a_full_redactor_removes_all_of_it():
    assert reach(redact(leaky()), f"{CANARY}abc123").clean


def test_dropping_a_key_removes_it_rather_than_masking_it():
    cleaned = redact(leaky(), drop=(GEN_AI["tool_arguments"],))
    assert all(GEN_AI["tool_arguments"] not in s.attributes for s in cleaned.spans)


def test_redaction_walks_into_nested_values():
    trace = Trace("t", (span("a", "tool.x", attributes={"k": {"deep": [f"{CANARY}z"]}}),))
    assert reach(redact(trace), f"{CANARY}z").clean


def test_a_clean_trace_reports_clean():
    assert reach(simple(), f"{CANARY}nothing").clean


# --- sampling -----------------------------------------------------------------


def corpus() -> list[Trace]:
    return [
        Trace(
            f"t{i}",
            (
                Span(
                    f"t{i}-r",
                    "agent.run",
                    trace_id=f"t{i}",
                    attributes={f"{AGENT}.cost_usd": 0.4 if i == 9 else 0.001},
                    status="error" if i == 0 else "unset",
                ),
            ),
        )
        for i in range(10)
    ]


def test_always_on_keeps_everything():
    assert retained(AlwaysOn(), corpus(), interesting=["t3"]).recall == 1.0


def test_never_keeps_nothing():
    assert retained(Never(), corpus()).kept == 0


def test_on_error_keeps_only_the_run_that_raised():
    assert retained(OnError(), corpus()).kept == 1


def test_on_error_keeps_none_of_the_quietly_wrong_runs():
    scored = retained(OnError(), corpus(), interesting=["t3", "t4", "t5"])
    assert scored.interesting == 3
    assert scored.interesting_kept == 0
    assert scored.recall == 0.0


def test_head_based_is_deterministic_in_the_trace_id():
    first = retained(HeadBased(0.3), corpus())
    assert first.kept == retained(HeadBased(0.3), corpus()).kept


def test_head_based_at_one_keeps_everything_and_at_zero_nothing():
    assert retained(HeadBased(1.0), corpus()).kept == 10
    assert retained(HeadBased(0.0), corpus()).kept == 0


def test_cost_tail_reads_the_custom_attribute():
    assert retained(CostTail(0.10), corpus()).kept == 1


def test_the_published_recipe_is_a_union():
    recipe = AnyOf((OnError(), CostTail(0.10), HeadBased(0.0)))
    assert retained(recipe, corpus()).kept == 2
    assert "any-of" in recipe.name


def test_what_matters_is_an_argument_not_a_property_of_the_trace():
    """A sampler that could read the label would be the answer, not a sampler."""
    assert retained(OnError(), corpus(), interesting=[]).recall == 0.0


# --- the wire -----------------------------------------------------------------


def rich() -> Trace:
    return Trace(
        "t",
        (
            span(
                "r",
                "agent.run",
                attributes={"s": "x", "i": 3, "f": 1.5, "b": True, "l": ["a", "b"]},
            ),
            span(
                "x",
                "tool.search",
                "r",
                attributes={"n": 1},
                events=(Event("e", 7, {"k": 2}),),
                status="error",
                message="boom",
            ),
        ),
    )


def test_identifiers_are_hex_not_base64():
    assert is_otlp_json(to_otlp([rich()]))


def test_a_payload_with_base64_identifiers_is_refused():
    payload = to_otlp([rich()])
    payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"] = "4PU40uu9yg=="
    assert not is_otlp_json(payload)


def test_an_empty_export_is_well_formed():
    assert is_otlp_json({"resourceSpans": []})


def test_timestamps_cross_as_strings():
    row = to_otlp([rich()])["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert isinstance(row["startTimeUnixNano"], str)


def test_a_bool_does_not_cross_as_an_int():
    row = to_otlp([rich()])["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    values = {kv["key"]: kv["value"] for kv in row["attributes"]}
    assert values["b"] == {"boolValue": True}
    assert values["i"] == {"intValue": "3"}


def test_every_attribute_type_survives_a_round_trip():
    back = round_trip(rich())
    root = next(s for s in back.spans if s.name == "agent.run")
    assert root.attributes == {"s": "x", "i": 3, "f": 1.5, "b": True, "l": ["a", "b"]}


def test_events_and_error_statuses_survive():
    back = round_trip(rich())
    tool = next(s for s in back.spans if s.name == "tool.search")
    assert tool.status == "error" and tool.message == "boom"
    assert tool.events[0].attributes == {"k": 2}


def test_the_wire_changes_nothing():
    assert wire_survives(rich())
    assert dropped_over_wire(rich()) == ()


def test_a_dropped_attribute_is_reported():
    trace = rich()
    payload = to_otlp([trace])
    payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"] = []
    back = from_otlp(payload)[0]
    assert any("dropped" in line for line in _diff(trace, back))


def _diff(a: Trace, b: Trace) -> list[str]:
    from fsllm.trace import _hex

    mine = {_hex(s.span_id, 16): s for s in a.spans}
    theirs = {s.span_id: s for s in b.spans}
    out = []
    for key, span_a in mine.items():
        span_b = theirs.get(key)
        if span_b is None:
            continue
        for attribute in span_a.attributes:
            if attribute not in span_b.attributes:
                out.append(f"attribute {attribute} dropped")
    return out


def test_an_opaque_identifier_is_hashed_rather_than_refused():
    back = round_trip(rich())
    assert len(back.trace_id) == 32
    assert back.trace_id != "t"


def test_from_otlp_groups_by_trace():
    payload = to_otlp([rich(), Trace("u", (Span("u-r", "agent.run", trace_id="u"),))])
    assert len(from_otlp(payload)) == 2


# --- the recordings and the reference SDK -------------------------------------


def test_the_recorded_bundle_corpus_loads():
    traces = load_traces(DATA / "traces.json")
    assert len(traces) == 6
    assert {t.trace_id for t in traces} >= {"t01-clean", "t06-leak"}


def test_load_traces_refuses_a_file_with_no_source(tmp_path: Path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"traces": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_traces(path)


def test_load_traces_refuses_a_duplicate_id(tmp_path: Path):
    path = tmp_path / "t.json"
    path.write_text(
        json.dumps({"source": "x", "traces": [{"trace_id": "a"}, {"trace_id": "a"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="repeats"):
        load_traces(path)


def test_load_traces_refuses_a_span_that_ends_before_it_starts(tmp_path: Path):
    path = tmp_path / "t.json"
    path.write_text(
        json.dumps(
            {
                "source": "x",
                "traces": [
                    {
                        "trace_id": "a",
                        "spans": [{"span_id": "s", "name": "n", "start_ns": 9, "end_ns": 1}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="ends before"):
        load_traces(path)


def test_the_recorded_observations_load_and_carry_three_encoders():
    rows = load_observations(DATA / "otlp.json")
    assert {o.implementation for o in rows} == {"fsllm", "otel", "otel-messagetodict"}


def test_our_encoder_agrees_with_the_recorded_reference_one():
    rows = load_observations(DATA / "otlp.json")
    ours = [o for o in rows if o.implementation == "fsllm"]
    theirs = [o for o in rows if o.implementation == "otel"]
    report = conformance(ours, theirs)
    assert report.spans == 4
    assert report.rate == 1.0


def test_the_messagetodict_path_disagrees_on_every_span():
    """The check earns its place: the obvious way to make JSON from the SDK is wrong."""
    rows = load_observations(DATA / "otlp.json")
    ours = [o for o in rows if o.implementation == "fsllm"]
    raw = [o for o in rows if o.implementation == "otel-messagetodict"]
    assert conformance(ours, raw).rate == 0.0
    assert all(not o.hex_ids for o in raw)


def test_the_encoding_column_is_separate_from_the_disagreements():
    rows = load_observations(DATA / "otlp.json")
    report = conformance(
        [o for o in rows if o.implementation == "fsllm"],
        [o for o in rows if o.implementation == "otel"],
    )
    assert report.disagreements == ()
    assert report.encoding  # proto3 omits default fields; we write them


def test_conformance_does_not_count_a_skipped_span_as_agreement():
    a = Observation("fsllm", "x", "one")
    b = Observation("otel", "y", "two")
    assert conformance([a], [b]).spans == 0


def test_observations_round_trip_through_a_file(tmp_path: Path):
    rows = load_observations(DATA / "otlp.json")
    path = tmp_path / "o.json"
    save_observations(path, rows, source="test")
    assert load_observations(path) == rows


def test_save_then_load_refuses_a_file_with_no_source(tmp_path: Path):
    path = tmp_path / "o.json"
    path.write_text(json.dumps({"observations": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_observations(path)


def test_observe_refuses_an_unknown_implementation():
    with pytest.raises(ConfigError, match="unknown implementation"):
        observe(simple(), implementation="jaeger")


@pytest.mark.skipif(not available(), reason="the opentelemetry extra is not installed")
def test_the_live_sdk_agrees_with_our_encoder():
    """Runs in CI, which installs the extra. A release that changes this fails the build."""
    from fsllm.trace import load_observations as load

    reference = next(t for t in load_traces(DATA / "traces.json") if t.trace_id == "t01-clean")
    ours = observe(reference, implementation="fsllm")
    theirs = observe(reference, implementation="otel")
    assert conformance(ours, theirs).rate == 1.0
    assert load(DATA / "otlp.json")


@pytest.mark.skipif(not available(), reason="the opentelemetry extra is not installed")
def test_the_live_sdk_path_without_the_repair_produces_base64():
    reference = next(t for t in load_traces(DATA / "traces.json") if t.trace_id == "t01-clean")
    raw = observe(reference, implementation="otel", repair_ids=False)
    assert all(not o.hex_ids for o in raw)


@pytest.mark.skipif(not available(), reason="the opentelemetry extra is not installed")
def test_the_recorded_versions_match_the_installed_ones():
    rows = load_observations(DATA / "otlp.json")
    recorded = {o.version for o in rows if o.implementation.startswith("otel")}
    assert recorded == {sdk_version()}


def test_importing_fsllm_does_not_pull_in_opentelemetry():
    """The main line never touches the extra, whether or not it is installed."""
    import subprocess
    import sys

    code = "import fsllm, sys; print('opentelemetry' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False"


def test_semconv_version_is_readable_or_empty():
    assert isinstance(semconv_version(), str)
