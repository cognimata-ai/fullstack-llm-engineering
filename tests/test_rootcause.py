"""The root-cause ladder, the repair test, and what a dashboard sees instead."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.errors import ConfigError
from fsllm.rootcause import (
    PANELS,
    STAGES,
    AlwaysStage,
    Bundle,
    ErrorOnly,
    Need,
    Oracle,
    StageLadder,
    blame,
    blind_spot,
    confirm,
    evidence_of,
    explain,
    invented,
    load_bundles,
    queries_of,
    score_ladder,
    stage_index,
    visible,
)
from fsllm.trace import AGENT, GEN_AI, Span, Trace

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-26-observability" / "data"
MS = 1_000_000


def tool_span(
    span_id: str,
    name: str,
    *,
    arguments: str = "{}",
    result: str = "",
    ok: bool = True,
    truncated: bool = False,
) -> Span:
    return Span(
        span_id=span_id,
        name=f"tool.{name}",
        trace_id="t",
        parent_id="s",
        start_ns=10 * MS,
        end_ns=20 * MS,
        attributes={
            GEN_AI["tool_name"]: name,
            GEN_AI["tool_arguments"]: arguments,
            GEN_AI["tool_result"]: result,
            f"{AGENT}.tool.truncated": truncated,
        },
        status="unset" if ok else "error",
        message="" if ok else "upstream unavailable",
    )


def trace_with(*tools: Span, cost: float = 0.002, ms: float = 100.0) -> Trace:
    return Trace(
        "t",
        (
            Span(
                "r",
                "agent.run",
                trace_id="t",
                start_ns=0,
                end_ns=int(ms * MS),
                attributes={f"{AGENT}.run_id": "t", f"{AGENT}.cost_usd": cost},
            ),
            Span("s", "agent.step", trace_id="t", parent_id="r", start_ns=0, end_ns=int(ms * MS)),
            Span(
                "m",
                "model.call",
                trace_id="t",
                parent_id="s",
                start_ns=0,
                end_ns=5 * MS,
            ),
            *tools,
        ),
    )


NEED = Need(
    question="What does SKU-0907 cost?",
    fact="9.99",
    claim="9.99",
    tool="lookup",
    terms=("sku-0907",),
)


def bundle(trace: Trace, answer: str, **kwargs: object) -> Bundle:
    return Bundle(id="t", trace=trace, need=NEED, answer=answer, **kwargs)  # type: ignore[arg-type]


# --- the ladder ---------------------------------------------------------------


def test_the_stages_are_ordered_earliest_first():
    assert stage_index("routing") == 0
    assert stage_index("truncation") < stage_index("evidence")
    assert stage_index("fabrication") == len(STAGES) - 1


def test_an_unknown_stage_raises_rather_than_sorting_first():
    with pytest.raises(ConfigError, match="unknown stage"):
        stage_index("retreival")


def test_a_need_defaults_its_claim_to_its_fact():
    assert Need(question="q", fact="54.5").claim == "54.5"


def test_routing_fires_when_the_tool_was_never_called():
    trace = trace_with(tool_span("x", "search", result="[]"))
    cause = blame(trace, NEED, "I don't know.")
    assert cause is not None and cause.stage == "routing"
    assert "search" in cause.why


def test_routing_abstains_when_the_need_names_no_tool():
    need = Need(question="q", fact="9.99", tool="")
    findings = {f.stage: f for f in explain(trace_with(), need, "")}
    assert not findings["routing"].fired
    assert not findings["routing"].applicable


def test_arguments_fires_when_no_call_carried_a_required_term():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-1140"}', result='{"price_gbp": 54.5}')
    )
    cause = blame(trace, NEED, "I don't know.")
    assert cause is not None and cause.stage == "arguments"
    assert cause.span_id == "x"


def test_arguments_passes_when_one_call_of_several_carried_them():
    trace = trace_with(
        tool_span("a", "lookup", arguments='{"sku": "SKU-1140"}'),
        tool_span("b", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 9.99}'),
    )
    fired = {f.stage for f in explain(trace, NEED, "9.99") if f.fired}
    assert "arguments" not in fired


def test_tool_error_fires_on_a_failing_span_and_names_it():
    trace = trace_with(tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', ok=False))
    cause = blame(trace, NEED, "I don't know.")
    assert cause is not None and cause.stage == "tool_error"
    assert cause.span_name == "tool.lookup"


def test_empty_fires_on_a_successful_call_that_returned_nothing():
    trace = trace_with(tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result="[]"))
    cause = blame(trace, NEED, "I don't know.")
    assert cause is not None and cause.stage == "empty"


def test_truncation_is_checked_before_evidence():
    """A result cut at a limit is a result that lacks the fact; blaming the retriever sends
    an engineer to a component that is working."""
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result="{", truncated=True)
    )
    cause = blame(trace, NEED, "I don't know.")
    assert cause is not None and cause.stage == "truncation"


def test_truncation_does_not_fire_when_the_fact_survived_the_cut():
    trace = trace_with(
        tool_span(
            "x",
            "lookup",
            arguments='{"sku": "SKU-0907"}',
            result='{"price_gbp": 9.99',
            truncated=True,
        )
    )
    fired = {f.stage for f in explain(trace, NEED, "9.99") if f.fired}
    assert "truncation" not in fired


def test_evidence_fires_when_the_fact_is_in_no_result():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 12.99}')
    )
    cause = blame(trace, NEED, "I don't know.")
    assert cause is not None and cause.stage == "evidence"


def test_synthesis_fires_when_the_fact_arrived_and_the_answer_lacks_it():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 9.99}')
    )
    cause = blame(trace, NEED, "The warranty is two years.")
    assert cause is not None and cause.stage == "synthesis"
    assert cause.span_name == "model.call"


def test_synthesis_abstains_when_the_fact_never_arrived():
    trace = trace_with(tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result="{}"))
    findings = {f.stage: f for f in explain(trace, NEED, "I don't know.")}
    assert not findings["synthesis"].applicable


def test_fabrication_fires_on_a_right_answer_with_an_invented_detail():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 9.99}')
    )
    cause = blame(trace, NEED, "It costs 9.99 pounds and there are 40 in Leeds.")
    assert cause is not None and cause.stage == "fabrication"
    assert "40" in cause.why and "Leeds" in cause.why


def test_a_correct_grounded_run_has_no_cause():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 9.99}')
    )
    assert blame(trace, NEED, "9.99") is None


def test_a_need_with_no_gold_fact_abstains_rather_than_blaming_the_retriever():
    """Part 09's rule: behaving correctly is not a failure with a different name."""
    need = Need(question="What is the capital of Peru?", fact="", tool="")
    findings = {f.stage: f for f in explain(trace_with(), need, "I don't know.")}
    for stage in ("truncation", "evidence", "synthesis"):
        assert not findings[stage].applicable
    assert blame(trace_with(), need, "I don't know.") is None


def test_explain_reports_every_stage_whether_it_fired_or_not():
    findings = explain(trace_with(), NEED, "")
    assert tuple(f.stage for f in findings) == STAGES
    assert all(f.why for f in findings)


def test_explain_does_not_short_circuit():
    trace = trace_with(tool_span("x", "search", result="[]"))
    fired = [f.stage for f in explain(trace, NEED, "I don't know.") if f.fired]
    assert fired == ["routing", "evidence"]
    assert blame(trace, NEED, "I don't know.").stage == "routing"  # type: ignore[union-attr]


# --- reading a trace ----------------------------------------------------------


def test_evidence_is_every_tool_result_in_call_order():
    trace = trace_with(
        tool_span("a", "lookup", result="first"),
        tool_span("b", "search", result="second"),
    )
    assert evidence_of(trace).splitlines() == ["first", "second"]


def test_queries_can_be_filtered_to_one_tool():
    trace = trace_with(
        tool_span("a", "lookup", arguments='{"sku": "X"}'),
        tool_span("b", "search", arguments='{"query": "y"}'),
    )
    assert queries_of(trace, "search") == ('{"query": "y"}',)
    assert len(queries_of(trace)) == 2


def test_invented_is_empty_when_every_item_has_a_span():
    trace = trace_with(tool_span("x", "lookup", result='{"price_gbp": 9.99, "name": "Northgate"}'))
    assert invented("Northgate costs 9.99.", trace) == ()


def test_invented_matches_on_token_boundaries():
    """A plain substring finds a fabricated 2 inside 9.99 and inside SKU-0902."""
    trace = trace_with(tool_span("x", "lookup", result='{"price_gbp": 9.99}'))
    assert "2" in invented("It costs 2 pounds.", trace)


# --- ladders ------------------------------------------------------------------


def test_a_constant_ladder_says_the_same_thing_every_time():
    ladder = AlwaysStage("evidence")
    assert ladder.blame(trace_with(), NEED, "").stage == "evidence"  # type: ignore[union-attr]
    assert ladder.name == "always-evidence"


def test_the_error_only_ladder_is_silent_without_a_failing_span():
    trace = trace_with(tool_span("x", "search", result="[]"))
    assert ErrorOnly().blame(trace, NEED, "I don't know.") is None


def test_the_error_only_ladder_speaks_when_something_raised():
    trace = trace_with(tool_span("x", "lookup", ok=False))
    cause = ErrorOnly().blame(trace, NEED, "")
    assert cause is not None and cause.stage == "tool_error"


def test_the_oracle_reads_the_label():
    oracle = Oracle(labels={"t": "synthesis"})
    assert oracle.blame(trace_with(), NEED, "").stage == "synthesis"  # type: ignore[union-attr]


def test_the_oracle_is_silent_on_an_unlabelled_run():
    assert Oracle(labels={}).blame(trace_with(), NEED, "") is None


# --- bundles ------------------------------------------------------------------


def test_the_shipped_bundles_load():
    bundles = load_bundles(DATA / "bundles.json")
    assert len(bundles) == 16
    assert {b.layer for b in bundles} == {"derived", "authored"}


def test_every_shipped_label_is_a_stage_or_none():
    for row in load_bundles(DATA / "bundles.json"):
        assert row.label == "none" or row.label in STAGES


def test_load_bundles_refuses_a_file_with_no_source(tmp_path: Path):
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"bundles": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_bundles(path)


def test_load_bundles_refuses_a_duplicate_id(tmp_path: Path):
    row = {
        "id": "a",
        "trace": {"spans": []},
        "need": {"question": "q", "fact": "f"},
        "answer": "",
        "label": "none",
    }
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"source": "x", "bundles": [row, row]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="repeats"):
        load_bundles(path)


def test_load_bundles_refuses_a_label_with_no_repair(tmp_path: Path):
    """A root cause nobody can undo is an opinion."""
    row = {
        "id": "a",
        "trace": {"spans": []},
        "need": {"question": "q", "fact": "f"},
        "answer": "",
        "label": "evidence",
        "repairs": {},
    }
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"source": "x", "bundles": [row]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="records no repair"):
        load_bundles(path)


def test_load_bundles_refuses_an_unknown_stage(tmp_path: Path):
    row = {
        "id": "a",
        "trace": {"spans": []},
        "need": {"question": "q", "fact": "f"},
        "answer": "",
        "label": "retreival",
        "repairs": {"retreival": "x"},
    }
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"source": "x", "bundles": [row]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown stage"):
        load_bundles(path)


def test_a_bundle_with_no_claim_is_not_counted_as_wrong():
    row = Bundle(
        id="t", trace=trace_with(), need=Need(question="q", fact=""), answer="I don't know."
    )
    assert row.correct


# --- the repair test ----------------------------------------------------------


def test_a_repair_that_fixes_the_answer_confirms_the_blame():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 12.99}')
    )
    row = bundle(trace, "12.99", label="evidence", repairs={"evidence": "It costs 9.99 pounds."})
    result = confirm(row)
    assert result.blamed == "evidence"
    assert result.confirmed and result.sole
    assert result.alternatives == ()


def test_a_repair_that_does_not_fix_the_answer_does_not_confirm_it():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 12.99}')
    )
    row = bundle(trace, "12.99", label="evidence", repairs={"evidence": "still wrong"})
    result = confirm(row)
    assert result.blamed == "evidence"
    assert not result.confirmed
    assert result.fixes == ()


def test_two_repairs_that_both_work_report_an_alternative():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 12.99}')
    )
    row = bundle(
        trace,
        "12.99",
        label="evidence",
        repairs={"evidence": "9.99 pounds", "arguments": "9.99 pounds"},
    )
    result = confirm(row)
    assert result.confirmed
    assert not result.sole
    assert result.alternatives == ("arguments",)


def test_fixes_come_back_in_ladder_order():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 12.99}')
    )
    row = bundle(
        trace,
        "12.99",
        label="evidence",
        repairs={"evidence": "9.99", "arguments": "9.99", "routing": "9.99"},
    )
    assert confirm(row).fixes == ("routing", "arguments", "evidence")


def test_confirm_accepts_a_different_ladder():
    trace = trace_with(tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', ok=False))
    row = bundle(trace, "", label="tool_error", repairs={"tool_error": "9.99"})
    assert confirm(row, ErrorOnly()).confirmed


def test_ten_of_the_eleven_shipped_injuries_are_confirmed_by_their_own_repair():
    bundles = [b for b in load_bundles(DATA / "bundles.json") if b.label != "none"]
    results = [confirm(b) for b in bundles]
    assert len(results) == 11
    assert sum(1 for r in results if r.confirmed) == 10


def test_the_over_determined_bundle_is_fixed_by_neither_single_repair():
    bundles = {b.id: b for b in load_bundles(DATA / "bundles.json")}
    result = confirm(bundles["b12-both"])
    assert result.blamed == "truncation"
    assert result.fixes == ()
    assert not result.confirmed


def test_one_shipped_bundle_is_fixed_by_either_of_two_repairs():
    bundles = {b.id: b for b in load_bundles(DATA / "bundles.json")}
    result = confirm(bundles["b09-evidence"])
    assert result.confirmed
    assert result.alternatives == ("arguments",)


# --- scoring ------------------------------------------------------------------


def test_the_ladder_recovers_every_shipped_injury():
    bundles = load_bundles(DATA / "bundles.json")
    score = score_ladder(StageLadder(), bundles)
    assert score.wrong == 0 and score.silent == 0 and score.spurious == 0
    assert score.accuracy == 1.0
    assert score.kappa == pytest.approx(1.0)


def test_the_error_only_baseline_is_silent_on_ten_of_eleven():
    bundles = load_bundles(DATA / "bundles.json")
    score = score_ladder(ErrorOnly(), bundles)
    assert score.silent == 10
    assert score.right == 1
    assert score.coverage == pytest.approx(1 / 11)


def test_a_constant_scores_at_chance():
    bundles = load_bundles(DATA / "bundles.json")
    assert score_ladder(AlwaysStage("evidence"), bundles).kappa == pytest.approx(0.0, abs=1e-9)


def test_silent_is_counted_separately_from_wrong():
    """Declining to diagnose is not the same as diagnosing badly."""
    bundles = load_bundles(DATA / "bundles.json")
    score = score_ladder(ErrorOnly(), bundles)
    assert score.wrong == 0
    assert score.silent > 0


def test_a_spurious_diagnosis_on_a_healthy_run_is_its_own_column():
    bundles = load_bundles(DATA / "bundles.json")
    score = score_ladder(AlwaysStage("evidence"), bundles)
    assert score.spurious == 5
    assert score.clean == 0


def test_layers_are_scored_separately():
    bundles = load_bundles(DATA / "bundles.json")
    assert score_ladder(StageLadder(), bundles, layer="derived").bundles == 12
    assert score_ladder(StageLadder(), bundles, layer="authored").bundles == 4


def test_the_confusion_table_is_published_rather_than_summarised():
    bundles = load_bundles(DATA / "bundles.json")
    score = score_ladder(AlwaysStage("routing"), bundles)
    assert ("none", "routing", 5) in score.confusions


def test_scoring_an_empty_set_does_not_divide_by_zero():
    score = score_ladder(StageLadder(), [])
    assert score.accuracy == 0.0 and score.coverage == 0.0 and score.kappa == 0.0


# --- the dashboard ------------------------------------------------------------


def test_a_wrong_answer_moves_no_panel_on_its_own():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 12.99}')
    )
    seen = visible(bundle(trace, "12.99"), slow_ms=1000.0, expensive_usd=0.10)
    assert seen.moved == ()
    assert seen.invisible


def test_a_judge_makes_it_visible_and_the_judge_is_a_person():
    trace = trace_with(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 12.99}')
    )
    seen = visible(bundle(trace, "12.99"), judged=True)
    assert seen.moved == ("accuracy",)
    assert seen.needs_human == ("accuracy",)
    assert seen.automatic == ()
    assert seen.invisible


def test_an_error_span_is_the_one_thing_a_dashboard_sees_by_itself():
    trace = trace_with(tool_span("x", "lookup", ok=False))
    seen = visible(bundle(trace, ""))
    assert seen.moved == ("request_errors",)
    assert not seen.invisible


def test_a_threshold_with_no_value_configured_never_fires():
    """Slow and expensive are decisions about a workload, not properties of a run."""
    trace = trace_with(tool_span("x", "lookup", result="{}"), ms=90_000.0, cost=9.0)
    assert visible(bundle(trace, "")).moved == ()
    assert "latency" in visible(bundle(trace, ""), slow_ms=1000.0).moved
    assert "cost" in visible(bundle(trace, ""), expensive_usd=0.10).moved


def test_the_panels_table_is_the_published_one():
    assert set(PANELS) == {
        "latency",
        "cost",
        "request_errors",
        "user_feedback",
        "implicit_feedback",
        "accuracy",
    }


def test_a_dashboard_sees_one_of_the_nine_wrong_shipped_runs():
    bundles = load_bundles(DATA / "bundles.json")
    wrong, seen = blind_spot(bundles, slow_ms=2000.0, expensive_usd=0.10)
    assert (wrong, seen) == (9, 1)
