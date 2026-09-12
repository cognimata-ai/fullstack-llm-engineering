"""The grader for Exercise 26. Red against starter.py, green against solution.py.

No network, no model, no environment: every check takes the facts it needs as
arguments, and the span sets are in ``fixtures.py``.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    COST,
    GOOD_RESULT,
    MS,
    PRICE_NEED,
    SAMPLES,
    STAGES,
    WRONG_RESULT,
    Event,
    Need,
    SpanRow,
    run_spans,
    tool_span,
)


def s(
    span_id: str,
    name: str,
    parent: str = "",
    start: float = 0.0,
    end: float = 1.0,
    **kwargs: object,
) -> SpanRow:
    return SpanRow(
        span_id=span_id,
        name=name,
        parent_id=parent,
        start_ns=int(start * MS),
        end_ns=int(end * MS),
        **kwargs,  # type: ignore[arg-type]
    )


CLEAN = (
    s("r", "agent.run", "", 0, 400),
    s("m", "model.call", "r", 0, 120),
    s("x", "tool.search", "r", 120, 400),
)


# --- group one: tree_shape ----------------------------------------------------


def test_a_clean_tree_has_one_root_and_no_orphans(ex: ModuleType):
    shape = ex.tree_shape(CLEAN)
    assert (shape.spans, shape.roots, shape.orphans) == (3, 1, 0)


def test_depth_counts_a_root_as_one(ex: ModuleType):
    assert ex.tree_shape((s("r", "agent.run"),)).depth == 1


def test_depth_counts_a_two_level_tree_as_two(ex: ModuleType):
    assert ex.tree_shape(CLEAN).depth == 2


def test_depth_counts_a_three_level_tree_as_three(ex: ModuleType):
    spans = (
        s("r", "agent.run"),
        s("p", "agent.step", "r"),
        s("m", "model.call", "p"),
    )
    assert ex.tree_shape(spans).depth == 3


def test_an_orphan_is_counted_as_an_orphan(ex: ModuleType):
    spans = (s("r", "agent.run"), s("x", "tool.a", "gone"))
    assert ex.tree_shape(spans).orphans == 1


def test_an_orphan_is_not_counted_as_a_root(ex: ModuleType):
    spans = (s("r", "agent.run"), s("x", "tool.a", "gone"))
    assert ex.tree_shape(spans).roots == 1


def test_two_roots_are_two_roots_and_no_orphans(ex: ModuleType):
    spans = (s("a", "agent.run"), s("b", "agent.run"))
    shape = ex.tree_shape(spans)
    assert (shape.roots, shape.orphans) == (2, 0)


def test_an_orphan_is_walked_rather_than_dropped(ex: ModuleType):
    """A renderer that omits what it cannot place makes a broken trace look clean."""
    spans = (s("r", "agent.run"), s("x", "tool.a", "gone"), s("y", "model.call", "x"))
    assert ex.tree_shape(spans).depth == 2


def test_export_order_does_not_change_the_shape(ex: ModuleType):
    """The reference SDK exports children before parents, because a child ends first."""
    assert ex.tree_shape(CLEAN) == ex.tree_shape(tuple(reversed(CLEAN)))


def test_an_empty_trace_has_no_depth(ex: ModuleType):
    shape = ex.tree_shape(())
    assert (shape.spans, shape.roots, shape.orphans, shape.depth) == (0, 0, 0, 0)


# --- group one: attribute_time ------------------------------------------------


def test_a_fully_covered_parent_leaves_nothing_unattributed(ex: ModuleType):
    spans = (s("r", "agent.run", "", 0, 100), s("a", "tool.a", "r", 0, 100))
    assert ex.attribute_time(spans, "r").unattributed_ms == 0.0


def test_a_gap_is_time_no_child_covers(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 400),
        s("a", "model.call", "r", 0, 100),
        s("b", "tool.a", "r", 300, 400),
    )
    assert ex.attribute_time(spans, "r").unattributed_ms == 200.0


def test_a_gap_has_no_overlap(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 400),
        s("a", "model.call", "r", 0, 100),
        s("b", "tool.a", "r", 300, 400),
    )
    assert ex.attribute_time(spans, "r").overlap_ms == 0.0


def test_two_children_at_once_report_an_overlap(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 300),
        s("a", "tool.a", "r", 0, 280),
        s("b", "tool.b", "r", 20, 300),
    )
    assert ex.attribute_time(spans, "r").overlap_ms == 260.0


def test_concurrency_covers_the_union_not_the_sum(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 300),
        s("a", "tool.a", "r", 0, 280),
        s("b", "tool.b", "r", 20, 300),
    )
    timing = ex.attribute_time(spans, "r")
    assert (timing.children_ms, timing.covered_ms) == (560.0, 300.0)


def test_concurrency_leaves_nothing_unattributed(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 300),
        s("a", "tool.a", "r", 0, 280),
        s("b", "tool.b", "r", 20, 300),
    )
    assert ex.attribute_time(spans, "r").unattributed_ms == 0.0


def test_three_overlapping_children_merge_into_one_interval(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 100),
        s("a", "tool.a", "r", 0, 60),
        s("b", "tool.b", "r", 40, 80),
        s("c", "tool.c", "r", 70, 100),
    )
    assert ex.attribute_time(spans, "r").covered_ms == 100.0


def test_a_grandchild_is_not_double_counted(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 100),
        s("p", "agent.step", "r", 0, 100),
        s("m", "model.call", "p", 0, 100),
    )
    assert ex.attribute_time(spans, "r").children_ms == 100.0


def test_attribution_can_be_pointed_at_any_span(ex: ModuleType):
    spans = (
        s("r", "agent.run", "", 0, 100),
        s("p", "agent.step", "r", 0, 100),
        s("m", "model.call", "p", 40, 100),
    )
    assert ex.attribute_time(spans, "p").unattributed_ms == 40.0


def test_a_childless_span_is_entirely_unattributed(ex: ModuleType):
    assert ex.attribute_time((s("r", "agent.run", "", 0, 50),), "r").unattributed_ms == 50.0


def test_attribution_refuses_a_span_that_is_not_there(ex: ModuleType):
    with pytest.raises(ValueError):
        ex.attribute_time(CLEAN, "nope")


def test_the_parent_duration_is_reported_too(ex: ModuleType):
    assert ex.attribute_time(CLEAN, "r").parent_ms == 400.0


# --- group one: unbounded_keys ------------------------------------------------


def trace(name: str, **attributes: object) -> tuple[SpanRow, ...]:
    return (
        s(f"{name}-r", "agent.run", "", 0, 10, attributes=dict(attributes)),
        s(f"{name}-x", "tool.search", f"{name}-r", 0, 5, attributes={"tool": "search"}),
    )


def test_a_new_value_every_trace_is_unbounded(ex: ModuleType):
    traces = [trace("t1", run_id="t1"), trace("t2", run_id="t2")]
    assert "run_id" in ex.unbounded_keys(traces)


def test_a_value_shared_by_two_traces_is_not_unbounded(ex: ModuleType):
    traces = [trace("t1", run_id="t1"), trace("t2", run_id="t2")]
    assert "tool" not in ex.unbounded_keys(traces)


def test_the_ratio_test_is_not_the_test(ex: ModuleType):
    """Two distinct values over two traces is a ratio of one and is not unbounded."""
    traces = [trace("t1", env="prod"), trace("t2", env="staging")]
    assert "env" in ex.unbounded_keys(traces)
    traces = [trace("t1", env="prod"), trace("t2", env="prod"), trace("t3", env="staging")]
    assert "env" not in ex.unbounded_keys(traces)


def test_a_key_in_one_trace_only_is_not_reported(ex: ModuleType):
    traces = [trace("t1", run_id="t1")]
    assert ex.unbounded_keys(traces) == ()


def test_the_result_is_sorted(ex: ModuleType):
    traces = [trace("t1", zed="1", alpha="1"), trace("t2", zed="2", alpha="2")]
    assert ex.unbounded_keys(traces) == ("alpha", "zed")


def test_a_non_string_value_does_not_crash_the_comparison(ex: ModuleType):
    traces = [trace("t1", n=1, ok=True), trace("t2", n=2, ok=True)]
    found = ex.unbounded_keys(traces)
    assert "n" in found and "ok" not in found


# --- group one: leak_places ---------------------------------------------------

SECRET = "sk-canary-9f2b7c"


def test_a_secret_in_an_attribute_is_found(ex: ModuleType):
    span = s("x", "tool.fetch", attributes={"token": SECRET})
    assert ex.leak_places(span, SECRET) == ("attributes",)


def test_a_secret_in_a_nested_attribute_is_found(ex: ModuleType):
    span = s("x", "tool.fetch", attributes={"args": {"headers": [SECRET]}})
    assert ex.leak_places(span, SECRET) == ("attributes",)


def test_a_secret_in_a_status_message_is_found(ex: ModuleType):
    span = s("x", "tool.fetch", status="error", message=f"401 for {SECRET}")
    assert ex.leak_places(span, SECRET) == ("message",)


def test_a_secret_in_an_event_attribute_is_found(ex: ModuleType):
    span = s("x", "tool.fetch", events=(Event("retry", 1, {"header": SECRET}),))
    assert ex.leak_places(span, SECRET) == ("events",)


def test_a_secret_in_a_span_name_is_found(ex: ModuleType):
    span = s("x", f"tool.fetch.{SECRET}")
    assert ex.leak_places(span, SECRET) == ("name",)


def test_one_secret_can_reach_all_four_places(ex: ModuleType):
    span = s(
        "x",
        f"tool.fetch.{SECRET}",
        attributes={"token": SECRET},
        events=(Event("retry", 1, {"header": SECRET}),),
        status="error",
        message=f"401 for {SECRET}",
    )
    assert ex.leak_places(span, SECRET) == ("attributes", "events", "message", "name")


def test_a_clean_span_reports_nothing(ex: ModuleType):
    assert ex.leak_places(s("x", "tool.fetch", attributes={"q": "hello"}), SECRET) == ()


# --- group two: evidence_of ---------------------------------------------------


def test_evidence_is_the_tool_results(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=GOOD_RESULT))
    assert ex.evidence_of(spans) == GOOD_RESULT


def test_evidence_skips_model_and_step_spans(ex: ModuleType):
    spans = run_spans()
    assert ex.evidence_of(spans) == ""


def test_evidence_is_in_call_order(ex: ModuleType):
    spans = run_spans(
        tool_span("b", "search", start=30, end=40, result="second"),
        tool_span("a", "lookup", start=10, end=20, result="first"),
    )
    assert ex.evidence_of(spans).splitlines() == ["first", "second"]


def test_evidence_joins_with_newlines(ex: ModuleType):
    spans = run_spans(
        tool_span("a", "lookup", start=10, end=20, result="one"),
        tool_span("b", "search", start=30, end=40, result="two"),
    )
    assert ex.evidence_of(spans) == "one\ntwo"


# --- group two: fired_stages --------------------------------------------------


def fired(ex: ModuleType, key: str, answer: str, need: Need = PRICE_NEED) -> tuple[str, ...]:
    return ex.fired_stages(SAMPLES[key], need, answer)


def test_a_healthy_run_fires_nothing(ex: ModuleType):
    assert fired(ex, "healthy", "It costs 9.99 pounds.") == ()


def test_routing_fires_when_the_tool_was_never_called(ex: ModuleType):
    assert "routing" in fired(ex, "routing", "I don't know.")


def test_routing_abstains_with_no_tool_named(ex: ModuleType):
    need = Need(question="q", fact="9.99", claim="9.99")
    assert "routing" not in ex.fired_stages(SAMPLES["routing"], need, "I don't know.")


def test_arguments_fires_when_no_call_carried_a_term(ex: ModuleType):
    assert "arguments" in fired(ex, "arguments", "I don't know.")


def test_arguments_abstains_with_no_terms(ex: ModuleType):
    need = Need(question="q", fact="9.99", claim="9.99", tool="lookup")
    assert "arguments" not in ex.fired_stages(SAMPLES["arguments"], need, "I don't know.")


def test_arguments_passes_when_one_call_of_several_carried_them(ex: ModuleType):
    spans = run_spans(
        tool_span("a", "lookup", start=10, end=20, arguments='{"sku": "SKU-1140"}'),
        tool_span(
            "b", "lookup", start=30, end=40, arguments='{"sku": "SKU-0907"}', result=GOOD_RESULT
        ),
    )
    assert "arguments" not in ex.fired_stages(spans, PRICE_NEED, "9.99")


def test_tool_error_fires_on_a_failing_span(ex: ModuleType):
    assert "tool_error" in fired(ex, "tool_error", "I don't know.")


def test_empty_fires_on_a_successful_call_that_returned_nothing(ex: ModuleType):
    assert "empty" in fired(ex, "empty", "I don't know.")


def test_empty_does_not_fire_on_a_failed_call(ex: ModuleType):
    assert "empty" not in fired(ex, "tool_error", "I don't know.")


def test_truncation_fires_when_the_cut_lost_the_fact(ex: ModuleType):
    assert "truncation" in fired(ex, "truncation", "I don't know.")


def test_truncation_does_not_fire_when_the_fact_survived(ex: ModuleType):
    spans = run_spans(
        tool_span(
            "x",
            "lookup",
            arguments='{"sku": "SKU-0907"}',
            result='{"price_gbp": 9.99',
            truncated=True,
        )
    )
    assert "truncation" not in ex.fired_stages(spans, PRICE_NEED, "9.99")


def test_evidence_fires_when_the_fact_is_in_no_result(ex: ModuleType):
    assert "evidence" in fired(ex, "evidence", "I don't know.")


def test_synthesis_fires_when_the_fact_arrived_and_the_answer_lacks_it(ex: ModuleType):
    assert "synthesis" in fired(ex, "synthesis", "The warranty is two years.")


def test_synthesis_does_not_fire_when_the_fact_never_arrived(ex: ModuleType):
    assert "synthesis" not in fired(ex, "evidence", "I don't know.")


def test_fabrication_fires_on_a_right_answer_with_an_invented_detail(ex: ModuleType):
    assert "fabrication" in fired(ex, "healthy", "It costs 9.99 pounds, 40 left in Leeds.")


def test_a_run_can_break_several_stages_at_once(ex: ModuleType):
    assert fired(ex, "routing", "I don't know.") == ("routing", "evidence")


def test_the_result_is_in_ladder_order(ex: ModuleType):
    found = fired(ex, "truncation", "I don't know.")
    assert list(found) == [stage for stage in STAGES if stage in found]


def test_every_fired_stage_is_a_known_stage(ex: ModuleType):
    for key in SAMPLES:
        assert set(fired(ex, key, "I don't know.")) <= set(STAGES)


def test_no_gold_fact_means_the_evidence_stages_abstain(ex: ModuleType):
    """Behaving correctly is not a failure with a different name."""
    need = Need(question="What is the capital of Peru?")
    found = ex.fired_stages(run_spans(), need, "I don't know.")
    assert found == ()


def test_the_fact_is_matched_on_token_boundaries(ex: ModuleType):
    """A plain substring finds 9.9 inside 19.99 and reports a missing fact as present."""
    spans = run_spans(
        tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result='{"price_gbp": 19.99}')
    )
    assert "evidence" in ex.fired_stages(spans, PRICE_NEED, "I don't know.")


def test_the_claim_is_matched_on_token_boundaries(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result=GOOD_RESULT))
    assert "synthesis" in ex.fired_stages(spans, PRICE_NEED, "It costs 19.99 pounds.")


# --- group two: earliest ------------------------------------------------------


def test_the_earliest_of_two_stages_wins(ex: ModuleType):
    assert ex.earliest(("evidence", "routing")) == "routing"


def test_truncation_beats_evidence(ex: ModuleType):
    assert ex.earliest(("evidence", "truncation")) == "truncation"


def test_nothing_fired_means_no_cause(ex: ModuleType):
    assert ex.earliest(()) == ""


def test_a_single_stage_is_its_own_earliest(ex: ModuleType):
    assert ex.earliest(("synthesis",)) == "synthesis"


def test_input_order_does_not_matter(ex: ModuleType):
    assert ex.earliest(("fabrication", "empty", "routing")) == "routing"


def test_an_unknown_stage_raises_rather_than_sorting_first(ex: ModuleType):
    with pytest.raises(ValueError):
        ex.earliest(("retreival",))


def test_an_unknown_stage_raises_even_beside_a_known_one(ex: ModuleType):
    with pytest.raises(ValueError):
        ex.earliest(("evidence", "retreival"))


# --- group two: invented_items ------------------------------------------------


def test_nothing_is_invented_when_every_item_has_a_source(ex: ModuleType):
    assert ex.invented_items("Northgate costs 9.99.", GOOD_RESULT) == ()


def test_an_invented_figure_is_reported(ex: ModuleType):
    assert "18.40" in ex.invented_items("It costs 18.40 pounds.", GOOD_RESULT)


def test_an_invented_name_is_reported(ex: ModuleType):
    assert "Leeds" in ex.invented_items("Forty left in Leeds.", GOOD_RESULT)


def test_a_digit_buried_in_a_stock_code_is_not_support(ex: ModuleType):
    """A plain substring finds a fabricated 2 inside SKU-0902 and passes it."""
    evidence = '{"document": "product-sku-0902", "price_gbp": 54.5}'
    assert "2" in ex.invented_items("Two arrive in 2 days.", evidence)


def test_a_decimal_point_is_a_token_boundary(ex: ModuleType):
    """And the rule has a limit worth knowing: 9.99 *does* contain the token 9,
    because a full stop is not a word character. It catches a digit buried in a
    run of word characters and not one sitting in front of a decimal point --
    Part 10's rule about extracting a claim in the shape it will be looked for,
    arriving from the other side."""
    assert "9" not in ex.invented_items("It costs 9 pounds.", GOOD_RESULT)


def test_the_result_is_sorted_and_deduplicated(ex: ModuleType):
    found = ex.invented_items("Leeds, Leeds and 40 and 40.", GOOD_RESULT)
    assert found == ("40", "Leeds")


def test_an_empty_answer_invents_nothing(ex: ModuleType):
    assert ex.invented_items("", GOOD_RESULT) == ()


# --- group three: confirmed ---------------------------------------------------


def test_a_working_repair_confirms_the_blame(ex: ModuleType):
    result = ex.confirmed("evidence", {"evidence": "It costs 9.99 pounds."}, "9.99")
    assert result.confirmed and result.sole
    assert result.fixes == ("evidence",)


def test_a_repair_that_does_not_work_does_not_confirm_it(ex: ModuleType):
    result = ex.confirmed("evidence", {"evidence": "still wrong"}, "9.99")
    assert not result.confirmed
    assert result.fixes == ()


def test_two_working_repairs_are_both_reported(ex: ModuleType):
    result = ex.confirmed("evidence", {"evidence": "9.99", "arguments": "9.99"}, "9.99")
    assert result.confirmed and not result.sole
    assert result.fixes == ("arguments", "evidence")


def test_fixes_come_back_in_ladder_order(ex: ModuleType):
    repairs = {"evidence": "9.99", "routing": "9.99", "arguments": "9.99"}
    assert ex.confirmed("evidence", repairs, "9.99").fixes == ("routing", "arguments", "evidence")


def test_a_repair_for_another_stage_alone_leaves_it_unconfirmed(ex: ModuleType):
    result = ex.confirmed("truncation", {"evidence": "9.99"}, "9.99")
    assert not result.confirmed
    assert result.fixes == ("evidence",)


def test_no_blame_is_never_confirmed(ex: ModuleType):
    assert not ex.confirmed("", {"evidence": "9.99"}, "9.99").confirmed


def test_the_claim_is_matched_on_token_boundaries_in_a_repair(ex: ModuleType):
    assert not ex.confirmed("evidence", {"evidence": "It costs 19.99."}, "9.99").confirmed


def test_no_repairs_recorded_means_no_fixes(ex: ModuleType):
    result = ex.confirmed("evidence", {}, "9.99")
    assert result.fixes == () and not result.confirmed and not result.sole


# --- group three: retention ---------------------------------------------------


def corpus() -> dict[str, tuple[SpanRow, ...]]:
    return {
        "ok": run_spans(tool_span("x", "lookup", result=GOOD_RESULT)),
        "wrong": run_spans(tool_span("x", "lookup", result=WRONG_RESULT)),
        "crashed": run_spans(tool_span("x", "lookup", ok=False)),
        "pricey": run_spans(tool_span("x", "lookup", result=GOOD_RESULT), cost=0.9),
    }


def keeps_errors(spans: object) -> bool:
    return any(span.failed for span in spans)  # type: ignore[attr-defined]


def keeps_everything(spans: object) -> bool:
    return True


def test_a_policy_that_keeps_everything_keeps_everything(ex: ModuleType):
    result = ex.retention(corpus(), keeps_everything, ["wrong"])
    assert result.kept == 4 and result.rate == 1.0


def test_a_policy_that_keeps_everything_has_full_recall(ex: ModuleType):
    assert ex.retention(corpus(), keeps_everything, ["wrong", "crashed"]).recall == 1.0


def test_an_error_policy_keeps_only_what_raised(ex: ModuleType):
    assert ex.retention(corpus(), keeps_errors, []).kept == 1


def test_an_error_policy_keeps_none_of_the_quietly_wrong_runs(ex: ModuleType):
    result = ex.retention(corpus(), keeps_errors, ["wrong"])
    assert result.interesting == 1
    assert result.interesting_kept == 0
    assert result.recall == 0.0


def test_what_matters_is_an_argument(ex: ModuleType):
    """A policy that could read the label would be the answer, not a sampler."""
    assert ex.retention(corpus(), keeps_errors, []).interesting == 0


def test_an_id_that_is_not_in_the_corpus_is_not_counted(ex: ModuleType):
    assert ex.retention(corpus(), keeps_everything, ["missing"]).interesting == 0


def test_an_empty_corpus_does_not_divide_by_zero(ex: ModuleType):
    result = ex.retention({}, keeps_everything, [])
    assert result.rate == 0.0 and result.recall == 0.0


# --- group three: moved_panels ------------------------------------------------


def test_a_wrong_answer_moves_nothing_on_its_own(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=WRONG_RESULT))
    assert ex.moved_panels(spans, wrong=True, slow_ms=1000.0, expensive_usd=0.1) == ()


def test_a_failing_span_moves_the_error_panel(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", ok=False))
    assert ex.moved_panels(spans, wrong=True) == ("request_errors",)


def test_a_judge_moves_the_accuracy_panel(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=WRONG_RESULT))
    assert ex.moved_panels(spans, wrong=True, judged=True) == ("accuracy",)


def test_feedback_moves_its_own_panel(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=WRONG_RESULT))
    assert ex.moved_panels(spans, wrong=True, feedback=True) == ("user_feedback",)


def test_a_right_answer_moves_neither_of_those(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=GOOD_RESULT))
    assert ex.moved_panels(spans, wrong=False, judged=True, feedback=True) == ()


def test_a_threshold_of_zero_never_fires(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=GOOD_RESULT), ms=90_000.0, cost=9.0)
    assert ex.moved_panels(spans, wrong=False) == ()


def test_a_latency_threshold_fires_when_it_is_set(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=GOOD_RESULT), ms=5000.0)
    assert "latency" in ex.moved_panels(spans, wrong=False, slow_ms=1000.0)


def test_a_cost_threshold_reads_our_own_attribute(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", result=GOOD_RESULT), cost=0.9)
    assert "cost" in ex.moved_panels(spans, wrong=False, expensive_usd=0.1)
    assert COST in spans[0].attributes


def test_implicit_feedback_is_never_returned(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", ok=False), ms=90_000.0, cost=9.0)
    moved = ex.moved_panels(
        spans, wrong=True, slow_ms=1.0, expensive_usd=0.1, judged=True, feedback=True
    )
    assert "implicit_feedback" not in moved


def test_the_panels_come_back_sorted(ex: ModuleType):
    spans = run_spans(tool_span("x", "lookup", ok=False), ms=90_000.0, cost=9.0)
    moved = ex.moved_panels(
        spans, wrong=True, slow_ms=1.0, expensive_usd=0.1, judged=True, feedback=True
    )
    assert list(moved) == sorted(moved)
    assert len(moved) == 5


# --- group three: ladder_score ------------------------------------------------


def test_a_correct_diagnosis_is_right(ex: ModuleType):
    assert ex.ladder_score([("evidence", "evidence")]).right == 1


def test_a_different_diagnosis_is_wrong(ex: ModuleType):
    assert ex.ladder_score([("evidence", "routing")]).wrong == 1


def test_declining_on_a_broken_run_is_silent_not_wrong(ex: ModuleType):
    score = ex.ladder_score([("evidence", "")])
    assert (score.silent, score.wrong) == (1, 0)


def test_a_diagnosis_on_a_healthy_run_is_spurious(ex: ModuleType):
    assert ex.ladder_score([("", "evidence")]).spurious == 1


def test_declining_on_a_healthy_run_is_clean(ex: ModuleType):
    assert ex.ladder_score([("", "")]).clean == 1


def test_accuracy_counts_right_and_clean(ex: ModuleType):
    score = ex.ladder_score([("evidence", "evidence"), ("", ""), ("routing", "")])
    assert score.accuracy == pytest.approx(2 / 3)


def test_an_empty_set_does_not_divide_by_zero(ex: ModuleType):
    assert ex.ladder_score([]).accuracy == 0.0


def test_the_five_outcomes_add_up(ex: ModuleType):
    pairs = [
        ("evidence", "evidence"),
        ("evidence", "routing"),
        ("routing", ""),
        ("", "empty"),
        ("", ""),
    ]
    score = ex.ladder_score(pairs)
    assert score.total == 5
    assert (score.right, score.wrong, score.silent, score.spurious, score.clean) == (1, 1, 1, 1, 1)


# --- group three: otlp_span ---------------------------------------------------


def test_identifiers_are_lowercase_hex(ex: ModuleType):
    row = ex.otlp_span(s("x", "tool.a"), "t")
    assert len(row["traceId"]) == 32 and row["traceId"].islower()
    assert len(row["spanId"]) == 16
    assert all(c in "0123456789abcdef" for c in row["traceId"] + row["spanId"])


def test_a_root_has_no_parent_span_id(ex: ModuleType):
    assert "parentSpanId" not in ex.otlp_span(s("x", "agent.run"), "t")


def test_a_child_carries_a_hex_parent_span_id(ex: ModuleType):
    row = ex.otlp_span(s("x", "tool.a", "r"), "t")
    assert len(row["parentSpanId"]) == 16


def test_timestamps_are_strings(ex: ModuleType):
    row = ex.otlp_span(s("x", "tool.a", "", 0, 250), "t")
    assert isinstance(row["startTimeUnixNano"], str)
    assert row["endTimeUnixNano"] == str(250 * MS)


def test_a_string_attribute_is_tagged(ex: ModuleType):
    row = ex.otlp_span(s("x", "tool.a", attributes={"k": "v"}), "t")
    assert row["attributes"] == [{"key": "k", "value": {"stringValue": "v"}}]


def test_an_int_attribute_crosses_as_a_string(ex: ModuleType):
    row = ex.otlp_span(s("x", "tool.a", attributes={"n": 3}), "t")
    assert row["attributes"][0]["value"] == {"intValue": "3"}


def test_a_float_attribute_stays_a_number(ex: ModuleType):
    row = ex.otlp_span(s("x", "tool.a", attributes={"f": 1.5}), "t")
    assert row["attributes"][0]["value"] == {"doubleValue": 1.5}


def test_a_bool_does_not_cross_as_an_int(ex: ModuleType):
    """True is an int in Python, and a checked-in-the-wrong-order encoder sends 1."""
    row = ex.otlp_span(s("x", "tool.a", attributes={"b": True}), "t")
    assert row["attributes"][0]["value"] == {"boolValue": True}


def test_an_unset_status_is_an_empty_object(ex: ModuleType):
    assert ex.otlp_span(s("x", "tool.a"), "t")["status"] == {}


def test_an_error_status_carries_a_code_and_a_message(ex: ModuleType):
    row = ex.otlp_span(s("x", "tool.a", status="error", message="boom"), "t")
    assert row["status"] == {"code": "STATUS_CODE_ERROR", "message": "boom"}


def test_an_ok_status_carries_a_code(ex: ModuleType):
    assert ex.otlp_span(s("x", "tool.a", status="ok"), "t")["status"] == {"code": "STATUS_CODE_OK"}


def test_the_name_survives(ex: ModuleType):
    assert ex.otlp_span(s("x", "tool.search"), "t")["name"] == "tool.search"


def test_two_spans_in_one_trace_share_a_trace_id(ex: ModuleType):
    a = ex.otlp_span(s("a", "tool.a"), "t")
    b = ex.otlp_span(s("b", "tool.b"), "t")
    assert a["traceId"] == b["traceId"]
    assert a["spanId"] != b["spanId"]


def test_a_span_with_no_attributes_still_has_the_key(ex: ModuleType):
    assert ex.otlp_span(s("x", "tool.a"), "t")["attributes"] == []
