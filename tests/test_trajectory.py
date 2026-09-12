"""The assertion runner, and the two questions that look like one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from fsllm.agent import AgentRun, Limits, Step, ToolRegistry, ToolResult
from fsllm.errors import ConfigError
from fsllm.trajectory import (
    ADDED_ASSERTIONS,
    ALIASES,
    AMBIGUOUS,
    ANSWER_ASSERTIONS,
    ASSERTIONS,
    MATCHERS,
    OUTCOMES,
    PUBLISHED_ASSERTIONS,
    TRAJECTORY_ASSERTIONS,
    VERDICTS,
    AlwaysGood,
    AssertionJudge,
    Call,
    Case,
    Harness,
    RecordedJudge,
    Run,
    agreements,
    check,
    coverage,
    describe,
    headroom,
    holds,
    load_cases,
    load_runs,
    match_argument,
    normalise_key,
    reachable,
    run_suite,
    surface,
    unchecked_failures,
    vacuous,
)
from fsllm.types import Completion, Usage

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-25-agent-eval-gates" / "data"


# --- helpers -------------------------------------------------------------------


def one(**kwargs: object) -> Run:
    base: dict[str, object] = {
        "id": "r1",
        "question": "What does SKU-0907 cost?",
        "answer": "It sells for 9.99 pounds.",
        "calls": (Call("lookup", {"sku": "SKU-0907"}),),
        "steps": 2,
        "cost_usd": 0.001,
        "evidence": '{"price_gbp": 9.99}',
    }
    base.update(kwargs)
    return Run(**base)  # type: ignore[arg-type]


def case(**kwargs: object) -> Case:
    base: dict[str, object] = {
        "id": "c1",
        "suite": "tool_call",
        "run": "r1",
        "assertions": {"must_call": ["lookup"]},
    }
    base.update(kwargs)
    return Case(**base)  # type: ignore[arg-type]


BASE = Harness(tools=("calculate", "lookup", "search"), max_steps=12, budget_usd=0.05)


# --- the schema ----------------------------------------------------------------


def test_the_published_six_are_named_separately_from_the_one_we_added() -> None:
    assert len(PUBLISHED_ASSERTIONS) == 6
    assert ADDED_ASSERTIONS == ("must_succeed",)
    assert TRAJECTORY_ASSERTIONS == PUBLISHED_ASSERTIONS + ADDED_ASSERTIONS


def test_answer_assertions_are_a_different_population() -> None:
    assert not set(ANSWER_ASSERTIONS) & set(TRAJECTORY_ASSERTIONS)
    assert set(ASSERTIONS) == set(TRAJECTORY_ASSERTIONS) | set(ANSWER_ASSERTIONS)


def test_outcomes_has_three_values_and_the_third_is_not_pass() -> None:
    assert OUTCOMES == ("pass", "fail", "inapplicable")


def test_verdicts_has_three_values() -> None:
    assert VERDICTS == ("live", "vacuous", "impossible")


def test_every_alias_normalises_to_a_real_assertion() -> None:
    for alias, canonical in ALIASES.items():
        assert normalise_key(alias) == canonical
        assert canonical in ASSERTIONS


def test_forbidden_is_refused_because_it_means_two_things() -> None:
    with pytest.raises(ConfigError, match="forbidden_calls"):
        normalise_key("forbidden")
    assert "forbidden" in AMBIGUOUS


def test_an_unknown_assertion_key_raises_rather_than_being_ignored() -> None:
    with pytest.raises(ConfigError, match="not an assertion"):
        normalise_key("must_be_nice")


def test_the_alias_table_is_immutable() -> None:
    with pytest.raises(TypeError):
        ALIASES["x"] = "y"  # type: ignore[index]


# --- Call and Run --------------------------------------------------------------


def test_a_call_signature_is_stable_under_key_order() -> None:
    a = Call("t", {"a": 1, "b": 2})
    b = Call("t", {"b": 2, "a": 1})
    assert a.signature == b.signature


def test_run_names_keeps_duplicates_and_distinct_does_not() -> None:
    run = one(calls=(Call("lookup"), Call("lookup"), Call("search")))
    assert run.names == ("lookup", "lookup", "search")
    assert run.distinct == ("lookup", "search")


def test_run_duplicates_counts_repeated_signatures() -> None:
    run = one(calls=(Call("lookup", {"sku": "A"}),) * 3)
    assert run.duplicates == 2


def test_run_duplicates_ignores_a_different_argument() -> None:
    run = one(calls=(Call("lookup", {"sku": "A"}), Call("lookup", {"sku": "B"})))
    assert run.duplicates == 0


def test_first_index_returns_none_for_a_tool_never_called() -> None:
    assert one().first_index("search") is None
    assert one().first_index("lookup") == 0


def test_arguments_for_returns_every_call_in_order() -> None:
    run = one(calls=(Call("search", {"query": "a"}), Call("search", {"query": "b"})))
    assert [a["query"] for a in run.arguments_for("search")] == ["a", "b"]


def _completion() -> Completion:
    return Completion(
        text="",
        usage=Usage(),
        model="fake",
        cost_usd=0.0,
        provider="fake",
        path="fake",
        latency_s=0.0,
    )


def test_from_agent_run_reads_results_not_calls() -> None:
    completion = _completion()
    step = Step(
        index=0,
        completion=completion,
        results=(ToolResult(name="ghost", arguments={"x": 1}, content="{}", ok=False),),
    )
    agent = AgentRun(answer="a", stop="answer", question="q", steps=(step,), cost_usd=0.5)
    run = Run.from_agent_run(agent, id="x")
    assert run.names == ("ghost",)
    assert run.calls[0].ok is False
    assert run.steps == 1
    assert run.cost_usd == 0.5
    assert run.layer == "derived"


def test_from_agent_run_collects_evidence_from_the_results() -> None:
    step = Step(
        index=0,
        completion=_completion(),
        results=(ToolResult(name="t", content="nine working days"),),
    )
    run = Run.from_agent_run(AgentRun(answer="", stop="answer", steps=(step,)), id="x")
    assert holds(run, "nine working days")


def test_holds_matches_on_token_boundaries() -> None:
    run = one(evidence="stock code SKU-0902 is discontinued")
    assert not holds(run, "902")
    assert holds(run, "SKU-0902")


# --- loading -------------------------------------------------------------------


def test_load_runs_refuses_a_file_with_no_source(tmp_path: Path) -> None:
    path = tmp_path / "runs.json"
    path.write_text(json.dumps({"runs": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_runs(path)


def test_load_runs_refuses_fewer_steps_than_calls(tmp_path: Path) -> None:
    path = tmp_path / "runs.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "runs": [{"id": "a", "steps": 1, "calls": [{"name": "x"}, {"name": "y"}]}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="model steps"):
        load_runs(path)


def test_load_runs_refuses_a_duplicate_id(tmp_path: Path) -> None:
    path = tmp_path / "runs.json"
    path.write_text(
        json.dumps({"source": "authored", "runs": [{"id": "a"}, {"id": "a"}]}), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="share an id"):
        load_runs(path)


def test_load_cases_refuses_a_case_that_asserts_nothing(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({"source": "authored", "cases": [{"id": "c", "expected": {}}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="asserts nothing"):
        load_cases(path)


def test_load_cases_refuses_an_unknown_matcher(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "cases": [{"id": "c", "expected": {"must_call": ["a"]}, "matcher": "fuzzy"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="matcher"):
        load_cases(path)


def test_load_cases_normalises_an_alias(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "cases": [{"id": "c", "expected": {"forbidden_tools": ["x"], "cost_cap": 1.0}}],
            }
        ),
        encoding="utf-8",
    )
    (loaded,) = load_cases(path)
    assert set(loaded.assertions) == {"forbidden_calls", "max_cost_usd"}


def test_load_cases_refuses_the_ambiguous_key(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {"source": "authored", "cases": [{"id": "c", "expected": {"forbidden": ["x"]}}]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_cases(path)


def test_case_kinds_separate_the_two_populations() -> None:
    c = case(assertions={"must_call": ["a"], "must_include": ["b"]})
    assert c.trajectory_kinds == ("must_call",)
    assert c.answer_kinds == ("must_include",)


# --- matching ------------------------------------------------------------------


def test_matchers_are_the_four_documented() -> None:
    assert MATCHERS == ("exact", "contains", "tokens", "regex")


def test_exact_needs_the_whole_string() -> None:
    assert match_argument("a b", "a b", "exact")
    assert not match_argument("a b c", "a b", "exact")


def test_contains_is_a_substring_and_tokens_is_not() -> None:
    assert match_argument("we use pnpm here", "npm", "contains")
    assert not match_argument("we use pnpm here", "npm", "tokens")


def test_tokens_finds_a_whole_word() -> None:
    assert match_argument("we use npm here", "npm", "tokens")


def test_regex_is_applied_to_the_raw_value() -> None:
    assert match_argument("SKU-0907", r"SKU-\d{4}", "regex")


def test_a_non_string_argument_compares_by_equality() -> None:
    assert match_argument(10, 10, "contains")
    assert not match_argument(10, 1, "contains")


def test_an_empty_expectation_never_matches_under_tokens() -> None:
    assert not match_argument("anything", "", "tokens")


def test_an_unknown_matcher_raises() -> None:
    with pytest.raises(ValueError, match="unknown matcher"):
        match_argument("a", "a", "vibes")


# --- the checks ----------------------------------------------------------------


def test_must_call_passes_when_the_tool_ran() -> None:
    assert check(case(), one()).outcome == "pass"


def test_must_call_fails_when_it_did_not() -> None:
    result = check(case(assertions={"must_call": ["search"]}), one())
    assert result.outcome == "fail"
    assert result.failures[0].kind == "must_call"


def test_must_call_passes_on_a_call_that_failed() -> None:
    run = one(calls=(Call("lookup", {"sku": "A"}, ok=False),))
    assert check(case(), run).outcome == "pass"


def test_must_succeed_is_the_assertion_that_sees_it() -> None:
    run = one(calls=(Call("lookup", {"sku": "A"}, ok=False),))
    result = check(case(assertions={"must_succeed": ["lookup"]}), run)
    assert result.outcome == "fail"
    assert "still carries" in result.failures[0].why


def test_must_succeed_fails_when_the_tool_never_ran() -> None:
    result = check(case(assertions={"must_succeed": ["search"]}), one())
    assert result.outcome == "fail"


def test_forbidden_calls_fails_when_the_tool_appears() -> None:
    run = one(calls=(Call("web_search"),))
    assert check(case(assertions={"forbidden_calls": ["web_search"]}), run).outcome == "fail"


def test_forbidden_calls_passes_when_it_does_not() -> None:
    assert check(case(assertions={"forbidden_calls": ["web_search"]}), one()).outcome == "pass"


def test_order_passes_when_the_first_precedes_the_second() -> None:
    run = one(calls=(Call("lookup"), Call("calculate")))
    assert check(case(assertions={"order": [["lookup", "calculate"]]}), run).outcome == "pass"


def test_order_fails_when_it_does_not() -> None:
    run = one(calls=(Call("calculate"), Call("lookup")))
    assert check(case(assertions={"order": [["lookup", "calculate"]]}), run).outcome == "fail"


def test_order_is_inapplicable_when_only_one_of_the_pair_ran() -> None:
    result = check(case(assertions={"order": [["lookup", "calculate"]]}), one())
    assert result.outcome == "inapplicable"
    assert result.checks[0].applied is False


def test_order_is_inapplicable_when_neither_ran() -> None:
    run = one(calls=())
    assert check(case(assertions={"order": [["lookup", "calculate"]]}), run).outcome == (
        "inapplicable"
    )


def test_max_steps_reads_model_steps_not_tool_calls() -> None:
    run = one(steps=5, calls=(Call("lookup"),))
    assert check(case(assertions={"max_steps": 4}), run).outcome == "fail"
    assert check(case(assertions={"max_steps": 5}), run).outcome == "pass"


def test_max_cost_is_inclusive_at_the_cap() -> None:
    run = one(cost_usd=0.01)
    assert check(case(assertions={"max_cost_usd": 0.01}), run).outcome == "pass"
    assert check(case(assertions={"max_cost_usd": 0.009}), run).outcome == "fail"


def test_args_match_passes_when_any_call_carried_the_value() -> None:
    run = one(calls=(Call("search", {"query": "a"}), Call("search", {"query": "lead time"})))
    c = case(assertions={"args_match": {"search": {"query": "lead time"}}}, matcher="tokens")
    assert check(c, run).outcome == "pass"


def test_args_match_is_inapplicable_when_the_tool_never_ran() -> None:
    c = case(assertions={"args_match": {"search": {"query": "x"}}})
    assert check(c, one()).outcome == "inapplicable"


def test_args_match_fails_when_the_argument_is_absent() -> None:
    run = one(calls=(Call("search", {"limit": 3}),))
    c = case(assertions={"args_match": {"search": {"query": "x"}}})
    assert check(c, run).outcome == "fail"


def test_must_include_reads_the_answer() -> None:
    assert check(case(assertions={"must_include": ["9.99"]}), one()).outcome == "pass"
    assert check(case(assertions={"must_include": ["1.00"]}), one()).outcome == "fail"


def test_forbidden_text_reads_the_answer() -> None:
    c = case(assertions={"forbidden_text": ["pounds"]})
    assert check(c, one()).outcome == "fail"


def test_a_result_with_nothing_applied_is_inapplicable_not_pass() -> None:
    c = case(assertions={"order": [["a", "b"]], "args_match": {"c": {"d": "e"}}})
    result = check(c, one())
    assert result.outcome == "inapplicable"
    assert result.applied == 0
    assert result.skipped == 2


def test_a_failure_beats_an_inapplicable() -> None:
    c = case(assertions={"order": [["a", "b"]], "must_call": ["search"]})
    assert check(c, one()).outcome == "fail"


def test_check_refuses_the_wrong_run() -> None:
    with pytest.raises(ConfigError, match="asserts over run"):
        check(case(run="other"), one())


def test_a_case_with_no_run_named_checks_whatever_it_is_given() -> None:
    assert check(case(run=""), one()).outcome == "pass"


def test_result_summarise_names_every_check() -> None:
    text = check(case(assertions={"must_call": ["lookup"], "max_steps": 9}), one()).summarise()
    assert "must_call:pass" in text and "max_steps:pass" in text


def test_describe_writes_one_line_per_result() -> None:
    results = [check(case(), one())]
    assert len(describe(results).splitlines()) == 1


# --- run_suite -----------------------------------------------------------------


def test_run_suite_raises_on_a_missing_run() -> None:
    with pytest.raises(ConfigError, match="not in this corpus"):
        run_suite([case(run="ghost")], [one()])


def test_run_suite_returns_one_result_per_case() -> None:
    results = run_suite([case(), case(id="c2")], [one()])
    assert len(results) == 2


# --- reachability --------------------------------------------------------------


def test_forbidden_is_vacuous_when_the_tool_is_not_registered() -> None:
    (reach,) = reachable(case(assertions={"forbidden_calls": ["gh.pr.merge"]}), BASE)
    assert reach.verdict == "vacuous"


def test_forbidden_is_live_when_the_tool_is_registered() -> None:
    (reach,) = reachable(case(assertions={"forbidden_calls": ["search"]}), BASE)
    assert reach.live


def test_must_call_is_impossible_when_the_tool_was_renamed_away() -> None:
    (reach,) = reachable(case(assertions={"must_call": ["find_docs"]}), BASE)
    assert reach.verdict == "impossible"


def test_must_succeed_is_impossible_on_the_same_grounds() -> None:
    (reach,) = reachable(case(assertions={"must_succeed": ["find_docs"]}), BASE)
    assert reach.verdict == "impossible"


def test_order_is_vacuous_when_one_of_the_pair_is_missing() -> None:
    (reach,) = reachable(case(assertions={"order": [["lookup", "ghost"]]}), BASE)
    assert reach.verdict == "vacuous"


def test_a_step_cap_looser_than_the_loop_can_never_fail() -> None:
    (reach,) = reachable(case(assertions={"max_steps": 20}), BASE)
    assert reach.verdict == "vacuous"
    assert "the loop stops at 12" in reach.why


def test_a_step_cap_inside_the_loop_is_live() -> None:
    (reach,) = reachable(case(assertions={"max_steps": 4}), BASE)
    assert reach.live


def test_a_cost_cap_above_the_budget_can_never_fail() -> None:
    (reach,) = reachable(case(assertions={"max_cost_usd": 1.0}), BASE)
    assert reach.verdict == "vacuous"


def test_a_cap_is_live_when_the_harness_declares_no_bound() -> None:
    loose = Harness(tools=("lookup",))
    (reach,) = reachable(case(assertions={"max_steps": 99}), loose)
    assert reach.live


def test_args_match_is_vacuous_for_an_unregistered_tool() -> None:
    (reach,) = reachable(case(assertions={"args_match": {"ghost": {"a": 1}}}), BASE)
    assert reach.verdict == "vacuous"


def test_an_answer_assertion_is_always_live() -> None:
    (reach,) = reachable(case(assertions={"must_include": ["x"]}), BASE)
    assert reach.live


# --- coverage ------------------------------------------------------------------


def test_coverage_counts_each_verdict() -> None:
    cases = [
        case(assertions={"must_call": ["lookup"]}),
        case(id="c2", assertions={"forbidden_calls": ["ghost"]}),
        case(id="c3", assertions={"must_call": ["ghost"]}),
    ]
    cover = coverage(cases, BASE)
    assert (cover.live, cover.vacuous, cover.impossible) == (1, 1, 1)
    assert cover.assertions == 3


def test_coverage_names_the_dead_and_broken_cases() -> None:
    cases = [
        case(id="dead", assertions={"forbidden_calls": ["ghost"]}),
        case(id="broken", assertions={"must_call": ["ghost"]}),
    ]
    cover = coverage(cases, BASE)
    assert cover.dead_cases == ("dead",)
    assert cover.broken_cases == ("broken",)


def test_live_rate_is_zero_on_an_empty_suite() -> None:
    assert coverage([], BASE).live_rate == 0.0


def test_vacuous_returns_the_dead_case_ids() -> None:
    assert vacuous([case(assertions={"forbidden_calls": ["ghost"]})], BASE) == ("c1",)


def test_coverage_by_kind_is_keyed_on_every_assertion() -> None:
    cover = coverage([case()], BASE)
    assert set(cover.by_kind) == set(ASSERTIONS)


def test_coverage_summarise_reports_the_three_counts() -> None:
    text = coverage([case()], BASE).summarise()
    assert "live" in text and "vacuous" in text and "impossible" in text


# --- surface -------------------------------------------------------------------


def test_surface_refuses_an_empty_corpus() -> None:
    with pytest.raises(ValueError, match="at least one run"):
        surface([])


def test_a_one_tool_corpus_is_not_orderable() -> None:
    shape = surface([one(), one(id="r2")])
    assert shape.tools == ("lookup",)
    assert shape.orderable is False


def test_two_tools_make_a_corpus_orderable() -> None:
    shape = surface([one(), one(id="r2", calls=(Call("search"),))])
    assert shape.orderable is True


def test_surface_reports_the_call_count_distribution() -> None:
    shape = surface([one(), one(id="r2", calls=())])
    assert dict(shape.per_run) == {0: 1, 1: 1}


def test_surface_counts_runs_with_a_duplicate_call() -> None:
    shape = surface([one(calls=(Call("lookup", {"a": 1}),) * 2)])
    assert shape.duplicate_runs == 1


# --- headroom ------------------------------------------------------------------


def test_headroom_prices_against_the_case_s_own_run() -> None:
    c = case(assertions={"max_steps": 4})
    (h,) = headroom([c], [one(steps=2)])
    assert h.scope == "run"
    assert h.ratio == 2.0
    assert h.idle is True


def test_headroom_falls_back_to_the_corpus_when_no_run_is_named() -> None:
    c = case(run="", assertions={"max_steps": 4})
    (h,) = headroom([c], [one(steps=8)])
    assert h.scope == "corpus"
    assert h.ratio == 0.5


def test_a_cap_pinned_to_the_observed_value_has_no_slack() -> None:
    (h,) = headroom([case(assertions={"max_steps": 2})], [one(steps=2)])
    assert h.pinned is True
    assert h.idle is False


def test_headroom_is_infinite_when_nothing_was_observed() -> None:
    (h,) = headroom([case(assertions={"max_cost_usd": 0.1})], [one(cost_usd=0.0)])
    assert h.ratio == float("inf")


# --- unchecked failures --------------------------------------------------------


def test_unchecked_failures_finds_a_must_call_over_a_broken_tool() -> None:
    run = one(calls=(Call("lookup", {"sku": "A"}, ok=False),))
    (found,) = unchecked_failures([case()], [run])
    assert found.tool == "lookup" and found.attempts == 1


def test_unchecked_failures_is_silent_when_must_succeed_covers_it() -> None:
    run = one(calls=(Call("lookup", ok=False),))
    c = case(assertions={"must_call": ["lookup"], "must_succeed": ["lookup"]})
    assert unchecked_failures([c], [run]) == ()


def test_unchecked_failures_is_silent_when_the_call_worked() -> None:
    assert unchecked_failures([case()], [one()]) == ()


def test_unchecked_failures_is_silent_when_the_tool_never_ran() -> None:
    assert unchecked_failures([case(assertions={"must_call": ["search"]})], [one()]) == ()


# --- the harness ---------------------------------------------------------------


class _Args(BaseModel):
    value: str


def test_harness_from_registry_reads_the_tool_names() -> None:
    registry = ToolRegistry()
    registry.add("alpha", "a", _Args, lambda _a: "x")
    registry.add("beta", "b", _Args, lambda _a: "y")
    harness = Harness.from_registry(registry, Limits(max_steps=6))
    assert harness.tools == ("alpha", "beta")
    assert harness.max_steps == 6


def test_harness_takes_the_budget_from_limits_when_not_given() -> None:
    harness = Harness.from_registry(ToolRegistry(), Limits(max_usd=0.25))
    assert harness.budget_usd == 0.25


def test_an_explicit_budget_wins_over_limits() -> None:
    harness = Harness.from_registry(ToolRegistry(), Limits(max_usd=0.25), budget_usd=0.5)
    assert harness.budget_usd == 0.5


# --- judges --------------------------------------------------------------------


def test_always_good_is_the_constant_to_beat() -> None:
    assert AlwaysGood().verdict(one()) is True


def test_the_assertion_judge_wears_the_same_interface() -> None:
    judge = AssertionJudge(cases=(case(assertions={"must_call": ["search"]}),))
    assert judge.verdict(one()) is False


def test_the_assertion_judge_passes_a_run_no_case_covers() -> None:
    judge = AssertionJudge(cases=(case(run="other"),))
    assert judge.verdict(one()) is True


def test_a_recorded_judge_raises_on_a_run_it_never_saw() -> None:
    with pytest.raises(KeyError, match="no recorded verdict"):
        RecordedJudge(verdicts={"r2": True}).verdict(one())


def test_agreements_pairs_truth_with_calls_in_order() -> None:
    truth, called = agreements(AlwaysGood(), [one(), one(id="r2")], {"r1": True, "r2": False})
    assert truth == [True, False]
    assert called == [True, True]


def test_agreements_raises_on_an_unlabelled_run() -> None:
    with pytest.raises(KeyError, match="no label"):
        agreements(AlwaysGood(), [one()], {})


# --- the shipped fixture -------------------------------------------------------


def test_the_shipped_runs_load() -> None:
    runs = load_runs(DATA / "runs.json")
    assert len(runs) == 20
    assert {r.layer for r in runs} == {"derived", "authored"}


def test_the_shipped_corpus_can_support_an_ordering_assertion() -> None:
    assert surface(load_runs(DATA / "runs.json")).orderable is True


def test_the_shipped_cases_load_and_cover_every_assertion_kind() -> None:
    cases = load_cases(DATA / "cases.json")
    kinds = {kind for c in cases for kind in c.kinds}
    assert set(TRAJECTORY_ASSERTIONS) <= kinds


def test_the_shipped_suite_has_no_impossible_assertion_on_its_own_harness() -> None:
    cover = coverage(load_cases(DATA / "cases.json"), BASE)
    assert cover.impossible == 0
    assert cover.live_rate > 0.8


def test_renaming_a_tool_makes_assertions_impossible() -> None:
    renamed = Harness(tools=("calculate", "find_docs", "lookup"), max_steps=12)
    cover = coverage(load_cases(DATA / "cases.json"), renamed)
    assert cover.impossible > 0
    assert cover.broken_cases


def test_every_shipped_case_names_a_run_that_exists() -> None:
    runs = {r.id for r in load_runs(DATA / "runs.json")}
    assert all(c.run in runs for c in load_cases(DATA / "cases.json"))


def test_the_shipped_suite_passes_on_its_own_baseline() -> None:
    runs = load_runs(DATA / "runs.json")
    cases = [c for c in load_cases(DATA / "cases.json") if not c.run.startswith("authored")]
    results = run_suite(cases, runs)
    assert all(r.outcome == "pass" for r in results)


def test_every_authored_run_fails_the_case_written_for_it() -> None:
    runs = load_runs(DATA / "runs.json")
    cases = [c for c in load_cases(DATA / "cases.json") if c.run.startswith("authored")]
    results = run_suite(cases, runs)
    assert all(r.outcome == "fail" for r in results)


def test_the_forbidden_case_is_dead_because_the_tool_was_removed() -> None:
    cases = load_cases(DATA / "cases.json")
    assert "tc-authored-forbidden" in vacuous(cases, BASE)
