"""The grader for exercise 29.

Every check takes its facts as arguments. No network, no daemon, no subprocess,
no model, and nothing reads the real environment -- a probe is a list of names
and a Dockerfile is a list of records.
"""

from __future__ import annotations

import math
from types import ModuleType

import pytest
from fixtures import (
    Dependency,
    Frame,
    Hop,
    Instruction,
    Policy,
    ProbeConfig,
    ProbeSpec,
    Step,
    Target,
)

# --- shared material ---------------------------------------------------------------

DEPS = (
    Dependency(name="database", downstream=True, required=True),
    Dependency(name="search", downstream=True, required=True),
    Dependency(name="model", downstream=True, required=True),
)
WITH_CACHE = (*DEPS, Dependency(name="cache", downstream=True, required=False))
IN_PROCESS = (Dependency(name="threadpool", downstream=False, required=True),)

PUBLISHED = ProbeSpec(kind="readiness", checks=("database", "search", "model"), policy="published")
STRICT = ProbeSpec(kind="readiness", checks=("database", "search", "model"), policy="strict")
SOFT = ProbeSpec(kind="readiness", checks=("database", "search", "model"), policy="degraded-503")
LIVENESS_BARE = ProbeSpec(kind="liveness", checks=(), policy="strict")
LIVENESS_MODEL = ProbeSpec(kind="liveness", checks=("model",), policy="strict")

PUBLISHED_CHAIN = (
    Hop(name="client", timeout_s=30.0),
    Hop(name="edge", timeout_s=60.0),
    Hop(name="app", timeout_s=300.0),
    Hop(name="model", timeout_s=1800.0),
)
RETRYING_CHAIN = (
    Hop(name="client", timeout_s=30.0, retries=1, backoff_s=1.0),
    Hop(name="edge", timeout_s=60.0, retries=1),
    Hop(name="app", timeout_s=300.0, retries=1, backoff_s=2.0),
    Hop(name="model", timeout_s=1800.0),
)
ORDERED_CHAIN = (
    Hop(name="client", timeout_s=30.0),
    Hop(name="edge", timeout_s=25.0),
    Hop(name="app", timeout_s=20.0),
    Hop(name="model", timeout_s=15.0),
)

HARDENED = (
    Instruction(kind="FROM", args="ghcr.io/astral-sh/uv:python3.12-bookworm AS base"),
    Instruction(kind="WORKDIR", args="/app"),
    Instruction(
        kind="COPY", args="pyproject.toml uv.lock ./", sources=("pyproject.toml", "uv.lock")
    ),
    Instruction(kind="RUN", args="uv sync --frozen --no-dev"),
    Instruction(kind="COPY", args="src /app/src", sources=("src",)),
    Instruction(kind="RUN", args="useradd --uid 10001 svc"),
)
BACKWARDS = (
    Instruction(kind="FROM", args="python:3.12-slim"),
    Instruction(kind="COPY", args="src /app/src", sources=("src",)),
    Instruction(kind="COPY", args="uv.lock ./", sources=("uv.lock",)),
    Instruction(kind="RUN", args="uv sync --frozen --no-dev"),
)
WHOLE_CONTEXT = (
    Instruction(kind="FROM", args="python:3.12-slim"),
    Instruction(kind="COPY", args=". /app", sources=(".",)),
    Instruction(kind="RUN", args="uv sync"),
)

SERVERLESS = Target(name="fn", mode="scale-to-zero", boot_ms=1400.0, idle_timeout_s=120.0)
ALWAYS_ON = Target(name="svc", mode="always-on", boot_ms=1400.0, min_instances=1)
EPHEMERAL = Target(name="eph", mode="per-request", boot_ms=1400.0, load_ms=45_000.0)

GAPS = (10.0, 200.0, 5.0, 130.0, 1.0, 119.9, 120.0, 500.0)
"""Eight gaps: three exceed a 120s timeout, and one sits exactly on it."""

WORK = (4.0, 8.0, 12.0, 75.0, 20.0, 6.0, 40.0, 9.0)
"""Output tokens per call, spread 18.75x."""


# ============================================================================
# group one -- the probe
# ============================================================================


def test_everything_up_is_ok(ex: ModuleType) -> None:
    assert ex.probe_status(PUBLISHED, DEPS, dict.fromkeys(PUBLISHED.checks, True)) == "ok"


def test_a_missing_name_counts_as_up(ex: ModuleType) -> None:
    assert ex.probe_status(PUBLISHED, DEPS, {}) == "ok"


def test_a_required_dependency_down_is_down(ex: ModuleType) -> None:
    assert ex.probe_status(PUBLISHED, DEPS, {"database": False}) == "down"


def test_an_optional_dependency_down_is_only_degraded(ex: ModuleType) -> None:
    spec = ProbeSpec(kind="readiness", checks=("cache",))
    assert ex.probe_status(spec, WITH_CACHE, {"cache": False}) == "degraded"


def test_down_beats_degraded_whatever_the_order(ex: ModuleType) -> None:
    spec = ProbeSpec(kind="readiness", checks=("cache", "database"))
    assert ex.probe_status(spec, WITH_CACHE, {"cache": False, "database": False}) == "down"
    spec = ProbeSpec(kind="readiness", checks=("database", "cache"))
    assert ex.probe_status(spec, WITH_CACHE, {"cache": False, "database": False}) == "down"


def test_a_probe_that_checks_nothing_is_ok(ex: ModuleType) -> None:
    assert ex.probe_status(LIVENESS_BARE, DEPS, dict.fromkeys(("database",), False)) == "ok"


def test_an_unknown_dependency_raises(ex: ModuleType) -> None:
    spec = ProbeSpec(kind="readiness", checks=("ghost",))
    with pytest.raises(KeyError):
        ex.probe_status(spec, DEPS, {})


def test_the_published_policy_is_a_constant(ex: ModuleType) -> None:
    assert {ex.code_for(status, "published") for status in ("ok", "degraded", "down")} == {200}


def test_the_strict_policy_fails_on_anything_but_ok(ex: ModuleType) -> None:
    assert ex.code_for("ok", "strict") == 200
    assert ex.code_for("degraded", "strict") == 503
    assert ex.code_for("down", "strict") == 503


def test_degraded_503_keeps_a_partly_working_instance(ex: ModuleType) -> None:
    assert ex.code_for("ok", "degraded-503") == 200
    assert ex.code_for("degraded", "degraded-503") == 200
    assert ex.code_for("down", "degraded-503") == 503


def test_an_unknown_status_raises(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.code_for("fine", "strict")


def test_an_unknown_policy_raises(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.code_for("ok", "lenient")


def test_three_dependencies_make_eight_scenarios(ex: ModuleType) -> None:
    assert ex.reachable_codes(PUBLISHED, DEPS).scenarios == 8


def test_the_published_health_check_cannot_fail(ex: ModuleType) -> None:
    reach = ex.reachable_codes(PUBLISHED, DEPS)
    assert reach.codes == (200,)
    assert reach.removing == 0
    assert reach.unfailable is True


def test_the_published_health_check_still_computes_a_down_status(ex: ModuleType) -> None:
    """The status is right and the code throws it away. That is the whole defect."""
    assert "down" in ex.reachable_codes(PUBLISHED, DEPS).statuses


def test_one_branch_makes_it_a_probe(ex: ModuleType) -> None:
    reach = ex.reachable_codes(STRICT, DEPS)
    assert reach.codes == (200, 503)
    assert reach.removing == 7
    assert reach.unfailable is False


def test_a_softer_policy_removes_fewer_instances(ex: ModuleType) -> None:
    assert ex.reachable_codes(SOFT, DEPS).removing == 7
    soft_cache = ProbeSpec(kind="readiness", checks=("cache",), policy="degraded-503")
    assert ex.reachable_codes(soft_cache, WITH_CACHE).removing == 0


def test_a_probe_with_no_checks_has_one_scenario(ex: ModuleType) -> None:
    reach = ex.reachable_codes(LIVENESS_BARE, DEPS)
    assert reach.scenarios == 1
    assert reach.unfailable is True


def test_the_reach_carries_its_own_kind_and_policy(ex: ModuleType) -> None:
    reach = ex.reachable_codes(STRICT, DEPS)
    assert reach.kind == "readiness"
    assert reach.policy == "strict"


def test_codes_and_statuses_come_back_sorted(ex: ModuleType) -> None:
    reach = ex.reachable_codes(STRICT, DEPS)
    assert list(reach.codes) == sorted(reach.codes)
    assert list(reach.statuses) == sorted(reach.statuses)


def test_a_liveness_probe_reading_a_model_cascades(ex: ModuleType) -> None:
    assert ex.cascading(LIVENESS_MODEL, DEPS) == ("model",)


def test_a_readiness_probe_never_cascades(ex: ModuleType) -> None:
    assert ex.cascading(STRICT, DEPS) == ()


def test_a_startup_probe_never_cascades(ex: ModuleType) -> None:
    spec = ProbeSpec(kind="startup", checks=("model",), policy="strict")
    assert ex.cascading(spec, DEPS) == ()


def test_an_in_process_dependency_does_not_cascade(ex: ModuleType) -> None:
    spec = ProbeSpec(kind="liveness", checks=("threadpool",), policy="strict")
    assert ex.cascading(spec, IN_PROCESS) == ()


def test_cascading_keeps_check_order(ex: ModuleType) -> None:
    spec = ProbeSpec(kind="liveness", checks=("model", "database"), policy="strict")
    assert ex.cascading(spec, DEPS) == ("model", "database")


def test_a_three_hundred_second_outage_restarts_six_times(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_MODEL, period_s=10.0, failure_threshold=3)
    loop = ex.restarts(config, DEPS, down=["model"], outage_s=300.0, boot_s=20.0)
    assert loop.restarts == 6


def test_those_restarts_cannot_fix_the_cause(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_MODEL, period_s=10.0, failure_threshold=3)
    loop = ex.restarts(config, DEPS, down=["model"], outage_s=300.0, boot_s=20.0)
    assert loop.curable is False
    assert loop.triggered_by == ("model",)


def test_the_restarts_add_their_own_downtime(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_MODEL, period_s=10.0, failure_threshold=3)
    loop = ex.restarts(config, DEPS, down=["model"], outage_s=300.0, boot_s=20.0)
    assert loop.unavailable_s == pytest.approx(120.0)


def test_detect_time_is_period_times_threshold(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_MODEL, period_s=15.0, failure_threshold=4)
    loop = ex.restarts(config, DEPS, down=["model"], outage_s=1.0, boot_s=1.0)
    assert loop.detect_s == pytest.approx(60.0)


def test_an_outage_shorter_than_detection_restarts_nothing(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_MODEL, period_s=10.0, failure_threshold=3)
    loop = ex.restarts(config, DEPS, down=["model"], outage_s=20.0, boot_s=5.0)
    assert loop.restarts == 0


def test_a_probe_that_reads_nothing_restarts_nothing(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_BARE, period_s=10.0, failure_threshold=3)
    loop = ex.restarts(config, DEPS, down=["model"], outage_s=600.0, boot_s=5.0)
    assert loop.restarts == 0
    assert loop.curable is True


def test_a_readiness_probe_restarts_nothing(ex: ModuleType) -> None:
    config = ProbeConfig(spec=STRICT, period_s=10.0, failure_threshold=3)
    loop = ex.restarts(config, DEPS, down=["database"], outage_s=600.0, boot_s=5.0)
    assert loop.restarts == 0


def test_a_dependency_that_is_up_triggers_nothing(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_MODEL, period_s=10.0, failure_threshold=3)
    loop = ex.restarts(config, DEPS, down=["database"], outage_s=600.0, boot_s=5.0)
    assert loop.restarts == 0


def test_restarts_refuses_negative_time(ex: ModuleType) -> None:
    config = ProbeConfig(spec=LIVENESS_MODEL)
    with pytest.raises(ValueError):
        ex.restarts(config, DEPS, down=["model"], outage_s=-1.0, boot_s=1.0)
    with pytest.raises(ValueError):
        ex.restarts(config, DEPS, down=["model"], outage_s=1.0, boot_s=-1.0)


# ============================================================================
# group two -- the deadline chain
# ============================================================================


def test_only_the_outermost_deadline_fires(ex: ModuleType) -> None:
    result = ex.binding_hop(PUBLISHED_CHAIN)
    assert result.hop == "client"
    assert result.timeout_s == 30.0
    assert result.effective_s == 30.0


def test_three_of_four_deadlines_can_never_fire(ex: ModuleType) -> None:
    assert ex.binding_hop(PUBLISHED_CHAIN).unreachable == ("edge", "app", "model")


def test_raising_the_client_promotes_the_edge(ex: ModuleType) -> None:
    raised = (Hop(name="client", timeout_s=120.0), *PUBLISHED_CHAIN[1:])
    result = ex.binding_hop(raised)
    assert result.hop == "edge"
    assert result.effective_s == 60.0
    assert result.unreachable == ("app", "model")


def test_the_outermost_hop_is_never_unreachable(ex: ModuleType) -> None:
    """Nothing above it constrains it, so its timeout is a budget rather than slack."""
    raised = (Hop(name="client", timeout_s=120.0), *PUBLISHED_CHAIN[1:])
    assert "client" not in ex.binding_hop(raised).unreachable


def test_an_inward_decreasing_chain_wastes_no_configuration(ex: ModuleType) -> None:
    result = ex.binding_hop(ORDERED_CHAIN)
    assert result.hop == "model"
    assert result.unreachable == ()


def test_a_single_hop_binds_on_itself(ex: ModuleType) -> None:
    result = ex.binding_hop((Hop(name="app", timeout_s=30.0),))
    assert result.hop == "app"
    assert result.unreachable == ()


def test_an_equal_timeout_downstream_can_never_fire_first(ex: ModuleType) -> None:
    chain = (Hop(name="a", timeout_s=30.0), Hop(name="b", timeout_s=30.0))
    result = ex.binding_hop(chain)
    assert result.hop == "a"
    assert result.unreachable == ("b",)


def test_binding_refuses_an_empty_chain(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.binding_hop(())


def test_a_chain_with_no_retries_does_not_amplify(ex: ModuleType) -> None:
    result = ex.amplification_factor(PUBLISHED_CHAIN)
    assert result.factor == 1
    assert result.retrying == ()


def test_three_hops_retrying_once_each_is_eight_requests(ex: ModuleType) -> None:
    assert ex.amplification_factor(RETRYING_CHAIN).factor == 8


def test_amplification_reports_the_running_product(ex: ModuleType) -> None:
    chain = (Hop(name="a", timeout_s=10.0, retries=1), Hop(name="b", timeout_s=5.0, retries=2))
    assert ex.amplification_factor(chain).per_hop == (("a", 2), ("b", 6))


def test_amplification_names_the_retrying_hops_in_order(ex: ModuleType) -> None:
    assert ex.amplification_factor(RETRYING_CHAIN).retrying == ("client", "edge", "app")


def test_the_outermost_hop_has_an_unbounded_allowance(ex: ModuleType) -> None:
    outer = ex.attempt_budgets(PUBLISHED_CHAIN)[0]
    assert outer.allowed_s == math.inf
    assert outer.fits is True


def test_an_allowance_is_the_running_minimum_above_it(ex: ModuleType) -> None:
    budgets = ex.attempt_budgets(PUBLISHED_CHAIN)
    assert [budget.allowed_s for budget in budgets] == [math.inf, 30.0, 30.0, 30.0]


def test_a_hop_with_no_retries_wastes_nothing(ex: ModuleType) -> None:
    """The edge's 60s behind a client's 30s issues one attempt, not a wasted one."""
    budgets = ex.attempt_budgets(PUBLISHED_CHAIN)
    assert sum(budget.wasted for budget in budgets) == 0
    assert budgets[1].started == 1


def test_a_hop_whose_timeout_outlives_its_caller_can_never_fire(ex: ModuleType) -> None:
    budgets = ex.attempt_budgets(PUBLISHED_CHAIN)
    assert budgets[1].completed == 0
    assert budgets[1].fits is False


def test_a_retry_that_starts_too_late_is_wasted(ex: ModuleType) -> None:
    chain = (
        Hop(name="app", timeout_s=25.0),
        Hop(name="model", timeout_s=20.0, retries=2, backoff_s=5.0),
    )
    inner = ex.attempt_budgets(chain)[-1]
    assert inner.started == 1
    assert inner.wasted == 2
    assert inner.fits is False


def test_a_retry_that_fits_wastes_nothing(ex: ModuleType) -> None:
    chain = (
        Hop(name="app", timeout_s=45.0),
        Hop(name="model", timeout_s=20.0, retries=1, backoff_s=2.0),
    )
    inner = ex.attempt_budgets(chain)[-1]
    assert inner.fits is True
    assert inner.started == 2
    assert inner.completed == 2
    assert inner.wasted == 0


def test_backoff_counts_against_the_budget(ex: ModuleType) -> None:
    tight = (Hop(name="app", timeout_s=41.0), Hop(name="model", timeout_s=20.0, retries=1))
    assert ex.attempt_budgets(tight)[-1].fits is True
    padded = (
        Hop(name="app", timeout_s=41.0),
        Hop(name="model", timeout_s=20.0, retries=1, backoff_s=5.0),
    )
    assert ex.attempt_budgets(padded)[-1].fits is False


def test_needs_is_every_attempt_plus_every_backoff(ex: ModuleType) -> None:
    chain = (Hop(name="model", timeout_s=20.0, retries=2, backoff_s=5.0),)
    assert ex.attempt_budgets(chain)[0].needs_s == pytest.approx(70.0)


def test_the_ordered_chain_wastes_nothing(ex: ModuleType) -> None:
    assert sum(budget.wasted for budget in ex.attempt_budgets(ORDERED_CHAIN)) == 0


def test_budgets_names_every_hop_in_order(ex: ModuleType) -> None:
    names = tuple(budget.hop for budget in ex.attempt_budgets(RETRYING_CHAIN))
    assert names == ("client", "edge", "app", "model")


# ============================================================================
# group three -- the stream
# ============================================================================


def test_failing_before_the_response_object_is_a_500(ex: ModuleType) -> None:
    result = ex.status_after("handler")
    assert result.status == 500
    assert result.bytes_sent == 0


def test_that_failure_can_still_reach_either_code(ex: ModuleType) -> None:
    assert set(ex.status_after("handler").reachable) == {200, 500}


def test_a_custom_failure_status_is_honoured(ex: ModuleType) -> None:
    assert ex.status_after("handler", failure_status=503).status == 503


def test_failing_at_the_response_is_already_a_200(ex: ModuleType) -> None:
    result = ex.status_after("response")
    assert result.status == 200
    assert result.reachable == (200,)


def test_failing_on_the_generators_first_iteration_is_still_a_200(ex: ModuleType) -> None:
    """Zero bytes written and the code is already fixed. Measured, not assumed."""
    result = ex.status_after("generator", bytes_sent=0)
    assert result.status == 200
    assert result.bytes_sent == 0
    assert result.reachable == (200,)


def test_bytes_already_sent_are_reported(ex: ModuleType) -> None:
    assert ex.status_after("generator", bytes_sent=512).bytes_sent == 512


def test_the_handler_stage_has_not_committed_yet(ex: ModuleType) -> None:
    assert "not yet" in ex.status_after("handler").committed_at


def test_the_other_stages_name_the_response_object(ex: ModuleType) -> None:
    for stage in ("response", "generator"):
        assert "response object" in ex.status_after(stage).committed_at


def test_status_after_refuses_an_unknown_stage(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.status_after("middleware")


def test_status_after_keeps_the_stage_it_was_asked_about(ex: ModuleType) -> None:
    assert ex.status_after("generator").stage == "generator"


def _chunks(*texts: str) -> tuple[Frame, ...]:
    return tuple(Frame(kind="chunk", data={"chunk": text}) for text in texts)


def test_a_done_frame_makes_the_end_decidable(ex: ModuleType) -> None:
    frames = (*_chunks("a"), Frame(kind="done", data={"done": True}))
    result = ex.end_is_decidable(frames, chunk_terminated=True)
    assert result.decidable is True
    assert result.has_done is True
    assert "done frame" in result.reason


def test_a_done_frame_works_even_on_a_broken_transport(ex: ModuleType) -> None:
    frames = (*_chunks("a"), Frame(kind="done", data={"done": True}))
    assert ex.end_is_decidable(frames, chunk_terminated=False).decidable is True


def test_chunked_framing_alone_is_not_decidable(ex: ModuleType) -> None:
    result = ex.end_is_decidable(_chunks("a", "b"), chunk_terminated=True)
    assert result.decidable is False
    assert result.chunk_terminated is True
    assert "chunked" in result.reason


def test_a_stream_that_just_stops_says_so(ex: ModuleType) -> None:
    result = ex.end_is_decidable(_chunks("a", "b"), chunk_terminated=False)
    assert result.decidable is False
    assert "just stops" in result.reason


def test_an_empty_stream_is_not_decidable(ex: ModuleType) -> None:
    assert ex.end_is_decidable((), chunk_terminated=False).decidable is False


def test_an_error_frame_is_not_a_terminator(ex: ModuleType) -> None:
    frames = (*_chunks("a"), Frame(kind="error", data={"error": "boom"}))
    assert ex.end_is_decidable(frames, chunk_terminated=True).decidable is False


def test_the_cached_path_collapses_newlines(ex: ModuleType) -> None:
    result = ex.replay_divergence("one\ntwo\nthree")
    assert result.equal is False
    assert ("newline", 2) in result.lost


def test_the_cached_path_collapses_runs_of_spaces(ex: ModuleType) -> None:
    result = ex.replay_divergence("a  b")
    assert ("repeated-space", 1) in result.lost


def test_a_longer_run_of_spaces_counts_every_position(ex: ModuleType) -> None:
    result = ex.replay_divergence("a    b")
    assert ("repeated-space", 3) in result.lost


def test_a_plain_sentence_still_gains_a_trailing_space(ex: ModuleType) -> None:
    result = ex.replay_divergence("one two three")
    assert result.replayed == "one two three "
    assert result.equal is False
    assert ("trailing-space-added", 1) in result.lost


def test_an_answer_that_already_ends_in_a_space_gains_nothing(ex: ModuleType) -> None:
    result = ex.replay_divergence("one two ")
    assert not any(name == "trailing-space-added" for name, _ in result.lost)


def test_the_replay_keeps_the_original(ex: ModuleType) -> None:
    result = ex.replay_divergence("a b")
    assert result.direct == "a b"
    assert result.replayed == "a b "


def test_lost_reports_nothing_it_did_not_destroy(ex: ModuleType) -> None:
    result = ex.replay_divergence("one two ")
    assert result.lost == ()
    assert result.equal is True


def test_one_worker_repeats_nothing(ex: ModuleType) -> None:
    steps = (Step(name="bot", singleton=True, cost_s=2.0),)
    result = ex.worker_repeats(steps, 1)
    assert result.repeated == ()
    assert result.duplicated == 0
    assert result.wasted_s == pytest.approx(0.0)


def test_four_workers_start_four_bots(ex: ModuleType) -> None:
    steps = (
        Step(name="bot", singleton=True, cost_s=2.0),
        Step(name="index", singleton=True, cost_s=1.0),
        Step(name="client", singleton=False, cost_s=0.1),
    )
    result = ex.worker_repeats(steps, 4)
    assert result.repeated == ("bot", "index")
    assert result.duplicated == 6
    assert result.wasted_s == pytest.approx(9.0)


def test_only_singletons_are_repeated(ex: ModuleType) -> None:
    steps = (Step(name="client", singleton=False, cost_s=5.0),)
    result = ex.worker_repeats(steps, 8)
    assert result.repeated == ()
    assert result.wasted_s == pytest.approx(0.0)


def test_the_worker_count_is_carried(ex: ModuleType) -> None:
    assert ex.worker_repeats((), 4).workers == 4


def test_worker_repeats_refuses_zero_workers(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.worker_repeats((), 0)


# ============================================================================
# group four -- the deployment
# ============================================================================


def test_a_source_edit_leaves_the_dependency_install_cached(ex: ModuleType) -> None:
    result = ex.rebuilt_by(HARDENED, "src/app.py")
    assert not any("uv sync" in step for step in result.rebuilt)
    assert any("uv sync" in step for step in result.cached)


def test_a_lockfile_edit_rebuilds_it(ex: ModuleType) -> None:
    result = ex.rebuilt_by(HARDENED, "uv.lock")
    assert any("uv sync" in step for step in result.rebuilt)


def test_a_lockfile_edit_costs_more_than_a_source_edit(ex: ModuleType) -> None:
    assert len(ex.rebuilt_by(HARDENED, "uv.lock").rebuilt) > len(
        ex.rebuilt_by(HARDENED, "src/app.py").rebuilt
    )


def test_the_first_step_to_see_the_change_is_named(ex: ModuleType) -> None:
    assert ex.rebuilt_by(HARDENED, "src/app.py").first == "COPY src /app/src"


def test_everything_after_a_dirty_step_is_dirty(ex: ModuleType) -> None:
    result = ex.rebuilt_by(HARDENED, "src/app.py")
    assert result.rebuilt == ("COPY src /app/src", "RUN useradd --uid 10001 svc")


def test_a_change_outside_the_context_rebuilds_nothing(ex: ModuleType) -> None:
    result = ex.rebuilt_by(HARDENED, "README.md")
    assert result.rebuilt == ()
    assert result.first == ""
    assert len(result.cached) == len(HARDENED)


def test_putting_the_source_copy_first_invalidates_the_install(ex: ModuleType) -> None:
    result = ex.rebuilt_by(BACKWARDS, "src/app.py")
    assert any("uv sync" in step for step in result.rebuilt)


def test_copying_the_whole_context_is_dirtied_by_anything(ex: ModuleType) -> None:
    result = ex.rebuilt_by(WHOLE_CONTEXT, "anything/at/all.txt")
    assert len(result.rebuilt) == 2


def test_a_leading_dot_slash_does_not_change_the_answer(ex: ModuleType) -> None:
    assert (
        ex.rebuilt_by(HARDENED, "./src/app.py").rebuilt
        == ex.rebuilt_by(HARDENED, "src/app.py").rebuilt
    )


def test_a_prefix_that_is_not_a_directory_boundary_does_not_match(ex: ModuleType) -> None:
    """`srcery/x.py` is not inside `src`."""
    assert ex.rebuilt_by(HARDENED, "srcery/x.py").rebuilt == ()


def test_the_changed_path_is_carried(ex: ModuleType) -> None:
    assert ex.rebuilt_by(HARDENED, "uv.lock").changed == "uv.lock"


def test_a_gap_longer_than_the_timeout_is_cold(ex: ModuleType) -> None:
    result = ex.cold_start_share(SERVERLESS, GAPS)
    assert result.cold == 3
    assert result.n == 8
    assert result.share == pytest.approx(0.375)


def test_a_gap_exactly_on_the_timeout_is_not_cold(ex: ModuleType) -> None:
    assert ex.cold_start_share(SERVERLESS, (120.0,)).cold == 0


def test_an_always_on_target_pays_none(ex: ModuleType) -> None:
    result = ex.cold_start_share(ALWAYS_ON, GAPS)
    assert result.cold == 0
    assert result.share == 0.0


def test_a_per_request_target_pays_one_every_time(ex: ModuleType) -> None:
    result = ex.cold_start_share(EPHEMERAL, GAPS)
    assert result.cold == 8
    assert result.share == 1.0


def test_an_empty_traffic_shape_is_not_a_division_by_zero(ex: ModuleType) -> None:
    for target in (SERVERLESS, ALWAYS_ON, EPHEMERAL):
        assert ex.cold_start_share(target, ()).share == 0.0


def test_a_measured_share_says_it_was_measured(ex: ModuleType) -> None:
    result = ex.cold_start_share(SERVERLESS, GAPS)
    assert result.source == "measured"
    assert result.mode == "scale-to-zero"


def test_the_model_is_exp_minus_rate_times_timeout(ex: ModuleType) -> None:
    assert ex.modelled_cold_share(1.0 / 40.0, 120.0) == pytest.approx(math.exp(-3.0))


def test_a_zero_timeout_makes_everything_cold(ex: ModuleType) -> None:
    assert ex.modelled_cold_share(1.0, 0.0) == pytest.approx(1.0)


def test_the_model_refuses_negative_inputs(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.modelled_cold_share(-1.0, 10.0)
    with pytest.raises(ValueError):
        ex.modelled_cold_share(1.0, -10.0)


def test_a_cold_share_enters_at_one_minus_itself(ex: ModuleType) -> None:
    assert ex.first_visible_quantile(0.05).entry == pytest.approx(0.95)


def test_a_five_per_cent_share_is_visible_to_p95(ex: ModuleType) -> None:
    result = ex.first_visible_quantile(0.05)
    assert 0.95 in result.visible
    assert 0.90 in result.hidden


def test_a_two_per_cent_share_hides_from_p95(ex: ModuleType) -> None:
    result = ex.first_visible_quantile(0.02)
    assert result.visible == (0.99,)
    assert 0.95 in result.hidden


def test_the_modelled_and_measured_shares_land_on_opposite_sides(ex: ModuleType) -> None:
    """0.0498 enters at p95.02 and 0.0600 at p94.00. One percentage point."""
    assert 0.95 in ex.first_visible_quantile(math.exp(-3.0)).hidden
    assert 0.95 in ex.first_visible_quantile(0.06).visible


def test_a_zero_share_is_visible_to_nothing(ex: ModuleType) -> None:
    assert ex.first_visible_quantile(0.0).visible == ()


def test_everything_cold_is_visible_everywhere(ex: ModuleType) -> None:
    assert ex.first_visible_quantile(1.0).hidden == ()


def test_a_custom_quantile_list_is_honoured(ex: ModuleType) -> None:
    result = ex.first_visible_quantile(0.05, (0.80, 0.999))
    assert result.visible == (0.999,)
    assert result.hidden == (0.80,)


def test_first_visible_quantile_refuses_an_impossible_share(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.first_visible_quantile(1.5)


def test_a_mixture_with_no_cold_is_the_warm_quantile(ex: ModuleType) -> None:
    assert ex.mixture_percentile((1.0, 2.0, 3.0, 4.0), (), 0.0, 0.5) == 2.0


def test_a_mixture_with_no_warm_is_the_cold_quantile(ex: ModuleType) -> None:
    assert ex.mixture_percentile((), (10.0, 20.0), 1.0, 0.5) == 10.0


def test_a_small_cold_share_is_invisible_at_p90(ex: ModuleType) -> None:
    warm = tuple(float(value) for value in range(1, 101))
    cold = (5000.0,) * 100
    assert ex.mixture_percentile(warm, cold, 0.05, 0.90) < 200.0


def test_the_same_mixture_is_all_cold_at_p99(ex: ModuleType) -> None:
    warm = tuple(float(value) for value in range(1, 101))
    cold = (5000.0,) * 100
    assert ex.mixture_percentile(warm, cold, 0.05, 0.99) == 5000.0


def test_a_mixture_at_q_zero_is_the_smallest_value(ex: ModuleType) -> None:
    assert ex.mixture_percentile((3.0, 1.0, 2.0), (9.0,), 0.25, 0.0) == 1.0


def test_a_mixture_at_q_one_is_the_largest(ex: ModuleType) -> None:
    assert ex.mixture_percentile((3.0, 1.0, 2.0), (9.0,), 0.25, 1.0) == 9.0


def test_mixture_refuses_two_empty_populations(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.mixture_percentile((), (), 0.5, 0.5)


def test_mixture_refuses_an_impossible_quantile(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.mixture_percentile((1.0,), (2.0,), 0.5, 1.5)


def test_mixture_refuses_an_impossible_share(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.mixture_percentile((1.0,), (2.0,), 2.0, 0.5)


def test_the_published_defaults_take_four_hundred_and_seventy_seconds(ex: ModuleType) -> None:
    policy = Policy(metric="invocations-per-instance", target_value=4.0)
    result = ex.reaction_time(policy, boot_s=90.0)
    assert result.alarm_s == 180.0
    assert result.cooldown_s == 200.0
    assert result.boot_s == 90.0
    assert result.total_s == pytest.approx(470.0)


def test_a_faster_alarm_reacts_sooner(ex: ModuleType) -> None:
    policy = Policy(metric="concurrency", target_value=4.0, scale_out_cooldown_s=30.0)
    result = ex.reaction_time(policy, boot_s=10.0, datapoints=1, period_s=10.0)
    assert result.total_s == pytest.approx(50.0)


def test_reaction_refuses_fewer_than_one_datapoint(ex: ModuleType) -> None:
    policy = Policy(metric="concurrency", target_value=4.0)
    with pytest.raises(ValueError):
        ex.reaction_time(policy, boot_s=1.0, datapoints=0)


def test_reaction_refuses_a_non_positive_period(ex: ModuleType) -> None:
    policy = Policy(metric="concurrency", target_value=4.0)
    with pytest.raises(ValueError):
        ex.reaction_time(policy, boot_s=1.0, period_s=0.0)


def test_reaction_refuses_a_negative_boot(ex: ModuleType) -> None:
    policy = Policy(metric="concurrency", target_value=4.0)
    with pytest.raises(ValueError):
        ex.reaction_time(policy, boot_s=-1.0)


def test_a_counting_metric_observes_none_of_the_work(ex: ModuleType) -> None:
    result = ex.metric_signal("invocations-per-instance", WORK)
    assert result.blind is True
    assert result.observed_cv == 0.0


def test_the_workload_itself_still_varies(ex: ModuleType) -> None:
    result = ex.metric_signal("invocations-per-instance", WORK)
    assert result.cv > 0.9
    assert result.spread == pytest.approx(18.75)


def test_a_token_metric_observes_all_of_it(ex: ModuleType) -> None:
    result = ex.metric_signal("tokens-per-instance", WORK)
    assert result.blind is False
    assert result.observed_cv == result.cv


def test_cpu_is_a_counting_metric_here(ex: ModuleType) -> None:
    assert ex.metric_signal("cpu", WORK).blind is True


def test_queue_depth_sees_the_work(ex: ModuleType) -> None:
    assert ex.metric_signal("queue-depth", WORK).blind is False


def test_the_mean_is_the_mean(ex: ModuleType) -> None:
    assert ex.metric_signal("concurrency", WORK).mean == pytest.approx(sum(WORK) / len(WORK))


def test_zeroes_are_excluded_from_the_spread(ex: ModuleType) -> None:
    assert ex.metric_signal("concurrency", (0.0, 2.0, 8.0)).spread == pytest.approx(4.0)


def test_an_all_zero_workload_has_a_spread_of_one(ex: ModuleType) -> None:
    assert ex.metric_signal("concurrency", (0.0, 0.0)).spread == pytest.approx(1.0)


def test_a_constant_workload_has_no_variation(ex: ModuleType) -> None:
    assert ex.metric_signal("concurrency", (5.0, 5.0, 5.0)).cv == pytest.approx(0.0)


def test_the_call_count_is_carried(ex: ModuleType) -> None:
    assert ex.metric_signal("concurrency", WORK).n == len(WORK)


def test_signal_refuses_an_empty_workload(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.metric_signal("concurrency", ())


def test_signal_refuses_an_unknown_metric(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.metric_signal("vibes", WORK)
