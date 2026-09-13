"""The service: probes, deadlines, stream framing, workers, and conformance."""

from __future__ import annotations

import json
import pathlib

import pytest

from fsllm.serve import (
    DIALECTS,
    KINDS,
    MEDIA_TYPES,
    POLICIES,
    PROBES,
    SCENARIOS,
    STAGES,
    STATUSES,
    Chain,
    Dependency,
    Frame,
    Hop,
    Lifespan,
    ProbeConfig,
    ProbeSpec,
    Step,
    amplification,
    available,
    binding,
    browser_reads,
    budgets,
    cache_divergence,
    cascades,
    code_for,
    commitment,
    conformance,
    crashloop,
    endpoints,
    framework_version,
    load_observations,
    observe,
    parse,
    per_worker,
    predict,
    probe,
    render,
    replay,
    round_trip,
    status_of,
    survives,
    terminated,
    unfailable,
)

DATA29 = pathlib.Path(__file__).resolve().parents[1] / "parts" / "part-29-serving" / "data"

DEPS = (
    Dependency(name="database", downstream=True, required=True),
    Dependency(name="search", downstream=True, required=True),
    Dependency(name="model", downstream=True, required=True),
)

PUBLISHED = ProbeSpec(kind="readiness", checks=("database", "search", "model"), policy="published")
STRICT = ProbeSpec(kind="readiness", checks=("database", "search", "model"), policy="strict")
LIVENESS = ProbeSpec(kind="liveness", checks=(), policy="strict")


# ---------------------------------------------------------------------------
# vocabularies


def test_the_three_probes_are_three_questions() -> None:
    assert PROBES == ("startup", "liveness", "readiness")


def test_three_statuses_and_three_policies() -> None:
    assert STATUSES == ("ok", "degraded", "down")
    assert POLICIES == ("published", "degraded-503", "strict")


def test_every_dialect_has_a_media_type() -> None:
    assert set(MEDIA_TYPES) == set(DIALECTS)


def test_stages_name_where_a_stream_can_fail() -> None:
    assert STAGES == ("handler", "response", "generator")


# ---------------------------------------------------------------------------
# probes


def test_an_unknown_probe_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        ProbeSpec(kind="alive")


def test_an_unknown_policy_is_refused() -> None:
    with pytest.raises(ValueError, match="policy must be one of"):
        ProbeSpec(kind="readiness", policy="lenient")


def test_a_probe_that_names_an_unknown_dependency_raises() -> None:
    spec = ProbeSpec(kind="readiness", checks=("ghost",))
    with pytest.raises(KeyError, match="ghost"):
        status_of(spec, DEPS, {})


def test_everything_up_is_ok() -> None:
    assert status_of(PUBLISHED, DEPS, {name: True for name in PUBLISHED.checks}) == "ok"


def test_a_required_dependency_down_is_down() -> None:
    assert status_of(PUBLISHED, DEPS, {"database": False}) == "down"


def test_an_optional_dependency_down_is_only_degraded() -> None:
    deps = (*DEPS, Dependency(name="cache", downstream=True, required=False))
    spec = ProbeSpec(kind="readiness", checks=("cache",))
    assert status_of(spec, deps, {"cache": False}) == "degraded"


def test_the_published_policy_maps_every_status_to_200() -> None:
    assert {code_for(status, "published") for status in STATUSES} == {200}


def test_the_strict_policy_separates_ok_from_everything_else() -> None:
    assert code_for("ok", "strict") == 200
    assert code_for("degraded", "strict") == 503
    assert code_for("down", "strict") == 503


def test_degraded_503_keeps_a_partly_working_instance() -> None:
    assert code_for("degraded", "degraded-503") == 200
    assert code_for("down", "degraded-503") == 503


def test_code_for_refuses_an_unknown_status() -> None:
    with pytest.raises(ValueError, match="status must be one of"):
        code_for("fine", "strict")


def test_a_report_names_its_failing_dependencies() -> None:
    report = probe(PUBLISHED, DEPS, {"database": True, "search": False, "model": False})
    assert report.failing == ("search", "model")


def test_the_published_health_check_cannot_fail() -> None:
    """Eight dependency subsets, one status code, and it is 200."""
    reach = unfailable(PUBLISHED, DEPS)
    assert reach.scenarios == 8
    assert reach.codes == (200,)
    assert reach.removing == 0
    assert reach.unfailable is True


def test_the_published_health_check_never_reaches_down_either() -> None:
    reach = unfailable(PUBLISHED, DEPS)
    assert "down" in reach.statuses  # the status is computed
    assert reach.codes == (200,)  # and then thrown away


def test_one_branch_makes_it_a_probe() -> None:
    reach = unfailable(STRICT, DEPS)
    assert reach.codes == (200, 503)
    assert reach.removing == 7
    assert reach.unfailable is False


def test_a_probe_with_no_checks_has_one_scenario() -> None:
    reach = unfailable(LIVENESS, DEPS)
    assert reach.scenarios == 1
    assert reach.unfailable is True


def test_a_liveness_probe_reading_a_downstream_dependency_cascades() -> None:
    spec = ProbeSpec(kind="liveness", checks=("model",), policy="strict")
    assert cascades(spec, DEPS) == ("model",)


def test_a_readiness_probe_never_cascades() -> None:
    assert cascades(STRICT, DEPS) == ()


def test_an_in_process_dependency_does_not_cascade() -> None:
    deps = (Dependency(name="threadpool", downstream=False),)
    spec = ProbeSpec(kind="liveness", checks=("threadpool",), policy="strict")
    assert cascades(spec, deps) == ()


def test_detect_time_is_period_times_threshold() -> None:
    assert ProbeConfig(spec=LIVENESS, period_s=10.0, failure_threshold=3).detect_s == 30.0


def test_a_dependency_outage_restarts_a_working_container() -> None:
    spec = ProbeSpec(kind="liveness", checks=("model",), policy="strict")
    config = ProbeConfig(spec=spec, period_s=10.0, failure_threshold=3)
    loop = crashloop(config, DEPS, down=["model"], outage_s=300.0, boot_s=20.0)
    assert loop.restarts == 6
    assert loop.curable is False
    assert loop.triggered_by == ("model",)


def test_a_restart_count_without_curable_would_read_as_progress() -> None:
    spec = ProbeSpec(kind="liveness", checks=("model",), policy="strict")
    config = ProbeConfig(spec=spec, period_s=10.0, failure_threshold=3)
    loop = crashloop(config, DEPS, down=["model"], outage_s=300.0, boot_s=20.0)
    assert loop.unavailable_s == pytest.approx(120.0)


def test_nothing_restarts_when_the_probe_does_not_read_the_broken_thing() -> None:
    loop = crashloop(ProbeConfig(spec=LIVENESS), DEPS, down=["model"], outage_s=300.0, boot_s=20.0)
    assert loop.restarts == 0
    assert loop.curable is True


def test_a_readiness_probe_never_restarts_anything() -> None:
    config = ProbeConfig(spec=STRICT)
    loop = crashloop(config, DEPS, down=["database"], outage_s=600.0, boot_s=5.0)
    assert loop.restarts == 0


def test_crashloop_refuses_negative_time() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        crashloop(ProbeConfig(spec=LIVENESS), DEPS, down=[], outage_s=-1.0, boot_s=1.0)


def test_a_surface_that_conflates_two_probes_says_so() -> None:
    surface = endpoints(
        [("GET", "/health", "liveness"), ("GET", "/health", "readiness"), ("POST", "/ask", "work")]
    )
    assert surface.conflated is True
    assert surface.probes == ("liveness", "readiness")


def test_two_paths_two_probes_is_not_conflated() -> None:
    surface = endpoints([("GET", "/livez", "liveness"), ("GET", "/readyz", "readiness")])
    assert surface.conflated is False


# ---------------------------------------------------------------------------
# deadlines


def _published_chain() -> Chain:
    return Chain(
        (
            Hop(name="client", timeout_s=30.0),
            Hop(name="edge", timeout_s=60.0),
            Hop(name="app", timeout_s=300.0),
            Hop(name="model", timeout_s=1800.0),
        )
    )


def test_a_hop_needs_a_positive_timeout() -> None:
    with pytest.raises(ValueError, match="positive timeout"):
        Hop(name="app", timeout_s=0.0)


def test_a_hop_cannot_have_negative_retries() -> None:
    with pytest.raises(ValueError, match="negative retries"):
        Hop(name="app", timeout_s=1.0, retries=-1)


def test_a_chain_needs_a_hop() -> None:
    with pytest.raises(ValueError, match="at least one hop"):
        Chain(())


def test_hop_names_must_be_unique() -> None:
    with pytest.raises(ValueError, match="unique"):
        Chain((Hop(name="a", timeout_s=1.0), Hop(name="a", timeout_s=2.0)))


def test_only_the_outermost_deadline_fires() -> None:
    result = binding(_published_chain())
    assert result.hop == "client"
    assert result.effective_s == 30.0


def test_three_of_four_deadlines_can_never_fire() -> None:
    result = binding(_published_chain())
    assert result.unreachable == ("edge", "app", "model")
    assert result.vacuous == 3


def test_raising_the_client_promotes_the_edge() -> None:
    chain = Chain(
        (
            Hop(name="client", timeout_s=120.0),
            Hop(name="edge", timeout_s=60.0),
            Hop(name="app", timeout_s=300.0),
            Hop(name="model", timeout_s=1800.0),
        )
    )
    result = binding(chain)
    assert result.hop == "edge"
    assert result.effective_s == 60.0


def test_the_outermost_hop_is_never_unreachable() -> None:
    """Nothing above it constrains it, so its timeout is a budget rather than slack."""
    chain = Chain(
        (
            Hop(name="client", timeout_s=120.0),
            Hop(name="edge", timeout_s=60.0),
            Hop(name="app", timeout_s=300.0),
        )
    )
    result = binding(chain)
    assert result.hop == "edge"
    assert result.unreachable == ("app",)


def test_an_inward_decreasing_chain_wastes_nothing() -> None:
    chain = Chain(
        (
            Hop(name="client", timeout_s=30.0),
            Hop(name="edge", timeout_s=25.0),
            Hop(name="app", timeout_s=20.0),
        )
    )
    assert binding(chain).unreachable == ()


def test_a_single_hop_binds_on_itself() -> None:
    result = binding(Chain((Hop(name="app", timeout_s=30.0),)))
    assert result.hop == "app"
    assert result.unreachable == ()


def test_attempts_is_one_more_than_retries() -> None:
    assert Hop(name="a", timeout_s=1.0, retries=2).attempts == 3


def test_retries_multiply_rather_than_add() -> None:
    chain = Chain(
        (
            Hop(name="client", timeout_s=30.0, retries=1),
            Hop(name="edge", timeout_s=60.0, retries=1),
            Hop(name="app", timeout_s=300.0, retries=1),
            Hop(name="model", timeout_s=1800.0),
        )
    )
    assert amplification(chain).factor == 8


def test_amplification_reports_the_count_at_each_hop() -> None:
    chain = Chain(
        (Hop(name="a", timeout_s=10.0, retries=1), Hop(name="b", timeout_s=5.0, retries=2))
    )
    assert amplification(chain).per_hop == (("a", 2), ("b", 6))


def test_a_chain_with_no_retries_does_not_amplify() -> None:
    result = amplification(_published_chain())
    assert result.factor == 1
    assert result.retrying == ()


def test_a_retry_that_starts_after_its_caller_has_left_is_wasted() -> None:
    chain = Chain(
        (
            Hop(name="app", timeout_s=25.0),
            Hop(name="model", timeout_s=20.0, retries=2, backoff_s=5.0),
        )
    )
    inner = budgets(chain)[-1]
    assert inner.fits is False
    assert inner.started == 1
    assert inner.completed == 1
    assert inner.wasted == 2


def test_a_hop_with_no_retries_wastes_nothing_however_long_its_timeout() -> None:
    """The edge's 60s behind a client's 30s issues one attempt, not a wasted one."""
    chain = Chain((Hop(name="client", timeout_s=30.0), Hop(name="edge", timeout_s=60.0)))
    inner = budgets(chain)[-1]
    assert inner.wasted == 0
    assert inner.started == 1
    assert inner.completed == 0  # its own timeout can never fire


def test_the_published_pairing_wastes_no_attempts_until_somebody_adds_a_retry() -> None:
    assert sum(budget.wasted for budget in budgets(_published_chain())) == 0


def test_a_retry_that_fits_is_not_wasted() -> None:
    chain = Chain((Hop(name="app", timeout_s=45.0), Hop(name="model", timeout_s=20.0, retries=1)))
    inner = budgets(chain)[-1]
    assert inner.fits is True
    assert inner.wasted == 0


def test_backoff_counts_against_the_budget() -> None:
    chain = Chain((Hop(name="app", timeout_s=41.0), Hop(name="model", timeout_s=20.0, retries=1)))
    inner = budgets(chain)[-1]
    assert inner.needs_s == pytest.approx(40.0)
    chain = Chain(
        (
            Hop(name="app", timeout_s=41.0),
            Hop(name="model", timeout_s=20.0, retries=1, backoff_s=5.0),
        )
    )
    assert budgets(chain)[-1].fits is False


def test_the_outermost_hop_has_an_unbounded_allowance() -> None:
    outer = budgets(_published_chain())[0]
    assert outer.allowed_s == float("inf")
    assert outer.fits is True


# ---------------------------------------------------------------------------
# streaming


def test_the_four_frame_kinds() -> None:
    assert KINDS == ("metadata", "chunk", "done", "error")


def test_an_unknown_frame_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        Frame(kind="heartbeat", data={})


def test_sse_frames_are_data_lines_with_a_blank_line() -> None:
    text = render(Frame(kind="chunk", data={"chunk": "hi"}), "sse")
    assert text == 'data: {"chunk": "hi"}\n\n'


def test_ndjson_frames_are_one_line_each() -> None:
    text = render(Frame(kind="chunk", data={"chunk": "hi"}), "ndjson")
    assert text.endswith("\n") and "\n\n" not in text


def test_render_refuses_an_unknown_dialect() -> None:
    with pytest.raises(ValueError, match="dialect must be one of"):
        render(Frame(kind="chunk", data={}), "protobuf")


def test_every_dialect_round_trips_ordinary_frames() -> None:
    frames = (
        Frame(kind="metadata", data={"sources": ["a"], "chunks_used": 2}),
        Frame(kind="chunk", data={"chunk": "hello "}),
        Frame(kind="done", data={"done": True, "answer": "hello"}),
    )
    for dialect in ("sse", "ndjson"):
        assert survives(frames, dialect).rate == 1.0


def test_a_newline_inside_a_chunk_survives_json_escaping() -> None:
    frames = (Frame(kind="chunk", data={"chunk": "line one\nline two"}),)
    assert survives(frames, "sse").rate == 1.0


def test_the_raw_dialect_loses_everything_after_the_first_frame() -> None:
    frames = (
        Frame(kind="chunk", data={"chunk": "a"}),
        Frame(kind="chunk", data={"chunk": "b"}),
    )
    fidelity = survives(frames, "raw")
    assert fidelity.survived == 0
    assert fidelity.lost == (0, 1)


def test_parse_ignores_a_truncated_final_frame() -> None:
    body = 'data: {"chunk": "a"}\n\ndata: {"chunk": "b'
    assert len(parse(body, "sse")) == 1


def test_round_trip_recovers_kinds() -> None:
    frames = (Frame(kind="error", data={"error": "boom"}),)
    assert round_trip(frames, "sse")[0].kind == "error"


def test_only_event_stream_is_read_by_a_browser() -> None:
    assert browser_reads("text/event-stream") is True
    assert browser_reads("text/event-stream; charset=utf-8") is True
    assert browser_reads("text/plain") is False
    assert browser_reads("application/x-ndjson") is False


def test_a_done_frame_makes_the_end_decidable() -> None:
    frames = (Frame(kind="chunk", data={"chunk": "a"}), Frame(kind="done", data={"done": True}))
    result = terminated(frames, dialect="sse", chunk_terminated=True)
    assert result.decidable is True
    assert result.has_done is True


def test_chunked_framing_alone_does_not_make_it_decidable() -> None:
    frames = (Frame(kind="chunk", data={"chunk": "a"}),)
    result = terminated(frames, dialect="sse", chunk_terminated=True)
    assert result.decidable is False
    assert "chunked terminator" in result.reason


def test_a_stream_that_just_stops_says_so() -> None:
    frames = (Frame(kind="chunk", data={"chunk": "a"}),)
    result = terminated(frames, dialect="sse", chunk_terminated=False)
    assert result.decidable is False
    assert "just stops" in result.reason


def test_failing_before_the_response_object_is_a_500() -> None:
    result = commitment("handler")
    assert result.status == 500
    assert 500 in result.reachable


def test_failing_inside_the_generator_is_a_200_with_no_bytes() -> None:
    result = commitment("generator", bytes_sent=0)
    assert result.status == 200
    assert result.bytes_sent == 0
    assert result.reachable == (200,)


def test_the_code_is_committed_at_the_handler_return() -> None:
    assert "returned the response object" in commitment("response").committed_at


def test_commitment_refuses_an_unknown_stage() -> None:
    with pytest.raises(ValueError, match="stage must be one of"):
        commitment("middleware")


def test_the_cached_path_collapses_newlines() -> None:
    answer = "Step one.\nStep two.\nStep three."
    divergence = cache_divergence(answer)
    assert divergence.equal is False
    assert ("newline", 2) in divergence.lost


def test_the_cached_path_collapses_repeated_spaces() -> None:
    divergence = cache_divergence("a  b")
    assert divergence.equal is False
    assert ("repeated-space", 1) in divergence.lost


def test_a_single_line_answer_still_gains_a_trailing_space() -> None:
    divergence = cache_divergence("one two three")
    assert divergence.replayed == "one two three "
    assert divergence.equal is False


def test_replay_is_the_published_reassembly() -> None:
    assert replay("a b") == ("a ", "b ")


# ---------------------------------------------------------------------------
# workers


def test_one_worker_repeats_nothing() -> None:
    lifespan = Lifespan((Step(name="bot", singleton=True, cost_s=2.0),))
    result = per_worker(lifespan, 1)
    assert result.repeated == ()
    assert result.safe is True


def test_four_workers_start_four_bots() -> None:
    lifespan = Lifespan(
        (
            Step(name="bot", singleton=True, cost_s=2.0),
            Step(name="index", singleton=True, cost_s=1.0),
            Step(name="client", singleton=False, cost_s=0.1),
        )
    )
    result = per_worker(lifespan, 4)
    assert result.repeated == ("bot", "index")
    assert result.duplicated == 6
    assert result.wasted_s == pytest.approx(9.0)
    assert result.safe is False


def test_a_lifespan_of_non_singletons_is_safe_at_any_worker_count() -> None:
    lifespan = Lifespan((Step(name="client", singleton=False),))
    assert per_worker(lifespan, 16).safe is True


def test_per_worker_refuses_zero_workers() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        per_worker(Lifespan(()), 0)


# ---------------------------------------------------------------------------
# conformance


def test_there_are_twelve_scenarios_and_half_of_them_are_failures() -> None:
    assert len(SCENARIOS) == 12
    failing = [name for name in SCENARIOS if "down" in name or "error" in name or "strict" in name]
    assert len(failing) >= 6


def test_predict_refuses_an_unknown_scenario() -> None:
    with pytest.raises(KeyError, match="unknown scenario"):
        predict("readiness-sometimes")


def test_our_reading_says_the_published_probe_is_200_when_everything_is_down() -> None:
    assert predict("readiness-published-all-down").status == 200


def test_our_reading_says_a_strict_probe_can_fail() -> None:
    assert predict("readiness-strict-one-down").status == 503


def test_our_reading_says_a_generator_failure_is_still_a_200() -> None:
    early = predict("stream-early-error")
    assert early.status == 200
    assert early.frames == 0
    assert early.terminated is False


def test_our_reading_says_a_handler_failure_is_a_500() -> None:
    assert predict("stream-before-response").status == 500


def test_the_recording_agrees_with_our_reading_on_every_scenario() -> None:
    recorded = load_observations(DATA29 / "scenarios.json")
    report = conformance(tuple(predict(name) for name in SCENARIOS), recorded)
    assert report.total == 12
    assert report.disagreements == ()
    assert report.rate == 1.0


def test_the_recording_names_the_versions_it_was_taken_against() -> None:
    raw = json.loads((DATA29 / "scenarios.json").read_text(encoding="utf-8"))
    assert raw["versions"]["fastapi"]
    assert raw["versions"]["uvicorn"]
    assert raw["recorded"]


def test_the_recording_also_carries_the_annotation_pitfall() -> None:
    """A strict probe whose `Response` annotation cannot be resolved is a 422.

    Not one of the twelve scenarios, because it is a fact about the framework
    rather than about serving -- but a measured one, and the reason
    `_serve_app` imports FastAPI at module level.
    """
    raw = json.loads((DATA29 / "scenarios.json").read_text(encoding="utf-8"))
    assert raw["observations"]["readiness-strict-unresolvable"]["status"] == 422


def test_conformance_reports_the_field_that_disagreed() -> None:
    ours = (predict("readiness-strict-one-down"),)
    theirs = (predict("readiness-published-one-down"),)
    theirs = (
        type(theirs[0])(
            scenario="readiness-strict-one-down",
            status=200,
            media_type="application/json",
            chunked=False,
            terminated=True,
            frames=1,
        ),
    )
    report = conformance(ours, theirs)
    assert report.agree == 0
    assert report.disagreements[0][1] == "status"


def test_conformance_over_nothing_is_zero() -> None:
    assert conformance((), ()).rate == 0.0


def test_framework_version_is_a_string_either_way() -> None:
    assert isinstance(framework_version(), str)


@pytest.mark.skipif(not available(), reason="the `serve` extra is not installed")
def test_a_real_asgi_stack_agrees_with_our_reading() -> None:
    """The reason the extra exists. It started at 10 of 12."""
    live = observe()
    report = conformance(tuple(predict(name) for name in SCENARIOS), live)
    assert report.disagreements == (), report.describe()
    assert report.rate == 1.0


@pytest.mark.skipif(not available(), reason="the `serve` extra is not installed")
def test_observe_returns_one_observation_per_scenario() -> None:
    assert tuple(obs.scenario for obs in observe()) == SCENARIOS
