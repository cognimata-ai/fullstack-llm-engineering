"""Deployment: the image, the cold start, the policy, and the table."""

from __future__ import annotations

import json
import math
import pathlib

import pytest

from fsllm.deploy import (
    CLASSES,
    METRICS,
    MODES,
    Build,
    ColdShare,
    DeployRow,
    Mixture,
    Policy,
    Target,
    appears_in,
    boots_before,
    carried,
    cold_share,
    compare_targets,
    earns_its_keep,
    enters_at,
    floor_is_start,
    hardening,
    invalidates,
    load_builds,
    mixture_quantile,
    parse_dockerfile,
    poisson_cold_share,
    reacts_in,
    read_back,
    serves,
    ships_builder,
    signal,
    simulate,
    symmetric,
    thrash,
)
from fsllm.serve import ProbeConfig, ProbeSpec

DATA29 = pathlib.Path(__file__).resolve().parents[1] / "parts" / "part-29-serving" / "data"
DOCKERFILES = DATA29 / "dockerfiles"


def _df(name: str) -> str:
    return (DOCKERFILES / f"Dockerfile.{name}").read_text(encoding="utf-8")


def _arrivals() -> dict[str, object]:
    return json.loads((DATA29 / "arrivals.json").read_text(encoding="utf-8"))


def _traffic(name: str) -> list[float]:
    for row in _arrivals()["traffic"]:  # type: ignore[union-attr]
        if row["name"] == name:
            return [float(gap) for gap in row["gaps"]]
    raise KeyError(name)


SERVERLESS = Target(
    name="serverless", mode="scale-to-zero", boot_ms=1410.7, load_ms=0.0, idle_timeout_s=120.0
)


# ---------------------------------------------------------------------------
# parsing


def test_a_single_stage_file_has_one_stage() -> None:
    assert len(parse_dockerfile(_df("single")).stages) == 1


def test_a_two_stage_file_has_two() -> None:
    assert len(parse_dockerfile(_df("published")).stages) == 2


def test_stage_aliases_are_read() -> None:
    names = [stage.name for stage in parse_dockerfile(_df("hardened")).stages]
    assert names == ["base", "final"]


def test_the_final_stage_is_the_last_one() -> None:
    assert parse_dockerfile(_df("published")).final.base == "python:3.12-slim"


def test_comments_and_blank_lines_are_skipped() -> None:
    text = "# a comment\n\nFROM scratch\n\n# another\nRUN true\n"
    stage = parse_dockerfile(text).stages[0]
    assert [instruction.kind for instruction in stage.instructions] == ["FROM", "RUN"]


def test_continuations_are_joined() -> None:
    text = "FROM scratch\nRUN one \\\n    two \\\n    three\n"
    assert parse_dockerfile(text).stages[0].instructions[1].args == "one two three"


def test_a_file_with_no_from_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one FROM"):
        parse_dockerfile("RUN true\n")


def test_a_stage_can_be_found_by_name() -> None:
    dockerfile = parse_dockerfile(_df("hardened"))
    assert dockerfile.stage_named("base") is not None
    assert dockerfile.stage_named("missing") is None


def test_a_tagged_base_is_pinned() -> None:
    assert parse_dockerfile("FROM python:3.12-slim\n").stages[0].pinned is True


def test_a_bare_base_is_not_pinned() -> None:
    assert parse_dockerfile("FROM python\n").stages[0].pinned is False


def test_latest_is_not_a_pin() -> None:
    assert parse_dockerfile("FROM python:latest\n").stages[0].pinned is False


def test_a_digest_is_a_pin() -> None:
    assert parse_dockerfile("FROM python@sha256:abc\n").stages[0].pinned is True


def test_copy_sources_are_the_context_paths() -> None:
    instruction = (
        parse_dockerfile("FROM x\nCOPY pyproject.toml uv.lock ./\n").stages[0].instructions[1]
    )
    assert instruction.sources == ("pyproject.toml", "uv.lock")


def test_a_run_instruction_has_no_sources() -> None:
    assert parse_dockerfile("FROM x\nRUN true\n").stages[0].instructions[1].sources == ()


def test_from_stage_is_read_off_a_cross_stage_copy() -> None:
    instruction = (
        parse_dockerfile("FROM x AS b\nFROM y\nCOPY --from=b /a /a\n").stages[1].instructions[1]
    )
    assert instruction.from_stage == "b"


# ---------------------------------------------------------------------------
# what a multi-stage carries


def test_the_published_shape_copies_the_whole_working_tree() -> None:
    carries = carried(parse_dockerfile(_df("published")))
    assert len(carries) == 1
    assert carries[0].source == "/app"
    assert carries[0].whole_stage is True


def test_the_hardened_shape_copies_only_the_environment() -> None:
    carries = carried(parse_dockerfile(_df("hardened")))
    assert carries[0].source == "/app/.venv"
    assert carries[0].whole_stage is False


def test_a_single_stage_carries_nothing_across() -> None:
    assert carried(parse_dockerfile(_df("single"))) == ()


def test_a_single_stage_ships_its_builder() -> None:
    assert ships_builder(parse_dockerfile(_df("single"))) is True


def test_a_two_stage_build_onto_slim_does_not() -> None:
    assert ships_builder(parse_dockerfile(_df("published"))) is False
    assert ships_builder(parse_dockerfile(_df("hardened"))) is False


# ---------------------------------------------------------------------------
# hardening


def test_the_published_shape_runs_as_root_with_no_health_check() -> None:
    report = hardening(parse_dockerfile(_df("published")))
    assert report.user == "root"
    assert report.healthcheck is False
    assert report.clean is False


def test_the_hardened_shape_declares_all_four() -> None:
    report = hardening(parse_dockerfile(_df("hardened")))
    assert report.user == "10001"
    assert report.healthcheck is True
    assert report.unpinned == ()
    assert report.clean is True


def test_a_version_arg_with_a_default_is_recorded() -> None:
    report = hardening(parse_dockerfile(_df("published")))
    assert "VERSION" in report.build_args


def test_healthcheck_none_does_not_count_as_one() -> None:
    text = "FROM python:3.12-slim\nHEALTHCHECK NONE\n"
    assert hardening(parse_dockerfile(text)).healthcheck is False


def test_an_unpinned_base_is_named() -> None:
    text = "FROM python\nUSER 1000\nHEALTHCHECK CMD true\n"
    assert hardening(parse_dockerfile(text)).unpinned == ("python",)


# ---------------------------------------------------------------------------
# cache invalidation


def test_a_source_edit_leaves_the_dependency_install_cached() -> None:
    result = invalidates(parse_dockerfile(_df("hardened")), "src/app.py")
    assert not any("uv sync" in step for step in result.rebuilt)
    assert any("uv sync" in step for step in result.cached)


def test_a_lockfile_edit_rebuilds_the_dependency_install() -> None:
    result = invalidates(parse_dockerfile(_df("hardened")), "uv.lock")
    assert any("uv sync" in step for step in result.rebuilt)


def test_a_lockfile_edit_costs_more_than_a_source_edit() -> None:
    dockerfile = parse_dockerfile(_df("hardened"))
    assert len(invalidates(dockerfile, "uv.lock").rebuilt) > len(
        invalidates(dockerfile, "src/app.py").rebuilt
    )


def test_a_dirty_builder_stage_dirties_the_copy_that_reads_it() -> None:
    result = invalidates(parse_dockerfile(_df("hardened")), "uv.lock")
    assert any("COPY --from=base" in step for step in result.rebuilt)


def test_a_source_edit_does_not_dirty_the_builder_in_the_hardened_shape() -> None:
    result = invalidates(parse_dockerfile(_df("hardened")), "src/app.py")
    assert not any(step.startswith("base:") for step in result.rebuilt)


def test_an_edit_to_nothing_in_the_context_rebuilds_nothing() -> None:
    result = invalidates(parse_dockerfile(_df("hardened")), "README.md")
    assert result.rebuilt == ()
    assert result.first == ""
    assert result.ratio == 0.0


def test_the_first_instruction_to_see_a_change_is_named() -> None:
    result = invalidates(parse_dockerfile(_df("hardened")), "src/app.py")
    assert result.first.startswith("final:COPY src")


def test_copying_the_whole_context_is_dirtied_by_anything() -> None:
    text = "FROM python:3.12-slim\nCOPY . /app\nRUN true\n"
    assert len(invalidates(parse_dockerfile(text), "anything/at/all.txt").rebuilt) == 2


def test_putting_the_source_copy_first_invalidates_the_install() -> None:
    text = "FROM python:3.12-slim\nCOPY src /app/src\nCOPY uv.lock ./\nRUN uv sync\n"
    result = invalidates(parse_dockerfile(text), "src/app.py")
    assert any("uv sync" in step for step in result.rebuilt)


# ---------------------------------------------------------------------------
# recorded builds


def test_the_recording_carries_its_own_provenance() -> None:
    meta, _ = load_builds(DATA29 / "builds.json")
    assert meta["recorded"]
    assert meta["docker"]
    assert meta["machine"]


def test_three_variants_were_built() -> None:
    _, builds = load_builds(DATA29 / "builds.json")
    assert set(builds) == {"single", "published", "hardened"}


def test_the_second_stage_is_worth_most_of_a_gigabyte() -> None:
    _, builds = load_builds(DATA29 / "builds.json")
    keep = earns_its_keep(builds["single"], builds["published"])
    assert keep.factor > 7.0
    assert keep.saved_bytes > 900_000_000


def test_tidying_inside_the_second_stage_is_worth_almost_nothing() -> None:
    _, builds = load_builds(DATA29 / "builds.json")
    keep = earns_its_keep(builds["published"], builds["hardened"])
    assert abs(keep.share) < 0.001
    assert "not bytes" in keep.verdict


def test_the_hardened_image_is_not_smaller_by_having_fewer_layers() -> None:
    _, builds = load_builds(DATA29 / "builds.json")
    assert builds["hardened"].layers > builds["published"].layers
    assert builds["hardened"].bytes < builds["published"].bytes


def test_only_the_hardened_image_drops_root() -> None:
    _, builds = load_builds(DATA29 / "builds.json")
    assert builds["published"].user == "root"
    assert builds["hardened"].user == "10001"


def test_only_the_hardened_image_declares_a_health_check() -> None:
    _, builds = load_builds(DATA29 / "builds.json")
    assert builds["published"].healthcheck is False
    assert builds["hardened"].healthcheck is True


def test_the_version_argument_default_ships_unchanged() -> None:
    raw = json.loads((DATA29 / "builds.json").read_text(encoding="utf-8"))
    assert raw["version_arg"]["default"] == "0.1.0"
    assert raw["version_arg"]["overridden"] == "1.2.3"


def test_the_venv_records_an_interpreter_the_image_does_not_run() -> None:
    raw = json.loads((DATA29 / "builds.json").read_text(encoding="utf-8"))
    assert raw["interpreter"]["venv_records"] != raw["interpreter"]["image_runs"]


def test_a_growing_image_is_reported_as_a_cost() -> None:
    small = Build(name="small", bytes=100, layers=1, user="root", healthcheck=False)
    big = Build(name="big", bytes=150, layers=1, user="root", healthcheck=False)
    keep = earns_its_keep(small, big)
    assert keep.saved_bytes == -50
    assert "costs" in keep.verdict


def test_megabytes_is_a_convenience_not_a_different_number() -> None:
    assert (
        Build(name="x", bytes=1_500_000, layers=1, user="root", healthcheck=False).megabytes == 1.5
    )


# ---------------------------------------------------------------------------
# modes and cold starts


def test_the_three_modes() -> None:
    assert MODES == ("always-on", "scale-to-zero", "per-request")


def test_an_always_on_target_needs_an_instance() -> None:
    with pytest.raises(ValueError, match="min_instances"):
        Target(name="x", mode="always-on", boot_ms=1.0, min_instances=0)


def test_a_scale_to_zero_target_needs_an_idle_timeout() -> None:
    with pytest.raises(ValueError, match="idle_timeout_s"):
        Target(name="x", mode="scale-to-zero", boot_ms=1.0)


def test_an_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        Target(name="x", mode="warm", boot_ms=1.0)


def test_a_cold_request_pays_boot_plus_load() -> None:
    target = Target(name="x", mode="per-request", boot_ms=1000.0, load_ms=45_000.0)
    assert target.cold_ms == 46_000.0


def test_an_always_on_target_pays_no_cold_starts() -> None:
    target = Target(name="x", mode="always-on", boot_ms=1.0, min_instances=1)
    assert cold_share(target, _traffic("smooth")).share == 0.0


def test_a_per_request_target_pays_one_every_time() -> None:
    target = Target(name="x", mode="per-request", boot_ms=1.0)
    assert cold_share(target, _traffic("smooth")).share == 1.0


def test_the_same_mean_rate_arranged_in_bursts_pays_more() -> None:
    smooth = cold_share(SERVERLESS, _traffic("smooth"))
    bursty = cold_share(SERVERLESS, _traffic("bursty"))
    assert bursty.share > smooth.share * 1.5


def test_the_two_shapes_really_do_have_the_same_mean_gap() -> None:
    smooth, bursty = _traffic("smooth"), _traffic("bursty")
    assert len(smooth) == len(bursty)
    assert abs(sum(smooth) / len(smooth) - sum(bursty) / len(bursty)) < 0.05


def test_the_poisson_model_understates_the_bursty_shape() -> None:
    modelled = poisson_cold_share(1.0 / 40.0, 120.0)
    assert modelled < cold_share(SERVERLESS, _traffic("bursty")).share


def test_the_poisson_model_is_exp_minus_three_at_three_timeouts() -> None:
    assert poisson_cold_share(1.0 / 40.0, 120.0) == pytest.approx(math.exp(-3.0))


def test_a_real_dense_session_never_goes_cold() -> None:
    assert cold_share(SERVERLESS, _traffic("session")).share == 0.0


def test_poisson_refuses_negative_inputs() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        poisson_cold_share(-1.0, 10.0)


def test_a_measured_share_says_it_was_measured() -> None:
    assert cold_share(SERVERLESS, _traffic("smooth")).source == "measured"


# ---------------------------------------------------------------------------
# the mixture


def test_a_cold_share_enters_at_one_minus_itself() -> None:
    assert enters_at(0.05) == pytest.approx(0.95)


def test_enters_at_refuses_a_share_outside_zero_to_one() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        enters_at(1.5)


def test_the_modelled_share_hides_from_p95_and_the_measured_one_does_not() -> None:
    """The whole finding, and the two numbers are one percentage point apart."""
    modelled = appears_in(poisson_cold_share(1.0 / 40.0, 120.0))
    measured = appears_in(cold_share(SERVERLESS, _traffic("smooth")).share)
    assert 0.95 in modelled.hidden
    assert 0.95 in measured.visible


def test_a_p99_sees_a_cold_start_the_p95_misses() -> None:
    appearance = appears_in(0.02)
    assert appearance.visible == (0.99,)
    assert 0.95 in appearance.hidden


def test_a_visible_percentile_still_needs_the_observations() -> None:
    appearance = appears_in(0.02)
    assert appearance.needed[0.99] == 100


def test_a_zero_share_is_visible_to_nothing() -> None:
    assert appears_in(0.0).visible == ()


def test_a_mixture_needs_a_population() -> None:
    with pytest.raises(ValueError, match="at least one population"):
        Mixture(warm=(), cold=(), share=0.5)


def test_a_mixture_refuses_a_share_outside_zero_to_one() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Mixture(warm=(1.0,), cold=(2.0,), share=2.0)


def test_a_mixture_with_no_cold_is_the_warm_quantile() -> None:
    mixture = Mixture(warm=(1.0, 2.0, 3.0, 4.0), cold=(), share=0.0)
    assert mixture_quantile(mixture, 0.5) == 2.0


def test_a_five_per_cent_cold_share_is_invisible_at_p90() -> None:
    warm = tuple(float(value) for value in range(1, 101))
    cold = (5000.0,) * 100
    mixture = Mixture(warm=warm, cold=cold, share=0.05)
    assert mixture_quantile(mixture, 0.90) < 200.0


def test_the_same_mixture_is_all_cold_at_p99() -> None:
    warm = tuple(float(value) for value in range(1, 101))
    cold = (5000.0,) * 100
    mixture = Mixture(warm=warm, cold=cold, share=0.05)
    assert mixture_quantile(mixture, 0.99) == 5000.0


def test_mixture_quantile_refuses_an_impossible_quantile() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        mixture_quantile(Mixture(warm=(1.0,), cold=(2.0,), share=0.5), 1.5)


# ---------------------------------------------------------------------------
# the boot probe


def test_a_thirty_second_liveness_probe_kills_a_ninety_second_boot() -> None:
    config = ProbeConfig(spec=ProbeSpec(kind="liveness"), period_s=10.0, failure_threshold=3)
    result = boots_before(config, 90_000.0)
    assert result.survives is False
    assert result.margin_s == -60.0


def test_a_startup_probe_with_room_survives() -> None:
    config = ProbeConfig(spec=ProbeSpec(kind="startup"), period_s=10.0, failure_threshold=30)
    assert boots_before(config, 90_000.0).survives is True


# ---------------------------------------------------------------------------
# the policy


def test_the_five_metrics() -> None:
    assert "invocations-per-instance" in METRICS
    assert "tokens-per-instance" in METRICS


def test_an_unknown_metric_is_refused() -> None:
    with pytest.raises(ValueError, match="metric must be one of"):
        Policy(metric="vibes", target_value=1.0)


def test_a_policy_needs_a_positive_target() -> None:
    with pytest.raises(ValueError, match="target_value must be positive"):
        Policy(metric="concurrency", target_value=0.0)


def test_a_policy_needs_sane_capacity_bounds() -> None:
    with pytest.raises(ValueError, match="capacity bounds"):
        Policy(metric="concurrency", target_value=1.0, min_capacity=5, max_capacity=2)


def test_the_applied_target_is_not_the_configured_one() -> None:
    policy = Policy(metric="invocations-per-instance", target_value=4.0, adjustment=1.0)
    assert policy.target_value == 4.0
    assert policy.applied_target == 5.0


def test_reading_the_policy_back_finds_the_adjustment() -> None:
    policy = Policy(metric="invocations-per-instance", target_value=4.0, adjustment=1.0)
    drifts = read_back(policy, {"target_value": 5.0})
    assert drifts[0].agrees is False
    assert drifts[0].configured == 4.0
    assert drifts[0].applied == 5.0


def test_a_policy_with_no_adjustment_reads_back_clean() -> None:
    policy = Policy(metric="concurrency", target_value=4.0)
    assert all(drift.agrees for drift in read_back(policy, {"target_value": 4.0}))


def test_read_back_ignores_fields_the_service_did_not_report() -> None:
    policy = Policy(metric="concurrency", target_value=4.0)
    assert read_back(policy, {}) == ()


def test_equal_cooldowns_are_symmetric() -> None:
    assert symmetric(Policy(metric="concurrency", target_value=1.0)) is True


def test_a_fast_scale_out_is_not_symmetric() -> None:
    policy = Policy(
        metric="concurrency", target_value=1.0, scale_out_cooldown_s=30.0, scale_in_cooldown_s=300.0
    )
    assert symmetric(policy) is False


def test_a_floor_taken_from_the_initial_count_is_named() -> None:
    assert floor_is_start(Policy(metric="concurrency", target_value=1.0, min_capacity=1), 1) is True


def test_a_deliberate_floor_is_not() -> None:
    policy = Policy(metric="concurrency", target_value=1.0, min_capacity=0, max_capacity=6)
    assert floor_is_start(policy, 1) is False


def test_the_published_defaults_take_nearly_eight_minutes_to_add_an_instance() -> None:
    policy = Policy(metric="invocations-per-instance", target_value=4.0)
    reaction = reacts_in(policy, boot_s=90.0)
    assert reaction.alarm_s == 180.0
    assert reaction.total_s == 470.0


def test_a_burst_shorter_than_the_reaction_is_not_served_by_it() -> None:
    reaction = reacts_in(Policy(metric="concurrency", target_value=4.0), boot_s=90.0)
    assert serves(reaction, 60.0) is False
    assert serves(reaction, 600.0) is True


def test_reacts_in_refuses_nonsense() -> None:
    with pytest.raises(ValueError, match="datapoints"):
        reacts_in(Policy(metric="concurrency", target_value=1.0), boot_s=1.0, datapoints=0)


def test_a_counting_metric_observes_none_of_the_work() -> None:
    work = [float(value) for value in _arrivals()["work"]["values"]]  # type: ignore[index]
    result = signal("invocations-per-instance", work)
    assert result.blind is True
    assert result.observed_cv == 0.0
    assert result.cv > 1.0


def test_a_token_metric_observes_all_of_it() -> None:
    work = [float(value) for value in _arrivals()["work"]["values"]]  # type: ignore[index]
    result = signal("tokens-per-instance", work)
    assert result.blind is False
    assert result.observed_cv == result.cv


def test_the_workload_really_does_vary_by_more_than_ten_times() -> None:
    work = [float(value) for value in _arrivals()["work"]["values"]]  # type: ignore[index]
    assert signal("concurrency", work).spread > 10.0


def test_signal_needs_a_call() -> None:
    with pytest.raises(ValueError, match="at least one call"):
        signal("concurrency", [])


def test_signal_refuses_an_unknown_metric() -> None:
    with pytest.raises(ValueError, match="metric must be one of"):
        signal("vibes", [1.0])


# ---------------------------------------------------------------------------
# the simulation


def _burst(name: str) -> tuple[list[int], float]:
    for row in _arrivals()["bursts"]:  # type: ignore[union-attr]
        if row["name"] == name:
            return [int(value) for value in row["arrivals"]], float(row["step_s"])
    raise KeyError(name)


def test_the_capacity_for_a_flash_burst_arrives_after_it_is_over() -> None:
    arrivals, step = _burst("flash")
    policy = Policy(metric="invocations-per-instance", target_value=4.0, adjustment=1.0)
    result = simulate(policy, arrivals, service_s=2.0, boot_s=90.0, step_s=step)
    burst_ends_at = 12 * step
    assert result.first_scale_s is not None
    assert result.first_scale_s > burst_ends_at


def test_a_flash_burst_sheds_requests_despite_the_policy() -> None:
    arrivals, step = _burst("flash")
    policy = Policy(metric="invocations-per-instance", target_value=4.0, adjustment=1.0)
    assert simulate(policy, arrivals, service_s=2.0, boot_s=90.0, step_s=step).shed > 0


def test_a_sustained_burst_is_eventually_served() -> None:
    arrivals, step = _burst("sustained")
    policy = Policy(metric="invocations-per-instance", target_value=4.0, adjustment=1.0)
    result = simulate(policy, arrivals, service_s=2.0, boot_s=90.0, step_s=step)
    assert result.served > result.shed


def test_capacity_never_exceeds_the_ceiling() -> None:
    arrivals, step = _burst("sustained")
    policy = Policy(metric="concurrency", target_value=4.0, max_capacity=6)
    assert simulate(policy, arrivals, service_s=2.0, boot_s=30.0, step_s=step).peak_capacity <= 6


def test_capacity_never_falls_below_the_floor() -> None:
    arrivals, step = _burst("sawtooth")
    policy = Policy(metric="concurrency", target_value=4.0, min_capacity=2, max_capacity=8)
    result = simulate(policy, arrivals, service_s=2.0, boot_s=10.0, step_s=step)
    assert min(tick.capacity for tick in result.ticks) >= 2


def test_a_quiet_workload_never_scales() -> None:
    policy = Policy(metric="concurrency", target_value=4.0, max_capacity=6)
    result = simulate(policy, [0] * 60, service_s=1.0, boot_s=10.0)
    assert result.first_scale_s is None
    assert result.shed == 0


def test_a_zero_boot_time_still_waits_out_the_cooldown() -> None:
    arrivals, step = _burst("sustained")
    policy = Policy(metric="concurrency", target_value=4.0, scale_out_cooldown_s=200.0)
    result = simulate(policy, arrivals, service_s=2.0, boot_s=0.0, step_s=step)
    assert result.first_scale_s is not None
    assert result.first_scale_s >= 180.0


def test_simulate_refuses_a_non_positive_service_time() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        simulate(Policy(metric="concurrency", target_value=1.0), [1], service_s=0.0, boot_s=1.0)


def test_a_monotone_ramp_does_not_thrash() -> None:
    policy = Policy(metric="concurrency", target_value=4.0, max_capacity=8)
    result = simulate(policy, list(range(0, 60)), service_s=2.0, boot_s=10.0)
    assert thrash(result) <= 1


def test_thrash_over_an_empty_simulation_is_zero() -> None:
    policy = Policy(metric="concurrency", target_value=1.0)
    assert thrash(simulate(policy, [], service_s=1.0, boot_s=1.0)) == 0


# ---------------------------------------------------------------------------
# the table


def test_three_column_classes() -> None:
    assert CLASSES == ("arithmetic", "measured", "modelled")


def _row(name: str, mode: str, source: str, share: float, load_ms: float = 0.0) -> DeployRow:
    return DeployRow(
        target=name,
        mode=mode,
        serve_ms=1.78,
        boot_ms=1410.7,
        load_ms=load_ms,
        cold=ColdShare(mode=mode, n=400, cold=int(share * 400), share=share, source=source),
        n=300,
    )


def test_a_row_says_which_column_is_which() -> None:
    row = _row("container", "scale-to-zero", "measured", 0.06)
    assert row.classes["serve_ms"] == "measured"
    assert row.classes["load_ms"] == "modelled"
    assert row.classes["cold_share"] == "measured"


def test_the_expected_cost_amortises_the_cold_start() -> None:
    row = _row("container", "scale-to-zero", "measured", 0.10)
    assert row.expected_ms == pytest.approx(1.78 + 0.10 * 1410.7, abs=0.01)


def test_a_warm_row_costs_only_its_serve_time() -> None:
    row = _row("always-on", "always-on", "measured", 0.0)
    assert row.expected_ms == pytest.approx(1.78)


def test_a_ledger_of_one_provenance_has_no_refusal() -> None:
    ledger = compare_targets([_row("a", "always-on", "measured", 0.0)])
    assert ledger.comparable() == ""


def test_a_ledger_mixing_measured_and_modelled_refuses() -> None:
    ledger = compare_targets(
        [
            _row("a", "scale-to-zero", "measured", 0.06),
            _row("b", "scale-to-zero", "modelled", 0.05),
        ]
    )
    refusal = ledger.comparable()
    assert "do not average" in refusal
    assert "measured" in refusal and "modelled" in refusal


def test_the_refusal_is_a_string_not_an_exception() -> None:
    ledger = compare_targets(
        [
            _row("a", "scale-to-zero", "measured", 0.06),
            _row("b", "scale-to-zero", "modelled", 0.05),
        ]
    )
    assert isinstance(ledger.comparable(), str)
    assert "note:" in ledger.table()


def test_the_table_names_its_column_classes() -> None:
    table = compare_targets([_row("a", "always-on", "measured", 0.0)]).table()
    assert "columns:" in table
    assert "load_ms=modelled" in table
