"""Which artifact the gate evaluated, who sees the canary, and what a stage costs."""

from __future__ import annotations

import fnmatch
import json
import subprocess
import sys
from pathlib import Path

import pytest

from fsllm.errors import ConfigError
from fsllm.rollout import (
    DESIGNS,
    PUBLISHED,
    REGISTRY,
    TOUCHED,
    UNITS,
    Bucketer,
    Change,
    Design,
    Recorded,
    RolloutRow,
    SaltedDigest,
    State,
    Suite,
    Traffic,
    compare_strategies,
    consistency,
    design_effect,
    detection,
    evaluate,
    gate_bill,
    glob_match,
    in_canary,
    load_history,
    mixed_sessions,
    mixed_share,
    peeking,
    power_at,
    price_ratio,
    replay,
    samples_needed,
    stage_power,
    switches,
    triggered,
)

# --- path filters ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("prompts/**", "prompts/a/b.txt", True),
        ("prompts/**", "prompts/x.txt", True),
        ("prompts/**", "promptsx/a", False),
        ("src/*", "src/a.py", True),
        ("src/*", "src/a/b.py", False),
        ("**/*.md", "docs/x/y.md", True),
        ("**/*.md", "README.md", True),
        ("src/?.py", "src/a.py", True),
        ("src/?.py", "src/ab.py", False),
    ],
)
def test_glob_match_follows_ci_path_filter_rules(pattern: str, path: str, matches: bool) -> None:
    assert glob_match(pattern, path) is matches


def test_fnmatch_would_let_a_star_cross_a_directory() -> None:
    """The reason glob_match exists: the standard library disagrees on one row."""
    assert fnmatch.fnmatch("src/a/b.py", "src/*")
    assert not glob_match("src/*", "src/a/b.py")


def test_triggered() -> None:
    assert triggered(["src/app.py"], ["prompts/**", "src/**"])
    assert not triggered(["README.md"], ["prompts/**", "src/**"])
    assert triggered(["README.md"], [])
    assert not triggered([], [])


# --- a small history ----------------------------------------------------------------------

GOOD = {"r0": True, "r1": True, "r2": False, "r3": False}
INITIAL = State(files={"v1.0": "r0"}, pointers={"production.txt": "v1.0", "PROMPT_VERSION": "v1.0"})
HISTORY = (
    Change("add-v1.1", "pr", paths=("prompts/support/v1.1.txt",), writes={"v1.1": "r1"}),
    Change("env-v1.1", "deploy", points={"PROMPT_VERSION": "v1.1"}),
    Change("add-v1.2", "pr", paths=("prompts/support/v1.2.txt",), writes={"v1.2": "r2"}),
    Change("env-v1.2", "deploy", points={"PROMPT_VERSION": "v1.2"}),
    Change("fix-readme", "pr", paths=("README.md",)),
    Change(
        "link-v1.2",
        "pr",
        paths=("prompts/support/production.txt",),
        points={"production.txt": "v1.2"},
    ),
    Change("refactor", "pr", paths=("src/app.py",)),
    Change("edit-in-place", "pr", paths=("prompts/support/v1.2.txt",), writes={"v1.2": "r3"}),
    Change("env-back", "deploy", points={"PROMPT_VERSION": "v1.1"}),
)


def test_state_applies_writes_and_pointer_moves() -> None:
    after = INITIAL.apply(HISTORY[0]).apply(HISTORY[1])
    assert after.release_at("PROMPT_VERSION") == "r1"
    assert after.release_at("production.txt") == "r0"
    with pytest.raises(ConfigError, match="no file"):
        INITIAL.apply(Change("bad", "deploy", points={"PROMPT_VERSION": "v9"}))
    with pytest.raises(ConfigError, match="not set"):
        INITIAL.release_at("CANARY_VERSION")


def test_change_and_design_validation() -> None:
    with pytest.raises(ConfigError, match="kind"):
        Change("x", "merge")
    with pytest.raises(ConfigError, match="gate must be"):
        Design("x", router="r", gate="vibes")
    with pytest.raises(ConfigError, match="gate_pointer"):
        Design("x", router="r", gate="pointer")


def test_published_gate_evaluates_the_symlink_while_traffic_reads_the_environment() -> None:
    before = INITIAL.apply(HISTORY[0])
    ev = evaluate(PUBLISHED, HISTORY[1], before, GOOD)
    assert not ev.triggered and ev.moved and ev.allowed
    state = before.apply(HISTORY[1])
    added = evaluate(PUBLISHED, HISTORY[2], state, GOOD)
    assert added.triggered and added.evaluated == ("r0",)
    assert not added.saw_served and added.allowed


def test_the_three_designs_over_one_history() -> None:
    published = replay(PUBLISHED, INITIAL, HISTORY, GOOD)
    touched = replay(TOUCHED, INITIAL, HISTORY, GOOD)
    registry = replay(REGISTRY, INITIAL, HISTORY, GOOD)

    assert published.exposed == ("env-v1.2",)
    assert published.blocked_harmless == ("link-v1.2", "refactor")
    assert (published.runs, published.blind) == (5, 1)

    assert touched.exposed == ("env-v1.2",)
    assert touched.blocked_harmless == ("add-v1.2", "link-v1.2")

    assert registry.exposed == () and registry.blocked_harmless == ()
    assert (registry.runs, registry.blind) == (4, 0)
    assert registry.score.kappa == 1.0
    assert published.score.kappa < registry.score.kappa
    assert "exposed 0" in registry.summarise()
    assert [d.name for d in DESIGNS] == ["published", "touched", "registry"]


def test_every_design_is_scored_over_the_same_truth() -> None:
    truths = {replay(d, INITIAL, HISTORY, GOOD).truth for d in DESIGNS}
    assert len(truths) == 1


def test_an_unlabelled_release_is_refused() -> None:
    with pytest.raises(ConfigError, match="no good/bad label"):
        evaluate(REGISTRY, Change("x", "pr", writes={"v1.0": "r9"}), INITIAL, GOOD)
    with pytest.raises(ValueError, match="no changes"):
        replay(REGISTRY, INITIAL, (), GOOD)


def _history_file(tmp_path: Path, **overrides: object) -> Path:
    payload: dict[str, object] = {
        "source": {"operations": "authored", "labels": "derived"},
        "initial": {"files": {"v1.0": "r0"}, "pointers": {"PROMPT_VERSION": "v1.0"}},
        "releases": {"r0": {"good": True}, "r1": {"good": False}},
        "changes": [
            {"id": "c1", "kind": "pr", "paths": ["prompts/v1.1.txt"], "writes": {"v1.1": "r1"}}
        ],
    }
    payload.update(overrides)
    path = tmp_path / "history.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_history_round_trips_and_refuses_undeclared_sources(tmp_path: Path) -> None:
    initial, changes, good, meta = load_history(_history_file(tmp_path))
    assert initial.release_at("PROMPT_VERSION") == "r0"
    assert changes[0].writes["v1.1"] == "r1" and good["r1"] is False
    assert meta["source"]["labels"] == "derived"
    with pytest.raises(ConfigError, match="source"):
        load_history(_history_file(tmp_path, source={"operations": "authored"}))
    dup = [{"id": "c1", "kind": "pr"}, {"id": "c1", "kind": "deploy"}]
    with pytest.raises(ConfigError, match="share an id"):
        load_history(_history_file(tmp_path, changes=dup))
    ghost = [{"id": "c1", "kind": "pr", "writes": {"v2": "r9"}}]
    with pytest.raises(ConfigError, match="unlabelled"):
        load_history(_history_file(tmp_path, changes=ghost))


# --- assignment ---------------------------------------------------------------------------


def test_salted_digest_is_stable_and_salted() -> None:
    a, b = SaltedDigest("exp-1"), SaltedDigest("exp-2")
    assert isinstance(a, Bucketer)
    assert a.bucket("user-7") == SaltedDigest("exp-1").bucket("user-7")
    assert 0 <= a.bucket("user-7") < a.buckets
    units = [f"user-{i}" for i in range(2000)]
    share = sum(in_canary(a, u, 0.05) for u in units) / len(units)
    assert 0.03 < share < 0.07
    overlap = sum(in_canary(a, u, 0.05) and in_canary(b, u, 0.05) for u in units)
    assert overlap < 20


def test_in_canary_validates_the_share() -> None:
    with pytest.raises(ValueError):
        in_canary(SaltedDigest("x"), "u", 1.5)
    assert not in_canary(SaltedDigest("x"), "u", 0.0)
    assert in_canary(SaltedDigest("x"), "u", 1.0)


def test_recorded_refuses_a_unit_it_never_saw() -> None:
    table = Recorded("seed-0", {"req-1": 3})
    assert table.bucket("req-1") == 3 and "seed-0" in table.name
    with pytest.raises(ConfigError, match="not recorded"):
        table.bucket("req-2")


def test_consistency_separates_the_reassuring_number_from_the_real_one() -> None:
    units = [f"req-{i}" for i in range(400)]
    a = Recorded("a", {u: i % 100 for i, u in enumerate(units)})
    b = Recorded("b", {u: (i * 37 + 11) % 100 for i, u in enumerate(units)})
    independent = consistency([a, b], units, 0.05)
    assert independent.consistent_rate > 0.85
    assert independent.canary_agreement < 0.2
    same = consistency([SaltedDigest("e")] * 3, units, 0.05)
    assert same.consistent_rate == 1.0 and same.canary_agreement == 1.0
    assert round(consistency([a, b], units, 0.05).expected_agreement, 3) == 0.026
    with pytest.raises(ValueError, match="two"):
        consistency([a], units, 0.05)
    with pytest.raises(ValueError, match="no units"):
        consistency([a, b], [], 0.05)


def test_python_hash_is_not_stable_across_processes() -> None:
    """The published bucketer, checked live: two interpreters, two assignments."""
    units = [f"req-{i}" for i in range(50)]
    script = (
        "import json, sys; print(json.dumps({u: hash(u) % 100 for u in json.loads(sys.argv[1])}))"
    )
    tables = []
    for seed in ("1", "2"):
        out = subprocess.run(
            [sys.executable, "-c", script, json.dumps(units)],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": seed},
        ).stdout
        tables.append(json.loads(out))
    assert tables[0] != tables[1]


def test_mixed_share_and_switches_closed_forms() -> None:
    assert mixed_share(0.05, 10) == 0.4013
    assert mixed_share(0.05, 1) == 0.0
    assert mixed_share(0.5, 10) == 0.998
    assert switches(0.05, 10) == 0.855
    assert switches(0.5, 1) == 0.0
    with pytest.raises(ValueError):
        mixed_share(0.05, 0)
    with pytest.raises(ValueError):
        switches(-0.1, 3)


def test_mixed_sessions_counts_what_one_function_did() -> None:
    sessions = {"s1": ["a", "b"], "s2": ["c", "d"]}
    table = Recorded("t", {"a": 1, "b": 90, "c": 80, "d": 70})
    assert mixed_sessions(table, sessions, 0.05) == 0.5
    with pytest.raises(ValueError):
        mixed_sessions(table, {}, 0.05)


def test_design_effect() -> None:
    assert design_effect(1, 0.9) == 1.0
    assert design_effect(8, 0.2) == 2.4
    with pytest.raises(ValueError):
        design_effect(0.5, 0.1)
    with pytest.raises(ValueError):
        design_effect(4, 1.5)
    assert UNITS == ("request", "session", "user")


# --- canary arithmetic -----------------------------------------------------------------------


def test_samples_needed() -> None:
    assert samples_needed(0.04, 0.08) == 435
    assert samples_needed(0.04, 0.05) > 10 * samples_needed(0.04, 0.08)
    assert samples_needed(0.04, 0.08, power=0.9) > 435
    with pytest.raises(ValueError, match="one-sided"):
        samples_needed(0.08, 0.04)
    with pytest.raises(ValueError):
        samples_needed(0.0, 0.1)
    with pytest.raises(ValueError):
        samples_needed(0.04, 0.08, alpha=1.0)


def test_power_at_is_monotone_and_hits_the_design_power() -> None:
    assert power_at(435, 0.04, 0.08) == pytest.approx(0.8, abs=0.005)
    assert power_at(100, 0.04, 0.08) < power_at(1000, 0.04, 0.08)
    with pytest.raises(ValueError):
        power_at(0, 0.04, 0.08)
    with pytest.raises(ValueError):
        power_at(10, 0.08, 0.04)


def test_harm_before_detection_does_not_depend_on_share_below_one_half() -> None:
    traffic = Traffic(1000, observed=0.05)
    small = detection(traffic, 0.01, 0.04, 0.08)
    medium = detection(traffic, 0.05, 0.04, 0.08)
    half = detection(traffic, 0.5, 0.04, 0.08)
    assert small.excess == medium.excess == half.excess == 348.0
    assert small.hours == pytest.approx(5 * medium.hours)
    large = detection(traffic, 0.8, 0.04, 0.08)
    assert large.bottleneck == "control" and large.excess > half.excess
    assert "extra failures" in medium.summarise()
    with pytest.raises(ValueError):
        detection(traffic, 1.0, 0.04, 0.08)


def test_correlated_units_cost_more_requests_for_the_same_samples() -> None:
    independent = detection(Traffic(1000, 0.05), 0.05, 0.04, 0.08)
    users = detection(Traffic(1000, 0.05, per_unit=8, icc=0.2), 0.05, 0.04, 0.08)
    assert users.hours == pytest.approx(independent.hours * 2.4)


def test_traffic_validation() -> None:
    with pytest.raises(ValueError):
        Traffic(0)
    with pytest.raises(ValueError):
        Traffic(10, observed=0.0)


def test_a_stage_on_a_clock_is_a_check_or_a_formality_depending_on_traffic() -> None:
    powers = [
        stage_power(Traffic(t, observed=0.05), 0.05, 24, 0.04, 0.08) for t in (100, 1000, 10000)
    ]
    assert powers == [0.0872, 0.2343, 0.8992]
    with pytest.raises(ValueError):
        stage_power(Traffic(100), 0.05, 0, 0.04, 0.08)
    with pytest.raises(ValueError):
        stage_power(Traffic(100), 0.0, 24, 0.04, 0.08)


def test_peeking_inflates_the_false_rollback_rate() -> None:
    once = peeking(1, 200, 0.04, trials=2000, seed=3)
    often = peeking(24, 20, 0.04, trials=2000, seed=3)
    assert abs(once.rate - 0.05) < 0.02
    assert often.rate > 3 * once.rate
    assert peeking(24, 20, 0.04, trials=500, seed=9) == peeking(24, 20, 0.04, trials=500, seed=9)
    assert "healthy releases" in often.summarise()
    for bad in (dict(looks=0), dict(per_look=0), dict(p0=0.0), dict(trials=0)):
        args: dict[str, object] = dict(looks=2, per_look=5, p0=0.1, trials=5)
        args.update(bad)
        with pytest.raises(ValueError):
            peeking(**args)  # type: ignore[arg-type]


# --- the gate bill -----------------------------------------------------------------------------


def test_gate_bill_on_both_paths() -> None:
    suite = Suite(200, calls_per_case=1.0, input_tokens=1500, output_tokens=200)
    haiku = gate_bill(suite, model="claude-haiku-4-5", runs=20)
    opus = gate_bill(suite, model="claude-opus-5", runs=20)
    local = gate_bill(suite, model="llama3.2:1b", runs=20, path="local")
    assert haiku.per_run_usd == 0.5 and haiku.total_usd == 10.0
    assert opus.per_run_usd == pytest.approx(5 * haiku.per_run_usd)
    assert local.total_usd == 0.0 and local.path == "local"
    assert "per run" in opus.summarise()
    with pytest.raises(ConfigError, match="no price"):
        gate_bill(suite, model="gpt-4o-mini", runs=1)
    with pytest.raises(ValueError):
        gate_bill(suite, model="claude-opus-5", runs=-1)
    with pytest.raises(ValueError):
        gate_bill(suite, model="claude-opus-5", runs=1, path="cloud")
    with pytest.raises(ValueError):
        Suite(0)
    with pytest.raises(ValueError):
        Suite(10, calls_per_case=0)
    assert Suite(40, 2.0).calls == 80


def test_the_ten_times_cheaper_judge_is_five_times_cheaper() -> None:
    assert price_ratio("claude-opus-5", "claude-haiku-4-5") == (5.0, 5.0)
    with pytest.raises(ConfigError):
        price_ratio("claude-opus-5", "gpt-4o")


# --- the ledger ----------------------------------------------------------------------------------


def test_ledger_refuses_to_average_across_assignment_units() -> None:
    request = RolloutRow(
        "request 5%", "request", 0.05, detection(Traffic(1000, 0.05), 0.05, 0.04, 0.08), 0.4013
    )
    user = RolloutRow(
        "user 5%",
        "user",
        0.05,
        detection(Traffic(1000, 0.05, per_unit=8, icc=0.2), 0.05, 0.04, 0.08),
        0.0,
        deff=2.4,
    )
    assert compare_strategies([request]).comparable() == ""
    ledger = compare_strategies([request, user])
    assert "assignment units" in ledger.comparable()
    table = ledger.table()
    assert "columns: hours=arithmetic" in table and "note:" in table
    assert compare_strategies([]).table() == "columns: -"
    with pytest.raises(ConfigError):
        RolloutRow("x", "tenant", 0.05, request.detection, 0.0)
    with pytest.raises(ConfigError):
        RolloutRow("x", "user", 0.05, request.detection, 0.0, mixed_source="guessed")


# --- the committed fixtures ----------------------------------------------------------------------

DATA30 = Path(__file__).resolve().parents[1] / "parts" / "part-30-llmops" / "data"


def test_the_committed_history_reproduces_its_hand_worked_answers() -> None:
    initial, changes, good, meta = load_history(DATA30 / "history.json")
    assert (len(changes), len(good)) == (29, 14)
    replays = {design.name: replay(design, initial, changes, good) for design in DESIGNS}
    for name, run in replays.items():
        assert list(run.exposed) == meta["expected"][name]["exposed"]
        assert list(run.blocked_harmless) == meta["expected"][name]["blocked_harmless"]
    assert replays["published"].score.kappa < 0.0
    assert replays["registry"].score.kappa == 1.0
    assert (replays["published"].runs, replays["published"].blind) == (17, 9)


def _recorded_tables(rows: dict[str, list[int]], units: list[str]) -> list[Recorded]:
    return [Recorded(name, dict(zip(units, table, strict=True))) for name, table in rows.items()]


def test_the_recorded_hash_tables_disagree_across_processes_and_workers() -> None:
    data = json.loads((DATA30 / "buckets.json").read_text(encoding="utf-8"))
    units = data["units"]
    across = consistency(_recorded_tables(data["processes"], units), units, 0.05)
    assert (across.consistent, across.ever, across.always) == (742, 258, 0)
    workers = data["workers"]
    assert workers["start_method"] == "spawn" and workers["workers_seen"] == 4
    inside = consistency(_recorded_tables(workers["tables"], units), units, 0.05)
    assert (inside.consistent, inside.ever, inside.always) == (810, 190, 0)
    assert data["seed_is_deterministic"] is True


def test_request_assignment_mixes_sessions_about_as_the_closed_form_says() -> None:
    data = json.loads((DATA30 / "buckets.json").read_text(encoding="utf-8"))
    units = data["units"]
    table = Recorded("seed-0", dict(zip(units, data["processes"]["seed-0"], strict=True)))
    sessions = {f"s{i}": units[i * 10 : (i + 1) * 10] for i in range(100)}
    assert mixed_sessions(table, sessions, 0.05) == 0.37
    assert mixed_share(0.05, 10) == 0.4013
