"""The grader for exercise 30.

Every check takes its facts as arguments. No network, no clock, no subprocess, no
model, and nothing reads the real environment -- a release is a mapping, a
registry is a list of events, and a canary is five numbers.
"""

from __future__ import annotations

import hashlib
from types import ModuleType

import pytest
from fixtures import PUBLISHED, REGISTRY, TOUCHED, Change, Event, Score, State

# --- group one: what a version is ----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "via", "state"),
    [
        ("prompts/customer-service/production.txt", "symlink", "floating"),
        ("prompts/customer-service/v2.0.txt", "file", "labelled"),
        ("prompts/customer-service/production.txt", "file", "floating"),
        ("v2.0", "env", "floating"),
        ("release/2026-q3", "branch", "floating"),
        ("select * from documents", "live", "floating"),
        ("claude-haiku-4-5-20251001", "literal", "pinned"),
        ("claude-opus-4-5@20251101", "literal", "pinned"),
        ("claude-opus-5", "literal", "labelled"),
        ("llama3.2:1b", "tag", "labelled"),
        ("llama3.2", "tag", "floating"),
        ("ecr.example/zenml-rlwlcs:latest", "tag", "floating"),
        ("registry.local:5000/app", "tag", "floating"),
        ("mlabonne/llmtwin", "repo", "floating"),
        ("mlabonne/llmtwin@" + "a" * 40, "repo", "pinned"),
        ("mlabonne/llmtwin@main", "repo", "floating"),
        ("mlabonne/llmtwin@v1.2", "repo", "labelled"),
        ("b" * 40, "literal", "pinned"),
        ("sha256:" + "c" * 64, "literal", "pinned"),
        ("c" * 64, "literal", "pinned"),
        ("python@sha256:" + "d" * 64, "tag", "pinned"),
        ("sha256:" + "e" * 64, "symlink", "floating"),
        ("mcp>=2.0", "range", "floating"),
        ("mcp>=2.0,<3", "range", "floating"),
        ("fastapi==0.141.1", "range", "pinned"),
        ("champion", "literal", "floating"),
        ("0.1.0", "literal", "labelled"),
    ],
)
def test_pin_state(ex: ModuleType, value: str, via: str, state: str) -> None:
    assert ex.pin_state(value, via) == state


def test_pin_state_defaults_to_a_literal(ex: ModuleType) -> None:
    assert ex.pin_state("claude-haiku-4-5-20251001") == "pinned"
    assert ex.pin_state("production") == "floating"


def test_release_id_is_a_sha256_of_the_canonical_components(ex: ModuleType) -> None:
    components = {"prompt": "sha256:" + "a" * 64, "model": "claude-opus-5"}
    assert (
        ex.release_id(components)
        == "sha256:80b14d3b52864101e9f72132718797318e331e764cbbf2caeef7c8d095d97c25"
    )


def test_release_id_ignores_insertion_order(ex: ModuleType) -> None:
    assert ex.release_id({"x": "1", "y": "2"}) == ex.release_id({"y": "2", "x": "1"})
    assert (
        ex.release_id({"y": "2", "x": "1"})
        == "sha256:77598779b16c57b6ba515c7700a023b2566abdfb829e8e32c600b3d7037498ca"
    )


def test_release_id_moves_with_any_component(ex: ModuleType) -> None:
    assert ex.release_id({"x": "1"}) != ex.release_id({"x": "2"})
    assert ex.release_id({"x": "1"}) != ex.release_id({"x": "1", "y": "1"})


def test_changed_components(ex: ModuleType) -> None:
    before = {"a": "1", "b": "2", "c": "3"}
    after = {"b": "20", "c": "3", "d": "4"}
    assert ex.changed_components(before, after) == ("a", "b", "d")


def test_changed_components_of_identical_releases_is_empty(ex: ModuleType) -> None:
    assert ex.changed_components({"a": "1"}, {"a": "1"}) == ()


def test_changed_components_is_sorted(ex: ModuleType) -> None:
    assert ex.changed_components({"z": "1", "a": "1"}, {"z": "2", "a": "2"}) == ("a", "z")


# --- group two: the log ------------------------------------------------------------------------

LOG = (
    Event("register", "A", verdict="pass"),
    Event("register", "B", verdict="pass"),
    Event("register", "C", verdict="pass"),
    Event("promote", "A", "production", "", "pass"),
    Event("promote", "B", "production", "A", "pass"),
    Event("rollback", "A", "production", "B"),
    Event("promote", "C", "production", "A", "pass"),
)
AGAIN = (*LOG, Event("rollback", "A", "production", "C"))


def test_resolve(ex: ModuleType) -> None:
    assert ex.resolve(LOG, "production") == "C"
    assert ex.resolve(AGAIN, "production") == "A"


def test_resolve_an_unset_alias(ex: ModuleType) -> None:
    assert ex.resolve(LOG, "staging") is None
    assert ex.resolve(LOG[:3], "production") is None


def test_revoked(ex: ModuleType) -> None:
    assert ex.revoked(LOG, "production") == frozenset({"B"})
    assert ex.revoked(AGAIN, "production") == frozenset({"B", "C"})


def test_re_promotion_clears_a_revocation(ex: ModuleType) -> None:
    log = (*AGAIN, Event("promote", "B", "production", "A", "pass"))
    assert ex.revoked(log, "production") == frozenset({"C"})


def test_revoked_is_per_alias(ex: ModuleType) -> None:
    assert ex.revoked(LOG, "staging") == frozenset()


def test_rollback_target_is_the_pointers_previous_value(ex: ModuleType) -> None:
    assert ex.rollback_target(LOG, "production") == "A"


def test_rollback_target_skips_revoked_releases(ex: ModuleType) -> None:
    assert ex.rollback_target(AGAIN, "production") is None


def test_rollback_target_of_a_simple_history(ex: ModuleType) -> None:
    log = (
        Event("promote", "A", "production"),
        Event("promote", "B", "production", "A"),
        Event("promote", "C", "production", "B"),
    )
    assert ex.rollback_target(log, "production") == "B"
    assert ex.rollback_target(log, "staging") is None


def test_numeric_previous_resurrects_the_revoked_release(ex: ModuleType) -> None:
    labels = ["v2.0", "v2.1", "v2.2"]
    assert ex.numeric_previous(labels, "v2.2") == "v2.1"


def test_numeric_previous_orders_by_number_not_text(ex: ModuleType) -> None:
    assert ex.numeric_previous(["v2.9", "v2.10", "v2.8"], "v2.10") == "v2.9"


def test_numeric_previous_at_the_bottom(ex: ModuleType) -> None:
    assert ex.numeric_previous(["v1.0", "v1.1"], "v1.0") is None


def test_known_good(ex: ModuleType) -> None:
    assert ex.known_good(LOG, "production") == "C"
    assert ex.known_good(AGAIN, "production") == "A"


def test_known_good_needs_a_recorded_pass(ex: ModuleType) -> None:
    log = (
        Event("promote", "A", "production", "", "pass"),
        Event("promote", "B", "production", "A"),
    )
    assert ex.known_good(log, "production") == "A"
    assert ex.known_good((Event("promote", "A", "production"),), "production") is None


# --- group three: combinations, state and comparable scores -------------------------------------


def test_deployable_count(ex: ModuleType) -> None:
    assert ex.deployable_count({"prompt": 3, "kb": 3}) == 9
    assert ex.deployable_count({"prompt": 3, "kb": 3, "tools": 3, "model": 3}) == 81


def test_deployable_count_refuses_nonsense(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.deployable_count({})
    with pytest.raises(ValueError):
        ex.deployable_count({"prompt": 0})


CURRENT = {"prompt": "p2", "corpus": "c2", "model": "m-new"}
TARGET = {"prompt": "p1", "corpus": "c1", "model": "m-old"}


def test_rollback_blockers_separate_pointers_from_state(ex: ModuleType) -> None:
    blockers = ex.rollback_blockers(
        CURRENT,
        TARGET,
        retained=[],
        retired=["m-old"],
        state={"memory": 212, "sessions": 40, "side-effects": 0},
    )
    assert blockers == ("corpus", "memory", "model", "sessions")


def test_rollback_blockers_clear_when_everything_was_kept(ex: ModuleType) -> None:
    assert ex.rollback_blockers(CURRENT, TARGET, retained=["c1"]) == ()


def test_a_pointer_component_never_blocks(ex: ModuleType) -> None:
    assert (
        ex.rollback_blockers({"prompt": "a", "tools": "t1"}, {"prompt": "b", "tools": "t0"}) == ()
    )


def test_added_and_removed_components_do_not_block(ex: ModuleType) -> None:
    assert ex.rollback_blockers({"index": "i1"}, {"judge": "j1"}) == ()


def test_an_unknown_component_is_refused(ex: ModuleType) -> None:
    with pytest.raises(KeyError):
        ex.rollback_blockers({"widget": "a"}, {"widget": "b"})


FULL = dict(cases=50, evalset="e1", judge="substring", rubric="r1", corpus="c1")


def test_a_literal_baseline_is_comparable_with_nothing(ex: ModuleType) -> None:
    assert ex.comparable_reason(Score(0.847), Score(0.85, **FULL)) == (
        "the baseline records no evalset; the baseline records no judge; "
        "the baseline records no rubric; the baseline records no corpus"
    )


def test_a_grown_golden_set_is_a_different_denominator(ex: ModuleType) -> None:
    baseline = Score(0.80, **{**FULL, "cases": 40, "evalset": "v1"})
    candidate = Score(0.83, **{**FULL, "cases": 70, "evalset": "v2"})
    assert ex.comparable_reason(baseline, candidate) == "evalset differs; 40 cases against 70"


def test_matching_scores_are_comparable(ex: ModuleType) -> None:
    assert ex.comparable_reason(Score(0.8, **FULL), Score(0.83, **FULL)) == ""


def test_neither_score_recording_anything(ex: ModuleType) -> None:
    reason = ex.comparable_reason(Score(0.1), Score(0.2))
    assert reason.startswith("neither score records its evalset")
    assert reason.count("neither") == 4


def test_a_candidate_missing_its_judge(ex: ModuleType) -> None:
    candidate = Score(0.9, **{**FULL, "judge": ""})
    assert ex.comparable_reason(Score(0.8, **FULL), candidate) == "the candidate records no judge"


# --- group four: which artifact the gate evaluated ----------------------------------------------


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
        ("evals/golden-set-v2.json", "evals/golden-set-v2.json", True),
        ("src/**", "README.md", False),
    ],
)
def test_path_triggers(ex: ModuleType, pattern: str, path: str, matches: bool) -> None:
    assert ex.path_triggers(pattern, path) is matches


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


def test_published_gate_evaluates_the_symlink(ex: ModuleType) -> None:
    before = INITIAL.apply(HISTORY[0]).apply(HISTORY[1])
    assert ex.gate_evaluates(PUBLISHED, HISTORY[2], before) == ("r0",)


def test_a_deploy_never_starts_an_ungated_design(ex: ModuleType) -> None:
    before = INITIAL.apply(HISTORY[0])
    assert ex.gate_evaluates(PUBLISHED, HISTORY[1], before) == ()
    assert ex.gate_evaluates(TOUCHED, HISTORY[1], before) == ()


def test_a_path_the_filters_do_not_match_starts_nothing(ex: ModuleType) -> None:
    assert ex.gate_evaluates(PUBLISHED, HISTORY[4], INITIAL) == ()


def test_touched_gate_evaluates_writes_then_pointer_targets(ex: ModuleType) -> None:
    change = Change(
        "both",
        "pr",
        paths=("prompts/support/v1.3.txt", "prompts/support/production.txt"),
        writes={"v1.3": "r3"},
        points={"production.txt": "v1.0"},
    )
    assert ex.gate_evaluates(TOUCHED, change, INITIAL) == ("r3", "r0")


def test_registry_gate_runs_only_when_what_serves_moves(ex: ModuleType) -> None:
    before = INITIAL.apply(HISTORY[0])
    assert ex.gate_evaluates(REGISTRY, HISTORY[1], before) == ("r1",)
    assert ex.gate_evaluates(REGISTRY, HISTORY[2], before.apply(HISTORY[1])) == ()


def test_touched_gate_deduplicates(ex: ModuleType) -> None:
    change = Change("dup", "pr", paths=("src/x.py",), writes={"v1.0": "r1", "v9": "r1"})
    assert ex.gate_evaluates(TOUCHED, change, INITIAL) == ("r1",)


def test_exposed_changes_published(ex: ModuleType) -> None:
    assert ex.exposed_changes(PUBLISHED, INITIAL, HISTORY, GOOD) == ("env-v1.2",)


def test_exposed_changes_touched(ex: ModuleType) -> None:
    assert ex.exposed_changes(TOUCHED, INITIAL, HISTORY, GOOD) == ("env-v1.2",)


def test_exposed_changes_registry(ex: ModuleType) -> None:
    assert ex.exposed_changes(REGISTRY, INITIAL, HISTORY, GOOD) == ()


def test_a_green_pull_request_that_evaluated_the_wrong_release(ex: ModuleType) -> None:
    initial = State(
        files={"v1.0": "g0", "v1.1": "g1"},
        pointers={"production.txt": "v1.0", "PROMPT_VERSION": "v1.1"},
    )
    edit = (Change("edit", "pr", paths=("src/loop.py",), writes={"v1.1": "b1"}),)
    good = {"g0": True, "g1": True, "b1": False}
    assert ex.exposed_changes(PUBLISHED, initial, edit, good) == ("edit",)
    assert ex.exposed_changes(TOUCHED, initial, edit, good) == ()
    assert ex.exposed_changes(REGISTRY, initial, edit, good) == ()


# --- group five: who sees the canary --------------------------------------------------------------


def test_salted_bucket(ex: ModuleType) -> None:
    assert ex.salted_bucket("exp-1", "user-7") == 7584
    assert ex.salted_bucket("exp-2", "user-7") == 6706
    assert ex.salted_bucket("exp-1", "user-7", 100) == 84


def test_salted_bucket_matches_its_definition(ex: ModuleType) -> None:
    expected = int(hashlib.sha256(b"trial:u-42").hexdigest(), 16) % 1000
    assert ex.salted_bucket("trial", "u-42", 1000) == expected


def test_salted_bucket_is_in_range(ex: ModuleType) -> None:
    assert all(0 <= ex.salted_bucket("s", f"u{i}", 7) < 7 for i in range(50))


UNITS = [f"u{i}" for i in range(10)]
A = {u: i for i, u in enumerate(UNITS)}
B = {u: b for u, b in zip(UNITS, (2, 1, 0, 9, 8, 7, 6, 5, 4, 3), strict=True)}
C = {u: b for u, b in zip(UNITS, (9, 8, 7, 0, 1, 2, 3, 4, 5, 6), strict=True)}
D = {u: b for u, b in zip(UNITS, (0, 9, 9, 9, 9, 9, 9, 9, 9, 1), strict=True)}


def test_canary_agreement_when_processes_agree(ex: ModuleType) -> None:
    assert ex.canary_agreement([A, B], UNITS, 0.3, modulus=10) == 1.0


def test_canary_agreement_when_processes_disagree_completely(ex: ModuleType) -> None:
    assert ex.canary_agreement([A, C], UNITS, 0.3, modulus=10) == 0.0


def test_canary_agreement_partial(ex: ModuleType) -> None:
    assert ex.canary_agreement([A, B, D], UNITS, 0.3, modulus=10) == 0.25


def test_canary_agreement_with_nobody_in_the_canary(ex: ModuleType) -> None:
    assert ex.canary_agreement([A, B], UNITS, 0.0, modulus=10) == 0.0


def test_mixed_share(ex: ModuleType) -> None:
    assert ex.mixed_share(0.05, 10) == 0.4013
    assert ex.mixed_share(0.1, 5) == 0.4095
    assert ex.mixed_share(0.5, 3) == 0.75


def test_a_single_turn_cannot_be_mixed(ex: ModuleType) -> None:
    assert ex.mixed_share(0.3, 1) == 0.0


def test_mixed_share_refuses_nonsense(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.mixed_share(1.2, 3)
    with pytest.raises(ValueError):
        ex.mixed_share(0.1, 0)


# --- group six: how long a stage takes, and what the gate costs ------------------------------------


def test_samples_needed(ex: ModuleType) -> None:
    assert ex.samples_needed(0.04, 0.08) == 435
    assert ex.samples_needed(0.10, 0.15) == 540


def test_samples_needed_with_more_power_or_less_alpha(ex: ModuleType) -> None:
    assert ex.samples_needed(0.02, 0.04, power=0.9) == 1245
    assert ex.samples_needed(0.04, 0.08, alpha=0.01) == 707


def test_samples_needed_is_one_sided(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.samples_needed(0.08, 0.04)
    with pytest.raises(ValueError):
        ex.samples_needed(0.0, 0.1)


def test_canary_hours(ex: ModuleType) -> None:
    assert ex.canary_hours(1000, 0.05, 0.05, 435) == 174.0
    assert ex.canary_hours(1000, 0.05, 0.01, 435) == 870.0


def test_canary_hours_past_one_half_is_control_limited(ex: ModuleType) -> None:
    assert ex.canary_hours(1000, 0.05, 0.8, 435) == 43.5


def test_canary_hours_with_correlated_units(ex: ModuleType) -> None:
    assert ex.canary_hours(1000, 0.05, 0.05, 435, deff=2.4) == 417.6


def test_harm_before_detection_does_not_depend_on_share(ex: ModuleType) -> None:
    harm = []
    for share in (0.01, 0.05, 0.5):
        hours = ex.canary_hours(1000, 0.05, share, 435)
        harm.append(round(1000 * share * hours * (0.08 - 0.04), 2))
    assert harm == [348.0, 348.0, 348.0]


@pytest.mark.parametrize(("per_hour", "power"), [(100, 0.0872), (1000, 0.2343), (10000, 0.8992)])
def test_stage_power_depends_on_the_traffic_nobody_states(
    ex: ModuleType, per_hour: float, power: float
) -> None:
    assert ex.stage_power(per_hour, 0.05, 0.05, 24, 0.04, 0.08) == power


def test_stage_power_another_stage(ex: ModuleType) -> None:
    assert ex.stage_power(500, 0.2, 0.1, 12, 0.10, 0.15) == 0.3173


def test_gate_cost(ex: ModuleType) -> None:
    assert ex.gate_cost(200, 1.0, 1500, 200, 1.0, 5.0, 20) == 10.0
    assert ex.gate_cost(50, 2.0, 2200, 150, 5.0, 25.0, 30) == 44.25


def test_the_free_path_costs_nothing(ex: ModuleType) -> None:
    assert ex.gate_cost(50, 2.0, 2200, 150, 0.0, 0.0, 30) == 0.0


def test_gate_cost_scales_with_runs(ex: ModuleType) -> None:
    one = ex.gate_cost(40, 2.0, 1000, 100, 3.0, 15.0, 1)
    assert ex.gate_cost(40, 2.0, 1000, 100, 3.0, 15.0, 20) == round(20 * one, 6)
