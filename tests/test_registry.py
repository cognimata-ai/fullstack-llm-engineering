"""References, releases, the registry log, and what a rollback can undo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.errors import ConfigError
from fsllm.registry import (
    COMPONENTS,
    REVERSAL,
    REVERSALS,
    STATES,
    Manifest,
    PipelineStep,
    Ref,
    Registry,
    Score,
    cache_key,
    canonical,
    census,
    classify,
    comparable,
    component_rollback,
    delta,
    deployable,
    diff,
    digest,
    exposure,
    numeric_previous,
    resurrection,
    reused_labels,
    rollback_plan,
    short,
    unpinned_inputs,
    version_key,
)

# --- references --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "via", "state", "rule"),
    [
        ("prompts/customer-service/production.txt", "symlink", "floating", "symlink"),
        ("prompts/customer-service/v2.0.txt", "file", "labelled", "file"),
        ("prompts/customer-service/production.txt", "file", "floating", "moving-name"),
        ("v2.0", "env", "floating", "env"),
        ("claude-haiku-4-5-20251001", "literal", "pinned", "dated"),
        ("claude-opus-4-5@20251101", "literal", "pinned", "dated"),
        ("claude-opus-5", "literal", "labelled", "name"),
        ("llama3.2:1b", "tag", "labelled", "tag"),
        ("llama3.2", "tag", "floating", "implicit-latest"),
        ("ecr.example/zenml-rlwlcs:latest", "tag", "floating", "moving-name"),
        ("mlabonne/llmtwin", "repo", "floating", "repo"),
        ("mlabonne/llmtwin@" + "a" * 40, "repo", "pinned", "repo-commit"),
        ("mlabonne/llmtwin@main", "repo", "floating", "repo-branch"),
        ("mlabonne/llmtwin@v1.2", "repo", "labelled", "repo-tag"),
        ("b" * 40, "literal", "pinned", "commit"),
        ("sha256:" + "c" * 64, "literal", "pinned", "digest"),
        ("python@sha256:" + "d" * 64, "tag", "pinned", "digest"),
        ("mcp>=2.0", "range", "floating", "range"),
        ("mcp>=2.0,<3", "range", "floating", "range"),
        ("fastapi==0.141.1", "range", "pinned", "exact"),
        ("select * from documents", "live", "floating", "live"),
        ("release/2026-q3", "branch", "floating", "branch"),
        ("champion", "literal", "floating", "moving-name"),
        ("0.1.0", "literal", "labelled", "name"),
    ],
)
def test_classify_decides_by_resolution_and_spelling(
    value: str, via: str, state: str, rule: str
) -> None:
    pinning = classify(Ref("x", value, via))
    assert (pinning.state, pinning.rule) == (state, rule)
    assert pinning.why


def test_resolution_beats_spelling() -> None:
    """A symlink holding a digest-like name is still a pointer."""
    assert classify(Ref("prompt", "sha256:" + "e" * 64, "symlink")).state == "floating"
    assert classify(Ref("prompt", "b" * 40, "env")).state == "floating"


def test_an_empty_reference_is_missing_not_floating() -> None:
    with pytest.raises(ConfigError, match="missing"):
        classify(Ref("model", "   "))


def test_an_unknown_via_is_refused() -> None:
    with pytest.raises(ConfigError, match="via"):
        Ref("model", "x", "guess")


def test_census_reports_the_worst_state() -> None:
    refs = [Ref("a", "b" * 40), Ref("b", "v1.0.txt", "file")]
    assert census(refs).worst == "labelled"
    assert not census(refs).reproducible
    refs.append(Ref("c", "latest", "tag"))
    counted = census(refs)
    assert counted.worst == "floating"
    assert dict(counted.counts) == {"pinned": 1, "labelled": 1, "floating": 1}
    assert census([Ref("a", "b" * 40)]).reproducible
    assert "not reproducible" in counted.summarise()
    with pytest.raises(ConfigError):
        counted.of("unknown")
    assert STATES == ("pinned", "labelled", "floating")


# --- content addressing ------------------------------------------------------------


def test_digest_hashes_exactly_the_bytes_given() -> None:
    assert digest("prompt\n") != digest("prompt")
    assert digest("prompt") == digest(b"prompt")
    assert digest("x").startswith("sha256:") and len(digest("x")) == 71
    assert short(digest("x")) == digest("x")[7:19]


def test_canonical_ignores_insertion_order() -> None:
    assert canonical({"b": 1, "a": 2}) == canonical({"a": 2, "b": 1})
    assert canonical({"a": "é"}) == '{"a":"é"}'.encode()


def _manifest(**overrides: str) -> Manifest:
    components = {
        "prompt": digest("prompt-1"),
        "tools": digest("tools-1"),
        "model": "claude-opus-5",
        "corpus": digest("corpus-1"),
        "evalset": digest("evalset-1"),
    }
    components.update(overrides)
    return Manifest(components=components)


def test_manifest_id_is_independent_of_component_order() -> None:
    a = Manifest({"x": digest("1"), "y": digest("2")})
    b = Manifest({"y": digest("2"), "x": digest("1")})
    assert a.id == b.id
    assert a.version == short(a.id)


def test_manifest_refuses_a_floating_reference() -> None:
    with pytest.raises(ConfigError, match="pointer is not a version"):
        Manifest({"prompt": "production.txt"}, vias={"prompt": "symlink"})
    with pytest.raises(ConfigError, match="latest"):
        Manifest({"model": "llama3.2:latest"}, vias={"model": "tag"})


def test_manifest_reports_labelled_components_rather_than_hiding_them() -> None:
    assert _manifest().labelled == ("model",)
    assert _manifest(model="claude-haiku-4-5-20251001").labelled == ()


def test_manifest_refuses_nothing_and_stray_vias() -> None:
    with pytest.raises(ConfigError, match="no components"):
        Manifest({})
    with pytest.raises(ConfigError, match="vias given"):
        Manifest({"a": digest("1")}, vias={"b": "file"})


def test_manifest_components_cannot_be_mutated() -> None:
    manifest = _manifest()
    with pytest.raises(TypeError):
        manifest.components["prompt"] = "x"  # type: ignore[index]


def test_with_component_is_a_new_release() -> None:
    base = _manifest()
    changed = base.with_component("prompt", digest("prompt-2"))
    assert changed.id != base.id
    assert base.components["prompt"] == digest("prompt-1")
    assert changed.to_json()["components"]["prompt"] == digest("prompt-2")
    assert Manifest.from_json(changed.to_json()).id == changed.id


def test_diff_names_added_removed_and_changed_components() -> None:
    before = Manifest({"a": digest("1"), "b": digest("2")})
    after = Manifest({"b": digest("3"), "c": digest("4")})
    kinds = {(c.component, c.kind) for c in diff(before, after)}
    assert kinds == {("a", "removed"), ("b", "changed"), ("c", "added")}
    assert diff(before, before) == ()


def test_reused_labels_finds_a_version_string_that_named_two_builds() -> None:
    reuse = reused_labels([("0.1.0", "a"), ("0.1.0", "b"), ("0.1.0", "a"), ("0.2.0", "c")])
    assert [(r.label, r.releases) for r in reuse] == [("0.1.0", ("a", "b"))]
    assert reused_labels([("0.1.0", "a"), ("0.2.0", "b")]) == ()


# --- the registry --------------------------------------------------------------------


def _registry() -> tuple[Registry, dict[str, str]]:
    registry = Registry()
    ids: dict[str, str] = {}
    for n, label in enumerate(("v2.0", "v2.1", "v2.2")):
        ids[label] = registry.register(
            _manifest(prompt=digest(label)), at=f"t{n}", label=label, verdict="pass"
        )
    return registry, ids


def test_register_is_idempotent_on_content() -> None:
    registry, ids = _registry()
    events = len(registry.events)
    assert registry.register(_manifest(prompt=digest("v2.0")), at="later") == ids["v2.0"]
    assert len(registry.events) == events


def test_register_refuses_two_labels_for_one_content_and_one_label_for_two() -> None:
    registry, ids = _registry()
    with pytest.raises(ConfigError, match="already registered"):
        registry.register(_manifest(prompt=digest("v2.0")), at="t", label="v9.9")
    with pytest.raises(ConfigError, match="already names"):
        registry.register(_manifest(prompt=digest("new")), at="t", label="v2.0")
    assert registry.by_label("v2.1") == ids["v2.1"]
    with pytest.raises(ConfigError):
        registry.by_label("v7")


def test_promote_refuses_the_unregistered_and_the_unchanged() -> None:
    registry, ids = _registry()
    with pytest.raises(ConfigError, match="never registered"):
        registry.promote("production", digest("nope"), at="t")
    registry.promote("production", ids["v2.0"], at="t")
    with pytest.raises(ConfigError, match="already points"):
        registry.promote("production", ids["v2.0"], at="t")
    with pytest.raises(ConfigError, match="alias"):
        registry.promote("", ids["v2.1"], at="t")


def test_rollback_lands_on_the_pointers_previous_value_not_the_previous_number() -> None:
    registry, ids = _registry()
    registry.promote("production", ids["v2.0"], at="t3", verdict="pass")
    registry.promote("production", ids["v2.1"], at="t4", verdict="pass")
    assert registry.rollback_target("production") == ids["v2.0"]
    event = registry.rollback("production", at="t5", note="quality fell")
    assert (event.release, event.previous) == (ids["v2.0"], ids["v2.1"])
    registry.promote("production", ids["v2.2"], at="t6", verdict="pass")

    assert registry.resolve("production") == ids["v2.2"]
    assert registry.revoked("production") == frozenset({ids["v2.1"]})
    assert registry.rollback_target("production") == ids["v2.0"]

    story = resurrection(registry, "production")
    assert (story.by_pointer, story.by_number) == ("v2.0", "v2.1")
    assert story.resurrects and not story.agree
    assert "already rolled back" in story.summarise()


def test_repeated_rollbacks_walk_back_and_then_refuse() -> None:
    registry, ids = _registry()
    for n, label in enumerate(("v2.0", "v2.1", "v2.2")):
        registry.promote("production", ids[label], at=f"p{n}", verdict="pass")
    assert registry.rollback("production", at="r1").release == ids["v2.1"]
    assert registry.rollback("production", at="r2").release == ids["v2.0"]
    with pytest.raises(ConfigError, match="somewhere to land"):
        registry.rollback("production", at="r3")
    with pytest.raises(ConfigError, match="never promoted"):
        registry.rollback("staging", at="r3")
    assert registry.rollback_target("staging") is None


def test_re_promoting_a_revoked_release_clears_the_revocation() -> None:
    registry, ids = _registry()
    registry.promote("production", ids["v2.0"], at="a")
    registry.promote("production", ids["v2.1"], at="b")
    registry.rollback("production", at="c")
    assert ids["v2.1"] in registry.revoked("production")
    registry.promote("production", ids["v2.1"], at="d", verdict="pass", note="fixed upstream")
    assert ids["v2.1"] not in registry.revoked("production")


def test_known_good_needs_a_recorded_pass_and_no_revocation() -> None:
    registry, ids = _registry()
    registry.promote("production", ids["v2.0"], at="a", verdict="pass")
    registry.promote("production", ids["v2.1"], at="b")
    assert registry.known_good("production") == ids["v2.0"]
    registry.promote("production", ids["v2.2"], at="c", verdict="pass")
    registry.rollback("production", at="d")
    assert registry.known_good("production") == ids["v2.0"]
    assert Registry().known_good("production") is None


def test_evaluated_is_every_release_with_a_passing_verdict() -> None:
    registry = Registry()
    passed = registry.register(_manifest(prompt=digest("a")), at="t", verdict="pass")
    registry.register(_manifest(prompt=digest("b")), at="t", verdict="fail")
    registry.register(_manifest(prompt=digest("c")), at="t")
    assert registry.evaluated() == frozenset({passed})
    assert registry.verdict(passed) == "pass"


def test_an_unknown_verdict_is_refused() -> None:
    with pytest.raises(ConfigError, match="verdict"):
        Registry().register(_manifest(), at="t", verdict="probably")


def test_history_and_labels() -> None:
    registry, ids = _registry()
    registry.promote("production", ids["v2.0"], at="a")
    registry.promote("staging", ids["v2.1"], at="b")
    assert [e.alias for e in registry.history("production")] == ["production"]
    assert registry.label(ids["v2.0"]) == "v2.0"
    assert registry.label(digest("unknown")) == short(digest("unknown"))
    assert dict(registry.labels)[ids["v2.2"]] == "v2.2"


def test_a_saved_registry_replays_byte_identically(tmp_path: Path) -> None:
    registry, ids = _registry()
    registry.promote("production", ids["v2.0"], at="a", verdict="pass")
    registry.promote("production", ids["v2.1"], at="b")
    registry.rollback("production", at="c")
    first = tmp_path / "registry.json"
    second = tmp_path / "again.json"
    registry.save(first)
    Registry.load(first).save(second)
    assert first.read_bytes() == second.read_bytes()
    assert Registry.load(first).resolve("production") == ids["v2.0"]


def test_loading_refuses_a_hand_edited_registry(tmp_path: Path) -> None:
    registry, ids = _registry()
    registry.promote("production", ids["v2.0"], at="a")
    payload = registry.to_json()

    tampered = json.loads(json.dumps(payload))
    tampered["releases"][ids["v2.0"]]["components"]["prompt"] = digest("edited")
    with pytest.raises(ConfigError, match="edited by hand"):
        Registry.from_json(tampered)

    reordered = json.loads(json.dumps(payload))
    reordered["events"][0]["seq"] = 7
    with pytest.raises(ConfigError, match="append-only"):
        Registry.from_json(reordered)

    orphan = json.loads(json.dumps(payload))
    orphan["events"][-1]["release"] = digest("ghost")
    with pytest.raises(ConfigError, match="unregistered"):
        Registry.from_json(orphan)


# --- the two readings of "previous" -------------------------------------------------


def test_version_key_orders_by_numbers() -> None:
    assert version_key("v2.10") > version_key("v2.9")
    with pytest.raises(ConfigError):
        version_key("production")


def test_numeric_previous() -> None:
    labels = ["v1.0", "v1.1", "v2.0", "v2.10", "v2.9"]
    assert numeric_previous(labels, "v2.10") == "v2.9"
    assert numeric_previous(labels, "v1.0") is None


def test_resurrection_needs_a_labelled_current_release() -> None:
    registry = Registry()
    release = registry.register(_manifest(), at="t")
    registry.promote("production", release, at="t")
    with pytest.raises(ConfigError, match="unlabelled"):
        resurrection(registry, "production")
    with pytest.raises(ConfigError, match="never promoted"):
        resurrection(registry, "staging")


# --- deployable against evaluated ---------------------------------------------------


def test_deployable_is_the_product_of_retained_versions() -> None:
    assert deployable({"prompt": 3, "kb": 3}) == 9
    assert deployable({"prompt": 3, "kb": 3, "tools": 3, "model": 3}) == 81
    with pytest.raises(ValueError):
        deployable({})
    with pytest.raises(ValueError):
        deployable({"prompt": 0})


def test_exposure_counts_what_the_gate_never_saw() -> None:
    exp = exposure({"prompt": 3, "kb": 3, "tools": 3, "model": 3}, evaluated=4)
    assert (exp.deployable, exp.unevaluated, exp.share) == (81, 77, 0.0494)
    assert "never tested" in exp.summarise()
    assert exposure({"prompt": 2}, evaluated=5).share == 1.0
    with pytest.raises(ValueError):
        exposure({"prompt": 2}, evaluated=-1)


def test_component_rollback_manufactures_an_unevaluated_release() -> None:
    registry = Registry()
    old = _manifest()
    new = _manifest(prompt=digest("prompt-2"), corpus=digest("corpus-2"))
    registry.register(old, at="a", verdict="pass")
    registry.register(new, at="b", verdict="pass")
    rolled, evaluated = component_rollback(new, "corpus", digest("corpus-1"), registry)
    assert rolled.id not in (old.id, new.id)
    assert evaluated is False
    _back, evaluated = component_rollback(new, "prompt", digest("prompt-1"), registry)
    assert evaluated is False
    whole, evaluated = component_rollback(
        _manifest(prompt=digest("prompt-2")), "prompt", digest("prompt-1"), registry
    )
    assert whole.id == old.id and evaluated is True
    with pytest.raises(ConfigError):
        component_rollback(new, "judge", digest("j"), registry)


# --- what a pointer move cannot undo -------------------------------------------------


def test_rollback_plan_separates_pointers_from_state() -> None:
    current = _manifest(prompt=digest("p2"), corpus=digest("c2"), model="claude-haiku-4-5-20260101")
    target = _manifest(model="claude-haiku-4-5-20251001")
    plan = rollback_plan(
        current,
        target,
        retained=[],
        retired=["claude-haiku-4-5-20251001"],
        state={"memory": 212, "sessions": 40, "side-effects": 0},
    )
    by = {step.component: step for step in plan.steps}
    assert by["prompt"].possible and by["prompt"].reversal == "pointer"
    assert not by["corpus"].possible and "not retained" in by["corpus"].why
    assert not by["model"].possible and "retired" in by["model"].why
    assert not by["memory"].possible and "212" in by["memory"].why
    assert by["sessions"].reversal == "in-flight"
    assert "side-effects" not in by
    assert plan.residue == ("memory", "sessions")
    assert not plan.revertible and len(plan.blocked) == 4


def test_rollback_plan_is_revertible_when_everything_was_kept() -> None:
    current = _manifest(prompt=digest("p2"), corpus=digest("c2"))
    plan = rollback_plan(current, _manifest(), retained=[digest("corpus-1")])
    assert plan.revertible
    assert "revertible" in plan.summarise()


def test_rollback_plan_handles_added_and_removed_components() -> None:
    current = Manifest({"prompt": digest("a"), "index": digest("i")})
    target = Manifest({"prompt": digest("a"), "judge": digest("j")})
    plan = rollback_plan(current, target)
    assert plan.revertible
    assert {s.component for s in plan.steps} == {"index", "judge"}


def test_rollback_plan_refuses_a_component_with_no_reversal_class() -> None:
    current = Manifest({"widget": digest("a")})
    with pytest.raises(ConfigError, match="declare how it comes back"):
        rollback_plan(current, Manifest({"widget": digest("b")}))
    with pytest.raises(ConfigError, match="only counted"):
        rollback_plan(current, current, state={"prompt": 3})


def test_every_default_component_has_a_reversal_class() -> None:
    assert set(COMPONENTS) <= set(REVERSAL)
    assert set(REVERSAL.values()) <= set(REVERSALS)


# --- comparable scores ----------------------------------------------------------------


def _score(value: float, **kw: object) -> Score:
    base: dict[str, object] = dict(
        cases=50, evalset="e1", judge="substring", rubric="r1", corpus="c1"
    )
    base.update(kw)
    return Score(value, **base)  # type: ignore[arg-type]


def test_a_literal_baseline_is_comparable_with_nothing() -> None:
    reason = comparable(Score(0.847), _score(0.85))
    assert "baseline records no evalset" in reason
    assert "judge" in reason and "rubric" in reason and "corpus" in reason
    with pytest.raises(ConfigError, match="cannot be subtracted"):
        delta(Score(0.847), _score(0.85))


def test_a_grown_golden_set_is_a_different_denominator() -> None:
    reason = comparable(_score(0.80, cases=40, evalset="v1"), _score(0.83, cases=70, evalset="v2"))
    assert "evalset differs" in reason and "40 cases against 70" in reason


def test_matching_fingerprints_subtract() -> None:
    assert comparable(_score(0.80), _score(0.83)) == ""
    assert delta(_score(0.80), _score(0.83)) == 0.03
    assert "neither score" in comparable(Score(0.1), Score(0.2))


# --- pipelines ---------------------------------------------------------------------------


def test_cache_key_moves_with_code_inputs_and_params_only() -> None:
    step = PipelineStep("clean", digest("code"), {"raw": digest("raw")}, params={"batch": 8})
    same = PipelineStep("clean", digest("code"), {"raw": digest("raw")}, params={"batch": 8})
    assert cache_key(step) == cache_key(same)
    assert cache_key(step) != cache_key(
        PipelineStep("clean", digest("code2"), {"raw": digest("raw")}, params={"batch": 8})
    )
    assert cache_key(step) != cache_key(
        PipelineStep("clean", digest("code"), {"raw": digest("raw")}, params={"batch": 16})
    )


def test_a_live_input_keeps_the_cache_key_fixed_while_the_answer_moves() -> None:
    query = "select * from documents where author = 'x'"
    step = PipelineStep("query", digest("code"), {"raw": query}, vias={"raw": "live"})
    assert cache_key(step) == cache_key(
        PipelineStep("query", digest("code"), {"raw": query}, vias={"raw": "live"})
    )
    unpinned = unpinned_inputs([step, PipelineStep("clean", digest("c"), {"x": digest("x")})])
    assert [(p.ref.component, p.state, p.ref.where) for p in unpinned] == [
        ("raw", "floating", "query")
    ]


# --- the committed fixtures ----------------------------------------------------------------------

DATA30 = Path(__file__).resolve().parents[1] / "parts" / "part-30-llmops" / "data"


def test_the_committed_registry_carries_a_real_rollback() -> None:
    registry = Registry.load(DATA30 / "registry.json")
    payload = json.loads((DATA30 / "registry.json").read_text(encoding="utf-8"))
    passed_and_bad = registry.by_label("r11-pasted-catalogue")
    assert payload["gate"]["verdicts"]["r11-pasted-catalogue"]["regression"] is True
    assert passed_and_bad in registry.revoked("production")
    assert registry.label(registry.resolve("production") or "") == "r02-rename-lookup"
    assert len(payload["refused"]) == 5
    assert sum(e.kind == "rollback" for e in registry.events) == 1


def test_this_products_own_releases_are_content_addressed() -> None:
    data = json.loads((DATA30 / "releases.json").read_text(encoding="utf-8"))
    rows = data["releases"]
    assert len(rows) == 28 and data["summary"]["triggered"] == 27
    assert (
        data["summary"]["moved"]["model-local"] == data["summary"]["moved"]["model-frontier"] == 0
    )
    for row in rows:
        manifest = Manifest(components=row["components"], vias=row["vias"])
        assert manifest.id == row["id"]
        assert manifest.labelled == ("model-frontier", "model-local")
    assert len({row["id"] for row in rows}) == len(rows)
