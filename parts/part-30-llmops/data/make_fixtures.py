"""Derive Part 30's three fixtures, and verify them before writing.

All three regenerate byte-identically.

``history.json``
    Twenty-nine changes to a prompt-versioned service laid out the way the
    audited MLOps chapter lays one out: version files, a ``production.txt``
    symlink that CI evaluates, and a ``PROMPT_VERSION`` environment variable
    that traffic reads. The **operations are authored** -- a person wrote the
    sequence, to exercise every path that layout documents. The **labels are
    derived**: every release a version file can hold is one of Part 25's
    fourteen, whose good/bad label is a model-free reach check nobody typed.
    The file carries the hand-worked answers for each design, and this script
    refuses to write unless :func:`fsllm.rollout.replay` reproduces them.

``releases.json``
    This repository's own product, v0.2 through v0.29, one release per merge
    to ``main``, read out of git. Every component id is a content address --
    a git tree or blob id, or a sha256 over the source that defines a prompt or
    a tool -- so the file is a registry that already existed and nobody read.

``registry.json``
    ``history.json`` replayed through :class:`fsllm.registry.Registry` under
    the design where every move of the serving pointer is a gated promotion.

Run it::

    uv run python parts/part-30-llmops/data/make_fixtures.py
"""

from __future__ import annotations

import ast
import itertools
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

from fsllm.gate import Baseline, Gate, SuiteRun, ZeroTolerance, load_releases
from fsllm.registry import Manifest, Ref, Registry, canonical, classify, digest
from fsllm.rollout import PUBLISHED, REGISTRY, TOUCHED, Change, State, replay, triggered
from fsllm.trajectory import Run, load_cases, run_suite

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA25 = HERE.parents[1] / "part-25-agent-eval-gates" / "data"

CHECKS: list[tuple[str, bool]] = []


def check(name: str, condition: bool) -> None:
    CHECKS.append((name, bool(condition)))


# ---------------------------------------------------------------------------
# history.json
# ---------------------------------------------------------------------------

S = "prompts/support"
OPERATIONS: tuple[tuple[str, str, tuple[str, ...], dict[str, str], dict[str, str], str], ...] = (
    (
        "c01-add-v1.1",
        "pr",
        (f"{S}/v1.1.txt",),
        {"v1.1": "r03-reword-prompt"},
        {},
        "add a version file",
    ),
    (
        "c02-promote-v1.1",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.1"},
        "update CURRENT_PROMPT_VERSION",
    ),
    (
        "c03-link-v1.1",
        "pr",
        (f"{S}/production.txt",),
        {},
        {"production.txt": "v1.1"},
        "move the symlink to match what serves",
    ),
    (
        "c04-cap-served",
        "pr",
        ("src/agent/loop.py",),
        {"v1.1": "r10-cap-steps"},
        {},
        "edit the serving release in place while both pointers agree",
    ),
    (
        "c05-rename-search",
        "pr",
        ("src/tools/search.py",),
        {"v1.1": "r01-rename-search"},
        {},
        "edit the serving release in place",
    ),
    (
        "c06-add-v1.2",
        "pr",
        (f"{S}/v1.2.txt",),
        {"v1.2": "r07-narrow-search"},
        {},
        "add a version file",
    ),
    (
        "c07-promote-v1.2",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.2"},
        "update CURRENT_PROMPT_VERSION",
    ),
    ("c08-runbook", "pr", ("docs/runbook.md",), {}, {}, "document the rollout"),
    (
        "c09-env-rollback",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.1"},
        "roll back by setting the variable",
    ),
    (
        "c10-add-v1.3",
        "pr",
        (f"{S}/v1.3.txt", f"{S}/production.txt"),
        {"v1.3": "r13-deeper-search"},
        {"production.txt": "v1.3"},
        "add a version and point the symlink at it",
    ),
    (
        "c11-promote-v1.3",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.3"},
        "update CURRENT_PROMPT_VERSION",
    ),
    (
        "c12-link-trusted",
        "pr",
        (f"{S}/production.txt",),
        {},
        {"production.txt": "v1.1"},
        "point the symlink back at the release everyone trusts",
    ),
    (
        "c13-cap-served",
        "pr",
        ("src/agent/loop.py",),
        {"v1.3": "r10-cap-steps"},
        {},
        "the same edit as c04, while the pointers disagree",
    ),
    (
        "c14-repeat-served",
        "pr",
        ("src/agent/loop.py",),
        {"v1.3": "r06-repeat"},
        {},
        "edit the serving release in place",
    ),
    (
        "c15-add-v1.4",
        "pr",
        (f"{S}/v1.4.txt",),
        {"v1.4": "r11-pasted-catalogue"},
        {},
        "add a version file",
    ),
    (
        "c16-promote-v1.4",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.4"},
        "update CURRENT_PROMPT_VERSION",
    ),
    (
        "c17-env-rollback",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.3"},
        "roll back by setting the variable",
    ),
    (
        "c18-link-newest",
        "pr",
        (f"{S}/production.txt",),
        {},
        {"production.txt": "v1.4"},
        "point the symlink at the newest version",
    ),
    (
        "c19-dearer-model",
        "pr",
        ("src/model/config.py",),
        {"v1.3": "r05-slower"},
        {},
        "edit the serving release in place",
    ),
    (
        "c20-grow-golden",
        "pr",
        ("evals/golden-set-v2.json",),
        {},
        {},
        "add thirty examples from production to the golden set",
    ),
    (
        "c21-add-v2.0",
        "pr",
        (f"{S}/v2.0.txt", f"{S}/production.txt"),
        {"v2.0": "r12-narrow-and-rename"},
        {"production.txt": "v2.0"},
        "add a version and point the symlink at it",
    ),
    (
        "c22-promote-v2.0",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v2.0"},
        "update CURRENT_PROMPT_VERSION",
    ),
    (
        "c23-edit-v1.0",
        "pr",
        (f"{S}/v1.0.txt",),
        {"v1.0": "r08-drop-lookup"},
        {},
        "edit an old version file nobody is serving",
    ),
    (
        "c24-rollback-v1.0",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.0"},
        "roll back to the original release by its label",
    ),
    (
        "c25-env-rollback",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v1.3"},
        "roll back by setting the variable",
    ),
    (
        "c26-add-v2.1",
        "pr",
        (f"{S}/v2.1.txt", f"{S}/production.txt"),
        {"v2.1": "r04-extra-step"},
        {"production.txt": "v2.1"},
        "add a version and point the symlink at it",
    ),
    (
        "c27-promote-v2.1",
        "deploy",
        (),
        {},
        {"PROMPT_VERSION": "v2.1"},
        "update CURRENT_PROMPT_VERSION",
    ),
    (
        "c28-rename-lookup",
        "pr",
        ("src/tools/catalogue.py",),
        {"v2.1": "r02-rename-lookup"},
        {},
        "edit the serving release in place",
    ),
    (
        "c29-add-v2.2",
        "pr",
        (f"{S}/v2.2.txt",),
        {"v2.2": "r09-drop-search"},
        {},
        "add a version file",
    ),
)

EXPECTED: dict[str, dict[str, tuple[str, ...]]] = {
    "published": {
        "exposed": (
            "c07-promote-v1.2",
            "c13-cap-served",
            "c16-promote-v1.4",
            "c22-promote-v2.0",
            "c24-rollback-v1.0",
        ),
        "blocked_harmless": (
            "c18-link-newest",
            "c19-dearer-model",
            "c21-add-v2.0",
            "c23-edit-v1.0",
        ),
    },
    "touched": {
        "exposed": (
            "c07-promote-v1.2",
            "c16-promote-v1.4",
            "c22-promote-v2.0",
            "c24-rollback-v1.0",
        ),
        "blocked_harmless": (
            "c06-add-v1.2",
            "c15-add-v1.4",
            "c18-link-newest",
            "c21-add-v2.0",
            "c23-edit-v1.0",
            "c29-add-v2.2",
        ),
    },
    "registry": {"exposed": (), "blocked_harmless": ()},
}
"""Worked by hand, change by change, before the replay was run against them."""

BAD_MOVES = (
    "c04-cap-served",
    "c07-promote-v1.2",
    "c13-cap-served",
    "c16-promote-v1.4",
    "c22-promote-v2.0",
    "c24-rollback-v1.0",
)


def build_history() -> dict[str, Any]:
    part25 = json.loads((DATA25 / "releases.json").read_text(encoding="utf-8"))
    releases = {
        row["id"]: {"good": bool(row["good"]), "change": row["change"]}
        for row in part25["releases"]
    }
    payload: dict[str, Any] = {
        "source": {
            "operations": "authored: a sequence written to exercise every path the audited layout documents",
            "labels": "derived: Part 25's releases.json, where a release is good when every question's fact is still in what its tools returned",
        },
        "generator": "make_fixtures.py",
        "note": (
            "Each write replaces what a version file holds with one of Part 25's fourteen releases. "
            "The releases are single transforms of one baseline, so a write describes what the file "
            "now holds, not a cumulative edit."
        ),
        "designs": {
            d.name: {
                "router": d.router,
                "gate": d.gate,
                "gate_pointer": d.gate_pointer,
                "filters": list(d.filters),
                "gates_deploys": d.gates_deploys,
            }
            for d in (PUBLISHED, TOUCHED, REGISTRY)
        },
        "releases": releases,
        "initial": {
            "files": {"v1.0": "r00-baseline"},
            "pointers": {"production.txt": "v1.0", "PROMPT_VERSION": "v1.0"},
        },
        "changes": [
            {
                "id": cid,
                "kind": kind,
                "paths": list(paths),
                "writes": writes,
                "points": points,
                "note": note,
            }
            for cid, kind, paths, writes, points, note in OPERATIONS
        ],
        "expected": {
            name: {k: list(v) for k, v in rows.items()} for name, rows in EXPECTED.items()
        },
    }

    initial = State(files=payload["initial"]["files"], pointers=payload["initial"]["pointers"])
    changes = tuple(
        Change(
            id=c["id"],
            kind=c["kind"],
            paths=tuple(c["paths"]),
            writes=c["writes"],
            points=c["points"],
            note=c["note"],
        )
        for c in payload["changes"]
    )
    good = {rid: row["good"] for rid, row in releases.items()}
    replays = {d.name: replay(d, initial, changes, good) for d in (PUBLISHED, TOUCHED, REGISTRY)}

    used = {r for c in OPERATIONS for r in c[3].values()} | {"r00-baseline"}
    check(
        "every one of Part 25's fourteen releases is held by some version file",
        used == set(releases),
    )
    check(
        "the labels are Part 25's, not re-typed",
        all(good[r["id"]] == r["good"] for r in part25["releases"]),
    )
    for name, rows in EXPECTED.items():
        check(
            f"{name}: the replay reproduces the hand-worked exposures",
            replays[name].exposed == rows["exposed"],
        )
        check(
            f"{name}: the replay reproduces the hand-worked harmless blocks",
            replays[name].blocked_harmless == rows["blocked_harmless"],
        )
    truth = {r.truth for r in replays.values()}
    check("every design is scored over one truth", len(truth) == 1)
    bad = tuple(
        e.change
        for e, ok in zip(replays["registry"].evaluations, next(iter(truth)), strict=True)
        if not ok
    )
    check("six changes put a bad release in front of users", bad == BAD_MOVES)
    pub = {e.change: e for e in replays["published"].evaluations}
    c04, c13 = pub["c04-cap-served"], pub["c13-cap-served"]
    check(
        "c04 and c13 serve the same release",
        c04.served_after == c13.served_after == "r10-cap-steps",
    )
    check("published catches c04 and passes c13", not c04.allowed and c13.allowed)
    check(
        "the only difference is whether the symlink agreed with the variable",
        c04.saw_served and not c13.saw_served,
    )
    blocks = [e for e in replays["published"].evaluations if not e.allowed]
    check(
        "published's only true block is c04",
        [e.change for e in blocks if e.moved and not good[e.served_after]] == ["c04-cap-served"],
    )
    check(
        "published blocks a good change to the serving release because the symlink points at a bad one",
        not pub["c19-dearer-model"].allowed and pub["c19-dearer-model"].moved,
    )
    check(
        "every deploy-time promotion of a bad release passes published and touched",
        all(
            c in replays["published"].exposed and c in replays["touched"].exposed
            for c in BAD_MOVES
            if c.split("-")[1] in ("promote", "rollback")
        ),
    )
    check(
        "a golden-set change triggers no eval under the published filters",
        not pub["c20-grow-golden"].triggered,
    )
    check("a docs change triggers no eval", not pub["c08-runbook"].triggered)
    check(
        "the registry design runs exactly once per move of the serving pointer",
        replays["registry"].runs == sum(e.moved for e in replays["registry"].evaluations),
    )
    check(
        "the published design runs once per triggered pull request",
        replays["published"].runs
        == sum(
            e.kind == "pr"
            and triggered(next(c for c in changes if c.id == e.change).paths, PUBLISHED.filters)
            for e in replays["published"].evaluations
        ),
    )
    state = initial
    served_by_v10 = []
    for change in changes:
        state = state.apply(change)
        if change.points.get("PROMPT_VERSION") == "v1.0":
            served_by_v10.append(state.release_at("PROMPT_VERSION"))
    check(
        "rolling back to label v1.0 serves a different release from the one v1.0 first named",
        served_by_v10 == ["r08-drop-lookup"]
        and initial.release_at("PROMPT_VERSION") == "r00-baseline",
    )

    payload["summary"] = {
        name: {
            "runs": r.runs,
            "blind": r.blind,
            "exposed": len(r.exposed),
            "blocked_harmless": len(r.blocked_harmless),
            "kappa": r.score.kappa,
            "false_accept_rate": r.score.false_accept_rate,
            "false_reject_rate": r.score.false_reject_rate,
        }
        for name, r in replays.items()
    }
    return payload


# ---------------------------------------------------------------------------
# registry.json
# ---------------------------------------------------------------------------

BASE_TOOLS = ["calculate", "lookup", "search"]


def manifest_for(release: dict[str, Any]) -> Manifest:
    """A manifest for one of Part 25's releases, derived from its declared transform.

    ``r03-reword-prompt``'s transform is empty -- its rewrite changed nothing a
    tool call can see -- so its prompt component is set from its id. That is the
    point of a prompt component: a change no trace can see is still a new release.
    """
    transform = release.get("transform", {})
    tools = list(release["tools"])
    prompt = "support-prompt:baseline"
    if release["id"] == "r03-reword-prompt":
        prompt = "support-prompt:reworded"
    if transform.get("prompt_facts"):
        prompt = "support-prompt:pasted-catalogue"
    loop = {k: transform[k] for k in ("cap", "extra", "repeat", "skip") if k in transform}
    return Manifest(
        components={
            "prompt": digest(prompt),
            "tools": digest(canonical(sorted(tools))),
            "params": digest(canonical({"k": int(transform.get("k", 3))})),
            "code": digest(canonical(loop)),
            "model": "claude-sonnet-5" if transform.get("cost") else "claude-haiku-4-5-20251001",
        }
    )


def suite_verdicts() -> dict[str, dict[str, bool]]:
    """Part 25's two suites under zero tolerance, per release: ``True`` means ship.

    Computed here from Part 25's own cases and runs, not copied from its chapter,
    so a change to either file shows up as a failed property below.
    """
    releases = load_releases(DATA25 / "releases.json")
    cases = list(load_cases(DATA25 / "cases.json"))

    def run_of(release: str, suite: str, runs: list[Run]) -> SuiteRun:
        ids = {r.id for r in runs}
        mine = [c for c in cases if c.suite == suite and c.run in ids]
        return SuiteRun(release=release, suite=suite, results=run_suite(mine, runs))

    base_runs = next(list(runs) for rel, runs in releases if rel.id == "r00-baseline")
    bases = {s: Baseline.from_run(run_of("r00-baseline", s, base_runs)) for s in SUITES}
    gate = Gate(policy=ZeroTolerance())
    return {
        rel.id: {s: not gate.decide(bases[s], run_of(rel.id, s, list(runs))).blocks for s in SUITES}
        for rel, runs in releases
    }


SUITES = ("tool_call", "regression")
GATING_SUITE = "regression"
"""The answer suite: Part 25's better classifier, and still not a perfect one."""


def build_registry(history: dict[str, Any]) -> tuple[Registry, dict[str, Any]]:
    """Replay the history through a registry whose gate is Part 25's answer suite.

    ``history.json`` hands every design a perfect gate so that the only thing that
    differs is where the gate looks. This file hands the registry a *real* one.
    It passes exactly one bad release, and the log is what shows it being rolled
    back -- which is the case a registry exists for.
    """
    part25 = {
        row["id"]: row
        for row in json.loads((DATA25 / "releases.json").read_text(encoding="utf-8"))["releases"]
    }
    good = {rid: row["good"] for rid, row in history["releases"].items()}
    verdicts = suite_verdicts()
    ships = {rid: v[GATING_SUITE] for rid, v in verdicts.items()}
    check(
        "the answer suite passes exactly one bad release, the pasted catalogue",
        sorted(r for r in ships if ships[r] and not good[r]) == ["r11-pasted-catalogue"],
    )
    check("the answer suite blocks no good release", all(ships[r] for r in good if good[r]))
    check(
        "the trajectory suite passes the narrowed retriever the answer suite blocks",
        verdicts["r07-narrow-search"]["tool_call"] and not ships["r07-narrow-search"],
    )

    registry = Registry()
    ids = {rid: manifest_for(part25[rid]).id for rid in sorted(part25)}
    baseline = registry.register(
        manifest_for(part25["r00-baseline"]),
        at="2026-09-01T09:00Z",
        label="r00-baseline",
        verdict="pass",
    )
    registry.promote(
        "production", baseline, at="2026-09-01T09:00Z", verdict="pass", note="first release"
    )

    state = State(files=history["initial"]["files"], pointers=history["initial"]["pointers"])
    refused: list[str] = []
    for n, row in enumerate(history["changes"], start=1):
        change = Change(
            id=row["id"],
            kind=row["kind"],
            paths=tuple(row["paths"]),
            writes=row["writes"],
            points=row["points"],
        )
        before = state.release_at("PROMPT_VERSION")
        state = state.apply(change)
        after = state.release_at("PROMPT_VERSION")
        if after == before:
            continue
        at = f"2026-09-{1 + n // 2:02d}T{9 + n % 8:02d}:00Z"
        verdict = "pass" if ships[after] else "fail"
        release = registry.register(
            manifest_for(part25[after]), at=at, label=after, verdict=verdict
        )
        if verdict == "fail":
            refused.append(row["id"])
            continue
        if registry.resolve("production") == release:
            continue
        if registry.rollback_target("production") == release and "roll back" in row["note"]:
            registry.rollback("production", at=at, note=row["id"])
        else:
            registry.promote("production", release, at=at, verdict="pass", note=row["id"])

    bad_passed = ids["r11-pasted-catalogue"]
    served = [
        e.release
        for e in registry.events
        if e.alias == "production" and e.kind in ("promote", "rollback")
    ]
    check(
        "the alias never points at a release the suite failed",
        all(ships[registry.label(r)] for r in served),
    )
    check(
        "every bad move the suite catches is a refused registration",
        tuple(refused) == tuple(c for c in BAD_MOVES if c != "c16-promote-v1.4"),
    )
    check("the bad release the suite passed was served", bad_passed in served)
    check(
        "and then rolled back, and the log says so",
        bad_passed in registry.revoked("production")
        and any(e.kind == "rollback" and e.previous == bad_passed for e in registry.events),
    )
    check(
        "manifests of distinct Part 25 releases are distinct releases",
        len(set(ids.values())) == len(ids),
    )
    check(
        "the registry ends on what the history ends on",
        registry.label(registry.resolve("production") or "") == "r02-rename-lookup",
    )
    check(
        "every rollback lands on a release the suite passed",
        all(ships[registry.label(e.release)] for e in registry.events if e.kind == "rollback"),
    )
    check("known-good is not the revoked release", registry.known_good("production") != bad_passed)
    reloaded = Registry.from_json(registry.to_json())
    check("the registry round-trips through JSON", reloaded.to_json() == registry.to_json())
    return registry, {
        "refused": refused,
        "gate": {"suite": GATING_SUITE, "policy": "zero-tolerance", "verdicts": verdicts},
    }


# ---------------------------------------------------------------------------
# releases.json -- this repository's own product, read out of git
# ---------------------------------------------------------------------------

THROUGH = 29
"""The last release included. Fixed, so regenerating after later merges changes nothing."""

FILTERS = ("src/**", "parts/*/capstone/**")
"""The audited ``prompts/**, src/**`` filter, translated to this repository's layout."""

CONTENT = ("prompt", "tools", "model-local", "model-frontier", "corpus", "bridge", "evalset")
"""Components an answer is computed from directly. ``app``, ``code`` and ``baseline`` are reported separately."""


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def git_id(commit: str, path: str) -> str:
    """The git object id at a path, or ``""`` if the path does not exist there."""
    out = git("ls-tree", commit, "--", path).strip()
    return out.split()[2] if out else ""


def source_components(source: str) -> tuple[dict[str, str], list[str]]:
    tree = ast.parse(source)
    systems: dict[str, str] = {}
    tools: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign | ast.AnnAssign):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if (
                isinstance(target, ast.Name)
                and target.id.endswith("SYSTEM")
                and node.value is not None
            ):
                try:
                    value = ast.literal_eval(node.value)
                except ValueError:
                    continue
                if isinstance(value, str):
                    systems[target.id] = value
            if isinstance(target, ast.Name) and target.id == "_TOOLS":
                tools.append(ast.get_source_segment(source, node) or "")
        elif isinstance(node, ast.ClassDef) and node.name.endswith("Args"):
            tools.append(ast.get_source_segment(source, node) or "")
    return systems, tools


def build_releases() -> dict[str, Any]:
    log = git("log", "--merges", "--first-parent", "--format=%H%x09%s", "main").splitlines()
    merges: list[tuple[str, int]] = []
    for line in reversed(log):
        sha, subject = line.split("\t", 1)
        parts = [int(p) for p in re.findall(r"part-(\d+)", subject)]
        if subject.startswith("merge:") and parts and max(parts) <= THROUGH:
            merges.append((sha, max(parts)))
    rows: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None
    for sha, part in merges:
        folder = next(
            p
            for p in git("ls-tree", "--name-only", sha, "parts/").split()
            if p.startswith(f"parts/part-{part:02d}-")
        )
        source = git("show", f"{sha}:{folder}/capstone/app.py")
        systems, tools = source_components(source)
        config = git("show", f"{sha}:src/fsllm/config.py")
        models = re.findall(r'model: str = "([^"]+)"', config)
        components: dict[str, str] = {}
        if systems:
            components["prompt"] = digest(canonical(systems))
        if tools:
            components["tools"] = digest("\n\n".join(tools))
        components["model-local"], components["model-frontier"] = models[0], models[1]
        for name, path in (
            ("corpus", "parts/part-07-chunking-embeddings/data/corpus"),
            ("bridge", "parts/part-12-graph-rag/data/bridge"),
            ("evalset", "parts/part-07-chunking-embeddings/data/evalset.json"),
            ("baseline", f"{folder}/capstone/baseline.json"),
            ("app", f"{folder}/capstone/app.py"),
            ("code", "src/fsllm"),
        ):
            oid = git_id(sha, path)
            if oid:
                components[name] = oid
        manifest = Manifest(components=components, vias={"model-local": "tag"})
        changed = git("diff", "--name-only", previous["commit"], sha).split() if previous else []
        moved = sorted(
            name
            for name in set(components) | set(previous["components"] if previous else {})
            if previous and components.get(name, "") != previous["components"].get(name, "")
        )
        row = {
            "version": f"v0.{part}",
            "part": part,
            "commit": sha,
            "components": dict(sorted(components.items())),
            "vias": {"model-local": "tag"},
            "id": manifest.id,
            "system_constants": sorted(systems),
            "paths_changed": len(changed),
            "triggered": bool(previous) and triggered(changed, FILTERS),
            "moved": moved,
        }
        rows.append(row)
        previous = row

    transitions = rows[1:]
    count = lambda name: sum(name in r["moved"] for r in transitions)  # noqa: E731
    check(
        "releases run from v0.2 to v0.29, one per merge",
        [r["part"] for r in rows] == list(range(2, THROUGH + 1)),
    )
    check(
        "the default model ids never moved in twenty-seven releases",
        count("model-local") == 0 and count("model-frontier") == 0,
    )
    local = classify(Ref("model", rows[-1]["components"]["model-local"], "tag"))
    frontier = classify(Ref("model", rows[-1]["components"]["model-frontier"]))
    check(
        "both default model ids are labels rather than pins",
        local.state == "labelled" and frontier.state == "labelled",
    )
    check("the capstone itself moved in every release", count("app") == len(transitions))
    unmoved = [r["version"] for r in transitions if "code" not in r["moved"]]
    check("the package tree moved in every release but one, v0.3", unmoved == ["v0.3"])
    check("the path filter fires on every release", all(r["triggered"] for r in transitions))
    prompt_moves = [r["part"] for r in transitions if "prompt" in r["moved"]]
    check("the system prompts moved in exactly three releases", len(prompt_moves) == 3)
    check(
        "content moved in fewer releases than the filter fired",
        sum(any(c in r["moved"] for c in CONTENT) for r in transitions) < len(transitions),
    )
    corpus_ids = {
        r["components"]["corpus"] for r in rows if r["part"] >= 7 and "corpus" in r["components"]
    }
    check("the corpus tree is one content address from v0.7 to v0.29", len(corpus_ids) == 1)
    check(
        "consecutive releases are distinct manifests",
        all(a["id"] != b["id"] for a, b in itertools.pairwise(rows)),
    )
    by_hand = sum(
        1
        for a, b in itertools.pairwise(rows)
        if a["components"].get("prompt") != b["components"].get("prompt")
    )
    check(
        "prompt moves counted by direct comparison agree with the moved lists",
        by_hand == len(prompt_moves),
    )

    content_moves = [r["part"] for r in transitions if any(c in r["moved"] for c in CONTENT)]
    return {
        "source": "derived: git history of this repository's main branch, merges only, first parent",
        "generator": "make_fixtures.py",
        "through": f"v0.{THROUGH}",
        "filters": list(FILTERS),
        "note": (
            "Component ids are content addresses: git tree and blob ids for directories and files, "
            "sha256 over the module-level *SYSTEM constants and over the source of _TOOLS and the *Args "
            "classes. The tools digest is a source-level proxy for the contract, and says so."
        ),
        "releases": rows,
        "summary": {
            "releases": len(rows),
            "transitions": len(transitions),
            "triggered": sum(r["triggered"] for r in transitions),
            "moved": {name: count(name) for name in (*CONTENT, "baseline", "app", "code")},
            "content_moved_in": content_moves,
            "prompt_moved_in": prompt_moves,
        },
    }


def write(name: str, payload: dict[str, Any]) -> None:
    (HERE / name).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    history = build_history()
    registry, meta = build_registry(history)
    releases = build_releases()

    failed = [name for name, ok in CHECKS if not ok]
    for name, ok in CHECKS:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} properties hold")
    if failed:
        print("refusing to write; fix the fixture, not the check", file=sys.stderr)
        return 1

    write("history.json", history)
    payload = registry.to_json()
    payload = {
        "source": "derived: history.json replayed under the registry design, gated by Part 25's answer suite",
        "generator": "make_fixtures.py",
        "gate": meta["gate"],
        "refused": meta["refused"],
        **payload,
    }
    write("registry.json", payload)
    write("releases.json", releases)
    print(
        f"history.json: {len(history['changes'])} changes over {len(history['releases'])} labelled releases"
    )
    print(f"registry.json: {len(registry.releases)} releases, {len(registry.events)} events")
    print(f"releases.json: {len(releases['releases'])} releases of this product")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
