"""What a version is, what the gate saw, and how long the canary had to run.

Run it::

    uv run python parts/part-30-llmops/worked_example.py

Nothing here needs a model, a key, a network or a clock. The hash tables, the
install footprints and the pool census were measured once by ``data/measure.py``
and committed. Everything else is arithmetic, a replay of a labelled history, or a
read of this repository's own git history, and is computed every time you run it.
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics

from fsllm.judge import rubric_text
from fsllm.registry import (
    Manifest,
    Ref,
    Registry,
    census,
    component_rollback,
    diff,
    digest,
    exposure,
    resurrection,
    reused_labels,
    rollback_plan,
)
from fsllm.rollout import (
    DESIGNS,
    PUBLISHED,
    Recorded,
    RolloutRow,
    SaltedDigest,
    Suite,
    Traffic,
    compare_strategies,
    consistency,
    design_effect,
    detection,
    gate_bill,
    load_history,
    mixed_sessions,
    mixed_share,
    peeking,
    price_ratio,
    replay,
    stage_power,
    switches,
)
from fsllm.tokens import estimate
from fsllm.types import user

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
DATA07 = HERE.parent / "part-07-chunking-embeddings" / "data"
DATA11 = HERE.parent / "part-11-rag-evaluation" / "data"
DATA29 = HERE.parent / "part-29-serving" / "data"


def load(path: pathlib.Path) -> dict[str, object]:
    loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def heading(text: str) -> None:
    print(f"\n{text}\n{'-' * len(text)}")


# --- 1. what a version is -------------------------------------------------------------------


def references() -> None:
    heading("1. Every reference a release depends on, classified")
    vectors = load(DATA07 / "vectors-bge-small-en-v1.5.json")
    releases = load(DATA / "releases.json")["releases"]
    corpus = releases[-1]["components"]["corpus"]  # type: ignore[index]
    layouts = {
        "the audited MLOps chapter": [
            Ref("prompt (CI)", "prompts/customer-service/production.txt", "symlink"),
            Ref("prompt (traffic)", "v2.0", "env"),
            Ref("golden set", "eval/golden-set-v2.json", "file"),
            Ref("model", "claude-opus-4-6"),
            Ref("judge", "claude-haiku-4-5-20251001"),
        ],
        "Packt's pipelines": [
            Ref(
                "image",
                "992382797823.dkr.ecr.eu-central-1.amazonaws.com/zenml-rlwlcs:latest",
                "tag",
            ),
            Ref("dataset", "mlabonne/llmtwin", "repo"),
            Ref("model", "mlabonne/TwinLlama-3.1-8B-DPO", "repo"),
            Ref("embedding", "sentence-transformers/all-MiniLM-L6-v2", "repo"),
            Ref("artifact", "cleaned_documents", "tag"),
            Ref("judge", "gpt-4o-mini"),
        ],
        "this product, v0.29": [
            Ref("model (local)", "llama3.2:1b", "tag"),
            Ref("model (frontier)", "claude-opus-5"),
            Ref("embedding", str(vectors["model"]), "repo"),
            Ref("vectors", str(vectors["bin_sha256"])),
            Ref("corpus", str(corpus)),
            Ref("image version", "0.1.0"),
            Ref("serve extra", "fastapi>=0.115", "range"),
        ],
    }
    for name, refs in layouts.items():
        counted = census(refs)
        print(f"{name}: {counted.summarise()}")
        for pinning in counted.pinnings:
            if pinning.state != "pinned":
                print(f"    {pinning.state:9} {pinning.ref.component:17} {pinning.why}")


def own_releases() -> None:
    heading("2. This product's own releases, read out of git")
    data = load(DATA / "releases.json")
    summary = data["summary"]
    rows = data["releases"]
    print(
        f"{summary['releases']} releases, {summary['transitions']} transitions; the path filter "  # type: ignore[index]
        f"{' and '.join(data['filters'])} fired on {summary['triggered']}"  # type: ignore[index]
    )
    for name, count in summary["moved"].items():  # type: ignore[index]
        print(f"    {name:15} moved in {count:2d} of {summary['transitions']}")  # type: ignore[index]
    print(f"    something an answer reads moved in releases {summary['content_moved_in']}")  # type: ignore[index]
    before = Manifest(components=rows[12]["components"], vias=rows[12]["vias"])  # type: ignore[index]
    after = Manifest(components=rows[13]["components"], vias=rows[13]["vias"])  # type: ignore[index]
    print(f"    {rows[12]['version']} -> {rows[13]['version']}:")  # type: ignore[index]
    for change in diff(before, after):
        print(f"      {change.summarise()}")
    print(f"    labelled, not pinned, in every release: {after.labelled}")


def version_labels() -> None:
    heading("3. A version typed by a person, against a version derived from content")
    defaults = {}
    for name in ("single", "published", "hardened"):
        text = (DATA29 / "dockerfiles" / f"Dockerfile.{name}").read_text(encoding="utf-8")
        match = re.search(r"^ARG VERSION=(\S+)", text, re.MULTILINE)
        defaults[name] = match.group(1) if match else ""
        print(f"    Dockerfile.{name:10} ARG VERSION default: {defaults[name] or '(none)'}")
    rows = load(DATA / "releases.json")["releases"]
    label = defaults["published"]
    builds = [(label, row["id"]) for row in rows]  # type: ignore[union-attr, index]
    for reuse in reused_labels(builds):
        print(f"    built from Dockerfile.published with no --build-arg, {reuse.summarise()}")
    versions = {Manifest(components=row["components"], vias=row["vias"]).version for row in rows}  # type: ignore[union-attr, index]
    print(
        f"    a version derived from each manifest names {len(versions)} releases {len(versions)} ways"
    )
    probe = load(DATA29 / "builds.json")["version_arg"]
    print(
        f"    measured in Part 29: no --build-arg reports {probe['default']!r}; one reports {probe['overridden']!r}"
    )  # type: ignore[index]


# --- 2. the log ---------------------------------------------------------------------------------


def rollback() -> None:
    heading("4. A rollback is a pointer move with a memory")
    registry = Registry()
    base = {
        "tools": digest("tools"),
        "corpus": digest("corpus"),
        "model": "claude-haiku-4-5-20251001",
    }
    ids = {}
    for n, label in enumerate(("v2.0", "v2.1", "v2.2")):
        manifest = Manifest(components={**base, "prompt": digest(label)})
        ids[label] = registry.register(manifest, at=f"day {n}", label=label, verdict="pass")
    registry.promote("production", ids["v2.0"], at="day 3", verdict="pass")
    registry.promote("production", ids["v2.1"], at="day 4", verdict="pass")
    registry.rollback("production", at="day 5")
    registry.promote("production", ids["v2.2"], at="day 6", verdict="pass")
    print(f"    {resurrection(registry, 'production').summarise()}")

    logged = Registry.load(DATA / "registry.json")
    payload = load(DATA / "registry.json")
    print(
        f"\n    registry.json: gated by Part 25's {payload['gate']['suite']} suite, {len(logged.events)} events"
    )  # type: ignore[index]
    for event in logged.events:
        if event.kind == "register" and event.verdict == "fail":
            print(f"      refused   {logged.label(event.release)}")
        elif event.kind in ("promote", "rollback"):
            print(f"      {event.kind:9} {logged.label(event.release):24} {event.note}")
    print(f"    revoked: {[logged.label(r) for r in logged.revoked('production')]}")
    print(f"    known good: {logged.label(logged.known_good('production') or '')}")

    print()
    print(
        f"    {exposure({'prompt': 3, 'tools': 3, 'corpus': 3, 'model': 3}, len(logged.evaluated())).summarise()}"
    )
    live = logged.releases[logged.resolve("production") or ""]
    narrow = logged.releases[logged.by_label("r07-narrow-search")]
    rolled, evaluated = component_rollback(live, "params", narrow.components["params"], logged)
    print(f"    rolling back only params gives {rolled.version}: evaluated={evaluated}")

    previous = logged.releases[logged.by_label("r04-extra-step")]
    plan = rollback_plan(live, previous, state={"memory": 212, "sessions": 40})
    print("    suppose the live release wrote 212 memories and 40 conversations are open:")
    for line in plan.summarise().splitlines():
        print(f"      {line}")


# --- 3. which artifact the gate evaluated ----------------------------------------------------------


def gate_designs() -> None:
    heading("5. Three gates, one history, and what each one actually evaluated")
    initial, changes, good, _ = load_history(DATA / "history.json")
    replays = {design.name: replay(design, initial, changes, good) for design in DESIGNS}
    for run in replays.values():
        print(f"    {run.summarise()}")
    for run in replays.values():
        print(f"    {run.score.summarise()}")
    published = {e.change: e for e in replays["published"].evaluations}
    print("\n    the same release, twice, under the published layout:")
    for change_id in ("c04-cap-served", "c13-cap-served"):
        print(f"      {published[change_id].summarise()}")
    print(f"    exposed by {PUBLISHED.name}: {', '.join(replays['published'].exposed)}")


# --- 4. who sees the canary -----------------------------------------------------------------------


def assignment() -> None:
    heading("6. hash() is salted per process")
    data = load(DATA / "buckets.json")
    units = data["units"]
    processes = [
        Recorded(name, dict(zip(units, table, strict=True)))  # type: ignore[arg-type]
        for name, table in data["processes"].items()  # type: ignore[union-attr]
    ]
    workers = [
        Recorded(name, dict(zip(units, table, strict=True)))  # type: ignore[arg-type]
        for name, table in data["workers"]["tables"].items()  # type: ignore[index]
    ]
    print(
        f"    recorded on python {data['recorded']['python']}, uvicorn {data['workers']['uvicorn']} ({data['workers']['start_method']})"
    )  # type: ignore[index]
    print(f"    {consistency(processes, units, 0.05).summarise()}")  # type: ignore[arg-type]
    print(f"    {consistency(workers, units, 0.05).summarise()}")  # type: ignore[arg-type]
    salted = [SaltedDigest("prompt-v2.1")] * 4
    print(f"    {consistency(salted, units, 0.05).summarise()}")  # type: ignore[arg-type]
    sessions = {f"s{i}": units[i * 10 : (i + 1) * 10] for i in range(100)}  # type: ignore[index]
    print(
        f"    ten-turn conversations seeing both prompts at 5%: closed form {mixed_share(0.05, 10):.3f}, "
        f"measured {mixed_sessions(processes[0], sessions, 0.05):.3f}; "
        f"{switches(0.05, 10):.3f} expected switches each"
    )


def canary() -> None:
    heading("7. How long a stage takes, and who pays for it")
    traffic = Traffic(per_hour=1000, observed=0.05)
    print("    a doubling from 4% to 8% failures, 1000 requests an hour, 5% of outcomes observed:")
    for share in (0.01, 0.05, 0.5, 0.8):
        print(f"      {detection(traffic, share, 0.04, 0.08).summarise()}")
    print("    'CANARY_TRAFFIC_PCT=5 for 24 hours', at three traffic rates:")
    for per_hour in (100, 1000, 10000):
        power = stage_power(Traffic(per_hour, observed=0.05), 0.05, 24, 0.04, 0.08)
        print(f"      {per_hour:6d} requests/h -> power {power:.3f}")
    print(f"    {peeking(1, 200, 0.04).summarise()}")
    print(f"    {peeking(24, 20, 0.04).summarise()}")
    rows = [
        RolloutRow(
            "by request",
            "request",
            0.05,
            detection(traffic, 0.05, 0.04, 0.08),
            mixed_share(0.05, 10),
        ),
        RolloutRow(
            "by user",
            "user",
            0.05,
            detection(Traffic(1000, 0.05, per_unit=8, icc=0.2), 0.05, 0.04, 0.08),
            0.0,
            deff=design_effect(8, 0.2),
        ),
    ]
    print()
    for line in compare_strategies(rows).table().splitlines():
        print(f"    {line}")


# --- 5. what the gate costs ----------------------------------------------------------------------------


def gate_cost() -> None:
    heading("8. What the gate costs, on both paths")
    answers = load(DATA11 / "answers.json")["answers"]
    verdicts = load(DATA11 / "verdicts.json")["verdicts"]
    rubric = rubric_text()
    answer_in = [
        estimate([user(f"{a['context']}\n\nQuestion: {a['question']}")]).tokens  # type: ignore[index]
        for a in answers  # type: ignore[union-attr]
    ]
    judge_in = [
        estimate(
            [user(f"{a['question']}\n{a['answer']}\n{a['context']}")],
            system=rubric,  # type: ignore[index]
        ).tokens
        for a in answers  # type: ignore[union-attr]
    ]
    answer_out = [estimate([user(a["answer"])]).tokens for a in answers]  # type: ignore[index, union-attr]
    judge_out = [estimate([user(json.dumps(v))]).tokens for v in verdicts]  # type: ignore[union-attr]
    suite = Suite(
        cases=50,
        calls_per_case=2.0,
        input_tokens=round(statistics.mean(answer_in + judge_in)),
        output_tokens=round(statistics.mean(answer_out + judge_out)),
    )
    print(
        f"    the frozen fifty, answered and judged: {suite.calls:.0f} calls at ~{suite.input_tokens} "
        f"in / ~{suite.output_tokens} out (estimates, from Part 11's contexts and verdicts)"
    )
    releases = load(DATA / "releases.json")["summary"]
    for runs, why in (
        (releases["triggered"], "every release the path filter fired on"),
        (len(releases["content_moved_in"]), "every release whose content moved"),
    ):  # type: ignore[index]
        print(f"    {runs} runs -- {why}:")
        for model in ("claude-haiku-4-5", "claude-sonnet-5", "claude-opus-5"):
            print(f"      {gate_bill(suite, model=model, runs=runs).summarise()}")
        print(f"      {gate_bill(suite, model='llama3.2:1b', runs=runs, path='local').summarise()}")
    two_hundred = Suite(
        cases=200,
        calls_per_case=1.0,
        input_tokens=suite.input_tokens,
        output_tokens=suite.output_tokens,
    )
    print("    'Running 200 LLM eval calls on every PR costs ~$1-5 per PR':")
    for model in ("claude-haiku-4-5", "claude-opus-5"):
        print(f"      {gate_bill(two_hundred, model=model, runs=1).summarise()}")
    print(
        f"    'Haiku is 10x cheaper than Opus': input, output = {price_ratio('claude-opus-5', 'claude-haiku-4-5')}"
    )


def declined() -> None:
    heading("9. The tools the table of contents names, priced and declined")
    footprints = load(DATA / "footprints.json")
    for name, row in footprints["packages"].items():  # type: ignore[union-attr]
        units = row.get("distributions", row.get("packages"))
        noun = "distributions" if "distributions" in row else "npm packages"
        print(f"    {name:14} {row['version']:9} {units:4d} {noun:13} {row['megabytes']:8.1f} MB")
    pool = load(DATA / "pool.json")
    print(
        f"    in the {pool['repositories']} audited repositories: mentioned in {pool['mentioned_in']}; "
        f"registry calls: {len(pool['registry_operations'])}"  # type: ignore[arg-type]
    )
    for op in pool["registry_operations"]:  # type: ignore[union-attr]
        kind = "community" if op["community"] == "true" else "first-party"
        print(f"      {op['repo']:38} {kind:11} {op['path']}")


def main() -> None:
    references()
    own_releases()
    version_labels()
    rollback()
    gate_designs()
    assignment()
    canary()
    gate_cost()
    declined()


if __name__ == "__main__":
    main()
