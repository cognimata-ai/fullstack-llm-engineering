"""One service, three deployment targets, one latency table.

Run it::

    uv run python parts/part-29-serving/worked_example.py

Nothing here needs a model, a key, a network or a Docker daemon. The image and
cold-start numbers were measured once by ``data/measure.py`` and committed; the
probe, deadline, framing and scaling numbers are arithmetic and are computed
here every time you run it.
"""

from __future__ import annotations

import json
import pathlib

from fsllm.deploy import (
    ColdShare,
    DeployRow,
    Policy,
    Target,
    appears_in,
    boots_before,
    carried,
    cold_share,
    compare_targets,
    earns_its_keep,
    hardening,
    invalidates,
    load_builds,
    parse_dockerfile,
    poisson_cold_share,
    reacts_in,
    read_back,
    serves,
    signal,
    simulate,
    symmetric,
    thrash,
)
from fsllm.serve import SCENARIOS as SERVE_SCENARIOS
from fsllm.serve import (
    Chain,
    Dependency,
    Frame,
    Hop,
    Lifespan,
    ProbeConfig,
    ProbeSpec,
    Step,
    amplification,
    binding,
    browser_reads,
    budgets,
    cache_divergence,
    cascades,
    commitment,
    conformance,
    crashloop,
    load_observations,
    per_worker,
    predict,
    probe,
    survives,
    terminated,
    unfailable,
)

DATA = pathlib.Path(__file__).resolve().parent / "data"

DEPENDENCIES = (
    Dependency(name="database", downstream=True, required=True),
    Dependency(name="search", downstream=True, required=True),
    Dependency(name="model", downstream=True, required=True),
)


def rule(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


# ---------------------------------------------------------------------------


def probes() -> None:
    rule("1. The health check that cannot fail")

    published = ProbeSpec(
        kind="readiness", checks=("database", "search", "model"), policy="published"
    )
    strict = ProbeSpec(kind="readiness", checks=("database", "search", "model"), policy="strict")

    for spec in (published, strict):
        reach = unfailable(spec, DEPENDENCIES)
        print(f"  {reach.describe()}")

    print()
    everything_down = dict.fromkeys(published.checks, False)
    answer = probe(published, DEPENDENCIES, everything_down)
    print(
        f"  everything down, published policy: HTTP {answer.http_status}, status {answer.status!r}"
    )
    print(f"    the load balancer keeps this instance: {answer.serving}")
    answer = probe(strict, DEPENDENCIES, everything_down)
    print(
        f"  everything down, strict policy:    HTTP {answer.http_status}, status {answer.status!r}"
    )
    print(f"    the load balancer keeps this instance: {answer.serving}")

    rule("2. The probe that restarts a working container")

    liveness = ProbeSpec(kind="liveness", checks=("model",), policy="strict")
    config = ProbeConfig(spec=liveness, period_s=10.0, failure_threshold=3)
    print(f"  downstream dependencies in the liveness probe: {cascades(liveness, DEPENDENCIES)}")
    loop = crashloop(config, DEPENDENCIES, down=["model"], outage_s=300.0, boot_s=20.0)
    print(
        f"  a {loop.outage_s:.0f}s model outage restarts the container {loop.restarts} times "
        f"(detect {loop.detect_s:.0f}s, boot {loop.boot_s:.0f}s)"
    )
    print(f"  can a restart fix it? {loop.curable}")
    print(f"  extra downtime the restarts caused: {loop.unavailable_s:.0f}s")

    safe = ProbeConfig(spec=ProbeSpec(kind="liveness"), period_s=10.0, failure_threshold=3)
    print(
        f"  the same outage with no dependency in the probe: {crashloop(safe, DEPENDENCIES, down=['model'], outage_s=300.0, boot_s=20.0).restarts} restarts"
    )

    boot = boots_before(config, 90_000.0)
    print(
        f"  and a 90s model load behind that same probe: survives={boot.survives}, "
        f"margin {boot.margin_s:+.0f}s"
    )


def deadlines() -> None:
    rule("3. Four deadlines, one of which fires")

    raw = json.loads((DATA / "chains.json").read_text(encoding="utf-8"))
    for row in raw["chains"]:
        chain = Chain(tuple(Hop(**hop) for hop in row["hops"]))
        bind = binding(chain)
        amp = amplification(chain)
        waste = sum(budget.wasted for budget in budgets(chain))
        print(
            f"  {row['name']:24s} binds at {bind.hop:7s} {bind.effective_s:7.1f}s  "
            f"unreachable={bind.vacuous}  amplification={amp.factor}x  wasted attempts={waste}"
        )
    print()
    print("  the published pairing, hop by hop:")
    published = next(row for row in raw["chains"] if row["name"] == "published-pairing")
    chain = Chain(tuple(Hop(**hop) for hop in published["hops"]))
    for budget in budgets(chain):
        allowed = "unbounded" if budget.allowed_s == float("inf") else f"{budget.allowed_s:.0f}s"
        print(f"    {budget.hop:7s} needs {budget.needs_s:7.1f}s, allowed {allowed}")


def streaming() -> None:
    rule("4. What a streamed failure looks like on the wire")

    for stage in ("handler", "response", "generator"):
        result = commitment(stage)
        print(
            f"  failure at {stage:10s} -> HTTP {result.status}, "
            f"{result.bytes_sent} body bytes, codes still reachable {result.reachable}"
        )

    print()
    frames = (
        Frame(kind="metadata", data={"sources": ["doc-1"], "chunks_used": 3}),
        Frame(kind="chunk", data={"chunk": "The lead time is "}),
        Frame(kind="chunk", data={"chunk": "four weeks."}),
    )
    with_done = (*frames, Frame(kind="done", data={"done": True}))
    for label, sequence, closed in (
        ("died mid-stream", frames, False),
        ("no terminator", frames, True),
        ("with a done frame", with_done, True),
    ):
        result = terminated(sequence, dialect="sse", chunk_terminated=closed)
        print(f"  {label:18s} decidable={result.decidable!s:5s} -- {result.reason}")

    print()
    for media in ("text/event-stream", "text/plain"):
        print(f"  a browser EventSource accepts {media!r}: {browser_reads(media)}")

    print()
    for dialect in ("sse", "ndjson", "raw"):
        fidelity = survives(with_done, dialect)
        print(f"  {dialect:7s} round-trips {fidelity.survived}/{fidelity.total} frames")

    print()
    answer = "Two things matter here:\n  - the lead time\n  - the certification"
    divergence = cache_divergence(answer)
    print("  the same answer served from cache rather than generated:")
    print(f"    identical: {divergence.equal}; destroyed: {divergence.lost}")
    print(f"    {divergence.replayed!r}")

    print()
    lifespan = Lifespan(
        (
            Step(name="telegram-bot", singleton=True, cost_s=1.5),
            Step(name="create-index", singleton=True, cost_s=0.8),
            Step(name="http-client", singleton=False, cost_s=0.05),
        )
    )
    workers = per_worker(lifespan, 4)
    print(f"  `--workers 4` runs these once per process: {workers.repeated}")
    print(f"    {workers.duplicated} extra executions, {workers.wasted_s:.1f}s of extra startup")


def conformance_check() -> None:
    rule("5. Our reading against a real ASGI stack")

    recorded = load_observations(DATA / "scenarios.json")
    raw = json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))
    report = conformance(tuple(predict(name) for name in SERVE_SCENARIOS), recorded)
    versions = ", ".join(f"{name} {value}" for name, value in raw["versions"].items())
    print(f"  {report.describe()}  ({versions}, recorded {raw['recorded']})")
    for name in ("stream-early-error", "stream-before-response"):
        row = raw["observations"][name]
        print(
            f"    {name:24s} HTTP {row['status']} {row['media_type']:18s} "
            f"chunked={row['chunked']} terminated={row['terminated']} body={len(row['body'])}B"
        )
    pitfall = raw["observations"]["readiness-strict-unresolvable"]
    print(f"    {'annotation pitfall':24s} HTTP {pitfall['status']} -- {pitfall['body'][:48]!r}")


def images() -> None:
    rule("6. Three Dockerfiles for one service")

    meta, builds = load_builds(DATA / "builds.json")
    for name in ("single", "published", "hardened"):
        build = builds[name]
        dockerfile = parse_dockerfile((DATA / "dockerfiles" / f"Dockerfile.{name}").read_text())
        harden = hardening(dockerfile)
        carries = carried(dockerfile)
        whole = any(carry.whole_stage for carry in carries)
        print(
            f"  {name:10s} {build.megabytes:9.1f} MB  layers={build.layers:2d}  "
            f"user={build.user:6s}  healthcheck={build.healthcheck!s:5s}  "
            f"ships-builder={harden.ships_builder!s:5s}  copies-whole-tree={whole}"
        )
    print(f"  (docker {meta['docker']}, {meta['machine']}, recorded {meta['recorded']})")

    print()
    print(f"  {earns_its_keep(builds['single'], builds['published']).verdict}")
    print(f"  {earns_its_keep(builds['published'], builds['hardened']).verdict}")

    print()
    raw = json.loads((DATA / "builds.json").read_text(encoding="utf-8"))
    print(
        f"  the version the published image reports, unbuilt-with-args: {raw['version_arg']['default']!r}"
    )
    print(
        f"  the same image built with --build-arg VERSION=1.2.3:        {raw['version_arg']['overridden']!r}"
    )
    print(
        f"  the venv records interpreter {raw['interpreter']['venv_records']}; "
        f"the image runs {raw['interpreter']['image_runs']}"
    )

    print()
    dockerfile = parse_dockerfile((DATA / "dockerfiles" / "Dockerfile.hardened").read_text())
    for changed in ("src/app.py", "uv.lock"):
        result = invalidates(dockerfile, changed)
        print(
            f"  editing {changed:12s} rebuilds {len(result.rebuilt):2d} steps, "
            f"keeps {len(result.cached):2d}; first to see it: {result.first}"
        )


def cold_starts() -> tuple[dict[str, ColdShare], dict[str, float]]:
    rule("7. Who pays the cold start")

    raw = json.loads((DATA / "arrivals.json").read_text(encoding="utf-8"))
    builds = json.loads((DATA / "builds.json").read_text(encoding="utf-8"))
    boot_ms = sorted(builds["cold_start_ms"]["hardened"])
    median_boot = boot_ms[len(boot_ms) // 2]

    target = Target(
        name="scale-to-zero",
        mode="scale-to-zero",
        boot_ms=median_boot,
        idle_timeout_s=raw["idle_timeout_s"],
    )
    shares: dict[str, ColdShare] = {}
    for row in raw["traffic"]:
        share = cold_share(target, [float(gap) for gap in row["gaps"]])
        shares[str(row["name"])] = share
        appearance = appears_in(share.share)
        print(
            f"  {row['name']:8s} ({row['layer']:9s}) mean gap {row['mean_gap_s']:6.1f}s  "
            f"cold {share.cold:3d}/{share.n:3d} = {share.share:.4f}  {appearance.describe()}"
        )

    modelled = poisson_cold_share(1.0 / float(raw["mean_gap_s"]), float(raw["idle_timeout_s"]))
    print(
        f"  {'modelled':8s} (exp(-rate*T))            "
        f"                       {modelled:.4f}  {appears_in(modelled).describe()}"
    )
    print()
    print("  the model and the measurement of the SAME mean rate land on opposite sides of p95.")
    return shares, {"boot_ms": median_boot}


def autoscaling() -> None:
    rule("8. The policy, and the two things it cannot see")

    policy = Policy(
        metric="invocations-per-instance",
        target_value=4.0,
        adjustment=1.0,
        min_capacity=1,
        max_capacity=6,
        scale_out_cooldown_s=200.0,
        scale_in_cooldown_s=200.0,
    )
    print(f"  configured target {policy.target_value}, applied target {policy.applied_target}")
    for drift in read_back(policy, {"target_value": policy.applied_target, "min_capacity": 1}):
        mark = "ok" if drift.agrees else "DRIFT"
        print(
            f"    [{mark:5s}] {drift.field}: configured {drift.configured}, applied {drift.applied}"
        )
    print(
        f"  cooldowns symmetric: {symmetric(policy)}  (scale-out late drops requests; scale-in late costs money)"
    )

    print()
    reaction = reacts_in(policy, boot_s=90.0)
    print(f"  {reaction.describe()}")
    for burst in (60.0, 600.0):
        print(f"    a {burst:.0f}s burst is served by that policy: {serves(reaction, burst)}")

    print()
    raw = json.loads((DATA / "arrivals.json").read_text(encoding="utf-8"))
    work = [float(value) for value in raw["work"]["values"]]
    for metric in ("invocations-per-instance", "tokens-per-instance"):
        print(f"  {signal(metric, work).describe()}")

    print()
    for row in raw["bursts"]:
        arrivals = [int(value) for value in row["arrivals"]]
        result = simulate(policy, arrivals, service_s=2.0, boot_s=90.0, step_s=float(row["step_s"]))
        first = "never" if result.first_scale_s is None else f"{result.first_scale_s:.0f}s"
        load_ends = max((index for index, count in enumerate(arrivals) if count > 10), default=-1)
        ends = f"{(load_ends + 1) * float(row['step_s']):.0f}s" if load_ends >= 0 else "-"
        print(
            f"  {row['name']:10s} load ends {ends:>6s}  capacity arrives {first:>6s}  "
            f"served {result.served:4d}  shed {result.shed:4d}  peak queue {result.peak_queue:3d}  "
            f"reversals {thrash(result)}"
        )


def table(shares: dict[str, ColdShare], measured: dict[str, float]) -> None:
    rule("9. The latency table, with every column labelled")

    serving = json.loads((DATA / "serving.json").read_text(encoding="utf-8"))
    warm = {name: values for name, values in serving["samples"].items()}
    median = {name: sorted(values)[len(values) // 2] for name, values in warm.items()}
    boot_ms = measured["boot_ms"]

    rows = [
        DeployRow(
            target="in-process (control)",
            mode="always-on",
            serve_ms=median["in-process"],
            boot_ms=0.0,
            load_ms=0.0,
            cold=ColdShare(mode="always-on", n=0, cold=0, share=0.0, source="measured"),
            n=len(warm["in-process"]),
        ),
        DeployRow(
            target="container",
            mode="always-on",
            serve_ms=median["loopback"],
            boot_ms=boot_ms,
            load_ms=0.0,
            cold=ColdShare(mode="always-on", n=0, cold=0, share=0.0, source="measured"),
            n=len(warm["loopback"]),
        ),
        DeployRow(
            target="container + ingress",
            mode="always-on",
            serve_ms=median["two-hop"],
            boot_ms=boot_ms,
            load_ms=0.0,
            cold=ColdShare(mode="always-on", n=0, cold=0, share=0.0, source="measured"),
            n=len(warm["two-hop"]),
        ),
        DeployRow(
            target="scale-to-zero",
            mode="scale-to-zero",
            serve_ms=median["loopback"],
            boot_ms=boot_ms,
            load_ms=0.0,
            cold=shares["smooth"],
            n=len(warm["loopback"]),
        ),
        DeployRow(
            target="per-request (+model load)",
            mode="per-request",
            serve_ms=median["loopback"],
            boot_ms=boot_ms,
            load_ms=45_000.0,
            cold=ColdShare(mode="per-request", n=400, cold=400, share=1.0, source="measured"),
            n=len(warm["loopback"]),
        ),
    ]
    print(compare_targets(rows).table())

    print()
    modelled = poisson_cold_share(1.0 / 40.0, 120.0)
    mixed = compare_targets(
        [
            rows[3],
            DeployRow(
                target="scale-to-zero (modelled)",
                mode="scale-to-zero",
                serve_ms=median["loopback"],
                boot_ms=boot_ms,
                load_ms=0.0,
                cold=ColdShare(
                    mode="scale-to-zero", n=400, cold=0, share=modelled, source="modelled"
                ),
                n=len(warm["loopback"]),
            ),
        ]
    )
    print(mixed.table())


def main() -> int:
    probes()
    deadlines()
    streaming()
    conformance_check()
    images()
    shares, measured = cold_starts()
    autoscaling()
    table(shares, measured)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
