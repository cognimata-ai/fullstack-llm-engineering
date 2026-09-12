"""Gate a release: the assertions, what they can see, and what a hard gate costs.

Six sections, none of which calls a model. Every number below is computed from
three committed files -- twenty agent runs (fourteen executed against Part 13's
real tools over the shared corpus, six authored), thirty-four assertion cases in
the schema ``oxbshw/LLM-Agents-Ecosystem-Handbook`` publishes, and fourteen
releases whose good/bad label is a set-membership check over what the tools
returned.

1. **The corpus decides the suite.** The tool surface a trajectory corpus
   exercised, and which assertions it can therefore never make fail.
2. **Three outcomes, not two.** Applicability belongs to the run, reachability
   to the harness, and a cap has an operating point at both ends.
3. **The assertion that had to be added.** What ``must_call`` does on a release
   that deleted the tool.
4. **The arithmetic of a hard gate.** What zero tolerance costs on a suite of
   any size that is not deterministic.
5. **The gate is a classifier.** Both error rates, over labelled releases, for
   the trajectory suite and the answer suite separately.
6. **The baseline, and the ratchet.** Pinned against rolling over one release
   sequence.

Run it and read what it prints. This repository is eleven for eleven on defects
found that way rather than by the suite.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from fsllm.gate import (
    Baseline,
    Gate,
    Release,
    SuiteRun,
    ZeroTolerance,
    false_block,
    live_enough,
    load_releases,
    ratchet,
    realised_threshold,
    report,
    reruns_needed,
    resolves,
    tolerable_flake,
)
from fsllm.instrument import score_classifier
from fsllm.trajectory import (
    ADDED_ASSERTIONS,
    PUBLISHED_ASSERTIONS,
    Call,
    Case,
    Harness,
    Run,
    coverage,
    headroom,
    load_cases,
    load_runs,
    reachable,
    run_suite,
    surface,
    unchecked_failures,
    vacuous,
)

DATA = Path(__file__).resolve().parent / "data"

BASE_TOOLS = ("calculate", "lookup", "search")
LOOP_MAX_STEPS = 12
LOOP_BUDGET_USD = 0.05

PUBLISHED_CASE = Case(
    id="tc-2026-04-12-001",
    suite="tool_call",
    run="",
    assertions=MappingProxyType(
        {
            "must_call": ["search", "fetch_url"],
            "forbidden_calls": ["write_file"],
            "order": [["search", "fetch_url"]],
            "max_steps": 8,
            "max_cost_usd": 0.10,
        }
    ),
)
"""The example case that documents the schema, in this module's key names.

Adapted from ``oxbshw/LLM-Agents-Ecosystem-Handbook``'s
``evals/examples/eval_dataset.jsonl`` (MIT). The values are theirs; the key
names are this repository's, because two of theirs are ambiguous and one has
three spellings across the eight rows of that file.
"""


def banner(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


# --- 1. the corpus decides the suite -------------------------------------------


def the_corpus_decides_the_suite(runs: list[Run]) -> None:
    banner("1. What a trajectory corpus lets an assertion mean")
    shape = surface(runs)
    print(f"  this corpus     {shape.summarise()}")
    print(f"  orderable       {shape.orderable}")

    # The only public agent-trajectory corpus in the pool, as measured: fifty
    # runs, one tool, forty-eight of them a single call to it. Reconstructed
    # here as runs rather than committed -- that repository has no licence.
    published = [
        Run(
            id=f"zoomcamp-{i:02d}",
            question="a student question",
            answer="an answer",
            calls=(Call("search", {"query": "a query the model wrote"}),) * (2 if i < 2 else 1),
            steps=2 if i < 2 else 1,
            cost_usd=0.0033 if i == 0 else 0.0014,
            layer="derived",
        )
        for i in range(50)
    ]
    published_shape = surface(published)
    print(f"  published shape {published_shape.summarise()}")
    print(f"  orderable       {published_shape.orderable}")

    print("\n  the published case's two caps, priced against each corpus:")
    for label, corpus in (("this corpus", runs), ("published corpus", published)):
        for h in headroom([PUBLISHED_CASE], corpus):
            print(f"    {label:18} {h.kind:14} {h.cap:g} vs {h.observed:g} -- {h.ratio:.1f}x")

    print("\n  the best suite each corpus can support, written over its own tools:")
    for label, tools, corpus in (
        ("this corpus", BASE_TOOLS, runs),
        ("published corpus", ("search",), published),
    ):
        shape = surface(corpus)
        best = Case(
            id=f"best-{label}",
            suite="tool_call",
            run="",
            assertions=MappingProxyType(
                {
                    "must_call": list(tools),
                    "must_succeed": list(tools),
                    "forbidden_calls": ["write_file"],
                    "max_steps": 8,
                    "args_match": {tools[0]: {"query": "x"}},
                    "max_cost_usd": 0.10,
                    **({"order": [[tools[0], tools[1]]]} if len(tools) > 1 else {}),
                }
            ),
        )
        verdicts = reachable(best, Harness(tools=tuple(sorted(tools))))
        live = sum(1 for v in verdicts if v.verdict == "live")
        dead = sum(1 for v in verdicts if v.verdict == "vacuous")
        idle = sum(1 for h in headroom([best], corpus) if h.idle)
        writable = len(best.kinds)
        print(
            f"    {label:18} {writable} of 7 kinds writable, {live} live, {dead} vacuous, "
            f"{idle} cap(s) above anything observed"
            + ("" if shape.orderable else "  -- `order` cannot be written at all")
        )


# --- 2. three outcomes ----------------------------------------------------------


def three_outcomes(runs: list[Run], cases: list[Case]) -> None:
    banner("2. Applicability belongs to the run; reachability to the harness")
    results = run_suite(cases, runs)
    counts = {
        outcome: sum(1 for r in results if r.outcome == outcome)
        for outcome in ("pass", "fail", "inapplicable")
    }
    print(f"  {len(results)} cases: " + ", ".join(f"{v} {k}" for k, v in counts.items()))

    print("\n  a case whose assertions this run never exercised:")
    price = next(run for run in runs if run.id == "price-sku-0907")
    never = Case(
        id="tc-never-exercised",
        suite="tool_call",
        run=price.id,
        assertions=MappingProxyType(
            {"order": [["lookup", "calculate"]], "args_match": {"search": {"query": "x"}}}
        ),
    )
    outcome = run_suite([never], runs)[0]
    print(f"    outcome {outcome.outcome}, {outcome.applied} applied, {outcome.skipped} skipped")
    for check in outcome.checks:
        print(f"      {check.kind:12} {check.outcome:13} {check.why[:60]}")
    print("    a boolean runner reports this case as a pass.")

    harness = Harness(tools=BASE_TOOLS, max_steps=LOOP_MAX_STEPS, budget_usd=LOOP_BUDGET_USD)
    cover = coverage(cases, harness)
    print(f"\n  {cover.summarise()}")
    for kind, (live, dead, broken) in cover.by_kind.items():
        if live or dead or broken:
            flag = "  <- every one of them green by construction" if live == 0 else ""
            print(f"    {kind:16} live {live:3}  vacuous {dead:3}  impossible {broken:3}{flag}")
    for case_id in vacuous(cases, harness):
        print(f"\n  dead case: {case_id}")
        for reach in reachable(next(c for c in cases if c.id == case_id), harness):
            print(f"    {reach.kind}({reach.detail}): {reach.why}")

    print("\n  the same case carries a cap with no slack and a cap with twelve times too much:")
    for h in headroom([c for c in cases if c.id == "tc-price-sku-0907"], runs):
        flag = "pinned" if h.pinned else ("idle" if h.idle else "")
        print(
            f"    {h.kind:14} cap {h.cap:<8g} run worst {h.observed:<10g} {h.ratio:6.2f}x  {flag}"
        )


# --- 3. the assertion that had to be added --------------------------------------


def the_assertion_that_had_to_be_added(cases: list[Case]) -> None:
    banner("3. A failed call still carries its name")
    print(f"  published: {', '.join(PUBLISHED_ASSERTIONS)}")
    print(f"  added:     {', '.join(ADDED_ASSERTIONS)}")

    releases = dict(load_releases(DATA / "releases.json"))
    dropped = next(runs for release, runs in releases.items() if release.id == "r08-drop-lookup")
    mine = [c for c in cases if c.suite == "tool_call" and c.run in {r.id for r in dropped}]
    stripped = [
        Case(
            id=c.id,
            suite=c.suite,
            run=c.run,
            assertions={k: v for k, v in c.assertions.items() if k != "must_succeed"},
            tags=c.tags,
            matcher=c.matcher,
        )
        for c in mine
    ]
    published_only = run_suite(stripped, list(dropped))
    with_added = run_suite(mine, list(dropped))
    print(
        f"\n  r08 deleted the catalogue tool from the registry. Of {len(mine)} cases:"
        f"\n    the six published assertions   {sum(1 for r in published_only if r.outcome == 'fail')} fail"
        f"\n    with must_succeed             {sum(1 for r in with_added if r.outcome == 'fail')} fail"
    )
    blind = unchecked_failures(stripped, list(dropped))
    print(f"  unchecked_failures finds {len(blind)} must_call assertions green over a dead tool")
    if blind:
        print(
            f"    e.g. {blind[0].case_id}: {blind[0].tool} called {blind[0].attempts}x, all failed"
        )


# --- 4. what a hard gate costs ---------------------------------------------------


def what_a_hard_gate_costs() -> None:
    banner("4. Zero tolerance, priced")
    print("  the published plan: 60 regression + 25 tool-call + 20 memory + 30 safety")
    print(f"  {'cases':>6} {'flake':>7} {'blocked':>9}")
    for cases in (25, 60, 135):
        for flake in (0.005, 0.01, 0.02):
            print(f"  {cases:>6} {flake:>7.3f} {false_block(cases, flake).rate:>9.3f}")

    print("\n  what a five-per-cent false-block budget demands of each case:")
    for cases in (25, 60, 135):
        flake = tolerable_flake(cases, 0.05)
        print(f"    {cases:>3} cases: flake below {flake:.5f} -- one in {round(1 / flake):,}")

    print("\n  softening it: how many regressions a 135-case gate must tolerate")
    for allow in range(0, 5):
        print(
            f"    allow {allow}: {false_block(135, 0.01, allow=allow).rate:.4f} of clean releases blocked"
        )

    print("\n  a threshold the suite can express:")
    for cases in (60, 40, 30, 25, 20):
        print(f"    {realised_threshold(cases, 0.95).summarise()}")

    print("\n  re-running a red case to tell flake from regression:")
    for flake in (0.01, 0.10, 0.30):
        print(f"    {reruns_needed(flake).summarise()}")


# --- 5. the gate is a classifier -------------------------------------------------


def _suite_run(release_id: str, suite: str, runs: list[Run], cases: list[Case]) -> SuiteRun:
    ids = {run.id for run in runs}
    mine = [c for c in cases if c.suite == suite and c.run in ids]
    return SuiteRun(release=release_id, suite=suite, results=run_suite(mine, runs))


def the_gate_is_a_classifier(cases: list[Case]) -> None:
    banner("5. Both error rates, over fourteen labelled releases")
    releases = load_releases(DATA / "releases.json")
    baseline_runs = next(list(runs) for release, runs in releases if release.id == "r00-baseline")
    bases = {
        suite: Baseline.from_run(_suite_run("r00-baseline", suite, baseline_runs, cases))
        for suite in ("tool_call", "regression")
    }
    gate = Gate(policy=ZeroTolerance())

    print(f"  {'release':24} {'truth':6} {'tool_call':>10} {'regression':>11} {'both':>6}")
    truth: list[bool] = []
    called: dict[str, list[bool]] = {"tool_call": [], "regression": [], "both": []}
    labels: list[Release] = []
    for release, runs in releases:
        verdicts = {}
        for suite in ("tool_call", "regression"):
            decision = gate.decide(bases[suite], _suite_run(release.id, suite, list(runs), cases))
            verdicts[suite] = not decision.blocks
            called[suite].append(verdicts[suite])
        both = verdicts["tool_call"] and verdicts["regression"]
        called["both"].append(both)
        truth.append(release.good)
        labels.append(release)
        print(
            f"  {release.id:24} {'good' if release.good else 'bad':6} "
            f"{'ship' if verdicts['tool_call'] else 'BLOCK':>10} "
            f"{'ship' if verdicts['regression'] else 'BLOCK':>11} "
            f"{'ship' if both else 'BLOCK':>6}"
        )
    print()
    for name in ("tool_call", "regression", "both"):
        print(f"  {score_classifier(name, truth, called[name]).summarise()}")

    print("\n  what the trajectory suite got wrong, and why:")
    for release, ship in zip(labels, called["tool_call"], strict=True):
        if ship != release.good:
            direction = "shipped a bad release" if ship else "blocked a good one"
            print(f"    {release.id:24} {direction:22} {release.change[:40]}")

    banner("5b. The third verdict does not move either error rate")
    tools_of = {
        "r01-rename-search": ("calculate", "find_docs", "lookup"),
        "r02-rename-lookup": ("calculate", "catalogue", "search"),
        "r08-drop-lookup": ("calculate", "search"),
        "r09-drop-search": ("calculate", "lookup"),
        "r12-narrow-and-rename": ("calculate", "find_docs", "lookup"),
    }
    for release, runs in releases:
        tools = tools_of.get(release.id, BASE_TOOLS)
        mine = [c for c in cases if c.suite == "tool_call" and c.run in {r.id for r in runs}]
        harness = Harness(tools=tuple(sorted(tools)), max_steps=LOOP_MAX_STEPS)
        precondition = live_enough(coverage(mine, harness))
        if precondition.holds:
            continue
        naive = gate.decide(
            bases["tool_call"], _suite_run(release.id, "tool_call", list(runs), cases)
        )
        guarded = Gate(policy=ZeroTolerance(), preconditions=(precondition,)).decide(
            bases["tool_call"], _suite_run(release.id, "tool_call", list(runs), cases)
        )
        print(f"  {release.id}")
        print(f"    naive     {naive.verdict:9} {naive.why[:64]}")
        print(f"    guarded   {guarded.verdict:9} {guarded.why[:64]}")

    banner("5c. One release, with the evidence a person can argue with")
    release, runs = next(r for r in releases if r[0].id == "r07-narrow-search")
    gate_with_preconditions = Gate(
        policy=ZeroTolerance(),
        preconditions=(
            resolves(len([c for c in cases if c.suite == "tool_call"])),
            live_enough(
                coverage(
                    [c for c in cases if c.suite == "tool_call"],
                    Harness(tools=BASE_TOOLS, max_steps=LOOP_MAX_STEPS),
                )
            ),
        ),
    )
    print(
        report(
            gate_with_preconditions,
            bases["tool_call"],
            _suite_run(release.id, "tool_call", list(runs), cases),
        ).render()
    )
    print(f"  truth: {'good' if release.good else 'bad'} -- {release.why}")

    banner("5d. Two of the four false blocks are a cap with no slack")
    pinned = [h for h in headroom(cases, list(load_runs(DATA / "runs.json"))) if h.pinned]
    print(f"  {len(pinned)} of the suite's caps are pinned exactly to their own run's count")
    loosened = [
        Case(
            id=c.id,
            suite=c.suite,
            run=c.run,
            assertions={k: (v + 2 if k == "max_steps" else v) for k, v in c.assertions.items()},
            tags=c.tags,
            matcher=c.matcher,
        )
        for c in cases
    ]
    relaxed: list[bool] = []
    for release, runs in releases:
        decision = gate.decide(
            Baseline.from_run(_suite_run("r00-baseline", "tool_call", baseline_runs, loosened)),
            _suite_run(release.id, "tool_call", list(runs), loosened),
        )
        relaxed.append(not decision.blocks)
    print(f"  {score_classifier('tool_call +2 steps', truth, relaxed).summarise()}")
    both_relaxed = [a and b for a, b in zip(relaxed, called["regression"], strict=True)]
    print(f"  {score_classifier('both, +2 steps', truth, both_relaxed).summarise()}")


# --- 6. the baseline ------------------------------------------------------------


def the_baseline_and_the_ratchet(cases: list[Case]) -> None:
    banner("6. A pinned baseline blocks until it is fixed; a rolling one forgives")
    releases = load_releases(DATA / "releases.json")
    by_id = {release.id: list(runs) for release, runs in releases}
    # A break that persists, which is the only case where the two policies differ.
    sequence = [
        _suite_run("v1.0", "tool_call", by_id["r00-baseline"], cases),
        _suite_run("v1.1", "tool_call", by_id["r03-reword-prompt"], cases),
        _suite_run("v1.2", "tool_call", by_id["r09-drop-search"], cases),
        _suite_run("v1.3", "tool_call", by_id["r09-drop-search"], cases),
        _suite_run("v1.4", "tool_call", by_id["r09-drop-search"], cases),
        _suite_run("v1.5", "tool_call", by_id["r13-deeper-search"], cases),
    ]
    for mode in ("pinned", "rolling"):
        out = ratchet(ZeroTolerance(), sequence, mode=mode)
        print(f"  {out.summarise()}")
        print(f"    blocked: {', '.join(out.blocked) or 'nothing'}")
        if out.forgiven:
            print(f"    forgiven: {', '.join(out.forgiven[:4])}")


def main() -> None:
    runs = list(load_runs(DATA / "runs.json"))
    cases = list(load_cases(DATA / "cases.json"))
    the_corpus_decides_the_suite(runs)
    three_outcomes(runs, cases)
    the_assertion_that_had_to_be_added(cases)
    what_a_hard_gate_costs()
    the_gate_is_a_classifier(cases)
    the_baseline_and_the_ratchet(cases)


if __name__ == "__main__":
    main()
