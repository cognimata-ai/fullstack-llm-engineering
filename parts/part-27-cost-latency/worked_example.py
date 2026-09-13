"""Cut the bill without losing the answers, and say which clock you cut.

Seven sections, none of which calls a model, reaches a network or spends a
penny. Every number below is computed from three committed files -- a
hundred-and-thirty-five-call workload derived from forty-one real turns, one
session's stable prefix rendered layer by layer, and five latency samples taken
off a real clock around real work in this repository.

1. **The zero that means four things.** ``cache_read_input_tokens == 0`` has
   four separately-fixable causes, the wire separates them into two pairs and
   stops, and all four are decidable before you send anything.
2. **Where the prefix moved.** One fingerprint says the cache broke; one per
   layer says who broke it. Four of this session's seven drifts change the
   prefix length by exactly zero characters.
3. **What the cache is worth, and what breaking it costs.** The same run priced
   three ways, and the failure that costs more than switching caching off.
4. **Routing against caching.** The cheap tier saves half the bill at list price
   and a seventh against a working cache, because the cheapest model has the
   highest cache floor.
5. **Not calling the model at all.** The biggest lever in the audited chapter,
   with the measured column beside it: two purposes need no model, and one has
   a plausible-looking stand-in that is right less than half the time.
6. **Latency is a distribution.** The floor under a p95, the estimators that
   disagree, the percentiles you cannot average, and the tail a success-only
   table deletes.
7. **Which clock the cache moves.** The whole saving lands in time to first
   token, and the audited notebook's own committed output disproves its
   README by two orders of magnitude.

Run it and read what it prints. This repository is eleven for eleven on defects
found that way rather than by the suite.
"""

from __future__ import annotations

from pathlib import Path

from fsllm.caching import CachePolicy
from fsllm.latency import (
    BUDGETS,
    METHODS,
    Budget,
    Speed,
    absent,
    break_even_output,
    cache_saving,
    censored,
    decompose,
    estimator_spread,
    load_samples,
    meets,
    pool,
    resolvable,
    smallest_n,
    summarise,
)
from fsllm.spend import (
    CAUSES,
    COST_MULTIPLIER,
    PURPOSES,
    TIER_MODELS,
    ByPurpose,
    Claim,
    Fixed,
    ModelRouter,
    Oracle,
    Rendered,
    SkipDeterministic,
    audit_claim,
    bill,
    break_even_share,
    cache_multiplier,
    compare_arms,
    diagnose,
    earns_its_keep,
    evidence,
    load_workload,
    localise,
    read_ceiling,
)
from fsllm.types import Usage

DATA = Path(__file__).resolve().parent / "data"

POLICY = CachePolicy()

TIER_OF_PURPOSE = {
    "answer": "deep",
    "grade": "fast",
    "classify": "fast",
    "title": "fast",
    "summarise": "fast",
    "rewrite": "balanced",
}
"""The routing everyone reaches for: the answer is hard, everything else is not."""

FREE_WITHOUT_A_MODEL = frozenset({"classify", "title"})
"""The two purposes whose deterministic stand-in was measured right on this workload."""


def rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --- 1 -----------------------------------------------------------------------------


def the_zero(prefix_tokens: int) -> None:
    rule("1. The zero that means four things")
    print("  the same number, four separately-fixable causes, priced:")
    for cause in CAUSES:
        print(f"    {cause:<14s} costs {COST_MULTIPLIER[cause]:.2f}x of not caching at all")
    print()
    print(f"  this workload's prefix is {prefix_tokens} tokens. Against the three tiers:")
    for tier in ("deep", "balanced", "fast"):
        model = TIER_MODELS[tier]
        print(
            f"    {tier:<9s} {diagnose(model=model, prefix_tokens=prefix_tokens, policy=POLICY).describe()}"
        )
    print()
    print("  and the other two causes, on the model that does clear its floor:")
    print(
        "    no policy    "
        + diagnose(model="claude-opus-5", prefix_tokens=prefix_tokens, policy=None).describe()
    )
    print(
        "    drifted      "
        + diagnose(
            model="claude-opus-5",
            prefix_tokens=prefix_tokens,
            policy=POLICY,
            drifted=("identity",),
        ).describe()
    )
    print(
        "    stale        "
        + diagnose(
            model="claude-opus-5",
            prefix_tokens=prefix_tokens,
            policy=POLICY,
            gap_s=900.0,
            ttl_s=300.0,
        ).describe()
    )

    print("\n  Now the other direction: what the response itself could have told you.")
    readings = {
        "nothing written, nothing read": [Usage(input_tokens=900, output_tokens=50)],
        "written once, nothing read": [
            Usage(input_tokens=40, output_tokens=50, cache_write_tokens=860)
        ],
        "written every call, nothing read": [
            Usage(input_tokens=40, output_tokens=50, cache_write_tokens=860) for _ in range(4)
        ],
        "something read": [Usage(input_tokens=40, output_tokens=50, cache_read_tokens=860)],
    }
    for label, usages in readings.items():
        print(f"    {label:<34s} {evidence(usages).describe()}")
    print()
    print("  Four causes, and the wire carries one bit: whether the marker was honoured.")
    print("  It halves the search space and stops. Reading the field tells you THAT the")
    print("  cache failed; the four questions above are answered from the bytes, the")
    print("  model's own table and the clock -- before the request is sent, for nothing.")


# --- 2 -----------------------------------------------------------------------------


def where_it_moved() -> None:
    rule("2. Where the prefix moved")
    import json

    payload = json.loads((DATA / "session.json").read_text(encoding="utf-8"))
    turns = [Rendered(turn=row["turn"], layers=row["layers"]) for row in payload["turns"]]
    print(f"  {len(turns)} turns, four planted events:")
    for turn, what in sorted(payload["planted"].items(), key=lambda kv: int(kv[0])):
        print(f"    turn {turn:>2s}  {what}")
    print()
    for change in localise(turns):
        if change.moved:
            print(f"    {change.describe()}")
    print()
    invisible = [d for d in localise(turns) if d.moved and d.delta_chars == 0]
    print(f"  {len(invisible)} of those drifts change the prefix length by exactly zero")
    print("  characters. A size check sees nothing; a diff of the whole prefix sees a")
    print("  reordering it cannot interpret. The per-layer fingerprint names the layer:")
    first, second = turns[1], turns[2]
    before, after = first.fingerprints(), second.fingerprints()
    for layer in payload["layers"]:
        mark = "MOVED" if before[layer] != after[layer] else "     "
        print(f"    {layer:<9s} {before[layer]} -> {after[layer]}  {mark}")
    print()
    print("  Three of the four events cost one cold request each. The timestamp costs")
    print("  one on every turn from the moment it lands, which is why it is the one")
    print("  that shows up as a bill rather than a blip.")


# --- 3 -----------------------------------------------------------------------------


def what_the_cache_is_worth(workload: object) -> None:
    rule("3. What the cache is worth, and what breaking it costs")
    deep = Fixed("deep")
    cached = bill(workload, deep, policy=POLICY)  # type: ignore[arg-type]
    plain = bill(workload, deep, policy=POLICY, cached=False)  # type: ignore[arg-type]
    moving = bill(workload, deep, policy=POLICY, drifting=True)  # type: ignore[arg-type]
    for label, run in (("no cache", plain), ("stable prefix", cached), ("moving prefix", moving)):
        print(
            f"    {label:<15s} ${run.total_usd:.4f}  read {run.read_share:5.1%}  "
            f"{run.total_usd / plain.total_usd:.2f}x of no cache"
        )
    print()
    print(f"  caching a stable prefix: {cache_multiplier(cached, plain):.2f}x")
    print(f"  caching a moving one:    {cache_multiplier(moving, plain):.2f}x -- worse than off")
    print()
    print("  The second row is the one with no symptom. Every request succeeds, the")
    print("  markers are exactly where the documentation says to put them, and the")
    print("  only thing that changed is a hit rate nobody is looking at.")


# --- 4 -----------------------------------------------------------------------------


def routing_against_caching(workload: object) -> None:
    rule("4. Routing against caching")
    deep, routed = Fixed("deep"), ByPurpose(TIER_OF_PURPOSE)
    with_cache = (
        bill(workload, routed, policy=POLICY).total_usd
        / bill(  # type: ignore[arg-type]
            workload,
            deep,
            policy=POLICY,  # type: ignore[arg-type]
        ).total_usd
    )
    at_list = (
        bill(workload, routed, policy=POLICY, cached=False).total_usd
        / bill(  # type: ignore[arg-type]
            workload,
            deep,
            policy=POLICY,
            cached=False,  # type: ignore[arg-type]
        ).total_usd
    )
    print(f"    routing at list price:            {at_list:.3f}x")
    print(f"    routing against a working cache:  {with_cache:.3f}x")
    print()
    print("  Same routing, same workload. The difference is that the tier you routed")
    print("  AWAY from is the only one whose floor this prefix clears, so the saving on")
    print("  the rate is paid back in cache misses on everything you moved.")
    print()
    run = bill(workload, routed, policy=POLICY)  # type: ignore[arg-type]
    print(f"    possible read share: {read_ceiling(workload, routed):.1%}")  # type: ignore[arg-type]
    print(f"    realised read share: {run.read_share:.1%}")
    print(f"    misses by cause:     {dict(run.causes())}")
    print()
    print("  And the router that asks a model which model to use:")
    priced = bill(workload, ModelRouter(TIER_OF_PURPOSE), policy=POLICY)  # type: ignore[arg-type]
    free = bill(workload, routed, policy=POLICY)  # type: ignore[arg-type]
    baseline = bill(workload, deep, policy=POLICY)  # type: ignore[arg-type]
    saved = baseline.total_usd - free.total_usd
    given_back = priced.total_usd - free.total_usd
    print(f"    {priced.router_calls} classifier calls, ${priced.router_usd:.4f}")
    print(f"    the same routing decided for free costs ${free.total_usd:.4f}")
    print(f"    deciding it with a model costs  ${priced.total_usd:.4f}")
    print(f"    -> it gives back {given_back / saved:.0%} of the saving to pay for itself")
    print()
    print("  There is a second mechanism, and it has nothing to do with the floor.")
    print("  A cache entry is per model and dies a TTL after it is last touched, so")
    print("  splitting traffic divides each tier's arrival rate by its share:")
    for share in (0.5, 0.2, 0.1, 0.05, 0.02):
        print(
            "    "
            + break_even_share(
                tier="fast",
                model=TIER_MODELS["fast"],
                calls=len(workload.calls),  # type: ignore[attr-defined]
                window_s=1800.0,
                ttl_s=300.0,
                share=share,
            ).describe()
        )
    print()
    print("  The same law read the way a team has the numbers -- calls per hour, and")
    print("  the smallest share of them a tier needs before its prefix caches at all:")
    for per_hour in (720, 240, 120, 48, 24, 12):
        crossing = break_even_share(
            tier="fast",
            model=TIER_MODELS["fast"],
            calls=per_hour,
            window_s=3600.0,
            ttl_s=300.0,
            share=1.0,
        )
        note = "" if crossing.min_share < 1.0 else "   <- nothing caches here"
        print(f"    {per_hour:>4d} calls/hour: needs >= {crossing.min_share:.0%} of traffic{note}")
    print("  A quiet service cannot cache a tier at all, however cheap that tier is.")


# --- 5 -----------------------------------------------------------------------------


def not_calling_it(workload: object) -> None:
    rule("5. Not calling the model at all")
    print("  the measured column: did a non-model implementation get this call right?")
    for purpose in PURPOSES:
        rows = [c for c in workload.calls if c.purpose == purpose]  # type: ignore[attr-defined]
        if not rows:
            continue
        ok = sum(1 for c in rows if c.deterministic_ok)
        print(f"    {purpose:<10s} {ok:>3d}/{len(rows):<3d} = {ok / len(rows):.3f}")
    print()
    print("  Two of the six need no model. One of the four that do -- the grader --")
    print("  has a stand-in that looks entirely plausible and is right less than half")
    print("  the time, which Part 11 already measured as kappa +0.115. Shipping it")
    print("  would be free and would quietly stop the product knowing anything.")
    print()
    deep = Fixed("deep")
    arms = {
        "everything on deep": deep,
        "tier by purpose": ByPurpose(TIER_OF_PURPOSE),
        "skip what needs no model": SkipDeterministic(FREE_WITHOUT_A_MODEL, deep),
        "both": SkipDeterministic(FREE_WITHOUT_A_MODEL, ByPurpose(TIER_OF_PURPOSE)),
        "oracle (reads the labels)": Oracle(),
    }
    runs = {name: bill(workload, router, policy=POLICY) for name, router in arms.items()}  # type: ignore[arg-type]
    ledger = compare_arms(list(runs.values()))
    print("\n".join("    " + line for line in ledger.describe().splitlines()))
    print()
    baseline = runs["everything on deep"]
    for run in runs.values():
        if run is baseline:
            continue
        print(f"    {earns_its_keep(run, baseline, tolerance=0.02).describe()}")
    print()
    print("  Where the money is, before any of that:")
    for purpose, usd in sorted(baseline.by_purpose().items(), key=lambda kv: -kv[1]):
        print(f"    {purpose:<10s} ${usd:.4f}  {usd / baseline.total_usd:5.1%}")


# --- 6 -----------------------------------------------------------------------------


def latency_is_a_distribution() -> None:
    rule("6. Latency is a distribution")
    samples = {s.name: s for s in load_samples(DATA / "samples.json")}
    machine = next(iter(samples.values())).machine
    print(f"  measured on {machine}; these are real durations of real work in this")
    print("  repository, so the numbers are small. The instruments are what transfers.")
    print()
    for sample in samples.values():
        print(f"    {sample.name:<22s} {sample.summary().describe()}")
    print()
    print("  The floor nobody is told about:")
    for q in (0.50, 0.90, 0.95, 0.99):
        print(f"    a p{q * 100:g} needs n >= {smallest_n(q)} before it stops being the maximum")
    for n in (5, 12, 20):
        print(f"    {resolvable(0.95, n).describe()}")
    print()
    print("  The estimators, on one real sample as it grows:")
    tail = samples["extractive-read"].durations
    for n in (8, 20, 40, 100, len(tail)):
        print(f"    {estimator_spread(tail[:n], 0.95).describe()}")
    print(f"    ({len(METHODS)} methods; a percentile quoted without one is not reproducible)")
    print()
    print("  Two shards of one service, at two retrieval depths:")
    a = list(samples["rag-answer"].durations)
    b = list(samples["rag-answer-k20"].durations)
    for q in (0.50, 0.95, 0.99):
        print(f"    {pool([a, b], q).describe()}")
    print("    averaging two percentiles is exact only when the shards are identical.")
    print()
    print("  And the tail a success-only table deletes:")
    result = censored(samples["budgeted-interpreter"].attempts)
    print(f"    {result.describe()}")
    factor = result.complete.p95 / result.observed.p95
    print(f"    dropping {result.drop_rate:.0%} of attempts divided the p95 by {factor:.1f}.")
    print("    The timeout duration is not an estimate: a request abandoned at the")
    print("    deadline really did occupy the deadline.")
    print()
    print("  Which of these numbers this repository can actually produce:")
    reach = absent(
        ("total", "tool"),
        derivable={"queue": ("total", "ttft"), "decode": ("total", "ttft")},
    )
    print(f"    {reach.describe()}")
    print(f"    absent: {', '.join(reach.absent)}")
    print("    Completion.latency_s is a total and ToolResult.elapsed_s is a tool.")
    print("    There is no field for time to first token anywhere in this repository,")
    print("    or in the forty-one the curriculum audits -- and it is the number that")
    print("    decides whether a chat feels fast.")


# --- 7 -----------------------------------------------------------------------------


SPEEDS = (
    Speed(prefill_tps=2_000.0, decode_tps=80.0, queue_ms=120.0, name="conservative"),
    Speed(prefill_tps=8_000.0, decode_tps=60.0, queue_ms=120.0, name="typical"),
    Speed(prefill_tps=20_000.0, decode_tps=40.0, queue_ms=120.0, name="aggressive"),
)
"""Three serving profiles. **Parameters, not measurements** -- nothing here can
reach a model. What is structural is the *ratio*: prefill is one batched pass
over the prompt and decode is one sequential pass per output token, so the first
rate is one to three orders of magnitude above the second on any transformer
serving stack. Every claim below is swept over the three."""


def which_clock(prefix_tokens: int) -> None:
    rule("7. Which clock the cache moves")
    prompt = prefix_tokens + 600
    print(f"  a {prompt}-token prompt, 90% of it cached, at three serving profiles:")
    for speed in SPEEDS:
        print(f"\n    {speed.name} (prefill/decode ratio {speed.ratio:.0f}x)")
        for output in (10, 100, 1000):
            saving = cache_saving(prompt, output, speed=speed, read_share=0.9)
            print(f"      {output:>5d} out: {saving.describe()}")
        floor = 0.05
        length = break_even_output(prompt, speed=speed, read_share=0.9, floor=floor)
        print(f"      above {length} output tokens the total saving falls below {floor:.0%}")
    print()
    print("  The faster the prefill, the *less* a cache moves the clock -- on the")
    print("  aggressive profile the queue is most of what is left, and a cache cannot")
    print("  touch a queue. The money moved identically in every row. The clock did")
    print("  not, because a")
    print("  prompt cache removes prefill and cannot make generation faster -- the")
    print("  whole saving lands in time to first token, always, by construction.")
    print()
    print("  Which is why an objective has to say which clock it is about:")
    split = decompose(prompt, 400, speed=SPEEDS[1])
    sample = summarise([split.total_ms] * 40)
    ttft_sample = summarise([split.ttft_ms] * 40)
    print(f"    {split.describe()}")
    print(f"    {meets(BUDGETS['interactive'], ttft_sample).describe()}")
    print(f"    {meets(BUDGETS['interactive-total'], sample).describe()}")
    print(f"    {meets(Budget('strict-total', 'total', p95_ms=3_000.0), sample).describe()}")


# --- 8 -----------------------------------------------------------------------------

WEEK6 = Claim(
    name="week6 README: '150-400x faster (~100ms vs 15-20s)'",
    stated=(150.0, 400.0),
    cold_ms=240.0,
    warm_ms=131.0,
    n_cold=1,
    n_warm=1,
    expected_cold_ms=15_000.0,
)
"""The pool's only executed cache measurement, read out of its own committed outputs.

``cold_ms`` and ``warm_ms`` are the two numbers the notebook printed
(``0.24 seconds`` and ``0.131 seconds``); ``expected_cold_ms`` is the bottom of
the range that same notebook prints as its own expectation for an uncached run.
The notebook's own summary line reads *"Speed Improvement: 2x faster"*, and its
``if speedup > 50`` branch never fires.
"""


def the_published_claim() -> None:
    rule("8. The published claim, checked against its own committed output")
    audit = audit_claim(WEEK6)
    print(f"    {audit.describe()}")
    print()
    print("  Two independent failures, and the second is the one that matters.")
    print("  The improvement was smaller than advertised -- and the baseline was not a")
    print("  baseline. A run the document itself says takes fifteen to twenty seconds")
    print("  came back in 0.24, so the 'before' was already served from the cache and")
    print("  the measurement compares one warm path against another warm path.")
    print()
    print("  It is also one sample per arm, which cannot express anything:")
    print(f"    {audit.resolution.describe()}")


def main() -> None:
    workload = load_workload(DATA / "workload.json")
    prefix_tokens = workload.calls[0].prefix_tokens
    print(f"workload: {workload.name} ({workload.source}), {len(workload.calls)} calls")
    print(f"purposes: {', '.join(workload.purposes)}")
    print(f"prefix:   {prefix_tokens} tokens, shared by every call")
    the_zero(prefix_tokens)
    where_it_moved()
    what_the_cache_is_worth(workload)
    routing_against_caching(workload)
    not_calling_it(workload)
    latency_is_a_distribution()
    which_clock(prefix_tokens)
    the_published_claim()


if __name__ == "__main__":
    main()
