"""Derive Part 29's two authored fixtures, and verify them before writing.

Two files come out of here and both regenerate byte-identically:

``arrivals.json``
    Three traffic shapes and one work vector. Two of the shapes are generated
    from a stated rate; the third is **derived** from Part 27's workload, which
    is a real session's call times. The work vector is the output-token count
    of each of those 135 calls, which is what a scaling metric that counts
    invocations cannot see.

``chains.json``
    Seven deadline chains in two declared layers, each carrying the answers a
    reader can check by hand: which hop binds, which hops can never fire, and
    how many requests one user request becomes.

The three *measured* files -- ``builds.json``, ``serving.json`` and
``scenarios.json`` -- come from ``measure.py`` and need a Docker daemon and the
``serve`` extra. They carry a ``recorded`` block and do not regenerate
byte-identically, because a clock and a daemon do not.

Every property below is checked on every run, and the script refuses to write
if one fails. Run it::

    uv run python parts/part-29-serving/data/make_fixtures.py
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
DATA27 = HERE.parents[1] / "part-27-cost-latency" / "data"

IDLE_TIMEOUT_S = 120.0
"""Two minutes -- the idle window the audited serverless deployment ships with."""

MEAN_GAP_S = 40.0
"""One request every forty seconds, which is three idle timeouts per gap."""

N_ARRIVALS = 400
"""Enough for a p99 to mean something; :func:`fsllm.latency.smallest_n` wants 100."""

STEP_S = 10.0
"""Simulation step for the burst sequences."""

CHECKS: list[tuple[str, bool]] = []


def check(name: str, condition: bool) -> None:
    CHECKS.append((name, bool(condition)))


# ---------------------------------------------------------------------------
# traffic


def _exponential_gaps(mean_s: float, n: int, seed: int) -> list[float]:
    """Memoryless inter-arrival times: the best case for a cold-start estimate."""
    rng = random.Random(seed)
    return [round(rng.expovariate(1.0 / mean_s), 4) for _ in range(n)]


def _bursty_gaps(total_s: float, n: int, seed: int, *, burst: int = 8) -> list[float]:
    """The same elapsed time and the same request count, arranged in clusters.

    Requests arrive in runs of ``burst`` a second or two apart, and the runs are
    separated by whatever is left of the budget. ``total_s`` is taken from the
    smooth shape's *realised* total rather than from a nominal rate, so the two
    sequences are identical in every summary statistic a capacity plan uses --
    count, duration, mean rate -- and differ only in arrangement. That is the
    only way to show that a cold-start share is not a function of the rate.
    """
    rng = random.Random(seed)
    total = total_s
    runs = max(1, n // burst)
    inside = [round(rng.uniform(1.0, 3.0), 4) for _ in range(n - runs)]
    spare = total - sum(inside)
    between = [round(spare / runs, 4)] * runs
    gaps: list[float] = []
    inside_iter = iter(inside)
    for index in range(runs):
        gaps.append(between[index])
        for _ in range(burst - 1):
            try:
                gaps.append(next(inside_iter))
            except StopIteration:
                break
    while len(gaps) < n:
        gaps.append(round(spare / runs, 4))
    return gaps[:n]


def _session_gaps() -> tuple[list[float], str]:
    """The gaps between calls in Part 27's real 135-call session."""
    raw = json.loads((DATA27 / "workload.json").read_text(encoding="utf-8"))
    times = [float(call["t_s"]) for call in raw["calls"]]
    gaps = [round(times[index] - times[index - 1], 4) for index in range(1, len(times))]
    return gaps, "part-27-cost-latency/data/workload.json call times"


def _work_vector() -> tuple[list[int], str]:
    """Output tokens per call from the same session -- the work an instance does."""
    raw = json.loads((DATA27 / "workload.json").read_text(encoding="utf-8"))
    return [int(call["output_tokens"]) for call in raw["calls"]], (
        "part-27-cost-latency/data/workload.json output_tokens"
    )


def _cold(gaps: list[float], timeout_s: float) -> int:
    return sum(1 for gap in gaps if gap > timeout_s)


# ---------------------------------------------------------------------------
# bursts


def _flash() -> list[int]:
    """Sixty seconds of load, over before any policy could have reacted."""
    return [1] * 6 + [40] * 6 + [1] * 24


def _sustained() -> list[int]:
    """Ten minutes of load, which outlasts the reaction and then some."""
    return [1] * 6 + [40] * 60 + [1] * 12


def _sawtooth() -> list[int]:
    """Alternating load, the shape symmetric cooldowns oscillate on."""
    out: list[int] = []
    for index in range(48):
        out.append(30 if (index // 6) % 2 == 0 else 2)
    return out


# ---------------------------------------------------------------------------
# deadline chains


def _chains() -> list[dict[str, object]]:
    """Seven chains, and the answers a reader can check with a pencil."""
    return [
        {
            "name": "published-pairing",
            "layer": "derived",
            "source": (
                "a browser calling the audited service, whose own serverless "
                "handler declares timeout=1800 for a call that generates five tokens"
            ),
            "hops": [
                {"name": "client", "timeout_s": 30.0, "retries": 0, "backoff_s": 0.0},
                {"name": "edge", "timeout_s": 60.0, "retries": 0, "backoff_s": 0.0},
                {"name": "app", "timeout_s": 300.0, "retries": 0, "backoff_s": 0.0},
                {"name": "model", "timeout_s": 1800.0, "retries": 0, "backoff_s": 0.0},
            ],
        },
        {
            "name": "published-with-retries",
            "layer": "derived",
            "source": "the same chain once each hop has grown its own retry",
            "hops": [
                {"name": "client", "timeout_s": 30.0, "retries": 1, "backoff_s": 1.0},
                {"name": "edge", "timeout_s": 60.0, "retries": 1, "backoff_s": 0.0},
                {"name": "app", "timeout_s": 300.0, "retries": 1, "backoff_s": 2.0},
                {"name": "model", "timeout_s": 1800.0, "retries": 0, "backoff_s": 0.0},
            ],
        },
        {
            "name": "raised-client",
            "layer": "authored",
            "source": "somebody raises the client to 120s to stop the timeouts",
            "hops": [
                {"name": "client", "timeout_s": 120.0, "retries": 0, "backoff_s": 0.0},
                {"name": "edge", "timeout_s": 60.0, "retries": 0, "backoff_s": 0.0},
                {"name": "app", "timeout_s": 300.0, "retries": 0, "backoff_s": 0.0},
                {"name": "model", "timeout_s": 1800.0, "retries": 0, "backoff_s": 0.0},
            ],
        },
        {
            "name": "ordered",
            "layer": "authored",
            "source": "deadlines that decrease inwards, which is the only arrangement with no slack",
            "hops": [
                {"name": "client", "timeout_s": 30.0, "retries": 0, "backoff_s": 0.0},
                {"name": "edge", "timeout_s": 25.0, "retries": 0, "backoff_s": 0.0},
                {"name": "app", "timeout_s": 20.0, "retries": 0, "backoff_s": 0.0},
                {"name": "model", "timeout_s": 15.0, "retries": 0, "backoff_s": 0.0},
            ],
        },
        {
            "name": "ordered-with-retries",
            "layer": "authored",
            "source": "the same, with one retry at the innermost hop that does fit",
            "hops": [
                {"name": "client", "timeout_s": 60.0, "retries": 0, "backoff_s": 0.0},
                {"name": "edge", "timeout_s": 50.0, "retries": 0, "backoff_s": 0.0},
                {"name": "app", "timeout_s": 45.0, "retries": 0, "backoff_s": 0.0},
                {"name": "model", "timeout_s": 20.0, "retries": 1, "backoff_s": 2.0},
            ],
        },
        {
            "name": "retry-does-not-fit",
            "layer": "authored",
            "source": "one retry at the innermost hop that cannot finish inside its caller",
            "hops": [
                {"name": "app", "timeout_s": 25.0, "retries": 0, "backoff_s": 0.0},
                {"name": "model", "timeout_s": 20.0, "retries": 2, "backoff_s": 5.0},
            ],
        },
        {
            "name": "single-hop",
            "layer": "authored",
            "source": "a service with nothing in front of it",
            "hops": [{"name": "app", "timeout_s": 30.0, "retries": 0, "backoff_s": 0.0}],
        },
    ]


def _label_chain(chain: dict[str, object]) -> dict[str, object]:
    """Work out the answers here, by hand, so the library can be checked against them."""
    hops = list(chain["hops"])  # type: ignore[arg-type]
    running = math.inf
    binder = hops[0]["name"]
    unreachable: list[str] = []
    for hop in hops:
        timeout = float(hop["timeout_s"])
        if timeout < running:
            running = timeout
            binder = str(hop["name"])
        else:
            unreachable.append(str(hop["name"]))
    factor = 1
    for hop in hops:
        factor *= 1 + int(hop["retries"])
    return {
        "binding": binder,
        "effective_s": running,
        "unreachable": unreachable,
        "amplification": factor,
    }


# ---------------------------------------------------------------------------


def build_arrivals() -> dict[str, object]:
    smooth = _exponential_gaps(MEAN_GAP_S, N_ARRIVALS, seed=29)
    bursty = _bursty_gaps(sum(smooth), N_ARRIVALS, seed=29)
    session, session_source = _session_gaps()
    work, work_source = _work_vector()

    smooth_mean = statistics.mean(smooth)
    bursty_mean = statistics.mean(bursty)
    smooth_cold = _cold(smooth, IDLE_TIMEOUT_S)
    bursty_cold = _cold(bursty, IDLE_TIMEOUT_S)
    modelled = math.exp(-(1.0 / MEAN_GAP_S) * IDLE_TIMEOUT_S)

    check("smooth and bursty have the same number of gaps", len(smooth) == len(bursty))
    check(
        "their mean gaps agree to within 0.1%", abs(smooth_mean - bursty_mean) / smooth_mean < 0.001
    )
    check(
        "their total elapsed times agree to within a second", abs(sum(smooth) - sum(bursty)) < 1.0
    )
    check("the bursty shape pays more cold starts", bursty_cold > smooth_cold)
    check(
        "the smooth shape's cold share is near the Poisson model",
        abs(smooth_cold / len(smooth) - modelled) < 0.03,
    )
    check("the Poisson model understates the bursty shape", modelled < bursty_cold / len(bursty))
    check("the modelled share is close to exp(-3)", abs(modelled - math.exp(-3.0)) < 1e-9)
    check(
        "the smooth cold share is small enough to hide below p95", smooth_cold / len(smooth) < 0.10
    )
    check("the session gaps come from 135 calls", len(session) == 134)
    check("no real session gap reaches the idle timeout", _cold(session, IDLE_TIMEOUT_S) == 0)
    check("the longest real session gap is under a minute", max(session) < 60.0)
    check("a 30s idle timeout would cost that session cold starts", _cold(session, 30.0) > 0)
    check("even then most of it stays warm", _cold(session, 30.0) < len(session) // 2)
    check("the work vector has one entry per call", len(work) == 135)
    check("every call did some work", all(value > 0 for value in work))
    check("work per call spreads by more than 10x", max(work) / min(work) > 10)
    check("work is not constant", len(set(work)) > 5)

    flash, sustained, sawtooth = _flash(), _sustained(), _sawtooth()
    check("the flash burst is 60 seconds of load", sum(1 for x in flash if x > 10) * STEP_S == 60.0)
    check(
        "the sustained burst is 600 seconds of load",
        sum(1 for x in sustained if x > 10) * STEP_S == 600.0,
    )
    check(
        "the flash burst is shorter than any plausible reaction",
        sum(1 for x in flash if x > 10) * STEP_S < 380.0,
    )
    check("the sustained burst outlasts one", sum(1 for x in sustained if x > 10) * STEP_S > 380.0)
    check(
        "the sawtooth alternates at least four times",
        sum(1 for i in range(1, len(sawtooth)) if (sawtooth[i] > 10) != (sawtooth[i - 1] > 10))
        >= 4,
    )
    check("every burst starts quiet", flash[0] < 5 and sustained[0] < 5)

    return {
        "synthetic": True,
        "generator": "make_fixtures.py",
        "source": "generated+derived",
        "note": (
            "Traffic shapes and the work each request carries. `smooth` and `bursty` are "
            "generated at the same mean gap and differ only in how the requests are "
            "arranged, which is the whole point: a cold-start share is a function of the "
            "gaps and not of the rate. `session` is derived from a real 135-call session. "
            "`work` is the output-token count of those same calls, and it is what an "
            "invocations-per-instance policy is blind to."
        ),
        "layers": {
            "generated": "inter-arrival times drawn from a stated distribution, seed 29",
            "derived": "read out of Part 27's committed workload",
        },
        "idle_timeout_s": IDLE_TIMEOUT_S,
        "mean_gap_s": MEAN_GAP_S,
        "modelled_cold_share": round(modelled, 6),
        "traffic": [
            {
                "name": "smooth",
                "layer": "generated",
                "source": "exponential inter-arrivals, mean 40s",
                "mean_gap_s": round(smooth_mean, 4),
                "cold_at_timeout": smooth_cold,
                "gaps": smooth,
            },
            {
                "name": "bursty",
                "layer": "generated",
                "source": "runs of eight a second or two apart, same mean gap",
                "mean_gap_s": round(bursty_mean, 4),
                "cold_at_timeout": bursty_cold,
                "gaps": bursty,
            },
            {
                "name": "session",
                "layer": "derived",
                "source": session_source,
                "mean_gap_s": round(statistics.mean(session), 4),
                "cold_at_timeout": _cold(session, IDLE_TIMEOUT_S),
                "gaps": session,
            },
        ],
        "work": {
            "layer": "derived",
            "source": work_source,
            "unit": "output tokens",
            "values": work,
        },
        "bursts": [
            {"name": "flash", "step_s": STEP_S, "arrivals": flash},
            {"name": "sustained", "step_s": STEP_S, "arrivals": sustained},
            {"name": "sawtooth", "step_s": STEP_S, "arrivals": sawtooth},
        ],
    }


def build_chains() -> dict[str, object]:
    chains = _chains()
    labelled = []
    for chain in chains:
        labels = _label_chain(chain)
        labelled.append({**chain, "labels": labels})

    by_name = {str(chain["name"]): chain for chain in labelled}

    published = by_name["published-pairing"]["labels"]
    check("the published chain binds at the client", published["binding"] == "client")
    check("three of its four hops can never fire", len(published["unreachable"]) == 3)  # type: ignore[arg-type]
    check("its effective deadline is 30 seconds", published["effective_s"] == 30.0)

    retried = by_name["published-with-retries"]["labels"]
    check("retries at three hops multiply to eight", retried["amplification"] == 8)

    raised = by_name["raised-client"]["labels"]
    check("raising the client promotes the edge", raised["binding"] == "edge")
    check("raising the client leaves two hops unreachable", len(raised["unreachable"]) == 2)  # type: ignore[arg-type]

    ordered = by_name["ordered"]["labels"]
    check("an inward-decreasing chain binds at the innermost hop", ordered["binding"] == "model")
    check("an inward-decreasing chain has no unreachable hop", ordered["unreachable"] == [])

    single = by_name["single-hop"]["labels"]
    check("a single hop binds on itself", single["binding"] == "app")
    check("a single hop has no unreachable hops", single["unreachable"] == [])
    check("a single hop does not amplify", single["amplification"] == 1)

    fits = by_name["ordered-with-retries"]
    inner = list(fits["hops"])[-1]  # type: ignore[arg-type]
    needs = (1 + int(inner["retries"])) * float(inner["timeout_s"]) + int(inner["retries"]) * float(
        inner["backoff_s"]
    )
    parent = float(list(fits["hops"])[-2]["timeout_s"])  # type: ignore[arg-type]
    check("the fitting chain's inner retry really fits", needs <= parent)

    misfit = by_name["retry-does-not-fit"]
    inner = list(misfit["hops"])[-1]  # type: ignore[arg-type]
    needs = (1 + int(inner["retries"])) * float(inner["timeout_s"]) + int(inner["retries"]) * float(
        inner["backoff_s"]
    )
    outer_hops = list(misfit["hops"])  # type: ignore[arg-type]
    parent = float(outer_hops[0]["timeout_s"])
    check("the misfitting chain's inner retry really does not fit", needs > parent)

    layers = {str(chain["layer"]) for chain in chains}
    check("both layers are declared", layers == {"derived", "authored"})
    check("every chain declares a source", all(chain.get("source") for chain in chains))
    check("every chain has at least one hop", all(chain["hops"] for chain in chains))  # type: ignore[arg-type]
    check(
        "hop names are unique within a chain",
        all(
            len({str(hop["name"]) for hop in chain["hops"]}) == len(list(chain["hops"]))  # type: ignore[arg-type]
            for chain in chains
        ),
    )
    check("there are seven chains", len(chains) == 7)

    return {
        "synthetic": True,
        "generator": "make_fixtures.py",
        "source": "derived+authored",
        "note": (
            "Deadline chains, outermost hop first. `labels` carries the answers worked out "
            "here with arithmetic rather than by calling the library, so the library can be "
            "checked against them rather than agreeing with itself."
        ),
        "layers": {
            "derived": "the pairing the audited sources actually ship",
            "authored": "arrangements written to separate the cases",
        },
        "chains": labelled,
    }


def main() -> int:
    arrivals = build_arrivals()
    chains = build_chains()

    failed = [name for name, ok in CHECKS if not ok]
    for name, ok in CHECKS:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} properties hold")
    if failed:
        print("refusing to write; fix the fixture, not the check", file=sys.stderr)
        return 1

    (HERE / "arrivals.json").write_text(json.dumps(arrivals, indent=1) + "\n", encoding="utf-8")
    (HERE / "chains.json").write_text(json.dumps(chains, indent=1) + "\n", encoding="utf-8")
    print(f"arrivals.json: {len(arrivals['traffic'])} shapes, {len(arrivals['bursts'])} bursts")  # type: ignore[arg-type]
    print(f"chains.json: {len(chains['chains'])} chains")  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
