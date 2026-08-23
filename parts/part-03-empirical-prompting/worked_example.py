"""A router eval you can believe, and the arithmetic that decides whether to.

Two halves.

**The harness.** ``run_eval(prompt, model, n_repeats)`` runs a prompt variant
over the 30-case routing set and returns one :class:`Outcome` per call --
per case, per repeat, with the department the model actually chose. It runs on
all three paths, and it reserves against a budget before the first call, because
300 calls at frontier rates is not a rounding error.

**The statistics.** Everything that turns those outcomes into a defensible
claim: paired case bookkeeping that refuses an unpaired comparison, McNemar's
exact test, a case-level bootstrap interval, Cohen's kappa for label quality,
and a simulated power curve for "how many cases would I have needed?".

Run it with no key, no network and no model -- ``main()`` analyses the recorded
log in ``data/router_eval.json``:

    uv run python parts/part-03-empirical-prompting/worked_example.py

To run the harness against a live model instead:

    FSLLM_PATH=local uv run python parts/part-03-empirical-prompting/worked_example.py --live

Adapted from ``aishwaryanr/awesome-generative-ai-guide`` (MIT) --
``resources/agentic_ai_course_lil/action_autonomy.ipynb`` and its
``v1_test_cases.csv``. The two prompts and the routing task are the source's.
Everything below ``--- statistics ---`` is written here; see REFERENCES.md.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fsllm import BudgetExceeded, CostMeter, FsllmError, llm_call

DATA = Path(__file__).parent / "data"

DEPARTMENTS: tuple[str, ...] = (
    "BILLING",
    "RETURNS",
    "TECHNICAL_SUPPORT",
    "ORDER_STATUS",
    "PRODUCT_INQUIRY",
    "ACCOUNT_MANAGEMENT",
    "ESCALATION",
)

# The two prompt variants, from the source notebook. sp-001 is deliberately
# minimal; sp-002 adds descriptions and three disambiguation rules that were
# written after reading sp-001's failures. Whether sp-002 is *better* is the
# question this part exists to answer, and the answer is not the obvious one.
SP_001 = """Route customer messages to departments.

Available departments: BILLING, RETURNS, TECHNICAL_SUPPORT, ORDER_STATUS,
PRODUCT_INQUIRY, ACCOUNT_MANAGEMENT, ESCALATION

Respond with JSON: {"department": "DEPARTMENT_NAME", "reasoning": "..."}
"""

SP_002 = """Route customer messages to departments.

Available departments:
- BILLING: payment issues, charges, refunds, refund status, balances, fees
- RETURNS: return requests, exchanges, return status, return policies
- TECHNICAL_SUPPORT: login problems, password resets, website and checkout errors
- ORDER_STATUS: order tracking, shipping updates, delivery questions
- PRODUCT_INQUIRY: product questions, specifications, availability, pricing
- ACCOUNT_MANAGEMENT: profile updates, saved payment methods, addresses
- ESCALATION: very upset customers demanding a manager or supervisor

Important:
- Login and password problems are TECHNICAL_SUPPORT, not ACCOUNT_MANAGEMENT
- Updating a payment method is ACCOUNT_MANAGEMENT, not BILLING
- Refund status is BILLING, not RETURNS

Respond with JSON: {"department": "DEPARTMENT_NAME", "reasoning": "..."}
"""

PROMPTS = {"sp-001": SP_001, "sp-002": SP_002}


# --- the harness ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Case:
    """One row of the evaluation set."""

    case_id: str
    message: str
    expected: str
    category: str = ""


@dataclass(frozen=True, slots=True)
class Outcome:
    """One model call, scored.

    ``repeat`` is the field the rest of this file exists for. An eval that
    records one outcome per case cannot distinguish a prompt that is better
    from a prompt that got a better roll.
    """

    case_id: str
    variant: str
    repeat: int
    expected: str
    predicted: str

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected


def load_cases(path: Path | None = None) -> list[Case]:
    """Read the 30-case routing set."""
    path = path or DATA / "v1_test_cases.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Case(
                row["test_id"], row["customer_message"], row["expected_department"], row["category"]
            )
            for row in csv.DictReader(handle)
        ]


def load_outcomes(path: Path | None = None) -> list[Outcome]:
    """Read the recorded eval log. Synthetic and labelled as such -- see its meta block."""
    path = path or DATA / "router_eval.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Outcome(**row) for row in payload["outcomes"]]


def parse_department(text: str) -> str:
    """Pull a department out of a model reply, or fall back to ESCALATION.

    A router that raises on malformed JSON drops the case from the eval, and a
    dropped case is worse than a wrong one: it silently unpairs the comparison,
    which is the defect :func:`paired_cases` refuses. Route the failure instead
    of losing it.
    """
    try:
        payload = json.loads(text[text.index("{") : text.rindex("}") + 1])
        name = str(payload.get("department", "")).strip().upper()
    except (ValueError, AttributeError, TypeError):
        name = ""
    return name if name in DEPARTMENTS else "ESCALATION"


def run_eval(
    prompt: str,
    *,
    variant: str,
    n_repeats: int = 5,
    cases: list[Case] | None = None,
    meter: CostMeter | None = None,
    max_tokens: int = 200,
) -> list[Outcome]:
    """Run one prompt variant over the case set and score every call.

    Args:
        prompt: The system prompt under test.
        variant: The label recorded on every outcome, e.g. ``"sp-002"``.
        n_repeats: Calls per case. **One is not an eval** -- it measures the
            prompt and the roll together and reports the sum as the prompt.
        cases: Defaults to the 30-case routing set.
        meter: Budget to gate against. ``run_eval`` makes
            ``len(cases) * n_repeats`` calls, so pass one.
        max_tokens: Output cap per call.

    Returns:
        One :class:`Outcome` per call, in case-then-repeat order.

    Note:
        On ``FSLLM_PATH=fake`` every repeat of a case returns the same text by
        construction, so the measured variance is exactly zero. That makes the
        fake path perfect for testing this function and useless for the thing
        the function is for.
    """
    cases = cases if cases is not None else load_cases()
    outcomes: list[Outcome] = []
    for case in cases:
        for repeat in range(1, n_repeats + 1):
            completion = llm_call(
                case.message,
                system=prompt,
                max_tokens=max_tokens,
                meter=meter,
                tag=f"part-03/{variant}/{case.case_id}#{repeat}",
            )
            outcomes.append(
                Outcome(
                    case_id=case.case_id,
                    variant=variant,
                    repeat=repeat,
                    expected=case.expected,
                    predicted=parse_department(completion.text),
                )
            )
    return outcomes


# --- statistics -------------------------------------------------------------


class UnpairedEval(FsllmError):
    """Two runs do not cover the same cases the same number of times.

    Comparing them anyway is the cheapest way to invent an improvement: a case
    that errored out of the candidate run is a case the candidate is no longer
    being scored on, and dropping the hard ones raises accuracy for free.
    """


@dataclass(frozen=True, slots=True)
class PairedCase:
    """One case, scored under both variants.

    ``baseline_rate`` and ``candidate_rate`` are success *rates* over the
    repeats, not booleans. Collapsing a case to one bit before comparing throws
    away the only measurement of run-to-run variance the eval contains.
    """

    case_id: str
    baseline_rate: float
    candidate_rate: float
    repeats: int

    @property
    def delta(self) -> float:
        return self.candidate_rate - self.baseline_rate


def success_rates(outcomes: list[Outcome], *, variant: str) -> dict[str, tuple[float, int]]:
    """Per-case ``(success rate, repeat count)`` for one variant."""
    hits: Counter[str] = Counter()
    runs: Counter[str] = Counter()
    seen: set[tuple[str, int]] = set()
    for outcome in outcomes:
        if outcome.variant != variant:
            continue
        key = (outcome.case_id, outcome.repeat)
        if key in seen:
            raise UnpairedEval(
                f"{variant}: {outcome.case_id} repeat {outcome.repeat} appears twice"
            )
        seen.add(key)
        runs[outcome.case_id] += 1
        hits[outcome.case_id] += int(outcome.correct)
    return {case_id: (hits[case_id] / n, n) for case_id, n in runs.items()}


def paired_cases(outcomes: list[Outcome], *, baseline: str, candidate: str) -> list[PairedCase]:
    """Pair the two runs case by case, refusing anything that is not paired.

    Raises:
        UnpairedEval: A case is missing from one run, or the two runs used a
            different number of repeats for the same case.
    """
    left = success_rates(outcomes, variant=baseline)
    right = success_rates(outcomes, variant=candidate)
    if not left or not right:
        raise UnpairedEval(f"no outcomes for {baseline if not left else candidate}")

    missing = set(left) ^ set(right)
    if missing:
        raise UnpairedEval(
            f"{len(missing)} case(s) scored under only one variant: "
            f"{', '.join(sorted(missing)[:5])}"
        )
    mismatched = [c for c in left if left[c][1] != right[c][1]]
    if mismatched:
        raise UnpairedEval(
            f"{len(mismatched)} case(s) have unequal repeat counts: "
            f"{', '.join(sorted(mismatched)[:5])}"
        )
    return [
        PairedCase(case_id, left[case_id][0], right[case_id][0], left[case_id][1])
        for case_id in sorted(left)
    ]


def discordant_counts(pairs: list[PairedCase], *, threshold: float = 0.5) -> tuple[int, int]:
    """``(b, c)`` -- cases only the baseline gets right, and only the candidate.

    A case counts as correct for a variant when its success rate is strictly
    above ``threshold``, i.e. a majority of repeats. With an even number of
    repeats a case can tie at exactly 0.5, in which case it counts as wrong for
    that variant; use an odd repeat count if that bothers you.

    The concordant cases -- both right, both wrong -- carry no information about
    which prompt is better, which is the whole idea behind McNemar's test.
    """
    correct = lambda rate: rate > threshold  # noqa: E731
    b = sum(1 for p in pairs if correct(p.baseline_rate) and not correct(p.candidate_rate))
    c = sum(1 for p in pairs if not correct(p.baseline_rate) and correct(p.candidate_rate))
    return b, c


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs.

    Under the null the candidate is neither better nor worse, so each discordant
    pair is a fair coin: given ``n = b + c`` disagreements, the number falling
    each way is Binomial(n, 0.5). The p-value is twice the smaller tail.

    ``n`` here is the number of *disagreements*, never the number of cases. A
    version that uses the case count is testing a hypothesis nobody asked about
    and will call almost anything significant.

    Returns:
        A p-value in ``(0, 1]``. Exactly ``1.0`` when there is nothing to test.
    """
    if b < 0 or c < 0:
        raise ValueError("discordant counts cannot be negative")
    n = b + c
    if n == 0:
        return 1.0
    smaller = min(b, c)
    tail = sum(math.comb(n, k) for k in range(smaller + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def bootstrap_delta_ci(
    pairs: list[PairedCase],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile confidence interval for the mean per-case delta.

    Resample **cases**, with replacement, carrying each case's baseline and
    candidate rates together. That is what keeps the comparison paired: the two
    prompts saw the same messages, so the case is the unit that varies when you
    imagine having drawn a different eval set.

    Resampling the individual observations instead -- 150 baseline calls here,
    150 candidate calls there, shuffled independently -- destroys the pairing and
    answers a question about two unrelated experiments.

    Returns:
        ``(low, high)`` for the mean of ``candidate_rate - baseline_rate``.
    """
    if not pairs:
        raise ValueError("no paired cases to resample")
    rng = random.Random(seed)
    deltas = [p.delta for p in pairs]
    n = len(deltas)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    alpha = 1.0 - confidence
    low = means[math.floor(alpha / 2 * n_resamples)]
    high = means[min(n_resamples - 1, math.ceil((1 - alpha / 2) * n_resamples) - 1)]
    return low, high


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Chance-corrected agreement between two annotators.

    Raw agreement flatters itself whenever one label dominates: two reviewers
    who both answer "acceptable" nine times in ten agree 82% of the time by
    accident. Kappa subtracts that floor.

    Returns:
        ``1.0`` for perfect agreement, ``0.0`` for chance, negative for worse
        than chance. Conventionally below 0.4 is poor, 0.6-0.8 substantial.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("annotators must label the same items")
    if not labels_a:
        raise ValueError("nothing to compare")
    n = len(labels_a)
    observed = sum(1 for x, y in zip(labels_a, labels_b, strict=True) if x == y) / n
    count_a, count_b = Counter(labels_a), Counter(labels_b)
    expected = sum(count_a[k] / n * count_b[k] / n for k in set(labels_a) | set(labels_b))
    if expected >= 1.0:
        # Every item carries the same label under both annotators; there is no
        # disagreement available, so kappa is undefined. 1.0 is the useful lie.
        return 1.0
    return (observed - expected) / (1.0 - expected)


def power_at(
    n_cases: int,
    *,
    p_improved: float,
    p_regressed: float,
    alpha: float = 0.05,
    trials: int = 2_000,
    seed: int = 0,
) -> float:
    """Simulated probability that McNemar's test detects a real improvement.

    Answers the question that actually decides an eval budget: *if the candidate
    truly fixes ``p_improved`` of cases and breaks ``p_regressed`` of them, how
    often would an eval this size notice?*

    Args:
        n_cases: Eval size.
        p_improved: True fraction of cases the candidate fixes.
        p_regressed: True fraction it breaks.
        alpha: Significance threshold.
        trials: Simulated evals. More is smoother, not more correct.
        seed: Makes the answer reproducible.

    Returns:
        The fraction of simulated evals reaching ``p < alpha``.
    """
    if p_improved < 0 or p_regressed < 0 or p_improved + p_regressed > 1:
        raise ValueError("p_improved and p_regressed must be non-negative and sum to <= 1")
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        b = c = 0
        for _ in range(n_cases):
            draw = rng.random()
            if draw < p_regressed:
                b += 1
            elif draw < p_regressed + p_improved:
                c += 1
        hits += mcnemar_exact(b, c) < alpha
    return hits / trials


# --- reporting --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Verdict:
    """What an eval is allowed to claim."""

    baseline: str
    candidate: str
    n_cases: int
    repeats: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    ci_low: float
    ci_high: float
    discordant_b: int
    discordant_c: int
    p_value: float
    alpha: float = 0.05

    @property
    def established(self) -> bool:
        """True only when the paired test clears alpha *and* the interval agrees."""
        return self.p_value < self.alpha and self.ci_low > 0.0

    def summary(self) -> str:
        call = "ESTABLISHED" if self.established else "NOT ESTABLISHED"
        return (
            f"{self.candidate} vs {self.baseline}: "
            f"{self.baseline_rate:.1%} -> {self.candidate_rate:.1%} "
            f"({self.delta:+.1%}, 95% CI [{self.ci_low:+.1%}, {self.ci_high:+.1%}]), "
            f"McNemar b={self.discordant_b} c={self.discordant_c} p={self.p_value:.3f} "
            f"-- {call} on {self.n_cases} cases x {self.repeats}"
        )


def compare(
    outcomes: list[Outcome], *, baseline: str, candidate: str, alpha: float = 0.05, seed: int = 0
) -> Verdict:
    """Pair, test, interval, verdict. The whole protocol in one call."""
    pairs = paired_cases(outcomes, baseline=baseline, candidate=candidate)
    b, c = discordant_counts(pairs)
    low, high = bootstrap_delta_ci(pairs, seed=seed)
    mean_baseline = sum(p.baseline_rate for p in pairs) / len(pairs)
    mean_candidate = sum(p.candidate_rate for p in pairs) / len(pairs)
    return Verdict(
        baseline=baseline,
        candidate=candidate,
        n_cases=len(pairs),
        repeats=pairs[0].repeats,
        baseline_rate=mean_baseline,
        candidate_rate=mean_candidate,
        delta=mean_candidate - mean_baseline,
        ci_low=low,
        ci_high=high,
        discordant_b=b,
        discordant_c=c,
        p_value=mcnemar_exact(b, c),
        alpha=alpha,
    )


def single_run(outcomes: list[Outcome], *, repeat: int = 1) -> list[Outcome]:
    """The view almost every published eval reports: one pass, no repeats."""
    return [o for o in outcomes if o.repeat == repeat]


def accuracy(outcomes: list[Outcome], *, variant: str) -> tuple[int, int]:
    """``(correct, total)`` for one variant, over whatever outcomes you pass."""
    scored = [o for o in outcomes if o.variant == variant]
    return sum(1 for o in scored if o.correct), len(scored)


def confusion(outcomes: list[Outcome], *, variant: str) -> list[tuple[str, str, int]]:
    """``(expected, predicted, count)`` for the errors, most frequent first."""
    misses = Counter(
        (o.expected, o.predicted) for o in outcomes if o.variant == variant and not o.correct
    )
    return [(e, p, n) for (e, p), n in misses.most_common()]


# --- the demonstration ------------------------------------------------------


def _headline(outcomes: list[Outcome]) -> None:
    run1 = single_run(outcomes)
    a_hit, a_n = accuracy(run1, variant="sp-001")
    b_hit, b_n = accuracy(run1, variant="sp-002")
    print("1. What one pass over 30 cases looks like\n")
    print(f"   sp-001  {a_hit}/{a_n} = {a_hit / a_n:.1%}")
    print(f"   sp-002  {b_hit}/{b_n} = {b_hit / b_n:.1%}")
    print(f"   improvement: {(b_hit - a_hit) / a_n:+.1%}   <- the number that gets shipped\n")

    pairs = paired_cases(run1, baseline="sp-001", candidate="sp-002")
    b, c = discordant_counts(pairs)
    print(f"   paired: {b} case(s) only sp-001 got right, {c} only sp-002 did")
    print(f"   McNemar exact p = {mcnemar_exact(b, c):.4f}")
    print("   Twenty points, and it does not clear 0.05. Eight disagreements is")
    print("   not enough evidence, however lopsided they look.\n")


def _with_repeats(outcomes: list[Outcome]) -> None:
    print("2. The same eval, five repeats per case\n")
    verdict = compare(outcomes, baseline="sp-001", candidate="sp-002")
    print(f"   {verdict.summary()}\n")
    majority_b, majority_c = verdict.discordant_b, verdict.discordant_c
    print(
        f"   Majority vote flips {majority_c} case(s) toward sp-002 and {majority_b} away from it."
    )
    print("   The 20-point jump was mostly which side the coin landed on run 1.\n")

    pairs = paired_cases(outcomes, baseline="sp-001", candidate="sp-002")
    unstable = [p for p in pairs if 0.0 < p.baseline_rate < 1.0 or 0.0 < p.candidate_rate < 1.0]
    print(f"   {len(unstable)} of {len(pairs)} cases changed answer between repeats:")
    for pair in unstable[:6]:
        print(
            f"     {pair.case_id}  sp-001 {pair.baseline_rate:.0%}  "
            f"sp-002 {pair.candidate_rate:.0%}  delta {pair.delta:+.0%}"
        )
    print(f"     ... and {max(0, len(unstable) - 6)} more\n")


def _how_many_cases() -> None:
    print("3. How big would the eval have to be?\n")
    print("   Probability McNemar's test detects a real improvement, by eval size:\n")
    scenarios = [
        ("+10 points  (fixes 15%, breaks 5%)", 0.15, 0.05),
        ("+6 points   (fixes 8%, breaks 2%)", 0.08, 0.02),
        ("no effect   (fixes 10%, breaks 10%)", 0.10, 0.10),
    ]
    sizes = (30, 50, 100, 200, 400)
    print("   " + " " * 36 + "".join(f"{n:>7}" for n in sizes))
    for label, improved, regressed in scenarios:
        row = "".join(
            f"{power_at(n, p_improved=improved, p_regressed=regressed, seed=1):>7.0%}"
            for n in sizes
        )
        print(f"   {label:36}{row}")
    print("\n   Thirty cases catches a genuine ten-point gain one time in ten.")
    print("   The bottom row is the false-positive rate: the exact test is")
    print("   conservative, so it sits under 0.05 rather than on it.\n")


def _label_quality() -> None:
    print("4. Before any of that: is the ground truth real?\n")
    reviewer_1 = ["ok"] * 85 + ["ok"] * 7 + ["no"] * 5 + ["no"] * 3
    reviewer_2 = ["ok"] * 85 + ["no"] * 7 + ["ok"] * 5 + ["no"] * 3
    agreed = sum(1 for x, y in zip(reviewer_1, reviewer_2, strict=True) if x == y)
    print(f"   Two reviewers, 100 borderline routings, agreed on {agreed}.")
    print(f"   raw agreement  {agreed / len(reviewer_1):.0%}   <- sounds fine")
    print(f"   Cohen's kappa  {cohens_kappa(reviewer_1, reviewer_2):.2f}   <- it is not")
    print("   Both answer 'acceptable' about nine times in ten, so most of that")
    print("   agreement is arithmetic. Fix the labels before tuning the prompt.\n")


def _errors(outcomes: list[Outcome]) -> None:
    print("5. Where the remaining errors go\n")
    for variant in ("sp-001", "sp-002"):
        print(f"   {variant}")
        for expected, predicted, count in confusion(outcomes, variant=variant)[:4]:
            print(f"     {expected:20} -> {predicted:20} {count:3} of 150 calls")
    print()


def demo_offline() -> None:
    """Everything, from the committed log. No key, no network, no model."""
    outcomes = load_outcomes()
    print("=" * 72)
    print("Prove it or drop it -- 30 routing cases, two prompts, five repeats")
    print("=" * 72)
    print()
    _headline(outcomes)
    _with_repeats(outcomes)
    _how_many_cases()
    _label_quality()
    _errors(outcomes)
    print("The claim that survives: sp-002 may be better, and 30 cases cannot")
    print("show it. Either grow the eval or stop reporting the delta.")


def demo_live(n_repeats: int = 3, limit_usd: float = 1.00) -> int:
    """Run the harness against whatever ``FSLLM_PATH`` points at."""
    meter = CostMeter(limit_usd=limit_usd)
    cases = load_cases()
    print(
        f"{len(cases)} cases x {n_repeats} repeats x {len(PROMPTS)} prompts = "
        f"{len(cases) * n_repeats * len(PROMPTS)} calls, budget ${limit_usd:.2f}\n"
    )
    outcomes: list[Outcome] = []
    try:
        for variant, prompt in PROMPTS.items():
            print(f"running {variant} ...")
            outcomes += run_eval(prompt, variant=variant, n_repeats=n_repeats, meter=meter)
    except BudgetExceeded as exc:
        print(f"\nstopped before a call that would breach the budget: {exc}", file=sys.stderr)
        return 1
    print(f"\n{meter.summary()}\n")
    print(compare(outcomes, baseline="sp-001", candidate="sp-002").summary())
    return 0


def main(argv: list[str] | None = None) -> int:
    args: Any = argv if argv is not None else sys.argv[1:]
    if "--live" in args:
        return demo_live()
    demo_offline()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
