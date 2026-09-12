"""Run the bake-off the pool is missing, and audit the instrument it uses.

Seven sections. Six of them need no model at all, and the seventh needs a
reader that is deliberately the stupidest thing that works.

1. **The taxonomy is derivable.** Three of the five category names in
   circulation are wrong, and the evidence column says so with no model.
2. **A benchmark is a dataset plus a protocol**, and only the dataset gets
   shipped. What the questions actually look like once the protocol is applied.
3. **The metrics punish a complete answer.** Part 11's ``rewards_truncation`` at
   a new boundary, with the key check as the control that cannot move.
4. **The ceiling comes first.** What each arm could get right if extraction were
   perfect -- set membership, no reader.
5. **The bake-off.** The middle column nobody runs, against the two that get
   published.
6. **The bill, both ways.** Whether a store is cheaper than long context depends
   on the prompt cache, and the answer flips.
7. **The order nobody specifies.** Same questions, same answers, 7.6x the bill.

Run it and read what it prints. The repository is nine for nine on defects found
that way rather than by the suite, and this part's own ceiling abstraction was
rewritten because running it showed that full context is not one.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fsllm.bakeoff import (
    ARMS,
    REPORTABLE,
    ArmRun,
    Bm25Store,
    Ceiling,
    FullContext,
    Reach,
    arm_named,
    ceiling,
    compare_arms,
    crossing,
    dependency_verdict,
    load_footprints,
    order_cost,
    run,
)
from fsllm.longmem import (
    CATEGORIES,
    Question,
    Transcript,
    abstention_blind,
    ask,
    audit_categories,
    bleu1,
    load_questions,
    load_transcripts,
    rewards_brevity,
    rouge_l,
    token_f1,
)
from fsllm.rag import fact_in

DATA = Path(__file__).resolve().parent / "data"
RULE = "=" * 78


def banner(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def load() -> tuple[tuple[Transcript, ...], tuple[Question, ...]]:
    return load_transcripts(DATA / "transcripts.json"), load_questions(DATA / "questions.json")


# --------------------------------------------------------------------------


def the_taxonomy_is_derivable(questions: Sequence[Question]) -> None:
    banner("1. The category names are derivable, and three of five are wrong")
    print(
        "The categories are integers in the data and named nowhere in it, so every\n"
        "name in circulation is somebody's reading. Derive one instead, from what\n"
        "the questions carry. No model, no reader, no API key.\n"
    )
    audit = audit_categories(questions)
    print(audit.table())
    print(
        "\nThe separating column is `multi` -- the share of questions citing more than\n"
        "one evidence turn. On the published LoCoMo release category 1 reads 0.98 and\n"
        "category 4 reads 0.05, and the dataset's own evaluation.py comments\n"
        "`multi-hop eval by splitting entire phrase into sub-answers` directly above\n"
        "`elif line['category'] in [1]`.\n"
    )
    for number, claimed, derived in audit.disagreements:
        print(f"  category {number}: circulated as {claimed!r}, derives as {derived!r}")
    print(
        "\nPer-category scores are the whole diagnostic claim of a benchmark shaped\n"
        "like this one. With the names wrong, a system that is weak at multi-hop\n"
        "reads as weak at single-hop and gets the opposite repair."
    )


def a_benchmark_is_also_a_protocol(questions: Sequence[Question]) -> None:
    banner("2. A benchmark is a dataset plus a protocol, and one of them ships")
    temporal = next(q for q in questions if q.category == 2)
    adversarial = next(q for q in questions if q.adversarial)
    print("As the dataset stores it:\n")
    print(f"  temporal    {temporal.question}")
    print(f"  adversarial {adversarial.question}")
    print("\nAs the benchmark's own harness asks it:\n")
    print(f"  temporal    {ask(temporal).prompt}")
    print(f"  adversarial {ask(adversarial).prompt}")
    print(
        "\nThe first appends an instruction that the conversation's own dates are the\n"
        "evidence; the second becomes a forced two-way choice. A harness that asks\n"
        "the raw question scores a date the model was never told to produce, and\n"
        "measures instruction-following as though it were memory."
    )
    blind = abstention_blind(questions)
    print(f"\nAnd the exclusion convention: {blind.summarise()}")
    print(
        "\nThat is the only category whose right answer is 'that was never said'.\n"
        "It is also, on the published release, the category the official harness\n"
        "cannot score: 444 of 446 of its rows carry `adversarial_answer` and no\n"
        "`answer` field, while evaluation.py and gpt_utils.py both index\n"
        "line['answer'] unconditionally. Excluding it is the only reason the\n"
        "harness runs at all. That is a defect with a convention in front of it."
    )


def the_metrics_punish_completeness() -> None:
    banner("3. Token-F1 and BLEU-1 pay a model to stop talking")
    reference = "It finished on 12 May 2025."
    addition = "The contractor was three weeks late."
    print(f"  reference:  {reference}")
    print(f"  prediction: {reference} {addition}")
    print("\nThe prediction is correct and says one more true, relevant thing.\n")
    for name, metric in (("token_f1", token_f1), ("bleu1", bleu1), ("rouge_l", rouge_l)):
        print("  " + rewards_brevity(metric, reference, addition, name=name).summarise())
    control = rewards_brevity(
        lambda p, r: float(fact_in(p, "12 May 2025")),
        reference,
        addition,
        name="key (control)",
    )
    print("  " + control.summarise())
    print(
        "\nAll three divide by the length of the prediction, so completeness is a\n"
        "penalty. The pool's notebook then instructs its model to answer in\n"
        "'1-2 sentences max', which is that incentive written down as a prompt.\n"
        "Part 11's rewards_truncation found the same shape in an nDCG whose ideal\n"
        "came from the retrieved list: normalising by the thing you are measuring.\n"
        "The control is a presence check, and it cannot fall."
    )


def the_ceiling_comes_first(
    transcripts: Sequence[Transcript], questions: Sequence[Question]
) -> dict[str, Ceiling]:
    banner("4. What each arm could get right, before any reader runs")
    print(
        "Set membership: is the answer in this arm's context at all? No model, and\n"
        "it cannot move when a vendor ships a checkpoint. Part 22's reach and\n"
        "Part 19's headroom at a third boundary.\n"
    )
    ceilings = {name: ceiling(arm_named(name), transcripts, questions) for name in ARMS}
    header = f"{'arm':<16}{'ceiling':>9}   " + "".join(
        f"{CATEGORIES[c].name:>13}" for c in sorted(CATEGORIES)
    )
    print(header)
    print("-" * len(header))
    for name in ARMS:
        got = ceilings[name]
        row = "".join(f"{got.per_category.get(c, 0.0):>13.3f}" for c in sorted(CATEGORIES))
        print(f"{name:<16}{got.overall:>9.3f}   {row}")
    lost = sorted(set(ceilings["headerless"].missing) - set(ceilings["full-context"].missing))
    print(
        f"\nDropping the session header costs exactly {len(lost)} questions: {', '.join(lost)}.\n"
        "Every one is temporal, and a session header is the only place their answer\n"
        "lives. Dropping it is the commonest thing a memory store does to a\n"
        "transcript, because a store remembers what was said and a date is metadata."
    )
    return ceilings


def the_bakeoff(
    transcripts: Sequence[Transcript],
    questions: Sequence[Question],
    ceilings: dict[str, Ceiling],
) -> list[ArmRun]:
    banner("5. The middle column nobody runs")
    runs = [run(arm_named(name), transcripts, questions) for name in ARMS]
    print(compare_arms(runs, ceilings=ceilings).table())
    by_arm = {r.arm: r for r in compare_arms(runs, ceilings=ceilings).rows}
    full, store = by_arm["full-context"], by_arm["bm25-8"]
    print(
        "\nThe pool publishes two of these rows: full-context as 'Memory' and\n"
        "no-context as 'No-Memory'. Between them sits an arm it never runs, which\n"
        f"scores {store.accuracy:.3f} against {full.accuracy:.3f} on "
        f"{store.prompt_tokens / full.prompt_tokens:.0%} of the tokens.\n"
    )
    print(
        f"Sending everything reaches {full.reachable:.3f} of the answers and returns "
        f"{full.accuracy:.3f}\nof them: an extraction gap of {full.extraction_gap:.3f}. "
        f"Retrieving eight turns reaches {store.reachable:.3f}\nand returns "
        f"{store.accuracy:.3f}: a gap of {store.extraction_gap:.3f}. The gap is not a\n"
        "constant -- it grows with the context handed over, because a fixed reader\n"
        "ranking four hundred candidate sentences is choosing among four hundred\n"
        "distractors. 'More context' and 'better answers' are two axes.\n"
    )
    adversarial = {
        r.arm: r.per_category.get(5, 0.0) for r in compare_arms(runs, ceilings=ceilings).rows
    }
    print(
        f"And on the category the notebook excludes: full-context "
        f"{adversarial['full-context']:.3f}, no-context {adversarial['no-context']:.3f}.\n"
        "The arm with everything in front of it never once says 'that was never\n"
        "said'. The arm with nothing is perfect at it. Excluding the category\n"
        "removes the one column where having no memory scores well."
    )
    print("\nDominated arms (loser, winner) -- beaten on accuracy and on price:")
    for loser, winner in compare_arms(runs, ceilings=ceilings).dominated():
        print(f"  {loser:<16} beaten outright by {winner}")
    return runs


def the_bill_both_ways(
    transcripts: Sequence[Transcript],
    questions: Sequence[Question],
    runs: Sequence[ArmRun],
) -> None:
    banner("6. Whether a store is cheaper depends on the cache, and it flips")
    for basis in ("list", "cached"):
        led = compare_arms(runs, basis=basis)
        by_arm = {r.arm: r for r in led.rows}
        full, store = by_arm["full-context"], by_arm["bm25-8"]
        print(
            f"  {basis:<7} full-context ${full.controlled_usd:.5f}  "
            f"bm25-8 ${store.controlled_usd:.5f}  "
            f"ratio {full.controlled_usd / store.controlled_usd:.2f}x"
        )
    print(
        "\nA benchmark asks many questions of one frozen transcript, so the transcript\n"
        "is a stable prefix shared by every question on it -- the best case a prompt\n"
        "cache has. A store injects different turns per question, so its prefix moves\n"
        "every time, and being short it sits below ModelSpec.cache_min_tokens and\n"
        "cannot cache at all.\n"
    )
    for basis in ("list", "cached"):
        got = crossing(Bm25Store(8), FullContext(), transcripts, questions, basis=basis)
        print(f"  {basis:<7} {got.summarise()}")
    print(
        "\nLoCoMo asks about two hundred questions per conversation. Priced with the\n"
        "cache, long context is the cheaper arm there -- and the pool's benchmark\n"
        "reports no cost column at all, so the question has never been asked.\n"
    )
    by_arm = {r.arm: r for r in compare_arms(runs, basis="cached").rows}
    small, large = by_arm["window-16"], by_arm["window-32"]
    print(
        f"One more, from Part 22 and still true: window-16 sends {small.prompt_tokens:,} tokens\n"
        f"and costs ${small.controlled_usd:.5f}; window-32 sends {large.prompt_tokens:,} and costs "
        f"${large.controlled_usd:.5f}.\nFewer tokens, "
        f"{small.controlled_usd / large.controlled_usd:.1f}x the money, because the smaller "
        "window's prefix is under\nthe cache floor and the marker is ignored with no error."
    )


def the_order_nobody_specifies(
    transcripts: Sequence[Transcript], questions: Sequence[Question]
) -> None:
    banner("7. Same questions, same answers, a different bill")
    for name in ("full-context", "window-32", "bm25-8"):
        print("  " + order_cost(arm_named(name), transcripts, questions).summarise())
    print(
        "\nNothing about the benchmark changed. The accuracy is identical -- the\n"
        "answers do not depend on the sequence. Only how much of each request the\n"
        "previous request had already paid for changed. No benchmark in the pool\n"
        "says which order it means, so a cost figure from one needs its order\n"
        "quoted beside it, the way Part 11 needs k and the gain convention.\n"
        "The retrieving arm is unmoved because it had nothing to lose."
    )


def the_frameworks() -> None:
    banner("Appendix. The four frameworks, measured rather than run")
    footprints = load_footprints(DATA / "footprints.json")
    print(Reach(footprints).table())
    print()
    for f in footprints:
        print(f"  {f.name:<9} {dependency_verdict(f).reasons} of 3 exclusion reasons apply")
    print(
        "\nNone of them is an arm above, and none is a dependency here. Every one\n"
        "needs a network and a model to do the thing a bake-off compares, because\n"
        "the write path is a model call: admitting one would not make a CI check\n"
        "real, it would make CI require somebody's credit card. That is the\n"
        "opposite of why langgraph and mcp were admitted.\n"
    )
    by_name = {f.name: f for f in footprints}
    total = len(REPORTABLE)
    print(
        f"  the most used reports the least:  mem0, 0 of {total}\n"
        f"  the least used reports the most:  letta, {len(by_name['letta'].reports)} of {total}\n"
        f"  the one that is not free reports: zep, {', '.join(by_name['zep'].reports)} -- a stopwatch\n"
        f"  and one does not import at all:   graphiti\n"
        f"      {by_name['graphiti'].import_error}"
    )


def main() -> None:
    transcripts, questions = load()
    print(
        f"{len(transcripts)} transcripts, "
        f"{sum(len(t.turns) for t in transcripts)} turns, "
        f"{sum(t.tokens for t in transcripts):,} tokens, "
        f"{len(questions)} questions.\n"
        "Authored for this curriculum. LoCoMo is CC BY-NC 4.0 and none of it is here."
    )
    the_taxonomy_is_derivable(questions)
    a_benchmark_is_also_a_protocol(questions)
    the_metrics_punish_completeness()
    ceilings = the_ceiling_comes_first(transcripts, questions)
    runs = the_bakeoff(transcripts, questions, ceilings)
    the_bill_both_ways(transcripts, questions, runs)
    the_order_nobody_specifies(transcripts, questions)
    the_frameworks()
    print(
        "\n" + RULE + "\nThe benchmark everybody cites compares the ceiling against the floor and\n"
        "leaves the interval empty. Running the interval takes an afternoon, and\n"
        "the arm in it beats the published one twice over at a ninth of the cost.\n" + RULE
    )


if __name__ == "__main__":
    main()
