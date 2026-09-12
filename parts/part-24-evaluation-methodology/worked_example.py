"""Audit an evaluation: the scale, the statistic, the harness, the material, the suite.

Seven sections, none of which calls a model. Every number below is computed from
two committed files: a hundred instruction-following items with four published
judge readings (Apache-2.0, from ``rasbt/LLMs-from-scratch``) and one authored
human reading of the same hundred, taken twice; and a labelled contamination set
built over the fifty-four documents Parts 07-12 share.

1. **The scale is not the scale.** What a judge handed a hundred points does
   with them, and what a mean over that can honestly say.
2. **A correlation is not an agreement.** The threshold every source quotes,
   applied to two judges one of which you would ship and one you would not.
3. **A judge is a classifier, and the threshold does not travel.** Both error
   rates, both constants, and what happens when an operating point is carried
   from a strong instrument to a weak one.
4. **What the harness does with a reply it cannot read.** Three policies, two of
   them shipped in audited code, and the one item that defeats all three.
5. **Position bias, and the function that computes it and throws it away.**
6. **Contamination: the scope nobody names.** A thirteen-gram check over an eval
   set this repository froze itself, in both scopes.
7. **What a suite this size can resolve.** Six items, at any n.

Run it and read what it prints. The repository is ten for ten on defects found
that way rather than by the suite.
"""

from __future__ import annotations

from pathlib import Path

from fsllm.contaminate import (
    AlwaysClean,
    AlwaysLeaked,
    Item,
    LexicalSystem,
    NgramDetector,
    Oracle,
    Study,
    coverage,
    decontaminate,
    inflate,
    load_items,
    longest_run,
    rank_damage,
    score_detector,
    words,
)
from fsllm.errors import ConfigError
from fsllm.instrument import (
    SCALES,
    AuthoredPairwise,
    Binning,
    Calibration,
    FirstWins,
    Impartial,
    alignment_damage,
    baselines,
    bin_sensitivity,
    concord,
    debiased,
    detectable,
    items_needed,
    load_calibration,
    load_pairs,
    load_replies,
    parse_damage,
    pearson,
    position_bias,
    resolution,
    resolvable,
    spread,
    sweep_threshold,
    transfers,
)

DATA = Path(__file__).resolve().parent / "data"
CORPUS = Path(__file__).resolve().parents[1] / "part-07-chunking-embeddings" / "data" / "corpus"
RULE = "=" * 78

THRESHOLDS = (40, 50, 60, 70, 80, 90, 95)
BINNINGS = [Binning(edges) for edges in ((40, 80), (34, 67), (50, 90), (25, 75), (20, 60))]


def banner(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


# --------------------------------------------------------------------------
# 1. The scale is not the scale
# --------------------------------------------------------------------------


def the_scale_is_not_the_scale(calibration: Calibration) -> None:
    banner("1. What a judge does with the scale it was handed")
    for reading in calibration.readings:
        if reading.system != "model-1":
            continue
        print("  " + resolution(reading.name, reading.grades(), reading.scale).summarise())
    judge = calibration.reading("gpt-4-turbo")
    measured = resolution(judge.name, judge.grades(), judge.scale)
    mean = sum(judge.grades()) / len(judge.grades())
    print(
        f"\n  The published mean for this judge is {mean:.2f}. It is a mean over "
        f"{measured.used} distinct\n"
        f"  answers, {measured.at_ends:.0%} of them on the two ends. The rubric anchored "
        f"{judge.scale.anchored} of its\n"
        f"  {judge.scale.offered} positions and the judge used {measured.used}: the other "
        f"{measured.unused} were decoration.\n"
        "  A hundred-point scale is a three-point scale with a wide error bar on the label."
    )


# --------------------------------------------------------------------------
# 2. A correlation is not an agreement
# --------------------------------------------------------------------------


def a_correlation_is_not_an_agreement(calibration: Calibration) -> None:
    banner("2. Six ways of asking whether two assessors agree")
    order = calibration.order
    human = calibration.reading("reader-pass-1")
    strong = calibration.reading("gpt-4-turbo")
    weak = calibration.reading("llama3-8b")
    pairs = (
        ("the two judges", strong, weak),
        ("a reader and the strong judge", human, strong),
        ("a reader and the weak judge", human, weak),
        ("the same reader, twice", human, calibration.reading("reader-pass-2")),
    )
    for label, left, right in pairs:
        print(f"  {label}:\n    " + concord(left, right, order).summarise())
    good = concord(human, strong, order)
    bad = concord(human, weak, order)
    print(
        f"\n  Both judges clear the published bar of r > 0.70 against a person "
        f"({good.pearson:.3f} and\n"
        f"  {bad.pearson:.3f}), and against each other ({concord(strong, weak, order).pearson:.3f})."
        f" Chance-corrected agreement\n"
        f"  puts them {good.kappa - bad.kappa:.3f} of a kappa apart. The statistic with the "
        "threshold attached\n  to it is the one that cannot separate them."
    )
    print("\n  And the cut points are part of the measurement, not the presentation:")
    for judge in (strong, weak):
        print("    " + bin_sensitivity(judge, human, order, BINNINGS).summarise())
    print(
        "\n  The judge that uses more of its scale is the one whose reported agreement moves\n"
        "  most when you choose the bins. Resolution you cannot reproduce is not resolution."
    )


# --------------------------------------------------------------------------
# 3. A judge is a classifier
# --------------------------------------------------------------------------


def a_judge_is_a_classifier(calibration: Calibration) -> None:
    banner("3. Both error rates, both constants, and a threshold that does not travel")
    order = calibration.order
    human = calibration.reading("reader-pass-1")
    truth = [human.of(iid) == 2 for iid in order]
    for constant in baselines(truth):
        print("  " + constant.summarise())
    for assessor in ("gpt-4-turbo", "llama3-8b"):
        print()
        for operating in sweep_threshold(
            calibration.reading(assessor), truth, order, (40, 60, 80, 90)
        ):
            print("  " + operating.summarise())
    print(
        "\n  Neither judge rejects a good answer and both pass bad ones. Every error an\n"
        "  LLM judge makes here is in the direction that leaves a suite green."
    )
    print()
    forward = transfers(
        calibration.reading("gpt-4-turbo"),
        calibration.reading("llama3-8b"),
        truth,
        order,
        thresholds=THRESHOLDS,
    )
    backward = transfers(
        calibration.reading("llama3-8b"),
        calibration.reading("gpt-4-turbo"),
        truth,
        order,
        thresholds=THRESHOLDS,
    )
    print("  " + forward.summarise())
    print("  " + backward.summarise())
    print(
        "\n  The transfer is asymmetric. A threshold tuned on the better instrument is unsafe\n"
        "  on the worse one; the reverse is merely wasteful. Retune, or say which judge the\n"
        "  number belongs to."
    )


# --------------------------------------------------------------------------
# 4. The reply the harness could not read
# --------------------------------------------------------------------------


def what_the_harness_ate() -> None:
    banner("4. Three policies for a reply that will not parse")
    replies = load_replies(DATA / "replies.json")
    scale = SCALES["hundred"]
    print(f"  {len(replies)} replies, in the shapes they actually arrive in:")
    for reply in replies:
        print(f"    {reply.kind:15} {reply.text[:44]!r}")
    print()
    try:
        parse_damage(replies, scale, policy="raise")
    except ConfigError as error:
        print(f"  raise    {type(error).__name__}: {str(error).splitlines()[0][:66]}")
    print("  " + parse_damage(replies, scale, policy="drop", pass_at=60).summarise())
    print("  " + parse_damage(replies, scale, policy="default", default=50, pass_at=60).summarise())
    print(
        "\n  `drop` is what one audited notebook does and its mean is honest over the wrong\n"
        "  denominator. `default` is what another does, and with a pass mark above the\n"
        "  substituted value it records the judge's own failures as failures of the system\n"
        "  under test. Neither raises. Neither appears in a report."
    )
    suspect = [r for r in replies if r.kind == "wrong-scale"]
    print(
        f"\n  And one reply defeats all three: {suspect[0].text!r} parses cleanly, sits inside\n"
        "  the scale, and is a judge answering out of five. Nothing failed, so no policy for\n"
        "  failures reaches it. A parse that succeeds is not a parse that is right."
    )


def what_the_drop_really_cost(calibration: Calibration) -> None:
    banner("4b. What one dropped grade cost the file it was dropped from")
    short = calibration.reading("llama3-8b", "model-2")
    full = calibration.reading("gpt-4-turbo", "model-2")
    print(f"  note: {short.note}")
    print("  " + alignment_damage(short).summarise())
    band = spread(short, full, calibration.order, pearson, name="pearson")
    print("  " + band.summarise())
    print(
        f"\n  The published correlation between these two judges is one of {alignment_damage(short).hypotheses}\n"
        f"  possible values spanning {band.width:.3f}, and a plain zip() returns the one where the\n"
        "  gap fell last. The cost of a dropped grade is not the grade."
    )


# --------------------------------------------------------------------------
# 5. Position bias
# --------------------------------------------------------------------------


def position_bias_and_the_number_thrown_away() -> None:
    banner("5. Show the same two answers both ways round")
    pairs = load_pairs(DATA / "pairwise.json")
    rules = {pair.pid: pair.rule for pair in pairs}
    authored = AuthoredPairwise(rules)
    for judge in (FirstWins(), Impartial(), authored):
        print("  " + position_bias(judge, pairs).summarise())
    probed = position_bias(authored, pairs)
    verdicts = [debiased(authored, pair) for pair in pairs]
    print(
        f"\n  The published fix runs both orders and calls a disagreement a tie: "
        f"{verdicts.count('tie')} of {len(pairs)}\n"
        f"  pairs come back as ties, {probed.ties} of which really were. The other "
        f"{probed.inconsistent} are the\n"
        "  position bias, folded into the same word and never reported. The function that\n"
        "  fixes the bias is the function that computes it and discards it."
    )


# --------------------------------------------------------------------------
# 6. Contamination
# --------------------------------------------------------------------------


def the_scope_nobody_names() -> None:
    banner("6. The same check, the same corpus, two scopes")
    study = Study.from_directory(CORPUS)
    items = load_items(DATA / "leaks.json")
    frozen = [item for item in items if item.lid.startswith("frozen-")]
    authored = [item for item in items if not item.lid.startswith("frozen-")]
    print(
        f"  corpus: {len(study.documents)} documents, {study.tokens:,} tokens\n"
        f"  items:  {len(authored)} authored (half of them leaked), "
        f"{len(frozen)} derived from Part 07's frozen eval set"
    )
    print("\n  Part 07's fifty questions, checked the way a published script checks them:")
    for scope in ("prompt", "answer"):
        for n in (8, 13):
            print("    " + coverage(frozen, study, n=n, scope=scope).summarise())
    print(
        "\n  Zero of fifty in the scope every implementation uses, and forty-three of those\n"
        "  fifty were too short to test at all -- the check abstained and the report read it\n"
        "  as clean. In the other scope it is fifty of fifty. Gold is a span in a document,\n"
        "  so a gold answer is corpus text by construction. Our own eval set."
    )
    print("\n  Detectors on the balanced authored layer, both error rates:")
    for detector in (
        NgramDetector(13, "prompt"),
        NgramDetector(8, "prompt"),
        NgramDetector(13, "answer"),
        NgramDetector(8, "answer"),
        NgramDetector(8, "both"),
        NgramDetector(3, "both"),
        AlwaysClean(),
        AlwaysLeaked(),
        Oracle(),
    ):
        print("    " + score_detector(detector, authored, study).summarise())
    print(
        "\n  The published rule is wrong on both axes it never states: thirteen is long\n"
        "  enough to miss a short gold answer, and `prompt` is the half that does not leak."
    )
    return_value = (study, items, authored)
    what_the_leak_is_worth(*return_value)


def what_the_leak_is_worth(study: Study, items: list, authored: list) -> None:
    banner("6b. What the leak is worth, and what removing it costs")
    system = LexicalSystem(study)
    quoted = inflate(
        items,
        system.answered,
        system="lexical retrieve-and-quote",
        scope_note="content-word overlap over corpus sentences",
    )
    answered_side = inflate(
        items,
        system.answered,
        system="lexical retrieve-and-quote",
        leaked_class="answer-only",
        clean_class="paraphrase",
    )
    print("  " + quoted.summarise())
    print("  " + answered_side.summarise())
    print(
        "\n  Twelve facts, each asked three ways, same document, same information available.\n"
        "  Quoting the source takes a lexical system from nothing to everything; putting the\n"
        "  leak in the *answer* buys it almost nothing, because it never sees the answer.\n"
        "  A memorising model is the opposite case, which is the one the published rules were\n"
        "  written for. Neither scope is safe on its own. `both` is."
    )
    print()
    for detector in (NgramDetector(3, "both"), NgramDetector(8, "both"), Oracle()):
        cleaned = decontaminate(detector, authored, study, system.answered)
        print("  " + cleaned.summarise())
        print("      " + detectable(cleaned.after).summarise())
    print(
        "\n  Decontamination is a classifier too, and its cheap direction is not free: every\n"
        "  clean item it deletes is an item the suite no longer has to resolve a difference\n"
        "  with. Honesty is bought with statistical power."
    )

    def memorised(item: Item) -> bool:
        """A system that has the corpus by heart: it answers when the gold is in it."""
        return longest_run(words(item.answer), study) >= 8

    arms = {"retriever": system.answered, "memoriser": memorised}
    for detector in (NgramDetector(13, "prompt"), Oracle()):
        damage = rank_damage(detector, items, study, arms)
        print(f"\n  {detector.name:16} " + damage.summarise())
    print(
        "\n  Two real systems over all ninety-eight items: one retrieves from the corpus, one\n"
        "  has it by heart. The prompt-scope pass deletes the quoted questions -- which are\n"
        "  exactly the items the *honest* system was winning on -- and leaves every answer-side\n"
        "  leak in place, so the contaminated system's lead gets **wider**. A partial\n"
        "  decontamination is not a partial correction; it is a correction with a sign.\n"
        "  Take every leak out and neither system can answer anything: on this corpus the\n"
        "  benchmark *was* the contamination, which is the honest end of the audit."
    )


# --------------------------------------------------------------------------
# 7. What a suite this size can resolve
# --------------------------------------------------------------------------


def what_a_suite_can_resolve(calibration: Calibration) -> None:
    banner("7. The floor under every paired comparison")
    for n in (3, 30, 40, 50, 100, 200, 1000):
        print("  " + detectable(n).summarise())
    print(
        f"\n  Six, at every size. McNemar's exact p-value with b one-sided disagreements is\n"
        f"  2 * 0.5**b, so five gives 0.0625 and six gives 0.03125. A forty-item suite -- the\n"
        f"  sample cap in one audited evaluation pipeline -- cannot show anything smaller than\n"
        f"  fifteen per cent of itself, however carefully it is run. A five-point improvement\n"
        f"  needs {items_needed(0.05)} items before it could be seen at all."
    )
    order = calibration.order
    strong = calibration.reading("gpt-4-turbo")
    second = calibration.reading("gpt-4-turbo", "model-2")
    seen = resolvable(
        "model-2",
        [second.of(iid) >= 80 for iid in order],
        "model-1",
        [strong.of(iid) >= 80 for iid in order],
    )
    print("\n  " + seen.summarise())
    print(
        f"  {seen.agreed} of {seen.cases} items carry no information about the difference at "
        f"all. Quote the\n  number that moved, not the number of items."
    )


def main() -> None:
    calibration = load_calibration(DATA / "calibration.json")
    print(
        f"{len(calibration.items)} items, {len(calibration.readings)} readings.\n{calibration.note}"
    )
    the_scale_is_not_the_scale(calibration)
    a_correlation_is_not_an_agreement(calibration)
    a_judge_is_a_classifier(calibration)
    what_the_harness_ate()
    what_the_drop_really_cost(calibration)
    position_bias_and_the_number_thrown_away()
    the_scope_nobody_names()
    what_a_suite_can_resolve(calibration)
    print(
        "\n"
        + RULE
        + "\nAn evaluation is a measuring instrument, and five of the things that go wrong\n"
        "with one are not in the judge. Every number above was computed with no model,\n"
        "from a published judge reading and a corpus this curriculum already owns.\n" + RULE
    )


if __name__ == "__main__":
    main()
