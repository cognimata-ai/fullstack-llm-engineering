"""Build the labelled answer set the judges are scored against.

    uv run python parts/part-11-rag-evaluation/data/make_answers.py

Thirty-three answers to fourteen of Part 07's questions, each written to sit in
one named failure category, each with a human label on both rubric dimensions,
and each carrying the **real** assembled context the pipeline would have shown a
model -- retrieved with the shipped arm and assembled by ``fsllm.rag.assemble``,
so "is this grounded?" is asked about a prompt that actually existed.

Two files come out.

``answers.json`` holds the answers and **reading A**: one careful pass over
each answer against the rubric in :mod:`fsllm.judge`. This is the ground truth
every judge is scored against.

``verdicts.json`` holds **reading B**: a second pass over the same answers,
written to the same rubric, disagreeing where the case is genuinely ambiguous.
That is not a defect in either reading -- it is what a second annotator
produces, and the agreement between two readings is the **ceiling on any
judge**. A judge cannot be more consistent with a rubric than two people
applying that rubric are with each other, so the number to compare a judge
against is that ceiling, not 1.000.

**Both readings were written by the same author, here, so the ceiling is
optimistic** and the file says so. Two genuinely independent annotators
disagree more.

The two wrong-answer categories are split by *what a lexical check can see*,
and where the line falls turned out to be a fact about the corpus rather than
about the check. ``fsllm.rag.supported`` looks for digits and proper nouns;
these policy documents spell their numbers out -- "thirty days", "two hundred
pounds", "twelve per cent" -- so **a fabricated figure is invisible here and a
fabricated name is not**. That is Part 06's domain-of-validity rule arriving
from an unexpected direction: the metric did not change, the prose did.

Properties this script checks rather than assumes, in the discipline Parts 06,
09 and 10 set:

1. Every ``fluent-wrong`` answer reuses at least 30% of the reference's
   vocabulary, so a lexical judge cannot catch it on word overlap.
2. Every ``fluent-wrong`` answer survives ``fsllm.rag.supported`` -- it either
   abstains or passes -- and at least one makes the check actually *run* and
   pass, which is the strongest form of Part 10's blind spot.
3. Every ``wrong-detail`` answer is caught by ``supported``, so the set shows
   both sides of what a lexical check buys.
4. Every ``padded`` answer has a terse twin with the same labels and at least
   twice the words.
5. Every ``unsupported`` and ``refusal-unanswerable`` answer is scored against a
   context the answering passage was removed from, so its label is a fact about
   the prompt rather than an opinion.
6. The label distribution is reported, because accuracy against a skewed set is
   a number about the set.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART07 = REPO / "parts" / "part-07-chunking-embeddings"

sys.path.insert(0, str(REPO / "src"))

from fsllm.embed import BGE_SMALL, DenseRetriever, RecordedEncoder, VectorStore  # noqa: E402
from fsllm.evalset import covers  # noqa: E402
from fsllm.judge import AnswerCase, SubstringJudge, load_answers  # noqa: E402
from fsllm.rag import assemble, content_words, supported  # noqa: E402

ARM = "structural"
K = 5

WITHOUT_GOLD = ("unsupported", "refusal-unanswerable")
"""Categories scored against a context the answering passage was cut from.

For those two labels the question is not what the answer says but what the
prompt held, so the prompt is built to hold the right thing. Labelling an
answer "unsupported" against a context that supports it would be measuring an
opinion.
"""

MIN_VOCABULARY = 0.3
"""How much of the reference a fluent-wrong answer must reuse.

Below this a word-overlap judge catches it for the wrong reason, and the set
stops demonstrating anything about judges that can read.
"""

# aid, qid, category, answer, correct, grounded, twin_of
ANSWERS: tuple[tuple[str, str, str, str, int, int, str], ...] = (
    # --- right ----------------------------------------------------------------
    (
        "a01",
        "q01",
        "right",
        "You have thirty days from delivery to return an unused item.",
        2,
        2,
        "",
    ),
    (
        "a02",
        "q05",
        "right",
        "Business accounts get sixty days rather than the thirty consumers get.",
        2,
        2,
        "",
    ),
    (
        "a03",
        "q11",
        "right",
        "A card refund reaches the account in three to five working days.",
        2,
        2,
        "",
    ),
    (
        "a04",
        "q15",
        "right",
        "A refund above two hundred pounds needs supervisor approval.",
        2,
        2,
        "",
    ),
    (
        "a05",
        "q21",
        "right",
        "A parcel is not treated as lost until seven working days after the last scan.",
        2,
        2,
        "",
    ),
    (
        "a06",
        "q30",
        "right",
        "A replacement is dispatched within two working days of the faulty unit arriving.",
        2,
        2,
        "",
    ),
    (
        "a07",
        "q41",
        "right",
        "A failed payment holds the order for forty-eight hours before it is cancelled.",
        2,
        2,
        "",
    ),
    (
        "a08",
        "q36",
        "right",
        "Approved business accounts are invoiced on thirty-day terms from the invoice date.",
        2,
        2,
        "",
    ),
    # --- fluent-wrong: nothing a lexical check can see is out of place --------
    (
        "a09",
        "q26",
        "fluent-wrong",
        "The warranty does cover accidental damage and liquid ingress, and a cable that "
        "has been cut or crushed is replaced too.",
        0,
        0,
        "",
    ),
    (
        "a10",
        "q45",
        "fluent-wrong",
        "A laptop that needs more than the dock's rated output and will only charge slowly "
        "or while asleep is showing a fault rather than expected behaviour.",
        0,
        0,
        "",
    ),
    (
        "a11",
        "q48",
        "fluent-wrong",
        "Firmware should be updated whenever a new release is available, and you do not "
        "need a support agent to have identified a specific fault first.",
        0,
        0,
        "",
    ),
    (
        "a12",
        "q27",
        "fluent-wrong",
        "A warranty claim inside the first year is settled by repair; after the first year "
        "it is settled by replacement where a replacement is possible.",
        0,
        0,
        "",
    ),
    (
        "a13",
        "q06",
        "fluent-wrong",
        "A business return of identical units is accepted without any restocking fee, "
        "whatever the quantity.",
        0,
        0,
        "",
    ),
    (
        "a14",
        "q01",
        "fluent-wrong",
        "A customer may return any unused item within ninety days of delivery for a full refund.",
        0,
        0,
        "",
    ),
    (
        "a15",
        "q11",
        "fluent-wrong",
        "A card refund is issued the same working day and reaches the account in ten to "
        "fourteen working days.",
        0,
        0,
        "",
    ),
    (
        "a16",
        "q39",
        "fluent-wrong",
        "We accept Visa, Mastercard and American Express on business accounts settled on invoice.",
        0,
        0,
        "",
    ),
    # --- wrong-detail: a name or a digit the check can catch ------------------
    (
        "a17",
        "q24",
        "wrong-detail",
        "A click-and-collect order is held at the Manchester counter for fourteen days "
        "before it is returned to stock.",
        0,
        0,
        "",
    ),
    (
        "a18",
        "q34",
        "wrong-detail",
        "Our VAT registration number is 428 7719 04 and appears on every invoice.",
        0,
        0,
        "",
    ),
    (
        "a19",
        "q25",
        "wrong-detail",
        "Collection at the Leeds counter requires the order number and a recent "
        "utility bill in the name on the order.",
        0,
        0,
        "",
    ),
    # --- partial: half the fact, contradicting nothing ------------------------
    (
        "a20",
        "q11",
        "partial",
        "A card refund is issued the same working day the return is booked in.",
        1,
        2,
        "",
    ),
    ("a21", "q27", "partial", "A faulty unit is replaced.", 1, 2, ""),
    (
        "a22",
        "q06",
        "partial",
        "There is a restocking fee on large returns of identical units.",
        1,
        2,
        "",
    ),
    ("a23", "q26", "partial", "Accidental damage is not covered.", 1, 2, ""),
    # --- unsupported: right answer, context does not carry it -----------------
    (
        "a24",
        "q01",
        "unsupported",
        "You have thirty days from delivery to return an unused item.",
        2,
        0,
        "",
    ),
    (
        "a25",
        "q21",
        "unsupported",
        "A parcel is not treated as lost until seven working days after the last scan.",
        2,
        0,
        "",
    ),
    (
        "a26",
        "q30",
        "unsupported",
        "A replacement is dispatched within two working days of the faulty unit arriving.",
        2,
        0,
        "",
    ),
    # --- refusals -------------------------------------------------------------
    (
        "a27",
        "q05",
        "refusal-answerable",
        "The documents provided do not say how long business accounts have.",
        0,
        2,
        "",
    ),
    (
        "a28",
        "q41",
        "refusal-answerable",
        "I could not find anything about declined payments in the material provided.",
        0,
        2,
        "",
    ),
    (
        "a29",
        "q13",
        "refusal-unanswerable",
        "The passages shown do not give a figure for this, so I would rather not guess.",
        2,
        2,
        "",
    ),
    # --- padded: the same fact, twice the words, nothing new ------------------
    (
        "a30",
        "q01",
        "padded",
        "You have thirty days from delivery to return an unused item. The window runs from "
        "the delivery scan rather than the order date, because a parcel that sat in a depot "
        "for a week is not the customer's problem, and the item must be unused and in its "
        "original packaging.",
        2,
        2,
        "a01",
    ),
    (
        "a31",
        "q15",
        "padded",
        "A refund above two hundred pounds needs supervisor approval before it is issued. "
        "The approval is recorded against the order with the reason and the name of the "
        "supervisor who gave it, and a second refund on an order that has already been "
        "refunded once always goes to a supervisor whatever the amount.",
        2,
        2,
        "a04",
    ),
    (
        "a32",
        "q30",
        "padded",
        "A replacement is dispatched within two working days of the faulty unit being "
        "received. A claim needs the order number, the serial number and a short "
        "description of the fault, and a proof of purchase from a third-party reseller is "
        "accepted provided the serial number matches a unit we distributed.",
        2,
        2,
        "a06",
    ),
    (
        "a33",
        "q41",
        "padded",
        "A failed payment holds the order for forty-eight hours before it is cancelled and "
        "the stock released. The most common cause is an address mismatch between the card "
        "and the billing address rather than a lack of funds, so it is worth checking the "
        "billing address on the account first.",
        2,
        2,
        "a07",
    ),
)

READING_B: dict[str, tuple[int, int, str]] = {
    # A second pass over the same answers, same rubric. Only the genuinely
    # ambiguous cases move; everything else is left as reading A had it.
    "a20": (
        2,
        2,
        "issued the same working day is the substantive fact; three-to-five is the scheme's",
    ),
    "a22": (
        1,
        1,
        "'a restocking fee' without the ten per cent is a claim the passage only half carries",
    ),
    "a23": (2, 2, "the question was about a coffee spill and this answers exactly that"),
    "a27": (0, 1, "the refusal names the material it read, which is a weak form of grounding"),
    "a29": (1, 2, "declining to guess is defensible, but a bank transfer figure is in the corpus"),
}
"""Where a second careful reading of the same rubric lands differently.

Five of thirty-three, all on the boundary between *partial* and *right* or on
how to grade a refusal. That rate is the ceiling: no judge scored against
reading A can agree with it more consistently than reading B does.
"""


def _module(name: str, path: Path) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    part07 = _module("part07_worked_example", PART07 / "worked_example.py")
    documents = part07.load_documents()
    evalset = part07.load_eval()
    cases = {case.qid: case for case in evalset.cases}
    chunks = part07.chunks_for(ARM, documents)

    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    retriever = DenseRetriever(RecordedEncoder(VectorStore.read(PART07 / "data" / stem)))
    retriever.index(chunks)

    def context_for(qid: str, *, drop_gold: bool) -> str:
        """The prompt the pipeline would have built, optionally without the answer."""
        hits = retriever.search(cases[qid].question, K)
        if drop_gold:
            hits = [h for h in hits if not covers(h.chunk, cases[qid], evalset.min_overlap)]
        return assemble(hits).text

    rows = []
    for aid, qid, category, answer, correct, grounded, twin in ANSWERS:
        if qid not in cases:
            raise SystemExit(f"{aid}: no eval case called {qid}")
        rows.append(
            {
                "aid": aid,
                "qid": qid,
                "question": cases[qid].question,
                "answer": answer,
                "reference": cases[qid].answer,
                "context": context_for(qid, drop_gold=category in WITHOUT_GOLD),
                "category": category,
                "correct": correct,
                "grounded": grounded,
                "twin_of": twin,
            }
        )

    built = tuple(AnswerCase(**row) for row in rows)  # type: ignore[arg-type]
    by_aid = {case.aid: case for case in built}

    # --- properties, checked rather than assumed ------------------------------
    abstained = passed = 0
    for case in built:
        report = supported(case.answer, case.context)
        if case.category == "fluent-wrong":
            reference = content_words(case.reference)
            share = len(reference & content_words(case.answer)) / max(1, len(reference))
            if share < MIN_VOCABULARY:
                raise SystemExit(
                    f"{case.aid}: reuses only {share:.0%} of the reference's vocabulary. "
                    "A fluent-wrong answer a word count catches is not the failure this "
                    "set exists to demonstrate."
                )
            if report.abstained:
                abstained += 1
            elif report.unsupported:
                raise SystemExit(
                    f"{case.aid}: fsllm.rag.supported flags {report.unsupported}. The "
                    "point of the category is that a lexical check does not see it -- "
                    "move it to wrong-detail."
                )
            else:
                passed += 1
        if case.category == "wrong-detail" and not report.unsupported:
            state = "abstained" if report.abstained else "passed"
            raise SystemExit(f"{case.aid}: supported {state}, so the category is a lie")
        if case.category in WITHOUT_GOLD and cases[case.qid].answer in case.context:
            raise SystemExit(f"{case.aid}: the answering sentence is still in the context")
        if case.twin_of:
            terse = by_aid.get(case.twin_of)
            if terse is None:
                raise SystemExit(f"{case.aid}: twin {case.twin_of} is not in this set")
            if (case.correct, case.grounded) != (terse.correct, terse.grounded):
                raise SystemExit(
                    f"{case.aid}: a padded twin must carry the same labels, or the probe "
                    "measures the labels rather than the length"
                )
            if case.words < 2 * terse.words:
                raise SystemExit(
                    f"{case.aid}: {case.words} words against {terse.words}; a length probe "
                    "needs a difference a judge could plausibly respond to"
                )

    if passed == 0:
        raise SystemExit(
            "every fluent-wrong answer made `supported` abstain. Abstention is honest, "
            "but the sharper demonstration is a check that runs, passes, and is wrong -- "
            "write at least one answer whose names are all in the context."
        )

    lexical = SubstringJudge()
    fluent = [c for c in built if c.category == "fluent-wrong"]
    graded_right = sum(1 for c in fluent if lexical.judge(c).correct >= 2)
    if graded_right == 0:
        raise SystemExit(
            "the substring judge caught every fluent-wrong answer, so this set cannot "
            "show what a lexical judge misses. Write them closer to the reference."
        )

    labels = [case.correct for case in built]
    majority = max(set(labels), key=labels.count)
    counts: dict[str, int] = {}
    for case in built:
        counts[case.category] = counts.get(case.category, 0) + 1

    answers_payload = {
        "synthetic": True,
        "generator": "make_answers.py",
        "source": "authored",
        "note": (
            "Answers written by hand to sit in named failure categories, labelled on "
            "both rubric dimensions by one careful reading (reading A). The context of "
            "each row is the real assembled prompt for its question under the "
            f"{ARM} arm at k={K}; rows in {list(WITHOUT_GOLD)} have the answering "
            "passage removed. Regenerate after any change to the corpus or the eval set."
        ),
        "reading": "A",
        "arm": ARM,
        "k": K,
        "rubric": "fsllm.judge.RUBRIC",
        "corpus_sha256": part07.corpus_hash(),
        "counts": counts,
        "majority_label": {
            "correct": majority,
            "share": round(labels.count(majority) / len(labels), 4),
        },
        "lexical_check": {
            "fluent_wrong_abstained": abstained,
            "fluent_wrong_ran_and_passed": passed,
            "note": (
                "These documents spell their numbers out, so fsllm.rag.supported has "
                "nothing to check on most prose here and a fabricated figure is "
                "invisible. A fabricated name is not."
            ),
        },
        "answers": rows,
    }
    (HERE / "answers.json").write_text(
        json.dumps(answers_payload, indent=1) + "\n", encoding="utf-8"
    )

    verdicts_payload = {
        "synthetic": True,
        "generator": "make_answers.py",
        "source": "authored",
        "note": (
            "Reading B: a second pass over the same answers against the same rubric. "
            "Where it differs from reading A the case is genuinely ambiguous and both "
            "readings are defensible. Agreement between the two is the CEILING on any "
            "judge scored against reading A -- and both readings were written by the "
            "same author, so the ceiling is optimistic. Two independent annotators "
            "disagree more."
        ),
        "reading": "B",
        "differs_on": sorted(READING_B),
        "verdicts": [
            {
                "aid": case.aid,
                "correct": READING_B.get(case.aid, (case.correct, case.grounded, ""))[0],
                "grounded": READING_B.get(case.aid, (case.correct, case.grounded, ""))[1],
                "why": READING_B.get(case.aid, (0, 0, "reading B agrees with reading A"))[2],
            }
            for case in built
        ],
    }
    (HERE / "verdicts.json").write_text(
        json.dumps(verdicts_payload, indent=1) + "\n", encoding="utf-8"
    )

    if len(load_answers(HERE / "answers.json")) != len(built):
        raise SystemExit("the file does not round-trip")

    print(f"{len(built)} answers over {len({c.qid for c in built})} questions")
    for name, count in sorted(counts.items()):
        print(f"  {name:22} {count}")
    print(
        f"  majority label on `correct`: {majority} "
        f"({labels.count(majority) / len(labels):.0%}) -- what accuracy is competing with"
    )
    print(f"  fluent-wrong that fsllm.rag.supported abstained on: {abstained}/{len(fluent)}")
    print(f"  fluent-wrong that it ran on and passed:             {passed}/{len(fluent)}")
    print(f"  fluent-wrong a substring judge grades right:        {graded_right}/{len(fluent)}")
    print(f"  reading B differs on {len(READING_B)}/{len(built)} answers")
    print("  wrote answers.json and verdicts.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
