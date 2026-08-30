"""Build the graded judgment set for Part 07's frozen fifty.

    uv run python parts/part-11-rag-evaluation/data/make_qrels.py

Two layers, and the file says which is which because they support different
claims.

**Derived, by rule.** Every case in the frozen eval set already names the
answering span, and that span is the grade-3 region by definition. The rest of
the same document is topical: it is about the right subject and does not hold
the fact. Both are a function of the eval set and the corpus, so both are
re-derivable and neither is a judgement anybody made.

**Authored, by hand.** The rule's assumption is that relevance stops at the
document boundary, and on this corpus that is false in a specific, checkable
way: `returns-window` says consumers get thirty days and `returns-business`
says businesses get sixty, so a chunk of the second is a real qualifier on the
first. A rule cannot know that. Every cross-document label below was written by
reading both documents, carries a reason, and is located by an **exact
sentence** so the generator fails loudly rather than silently mislabelling a
region if the corpus ever moves.

What the split buys is honesty about what the numbers mean. The derived layer
would produce a complete-looking judgment set on its own, and every nDCG
computed from it would be measuring a rule rather than relevance.

**The set is complete, with one stated assumption.** Every chunk in the corpus
gets a grade -- 0 for everything unlabelled -- so nothing here is
pool-limited, which is what makes the pooling experiment in the worked example
possible at all. The assumption is that the authored layer found the
cross-document relevance that exists; a genuinely relevant chunk in a document
nobody looked at would be scored 0. That risk is why the file records which
documents were read.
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

from fsllm.chunk import document_text  # noqa: E402
from fsllm.metrics import (  # noqa: E402
    ANSWERING,
    PARTIAL,
    TOPICAL,
    Judgment,
    Judgments,
)

# --- the authored layer -------------------------------------------------------

TOPICAL_DOCS: dict[str, tuple[str, ...]] = {
    # Returns and refunds are one policy area a customer moves around inside.
    "q01": ("returns-business", "returns-damaged"),
    "q02": ("returns-business",),
    "q03": ("returns-damaged",),
    "q04": ("recycling-weee",),
    "q05": ("returns-window",),
    "q06": ("returns-window",),
    "q07": ("returns-window",),
    "q08": ("returns-window", "warranty-claim"),
    "q09": ("returns-window", "warranty-claim"),
    "q10": ("returns-window",),
    "q11": ("refunds-approval", "returns-window"),
    "q12": ("refunds-approval",),
    "q13": ("refunds-approval",),
    "q14": ("refunds-approval",),
    "q15": ("refunds-timing",),
    "q16": ("refunds-timing",),
    "q17": ("refunds-timing",),
    # Delivery: tracking and a missing parcel are the same conversation.
    "q18": ("delivery-missing",),
    "q19": ("delivery-missing",),
    "q20": ("delivery-missing",),
    "q21": ("delivery-tracking",),
    "q22": ("delivery-tracking",),
    "q23": ("delivery-tracking",),
    "q24": ("delivery-tracking",),
    "q25": ("delivery-tracking",),
    # Warranty: three documents that constantly refer to each other.
    "q26": ("warranty-claim", "warranty-extended"),
    "q27": ("warranty-claim", "warranty-extended"),
    "q28": ("warranty-standard",),
    "q29": ("warranty-standard",),
    "q30": ("warranty-standard", "warranty-extended"),
    "q31": ("warranty-standard",),
    "q32": ("warranty-standard",),
    # Account and billing.
    "q33": ("account-business",),
    "q34": ("account-business",),
    "q35": ("account-business",),
    "q36": ("account-vat", "billing-failed-payment"),
    "q37": ("billing-failed-payment",),
    "q38": ("account-vat",),
    "q39": ("billing-failed-payment",),
    "q40": ("billing-failed-payment",),
    "q41": ("billing-payment-methods",),
    "q42": ("billing-payment-methods",),
    # Troubleshooting: a dock fault is diagnosed across all five documents.
    "q43": ("troubleshoot-dock-power", "troubleshoot-hdmi-flicker", "troubleshoot-firmware"),
    "q44": ("troubleshoot-dock-power", "troubleshoot-firmware"),
    "q45": ("troubleshoot-dock-no-display", "troubleshoot-firmware"),
    "q46": ("warranty-standard",),
    "q47": ("troubleshoot-dock-no-display", "troubleshoot-firmware"),
    "q48": ("troubleshoot-dock-power", "troubleshoot-dock-no-display"),
    "q49": ("returns-window",),
}
"""Other documents an assessor marks *about the right subject*, graded topical.

Whole-document labels, because that is the resolution at which "same subject"
is a real judgement. The answer-bearing resolution is the sentence, and that is
what :data:`SUPPORTING` is for.
"""

SUPPORTING: dict[str, tuple[tuple[str, str, str], ...]] = {
    "q01": (
        (
            "returns-business",
            "Business accounts have sixty days to return an unused item rather "
            "than the thirty consumers get.",
            "names a different window for a different customer; a support agent "
            "answering 'thirty days' without it gives a business customer the wrong "
            "answer",
        ),
    ),
    "q05": (
        (
            "returns-window",
            "A customer may return any unused item within thirty days of delivery "
            "for a full refund.",
            "the baseline the sixty-day answer is defined against",
        ),
    ),
    "q11": (
        (
            "refunds-approval",
            "A refund above two hundred pounds must be approved by a supervisor "
            "before it is issued.",
            "approval happens before the three-to-five days start, so it changes "
            "when the money actually arrives",
        ),
    ),
    "q27": (
        (
            "warranty-claim",
            "A warranty replacement is dispatched within two working days of the "
            "faulty unit being received.",
            "the replace half of replace-or-repair, with what it costs in time",
        ),
    ),
    "q30": (
        (
            "warranty-standard",
            "A warranty claim inside the first year is settled by replacement; "
            "after the first year it is settled by repair where a repair is possible.",
            "whether a replacement ships at all depends on this, so a dispatch "
            "time alone can be true and useless",
        ),
    ),
    "q31": (
        (
            "warranty-standard",
            "A warranty claim inside the first year is settled by replacement; "
            "after the first year it is settled by repair where a repair is possible.",
            "'adds two years to the standard cover' means nothing without the standard cover",
        ),
    ),
    "q42": (
        (
            "billing-payment-methods",
            "American Express is not available on business accounts settled on invoice.",
            "a second real cause of a decline, and the one an agent will not "
            "guess from the address-mismatch answer",
        ),
    ),
    "q49": (
        (
            "returns-window",
            "Cables, adapters and consumables under twenty pounds do not need to "
            "be sent back at all; refund them and tell the customer to keep or "
            "recycle the item.",
            "the other half of take-back: some items are recycled by the customer "
            "rather than collected",
        ),
    ),
}
"""Sentences in *other* documents that qualify the answer. Graded partial.

Partial rather than answering, and the distinction is the point: a chunk
carrying one of these cannot answer the question, and an answer given without
it is incomplete rather than wrong. Located by exact text so the generator
fails loudly if the corpus moves.
"""


def _module(name: str, path: Path) -> ModuleType:
    """Load a part's worked example under an unambiguous name."""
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
    texts = {doc_id: document_text(blocks) for doc_id, blocks in documents}
    evalset = part07.load_eval()
    corpus_sha = part07.corpus_hash()

    judgments: list[Judgment] = []
    derived = authored_topical = authored_supporting = 0

    for case in evalset.cases:
        text = texts[case.doc_id]
        if text[case.start : case.end] != case.answer:
            raise SystemExit(
                f"{case.qid}: the frozen span no longer holds its sentence. "
                "Run fsllm.evalset.audit before regenerating anything."
            )
        judgments.append(
            Judgment(
                qid=case.qid,
                doc_id=case.doc_id,
                start=case.start,
                end=case.end,
                grade=ANSWERING,
                why="derived: the frozen eval set's answering span",
            )
        )
        judgments.append(
            Judgment(
                qid=case.qid,
                doc_id=case.doc_id,
                start=0,
                end=len(text),
                grade=TOPICAL,
                why="derived: the rest of the document holding the answer",
            )
        )
        derived += 2

        for doc_id in TOPICAL_DOCS.get(case.qid, ()):
            if doc_id == case.doc_id:
                raise SystemExit(f"{case.qid}: {doc_id} is the gold document, not a neighbour")
            if doc_id not in texts:
                raise SystemExit(f"{case.qid}: no document called {doc_id}")
            judgments.append(
                Judgment(
                    qid=case.qid,
                    doc_id=doc_id,
                    start=0,
                    end=len(texts[doc_id]),
                    grade=TOPICAL,
                    why="authored: same subject, does not hold the fact",
                )
            )
            authored_topical += 1

        for doc_id, sentence, why in SUPPORTING.get(case.qid, ()):
            if doc_id not in texts:
                raise SystemExit(f"{case.qid}: no document called {doc_id}")
            body = texts[doc_id]
            if body.count(sentence) != 1:
                raise SystemExit(
                    f"{case.qid}: the supporting sentence occurs {body.count(sentence)} "
                    f"times in {doc_id}, not once. Authored labels are located by exact "
                    "text so that a corpus change breaks this script rather than the "
                    "judgment set."
                )
            start = body.index(sentence)
            judgments.append(
                Judgment(
                    qid=case.qid,
                    doc_id=doc_id,
                    start=start,
                    end=start + len(sentence),
                    grade=PARTIAL,
                    why=f"authored: {why}",
                )
            )
            authored_supporting += 1

    judged = Judgments(
        judgments=tuple(judgments),
        min_overlap=evalset.min_overlap,
        corpus_sha256=corpus_sha,
        source="derived+authored",
    )

    # --- properties, checked rather than assumed ------------------------------
    gold = {case.qid: case.doc_id for case in evalset.cases}
    reach = {qid for qid in judged.qids if any(j.doc_id != gold[qid] for j in judged.for_qid(qid))}
    if len(reach) < 20:
        raise SystemExit(
            f"only {len(reach)} of {len(evalset)} questions have a label outside their "
            "own document. An overlay that changes nothing is decoration; either author "
            "more of it or drop the layer and say the set is derived."
        )

    documents_read = sorted(
        {doc for docs in TOPICAL_DOCS.values() for doc in docs}
        | {doc for items in SUPPORTING.values() for doc, _, _ in items}
        | {case.doc_id for case in evalset.cases}
    )

    payload = {
        "synthetic": True,
        "generator": "make_qrels.py",
        "source": "derived+authored",
        "note": (
            "Graded relevance over Part 07's corpus for Part 07's frozen fifty. The "
            "grade-3 span and the whole-document topical span are derived from the eval "
            "set; every judgment in another document was written by hand and carries its "
            "reason. Regenerate after any change to the corpus or the eval set."
        ),
        "rule": (
            "A chunk earns a judgment's grade by covering min_overlap of its region, "
            "and is demoted to partial (2) when it only clips it. Everything unlabelled "
            "is irrelevant (0)."
        ),
        "min_overlap": judged.min_overlap,
        "corpus_sha256": corpus_sha,
        "evalset_fingerprint": evalset.fingerprint,
        "documents_read": documents_read,
        "counts": {
            "judgments": len(judgments),
            "derived": derived,
            "authored_topical": authored_topical,
            "authored_supporting": authored_supporting,
            "questions": len(evalset),
            "questions_with_a_label_elsewhere": len(reach),
        },
        "judgments": [
            {
                "qid": j.qid,
                "doc_id": j.doc_id,
                "start": j.start,
                "end": j.end,
                "grade": j.grade,
                "why": j.why,
            }
            for j in judgments
        ],
    }
    out = HERE / "qrels.json"
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")

    print(f"{len(judgments)} judgments over {len(evalset)} questions")
    print(f"  derived              {derived}")
    print(f"  authored topical     {authored_topical}")
    print(f"  authored supporting  {authored_supporting}")
    print(f"  questions reaching outside their own document: {len(reach)}/{len(evalset)}")
    print(f"  documents read while authoring: {len(documents_read)} of {len(texts)}")
    print(f"  fingerprint {judged.fingerprint[:16]}…")
    print(f"  corpus      {corpus_sha[:16]}…")
    print(f"  wrote {out.relative_to(REPO)} ({len(json.dumps(payload)):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
