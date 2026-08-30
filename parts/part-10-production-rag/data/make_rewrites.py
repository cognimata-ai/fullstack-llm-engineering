"""Authored query rewrites, and the follow-up turns that need them.

    uv run python parts/part-10-production-rag/data/make_rewrites.py

Standard library only, deterministic, offline. What is committed is
`rewrites.json` and `followups.json`.

## These are authored. They are not a recording.

Part 07 records an encoder and Part 10 records a cross-encoder, because both
are deterministic functions this repository can run offline. A rewriter is not:
it is a generative call whose output moves when a vendor ships a checkpoint.

So the rewrites here are written by hand and the file says ``"source":
"authored"`` -- :func:`fsllm.rewrite.load_rewrites` refuses a file that does
not say. That is weaker than a recording, and it is also the more useful
experiment: a hand-written rewrite is close to the best a rewriter could
plausibly produce on a fixed probe set, so what it buys is an **upper bound** on
what query rewriting buys on this corpus. A ceiling worth less than its latency
is a decision you can take without an API key.

``fsllm.rewrite.ModelRewriter`` is the real thing behind the same seam. Swap it
in and the numbers become that model's numbers.

## The two kinds of entry

**Standalone probes.** Part 09's 26 questions, keyed on the question alone.
Their ``resolved`` form is usually the question unchanged -- they were written
to stand alone -- so what they exercise is the *fan-out*, not the resolution.
Variants are written to pull in different directions: one that a keyword search
would rank differently (a SKU, a destination, a fee), one that a semantic search
would (a paraphrase with none of the document's wording).

**Follow-ups.** Five short conversations whose second turn cannot be retrieved
for on its own -- "And for business accounts?" has its subject in the previous
turn. Part 09 named that limit and left it here, because a retrieval gate cannot
fix it: the turn *is* a question and should retrieve. These are the entries that
exercise resolution, and they are keyed on the conversation so far.

Each follow-up turn carries a pinned fact and a gold span, exactly like a Part 09
probe, so the same ladder scores it.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SHARED = REPO / "parts" / "part-07-chunking-embeddings" / "data"
PART09 = REPO / "parts" / "part-09-naive-rag" / "data"

sys.path.insert(0, str(REPO / "src"))

from fsllm.chunk import document_text  # noqa: E402
from fsllm.ingest import ingest  # noqa: E402
from fsllm.rewrite import history_key  # noqa: E402

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


# --- fan-out variants for the standalone probes -------------------------------

VARIANTS: dict[str, tuple[str, ...]] = {
    # boundary — the fact is a figure in a table or a clause list, so a lexical
    # phrasing that names the figure's row is the one that can reach it.
    "What is the delivery surcharge for the Channel Islands?": (
        "Channel Islands surcharge amount",
        "delivery surcharge table by destination",
    ),
    "What is the restocking fee on a bulk order of twelve units?": (
        "trade return restocking fee per unit",
        "returns policy clauses bulk order",
    ),
    "How long does an escalated warranty claim have for a response?": (
        "escalated warranty claim response target",
        "warranty escalation account manager days",
    ),
    # duplicate — twenty-six near-identical product pages. The SKU and the exact
    # product name are the only tokens that separate them, and they are exactly
    # what a 384-dimension embedding averages away.
    "How much does the Northgate HDMI Cable 5m cost?": (
        "Northgate HDMI Cable 5m price including VAT",
        "SKU-0908 sells for",
    ),
    "What is the price of the Northgate DisplayPort Cable 2m?": (
        "Northgate DisplayPort Cable 2m price including VAT",
        "SKU-0909 sells for",
    ),
    "How long is the warranty on the Northgate Monitor Arm Dual?": (
        "Northgate Monitor Arm Dual warranty from delivery date",
        "SKU-1140 warranty years",
    ),
    "What does the Northgate Webcam 4K sell for?": (
        "Northgate Webcam 4K price including VAT",
        "SKU-5512 sells for",
    ),
    "How many working days is delivery to the Channel Islands?": (
        "standard delivery to the Channel Islands working days",
        "Channel Islands dispatch time",
    ),
    "How long does delivery to the Republic of Ireland take?": (
        "standard delivery to the Republic of Ireland working days",
        "Republic of Ireland dispatch time",
    ),
    # absent — nothing can rescue these, and the variants are written as if
    # nobody knew that. A fan-out that quietly stopped trying on the questions
    # it cannot answer would be measuring the author rather than the technique.
    "Do you deliver to Gibraltar?": (
        "Gibraltar delivery service",
        "shipping destinations outside the UK",
    ),
    "What is the price of SKU-9999?": ("SKU-9999 price", "product price list"),
    "Can I pay with Klarna?": ("Klarna payment option", "accepted payment methods"),
    # control — Part 07's frozen questions, so the fan-out is measured on the
    # same set every other retrieval number in this curriculum is measured on.
    "How many days do I have to return an unused item?": (
        "return window unused item days",
        "how long to send something back",
    ),
    "When is the restocking fee waived?": (
        "restocking fee waived picking error",
        "when do we not charge for a return",
    ),
    "Does the number of tracking scans affect how often people contact support?": (
        "tracking scans support contact rate",
        "do more scans mean fewer questions",
    ),
    "How long is a click and collect order held?": (
        "click and collect held at counter days",
        "how long before an uncollected order goes back to stock",
    ),
    "Can I buy longer cover later on?": (
        "extended warranty bought within days of delivery",
        "adding cover after purchase",
    ),
    "When is my card actually charged?": (
        "card authorised at checkout charged at dispatch",
        "when does the money leave my account",
    ),
}


# --- the follow-up conversations ----------------------------------------------

FOLLOWUPS: tuple[dict[str, object], ...] = (
    {
        "cid": "f1",
        "topic": "product price",
        "turns": (
            (
                "How long is the warranty on the Northgate HDMI Cable 5m?",
                "2-year",
                "product-sku-0908",
            ),
            ("How much is it?", "17.49", "product-sku-0908"),
        ),
        "resolved": "How much does the Northgate HDMI Cable 5m cost?",
        "variants": ("Northgate HDMI Cable 5m price including VAT", "SKU-0908 sells for"),
    },
    {
        "cid": "f2",
        "topic": "product warranty",
        "turns": (
            ("What does the Northgate Monitor Arm Dual cost?", "54.50", "product-sku-1140"),
            ("What is the warranty on it?", "5-year", "product-sku-1140"),
        ),
        "resolved": "How long is the warranty on the Northgate Monitor Arm Dual?",
        "variants": ("Northgate Monitor Arm Dual warranty from delivery date", "SKU-1140 warranty"),
    },
    {
        "cid": "f3",
        "topic": "refund timing",
        "turns": (
            ("When is my card actually charged?", "authorised", "billing-payment-methods"),
            ("How long for the money to come back?", "five", "refunds-timing"),
        ),
        "resolved": "How long does a card refund take to reach the account?",
        "variants": ("card refund working days to reach the account", "refund timing card scheme"),
    },
    {
        "cid": "f4",
        "topic": "extended warranty",
        "turns": (
            (
                "How long does an extended warranty add to the standard cover?",
                "two years",
                "warranty-extended",
            ),
            ("How long do I have to buy one?", "ninety", "warranty-extended"),
        ),
        "resolved": "How long after delivery may an extended warranty be bought?",
        "variants": ("extended warranty bought within days of delivery", "deadline to add cover"),
    },
    {
        "cid": "f5",
        "topic": "product price",
        "turns": (
            ("How long is the warranty on the Northgate Webcam 4K?", "2-year", "product-sku-5512"),
            ("And what does it cost?", "119.00", "product-sku-5512"),
        ),
        "resolved": "What does the Northgate Webcam 4K sell for?",
        "variants": ("Northgate Webcam 4K price including VAT", "SKU-5512 sells for"),
    },
)
"""Five conversations whose second turn carries no topic word at all.

The first draft of these did not work, and the reason is worth keeping. "And for
business accounts?" and "What about the Channel Islands?" *read* like pronoun
follow-ups and are not: they name their subject, so a lexical arm finds the
right document without any history, and four of five turns passed the "needs
resolution" test by accident. The generator now **checks** the property instead
of assuming it -- see :func:`verify_followups` -- and every turn here is a real
pronoun.

The facts are figures or terms appearing in exactly one document, so a turn that
retrieves the previous topic's article scores a miss rather than a coincidence.
"""


def sentence_span(document: str, needle: str) -> tuple[int, int, str]:
    """The sentence containing ``needle``, and where it sits in the document text."""
    cursor = 0
    for piece in _SENTENCE.split(document):
        start = document.index(piece, cursor)
        cursor = start + len(piece)
        if needle in piece:
            return start, start + len(piece.rstrip()), piece.rstrip()
    raise SystemExit(f"no sentence in the document contains {needle!r}")


def verify_followups(corpus: dict[str, str]) -> None:
    """Refuse to write a follow-up whose second turn works without its history.

    Part 06's rule, applied to a conversation: a demonstration that passes
    "usually" is not a demonstration. The check runs on BM25 alone, which is the
    arm most sensitive to a topic word appearing in the question -- if BM25
    cannot find the answer from the words of the turn, no history-free retrieval
    can.
    """
    from fsllm.chunk import ChunkPolicy
    from fsllm.embed import Bm25Retriever
    from fsllm.rag import assemble, fact_in

    policy = ChunkPolicy(target_words=70, prepend_heading=True)
    pool: list[object] = []
    for name in sorted(corpus):
        pool.extend(_chunks_for(name, policy))
    retriever = Bm25Retriever()
    retriever.index(pool)  # type: ignore[arg-type]
    for conversation in FOLLOWUPS:
        question, fact, _ = conversation["turns"][-1]  # type: ignore[index]
        context = assemble(retriever.search(str(question), 5), budget_chars=6000)
        if fact_in(context.text, str(fact)):
            raise SystemExit(
                f"{conversation['cid']}: {question!r} already finds {fact!r} with no "
                "history, so it does not demonstrate resolution. Write a turn whose "
                "words do not name its subject."
            )
    print(f"verified: all {len(FOLLOWUPS)} follow-up turns fail without their history")


def _chunks_for(name: str, policy: object) -> list[object]:
    from fsllm.chunk import CHUNKERS, chunk_corpus

    path = _path_for(name)
    return chunk_corpus([(name, ingest(path).blocks)], CHUNKERS["structural"], policy)  # type: ignore[arg-type,list-item]


def _path_for(name: str) -> Path:
    shared = SHARED / "corpus" / f"{name}.md"
    return shared if shared.is_file() else PART09 / "failures" / f"{name}.md"


def documents() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted((SHARED / "corpus").glob("*.md")):
        out[path.stem] = document_text(ingest(path).blocks)
    for path in sorted((PART09 / "failures").glob("*.md")):
        out[path.stem] = document_text(ingest(path).blocks)
    return out


def fingerprint(paths: list[Path]) -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(paths))).hexdigest()


def main() -> int:
    corpus = documents()
    verify_followups(corpus)
    probes = json.loads((PART09 / "probes.json").read_text(encoding="utf-8"))["probes"]

    rewrites: list[dict[str, object]] = []
    covered = 0
    for probe in probes:
        question = str(probe["question"])
        variants = VARIANTS.get(question)
        if variants is None:
            continue  # chatter and the gate's edge cases: nothing to rewrite
        covered += 1
        rewrites.append(
            {
                "key": history_key(question, []),
                "resolved": question,
                "variants": [question, *variants],
                "note": "standalone: resolution is a no-op, this entry is the fan-out",
            }
        )

    followups: list[dict[str, object]] = []
    for conversation in FOLLOWUPS:
        turns = list(conversation["turns"])  # type: ignore[arg-type]
        asked: list[str] = []
        rows: list[dict[str, object]] = []
        for index, (question, fact, doc_id) in enumerate(turns):
            start, end, answer = sentence_span(corpus[doc_id], fact)
            rows.append(
                {
                    "pid": f"{conversation['cid']}t{index + 1}",
                    "question": question,
                    "fact": fact,
                    "doc_id": doc_id,
                    "start": start,
                    "end": end,
                    "answer": answer,
                    "needs_history": index > 0,
                }
            )
            asked.append(question)
        resolved = str(conversation["resolved"])
        variants = [resolved, *conversation["variants"]]  # type: ignore[misc]
        rewrites.append(
            {
                "key": history_key(str(turns[-1][0]), _as_history(asked[:-1])),
                "resolved": resolved,
                "variants": variants,
                "note": f"follow-up {conversation['cid']}: the subject is in the previous turn",
            }
        )
        followups.append(
            {
                "cid": conversation["cid"],
                "topic": conversation["topic"],
                "turns": rows,
            }
        )

    (HERE / "rewrites.json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "source": "authored",
                "generator": "make_rewrites.py",
                "note": (
                    "Hand-authored, NOT recorded from a model. A hand-written rewrite is "
                    "close to the best a rewriter could produce on a fixed probe set, so "
                    "what these buy is an upper bound on what query rewriting buys here. "
                    "Swap in fsllm.rewrite.ModelRewriter for a model's actual numbers."
                ),
                "corpus_sha256": fingerprint(sorted((SHARED / "corpus").glob("*.md"))),
                "rewrites": rewrites,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (HERE / "followups.json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "source": "authored",
                "generator": "make_rewrites.py",
                "note": (
                    "Five conversations whose second turn cannot be retrieved for on its "
                    "own. Facts and spans are pinned the same way Part 09's probes are, so "
                    "the same ladder scores them."
                ),
                "conversations": followups,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"rewrites.json: {len(rewrites)} entries")
    print(f"  {covered} of {len(probes)} Part 09 probes ({len(probes) - covered} are chatter/edge)")
    print(f"  {len(followups)} follow-up conversations")
    print(f"followups.json: {sum(len(c['turns']) for c in followups)} turns")  # type: ignore[arg-type]
    return 0


def _as_history(questions: list[str]) -> list[object]:
    from fsllm.types import user

    return [user(q) for q in questions]


if __name__ == "__main__":
    raise SystemExit(main())
