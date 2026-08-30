"""The frozen eval set, the span-overlap rule, and the bake-off it makes possible."""

from __future__ import annotations

import json

import pytest

from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy
from fsllm.embed import Bm25Retriever, DenseRetriever, HashingEncoder, Hit
from fsllm.errors import ConfigError
from fsllm.evalset import (
    Arm,
    EvalCase,
    EvalSet,
    audit,
    corpus_fingerprint,
    covers,
    evaluate,
    fingerprint_cases,
    load_evalset,
    rank_of,
    run_bakeoff,
)
from fsllm.ingest.types import Block

ANSWER = "A customer may return any unused item within thirty days of delivery."
FILLER = "Northgate Electronics sells desk hardware to businesses across the country. "


def case(start: int = 100, end: int = 100 + len(ANSWER)) -> EvalCase:
    return EvalCase(
        qid="q01",
        question="How long do I have to send an item back?",
        kind="paraphrase",
        doc_id="returns",
        start=start,
        end=end,
        answer=ANSWER,
    )


def chunk(start: int, end: int, doc: str = "returns", text: str = "x") -> Chunk:
    return Chunk(text=text, doc_id=doc, start=start, end=end, ordinal=0)


def evalset(*cases: EvalCase) -> EvalSet:
    chosen = cases or (case(),)
    return EvalSet(cases=chosen, min_overlap=0.5, fingerprint=fingerprint_cases(chosen))


class TestSpanRule:
    def test_a_chunk_that_holds_the_whole_answer_counts(self) -> None:
        assert covers(chunk(50, 400), case(), 0.5)

    def test_a_chunk_in_another_document_never_counts(self) -> None:
        """Two documents can say the same sentence; only one is the gold."""
        assert not covers(chunk(50, 400, doc="business-returns"), case(), 0.5)

    def test_a_chunk_holding_most_of_the_answer_counts(self) -> None:
        gold = case()
        cut = gold.start + int(gold.span * 0.7)
        assert covers(chunk(gold.start, cut), gold, 0.5)

    def test_a_chunk_holding_a_sliver_does_not(self) -> None:
        """Boundary damage is penalised in proportion, not forgiven."""
        gold = case()
        cut = gold.start + int(gold.span * 0.3)
        assert not covers(chunk(gold.start, cut), gold, 0.5)

    def test_a_chunk_beside_the_answer_does_not(self) -> None:
        gold = case()
        assert not covers(chunk(0, gold.start), gold, 0.5)


class TestRanking:
    def hits(self, *chunks: Chunk) -> list[Hit]:
        return [Hit(c, 1.0 - i / 10, i) for i, c in enumerate(chunks)]

    def test_the_first_covering_chunk_wins(self) -> None:
        gold = case()
        hits = self.hits(chunk(0, 50), chunk(gold.start, gold.end), chunk(0, 400))
        assert rank_of(hits, gold, 0.5) == 1

    def test_a_ranking_with_no_answer_returns_none(self) -> None:
        assert rank_of(self.hits(chunk(0, 50)), case(), 0.5) is None

    def test_an_empty_ranking_returns_none(self) -> None:
        assert rank_of([], case(), 0.5) is None


class TestFreezing:
    def test_the_fingerprint_depends_on_the_questions(self) -> None:
        one = fingerprint_cases([case()])
        two = fingerprint_cases([case(start=200, end=200 + len(ANSWER))])
        assert one != two

    def test_the_fingerprint_is_stable(self) -> None:
        assert fingerprint_cases([case()]) == fingerprint_cases([case()])

    def test_a_moved_corpus_is_refused(self) -> None:
        """Gold spans are offsets. If the corpus moved, they point elsewhere."""
        frozen = EvalSet(cases=(case(),), corpus_sha256="a" * 64)
        with pytest.raises(ConfigError, match="corpus has changed"):
            frozen.verify("b" * 64)

    def test_the_matching_corpus_passes(self) -> None:
        EvalSet(cases=(case(),), corpus_sha256="a" * 64).verify("a" * 64)

    def test_a_set_with_no_recorded_corpus_does_not_block(self) -> None:
        EvalSet(cases=(case(),)).verify("anything")

    def test_corpus_fingerprint_changes_with_content(self, tmp_path) -> None:
        first = tmp_path / "a.md"
        first.write_text("one", encoding="utf-8")
        before = corpus_fingerprint([first])
        first.write_text("two", encoding="utf-8")
        assert corpus_fingerprint([first]) != before

    def test_reading_a_frozen_set_from_disk(self, tmp_path) -> None:
        path = tmp_path / "evalset.json"
        path.write_text(
            json.dumps(
                {
                    "min_overlap": 0.5,
                    "corpus_sha256": "c" * 64,
                    "cases": [
                        {
                            "qid": "q01",
                            "question": "how long?",
                            "kind": "lexical",
                            "doc_id": "returns",
                            "start": 10,
                            "end": 40,
                            "answer": ANSWER,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        loaded = load_evalset(path)
        assert len(loaded) == 1
        assert loaded.corpus_sha256 == "c" * 64
        assert loaded.fingerprint

    def test_a_subset_keeps_the_parent_fingerprint(self) -> None:
        """Two kinds reported from one frozen set are still one experiment."""
        mixed = evalset(case(), EvalCase("q02", "q", "lexical", "returns", 0, 10, "x"))
        assert mixed.of_kind("lexical").fingerprint == mixed.fingerprint
        assert len(mixed.of_kind("lexical")) == 1


# --- scoring an arm -----------------------------------------------------------


def document() -> list[Block]:
    return [
        Block("Returns", kind="heading", page=1),
        Block(FILLER * 2 + ANSWER + " " + FILLER * 2, page=1),
    ]


def real_case(blocks: list[Block]) -> EvalCase:
    from fsllm.chunk import document_text

    text = document_text(blocks)
    start = text.index(ANSWER)
    return EvalCase(
        qid="q01",
        question="how long do I have to return an unused item",
        kind="lexical",
        doc_id="returns",
        start=start,
        end=start + len(ANSWER),
        answer=ANSWER,
    )


class TestEvaluate:
    def setup_method(self) -> None:
        self.blocks = document()
        self.set = evalset(real_case(self.blocks))
        self.chunks = CHUNKERS["fixed"]("returns", self.blocks, ChunkPolicy(target_words=25))

    def test_a_retriever_that_finds_the_answer_scores_one(self) -> None:
        retriever = Bm25Retriever()
        retriever.index(self.chunks)
        result = evaluate(retriever, self.set, k=5)
        assert result.recall == 1.0
        assert result.per_case == (1.0,)
        assert result.ranks[0] is not None

    def test_mrr_falls_as_the_answer_sinks(self) -> None:
        retriever = Bm25Retriever()
        retriever.index(self.chunks)
        assert evaluate(retriever, self.set, k=5).mrr <= 1.0

    def test_a_retriever_that_misses_scores_zero(self) -> None:
        elsewhere = evalset(EvalCase("q9", "q", "lexical", "other-doc", 0, 50, "x"))
        retriever = Bm25Retriever()
        retriever.index(self.chunks)
        result = evaluate(retriever, elsewhere, k=5)
        assert result.recall == 0.0
        assert result.ranks == (None,)

    def test_per_case_is_what_makes_a_paired_comparison_possible(self) -> None:
        retriever = DenseRetriever(HashingEncoder())
        retriever.index(self.chunks)
        result = evaluate(retriever, self.set, k=5)
        assert len(result.per_case) == len(self.set)

    def test_the_arm_name_defaults_to_the_retriever(self) -> None:
        retriever = Bm25Retriever()
        retriever.index(self.chunks)
        assert evaluate(retriever, self.set, k=1).arm == "bm25"


class TestBakeOff:
    def setup_method(self) -> None:
        self.blocks = document()
        self.documents = [("returns", self.blocks)]
        self.set = evalset(real_case(self.blocks))

    def arms(self) -> list[Arm]:
        policy = ChunkPolicy(target_words=25)
        return [
            Arm("fixed", CHUNKERS["fixed"], policy, "bm25", Bm25Retriever),
            Arm(
                "fixed",
                CHUNKERS["fixed"],
                policy,
                "hashing",
                lambda: DenseRetriever(HashingEncoder()),
            ),
        ]

    def test_every_arm_is_scored(self) -> None:
        result = run_bakeoff(self.arms(), self.documents, self.set, k=5)
        assert len(result.results) == 2
        assert result.cases == 1

    def test_arms_answer_the_same_questions(self) -> None:
        """The fingerprint is the evidence the rows belong in one table."""
        result = run_bakeoff(self.arms(), self.documents, self.set, k=5)
        assert result.fingerprint == self.set.fingerprint
        assert len({len(r.per_case) for r in result.results}) == 1

    def test_each_arm_gets_a_fresh_retriever(self) -> None:
        """A retriever reused across arms scores the previous arm's chunks --
        an error that produces entirely plausible numbers."""
        result = run_bakeoff(self.arms(), self.documents, self.set, k=5)
        assert {r.arm for r in result.results} == {"fixed x bm25", "fixed x hashing"}

    def test_it_refuses_a_corpus_the_set_was_not_frozen_against(self) -> None:
        frozen = EvalSet(
            cases=self.set.cases, corpus_sha256="a" * 64, fingerprint=self.set.fingerprint
        )
        with pytest.raises(ConfigError, match="corpus has changed"):
            run_bakeoff(self.arms(), self.documents, frozen, corpus_sha256="b" * 64)

    def test_lookup_and_best(self) -> None:
        result = run_bakeoff(self.arms(), self.documents, self.set, k=5)
        assert result["fixed x bm25"].arm == "fixed x bm25"
        assert result.best().recall >= min(r.recall for r in result.results)

    def test_the_table_lists_every_arm(self) -> None:
        table = run_bakeoff(self.arms(), self.documents, self.set, k=5).table()
        assert "fixed x bm25" in table
        assert len(table.splitlines()) == 3


class TestDriftAudit:
    """`verify` is a hard stop; `audit` is the repair list it cannot give you."""

    def _documents(self, text: str, doc: str = "returns") -> list[tuple[str, list[Block]]]:
        return [(doc, [Block(kind="paragraph", text=text, page=1)])]

    def _intact(self) -> tuple[EvalSet, list[tuple[str, list[Block]]]]:
        text = FILLER + ANSWER + " " + FILLER
        gold = case(start=text.index(ANSWER), end=text.index(ANSWER) + len(ANSWER))
        return evalset(gold), self._documents(text)

    def test_an_unchanged_corpus_audits_clean(self) -> None:
        frozen, documents = self._intact()
        report = audit(frozen, documents)
        assert report.usable
        assert report.rotted == ()
        assert report.intact == 1

    def test_a_case_whose_sentence_moved_is_named(self) -> None:
        frozen, _ = self._intact()
        shifted = self._documents("Extra sentence inserted. " + FILLER + ANSWER)
        report = audit(frozen, shifted)
        assert report.rotted == ("q01",)
        assert not report.usable

    def test_an_edit_after_the_span_leaves_the_case_intact(self) -> None:
        """The whole point: one edit does not cost you all fifty questions."""
        text = FILLER + ANSWER + " " + FILLER
        frozen = evalset(case(start=text.index(ANSWER), end=text.index(ANSWER) + len(ANSWER)))
        report = audit(frozen, self._documents(text + " A late addition."))
        assert report.rotted == ()
        assert report.usable

    def test_a_document_a_case_names_and_the_corpus_lacks_is_orphaned(self) -> None:
        frozen, _ = self._intact()
        report = audit(frozen, self._documents(ANSWER, doc="somewhere-else"))
        assert report.missing == ("q01",)
        assert report.intact == 0

    def test_documents_no_question_asks_about_are_counted(self) -> None:
        frozen, documents = self._intact()
        documents.append(("delivery", [Block(kind="paragraph", text=FILLER, page=1)]))
        report = audit(frozen, documents)
        assert report.unasked == ("delivery",)
        assert report.coverage == 0.5

    def test_a_moved_hash_is_reported_without_raising(self) -> None:
        text = FILLER + ANSWER
        frozen = EvalSet(
            cases=(case(start=text.index(ANSWER), end=text.index(ANSWER) + len(ANSWER)),),
            corpus_sha256="abc",
        )
        report = audit(frozen, self._documents(text), corpus_sha256="def")
        assert report.moved
        assert report.usable
        assert "MOVED" in report.summarise()

    def test_an_unknown_hash_is_not_a_moved_one(self) -> None:
        frozen, documents = self._intact()
        assert not audit(frozen, documents).moved
