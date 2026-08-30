"""The naive pipeline, the instruments that watch it, and the ladder that blames it."""

from __future__ import annotations

import pytest

from fsllm.chunk import Chunk
from fsllm.embed import Bm25Retriever, DenseRetriever, HashingEncoder, Hit
from fsllm.errors import ConfigError
from fsllm.evalset import EvalCase
from fsllm.rag import (
    BY_ID,
    CATALOGUE,
    STAGES,
    Answer,
    Context,
    Evidence,
    ExtractiveReader,
    NaiveRag,
    any_holds_answer,
    assemble,
    content_words,
    context_covers,
    evidence_for,
    fact_in,
    holds_answer,
    names_in,
    normalise_fact,
    query_bearing,
    signal_share,
    split_sentences,
    supported,
    tally,
    triage,
)

DOC = (
    "A customer may return any unused item within thirty days of delivery for a full refund. "
    "Business accounts have sixty days. "
    "The restocking fee is 15.00 pounds on a bulk order."
)


def chunk(text: str, doc: str, start: int, ordinal: int = 0) -> Chunk:
    return Chunk(text=text, doc_id=doc, start=start, end=start + len(text), ordinal=ordinal)


def hit(text: str, doc: str, start: int, rank: int, score: float = 1.0) -> Hit:
    return Hit(chunk(text, doc, start, rank), score, rank)


CORPUS = [
    chunk("A customer may return any unused item within thirty days of delivery.", "returns", 0),
    chunk("Business accounts have sixty days to return an unused item.", "business", 0, 1),
    chunk("We accept Visa, Mastercard, American Express and bank transfer.", "pay", 0, 2),
    chunk("A monitor arm that sags needs its gas spring tension increased.", "arm", 0, 3),
]


# --- assembly -----------------------------------------------------------------


def test_passages_go_in_ranked_order_with_their_labels() -> None:
    context = assemble([hit("first", "a", 0, 0), hit("second", "b", 0, 1)])
    assert [p.label for p in context.passages] == ["[1] a", "[2] b"]
    assert context.text == "[1] a\nfirst\n\n[2] b\nsecond"
    assert context.dropped == 0


def test_a_passage_knows_where_it_sits_in_the_assembled_text() -> None:
    context = assemble([hit("first", "a", 0, 0), hit("second", "b", 0, 1)])
    for passage in context.passages:
        assert context.text[passage.start : passage.end] == passage.text


def test_the_budget_drops_whole_chunks_and_counts_them() -> None:
    hits = [hit("x" * 40, "a", 0, 0), hit("y" * 40, "b", 0, 1), hit("z" * 40, "c", 0, 2)]
    context = assemble(hits, budget_chars=100)
    assert context.dropped == 1
    assert len(context.passages) == 2
    assert context.chars <= 100


def test_nothing_is_truncated_mid_chunk() -> None:
    """A half chunk reads as a whole one, which is boundary damage applied twice."""
    hits = [hit("a" * 30, "a", 0, 0), hit("b" * 30, "b", 0, 1)]
    context = assemble(hits, budget_chars=50)
    assert [p.text for p in context.passages] == ["a" * 30]
    assert "b" not in context.text


def test_a_later_hit_can_still_fit_after_a_larger_one_is_dropped() -> None:
    """Dropping is per hit, not a stop -- a small chunk behind a big one survives."""
    hits = [hit("a" * 10, "a", 0, 0), hit("b" * 200, "b", 0, 1), hit("c" * 10, "c", 0, 2)]
    context = assemble(hits, budget_chars=60)
    assert [p.chunk.doc_id for p in context.passages] == ["a", "c"]
    assert context.dropped == 1


def test_a_zero_budget_is_a_configuration_error() -> None:
    with pytest.raises(ConfigError, match="budget_chars"):
        assemble([hit("x", "a", 0, 0)], budget_chars=0)


# --- the reader ---------------------------------------------------------------


def test_the_extractive_reader_returns_a_sentence_from_the_context() -> None:
    answer = ExtractiveReader().read("How many days to return an item?", DOC)
    assert answer in split_sentences(DOC)
    assert "thirty days" in answer


def test_the_extractive_reader_admits_it_when_nothing_overlaps() -> None:
    assert ExtractiveReader().read("What is the capital of Peru?", DOC) == "I don't know."


def test_the_extractive_reader_is_deterministic() -> None:
    reader = ExtractiveReader()
    first = reader.read("restocking fee on a bulk order", DOC)
    assert first == reader.read("restocking fee on a bulk order", DOC)


def test_content_words_drop_function_words() -> None:
    assert content_words("How long is the return window?") == {"long", "return", "window"}


def test_split_sentences_keeps_a_decimal_together() -> None:
    assert split_sentences("The fee is 15.00 pounds. It applies once.") == [
        "The fee is 15.00 pounds.",
        "It applies once.",
    ]


# --- the gate -----------------------------------------------------------------


@pytest.mark.parametrize("turn", ["hello", "thanks!", "ok cool", "Hi there", "yes please"])
def test_chatter_is_not_query_bearing(turn: str) -> None:
    assert query_bearing(turn) is False


@pytest.mark.parametrize(
    "turn",
    ["How long is the return window?", "restocking fee", "thanks — what about business accounts?"],
)
def test_a_question_is_query_bearing(turn: str) -> None:
    assert query_bearing(turn) is True


def test_a_pronoun_follow_up_passes_the_gate_with_no_referent() -> None:
    """A known limit, asserted so it is a property rather than a surprise.

    "about" is a content word, so the turn retrieves -- for a query whose
    subject is in the previous turn. Resolving it is Part 10's rewriting.
    """
    assert query_bearing("what about those?") is True


def test_a_question_made_only_of_greeting_words_is_refused() -> None:
    """The mirror miss. This is why the capstone measures the gate both ways."""
    assert query_bearing("is that a yes?") is False


# --- the pipeline -------------------------------------------------------------


def build(**kwargs: object) -> NaiveRag:
    pipeline = NaiveRag(retriever=Bm25Retriever(), **kwargs)  # type: ignore[arg-type]
    pipeline.index(CORPUS)
    return pipeline


def test_the_naive_pipeline_retrieves_for_every_turn() -> None:
    """A dense retriever has no zero. "hello" gets five chunks and a cosine."""
    pipeline = NaiveRag(retriever=DenseRetriever(HashingEncoder(dim=64)))
    pipeline.index(CORPUS)
    answer = pipeline.answer("hello")
    assert answer.retrieved is True
    assert len(answer.context.passages) == len(CORPUS)
    assert [p.rank for p in answer.context.passages] == [0, 1, 2, 3]


def test_bm25_returns_nothing_for_a_greeting_and_that_is_not_a_gate() -> None:
    """BM25 self-gates lexically, which looks like the fix and is a coincidence:
    it fails the moment a greeting shares one token with the corpus."""
    assert build().answer("hello").context.passages == ()
    assert build().answer("thanks for the delivery").context.passages != ()


def test_a_gate_stops_retrieval_and_leaves_an_empty_context() -> None:
    answer = build(gate=query_bearing).answer("hello")
    assert answer.retrieved is False
    assert answer.context.passages == ()
    assert answer.text == ""


def test_the_pipeline_answers_from_the_retrieved_context() -> None:
    answer = build(gate=query_bearing).answer("How long do business accounts have?")
    assert "sixty days" in answer.text
    assert answer.reader == "extractive"


def test_top_k_bounds_what_reaches_the_prompt() -> None:
    assert len(build(top_k=2).answer("return an item").context.passages) <= 2


# --- the instruments ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("£1,250.00", "1250.00"), ("1250.00 pounds", "1250.00"), ("SKU-0908", "sku 0908")],
)
def test_notation_is_normalised_and_wording_is_not(raw: str, expected: str) -> None:
    assert normalise_fact(raw) == expected


def test_a_fact_survives_a_change_of_currency_notation() -> None:
    assert fact_in("The fee is 15.00 pounds.", "£15.00")
    assert not fact_in("The fee is 15.00 pounds.", "£16.00")


def test_an_empty_fact_is_never_found() -> None:
    assert fact_in("anything at all", "  ") is False


def test_a_fact_matches_on_token_boundaries_not_substrings() -> None:
    """A bare digit is a substring of half the corpus; matching it that way
    passes every single-digit invention there is."""
    assert fact_in("It is stocked as SKU-0902.", "2") is False
    assert fact_in("The surcharge is 150.00 pounds.", "0.00") is False
    assert fact_in("It takes 2 working days.", "2") is True


CASE = EvalCase(
    qid="q1",
    question="How long do business accounts have?",
    kind="lexical",
    doc_id="business",
    start=0,
    end=59,
    answer="Business accounts have sixty days to return an unused item.",
)


def test_signal_share_falls_as_more_passages_are_added() -> None:
    gold = Hit(CORPUS[1], 1.0, 0)
    alone = signal_share(assemble([gold]), CASE)
    crowded = signal_share(
        assemble([gold] + [Hit(c, 0.5, n + 1) for n, c in enumerate(CORPUS[2:])]), CASE
    )
    assert alone > crowded > 0.0


def test_signal_share_is_zero_when_the_answer_is_not_there() -> None:
    assert signal_share(assemble([Hit(CORPUS[2], 1.0, 0)]), CASE) == 0.0


def test_context_covers_reads_the_ranking_and_holds_answer_reads_the_index() -> None:
    assert any_holds_answer(CORPUS, CASE, "sixty days", 0.5) is True
    assert context_covers([Hit(CORPUS[2], 1.0, 0)], CASE, 0.5) is False
    assert context_covers([Hit(CORPUS[1], 1.0, 0)], CASE, 0.5) is True


def test_a_chunk_that_covers_the_span_without_the_fact_cannot_answer() -> None:
    """The conjunction is the finding: span coverage alone is not answerability."""
    tail = chunk(
        "units is a trade return. The fee is waived where sent in error.", "business", 0, 1
    )
    assert covers_span(tail) is True
    assert holds_answer(tail, CASE, "sixty days", 0.5) is False
    assert holds_answer(CORPUS[1], CASE, "sixty days", 0.5) is True


def covers_span(c: Chunk) -> bool:
    from fsllm.evalset import covers

    return covers(c, CASE, 0.5)


def test_one_boundary_can_never_fail_span_coverage() -> None:
    """Why the ladder reads the fact and not the overlap.

    Cut a span anywhere and one side keeps at least half of it, so some chunk
    always counts as a hit -- however little of the answer it carries.
    """
    from fsllm.evalset import covers

    span = CASE.end - CASE.start
    for cut in range(1, span):
        left = Chunk(
            text="x", doc_id=CASE.doc_id, start=CASE.start, end=CASE.start + cut, ordinal=0
        )
        right = Chunk(text="y", doc_id=CASE.doc_id, start=CASE.start + cut, end=CASE.end, ordinal=1)
        assert covers(left, CASE, 0.5) or covers(right, CASE, 0.5)


def test_support_finds_a_fabricated_figure() -> None:
    check = supported("The window is 45 days.", "The window is thirty days.")
    assert check.unsupported == ("45",)
    assert check.share == 0.0
    assert check.checked == 1
    assert check.abstained is False


def test_a_sentence_opener_is_not_read_as_a_name() -> None:
    """Capitalisation at the start of a sentence is orthography, not a claim."""
    assert names_in("The window is thirty days.") == []
    assert names_in("Pay with Klarna today.") == ["Klarna"]
    assert names_in("It is stocked as SKU-0908.") == ["SKU-0908"]


def test_support_passes_a_figure_that_is_in_the_context() -> None:
    assert supported("The fee is 15.00 pounds.", DOC).share == 1.0


def test_support_abstains_rather_than_passing_when_nothing_is_checkable() -> None:
    check = supported("it depends on the courier", "anything")
    assert check.abstained is True
    assert check.checked == 0
    assert check.share == 0.0


def test_a_figure_and_its_unit_are_one_claim() -> None:
    """`5` out of `5m` is a claim that can never be found in its own source."""
    check = supported("The Cable 5m is 2-year covered.", "The Cable 5m is 2-year covered.")
    assert check.unsupported == ()
    assert check.share == 1.0


def test_support_checks_names_as_well_as_numbers() -> None:
    check = supported("Pay with Klarna.", "We accept Visa and Mastercard.")
    assert "Klarna" in check.unsupported


# --- the ladder ---------------------------------------------------------------


def test_a_clean_turn_has_no_failure() -> None:
    assert triage(Evidence()) is None


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        (Evidence(query_bearing=False), "needless-retrieval"),
        (Evidence(retrieved=False), "gate-miss"),
        (Evidence(in_corpus=False), "unanswerable"),
        (Evidence(chunk_holds_answer=False), "boundary-damage"),
        (Evidence(retrieved_holds_answer=False), "retrieval-miss"),
        (Evidence(fact_in_context=False), "assembly-loss"),
        (Evidence(fact_in_answer=False), "dilution"),
        (Evidence(support=0.5), "ungrounded"),
    ],
)
def test_each_rung_is_reachable(evidence: Evidence, expected: str) -> None:
    diagnosis = triage(evidence)
    assert diagnosis is not None
    assert diagnosis.id == expected


def test_the_earliest_stage_wins_when_several_are_true() -> None:
    """A span no chunk holds is also a span no retrieved chunk holds."""
    both = Evidence(chunk_holds_answer=False, retrieved_holds_answer=False, fact_in_context=False)
    diagnosis = triage(both)
    assert diagnosis is not None
    assert diagnosis.id == "boundary-damage"


def test_a_missing_corpus_outranks_every_pipeline_failure() -> None:
    diagnosis = triage(
        Evidence(
            in_corpus=False,
            chunk_holds_answer=False,
            retrieved_holds_answer=False,
            fact_in_context=False,
            fact_in_answer=False,
            support=0.0,
        )
    )
    assert diagnosis is not None
    assert diagnosis.id == "unanswerable"


def test_a_greeting_that_retrieved_outranks_everything() -> None:
    diagnosis = triage(Evidence(query_bearing=False, in_corpus=False))
    assert diagnosis is not None
    assert diagnosis.id == "needless-retrieval"


def test_the_gate_miss_needs_both_halves() -> None:
    """Not retrieving a greeting is correct behaviour, not a failure."""
    assert triage(Evidence(retrieved=False, query_bearing=False)) is None


def test_the_ladder_walks_the_catalogue_in_order() -> None:
    order = [f.id for f in CATALOGUE]
    assert order.index("boundary-damage") < order.index("retrieval-miss")
    assert order.index("retrieval-miss") < order.index("assembly-loss")
    assert order.index("assembly-loss") < order.index("dilution")


def test_every_catalogued_stage_is_a_known_stage() -> None:
    assert {f.stage for f in CATALOGUE} <= set(STAGES)


def test_every_catalogued_failure_says_where_its_fix_lives() -> None:
    for failure in CATALOGUE:
        assert failure.fix.strip()
        assert failure.tell.strip()


def test_ids_are_unique_and_indexed() -> None:
    assert len(BY_ID) == len(CATALOGUE)


# --- evidence and tallying ----------------------------------------------------


def test_evidence_is_assembled_from_facts_passed_in() -> None:
    pipeline = build()
    answer = pipeline.answer(CASE.question)
    evidence = evidence_for(
        answer,
        CASE,
        fact="sixty days",
        chunks=CORPUS,
        corpus_text=" ".join(c.text for c in CORPUS),
    )
    assert evidence.in_corpus is True
    assert evidence.chunk_holds_answer is True
    assert evidence.retrieved_holds_answer is True
    assert evidence.fact_in_answer is True
    assert triage(evidence) is None


def test_evidence_sees_assembly_loss_only_when_given_the_full_ranking() -> None:
    """The passages that survived cannot report what the budget cut. The ranking can."""
    ranking = [Hit(CORPUS[0], 2.0, 0), Hit(CORPUS[1], 1.0, 1)]
    context = assemble(ranking, budget_chars=85)
    assert context.dropped == 1
    answer = Answer(
        question=CASE.question,
        text=ExtractiveReader().read(CASE.question, context.text),
        context=context,
        retrieved=True,
        reader="extractive",
    )
    common = {
        "fact": "sixty days",
        "chunks": CORPUS,
        "corpus_text": " ".join(c.text for c in CORPUS),
    }
    from_passages = evidence_for(answer, CASE, **common)  # type: ignore[arg-type]
    from_ranking = evidence_for(answer, CASE, hits=ranking, **common)  # type: ignore[arg-type]

    assert triage(from_passages) is not None
    assert triage(from_passages).id == "retrieval-miss"  # type: ignore[union-attr]
    assert triage(from_ranking).id == "assembly-loss"  # type: ignore[union-attr]


def test_an_unanswerable_probe_is_caught_by_the_corpus_rung() -> None:
    pipeline = build()
    answer = pipeline.answer("Do you ship to Gibraltar?")
    evidence = evidence_for(
        answer,
        CASE,
        fact="Gibraltar",
        chunks=CORPUS,
        corpus_text=" ".join(c.text for c in CORPUS),
    )
    diagnosis = triage(evidence)
    assert diagnosis is not None
    assert diagnosis.id == "unanswerable"


def test_a_tally_keeps_the_zeros_so_the_table_stays_the_catalogue() -> None:
    counted = tally([BY_ID["dilution"], None, BY_ID["dilution"], BY_ID["unanswerable"]])
    assert counted.total == 4
    assert counted.correct == 1
    assert counted.accuracy == 0.25
    assert counted.counts["dilution"] == 2
    assert counted.counts["boundary-damage"] == 0
    assert "boundary-damage" in counted.table()


def test_an_empty_tally_does_not_divide_by_zero() -> None:
    assert tally([]).accuracy == 0.0


def test_an_answer_is_a_plain_record() -> None:
    empty = Context(text="", passages=(), dropped=0, budget_chars=10)
    answer = Answer(question="q", text="", context=empty, retrieved=False, reader="extractive")
    assert answer.context.chars == 0
