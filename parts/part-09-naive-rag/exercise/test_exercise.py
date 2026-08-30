"""Grader for exercise 09. Red against ``starter.py``, green against ``solution.py``.

Six groups, in the order the pipeline runs. The last one is the only check that
touches the real corpus, and it is the one the whole part is for: the same
question, the same retriever and the same reader, chunked two ways, with the
ladder naming the stage that changed.

No network, no subprocess, no environment. Every fact arrives as an argument.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    MIN_OVERLAP,
    RETURNS,
    SURCHARGE,
    K,
    Probe,
    chunks,
    corpus_text,
    probe,
    probes,
    retriever,
    scripted,
    small_corpus,
)

from fsllm.errors import ConfigError
from fsllm.evalset import covers
from fsllm.rag import Evidence, ExtractiveReader, query_bearing

CORPUS = small_corpus()


# --- assemble -----------------------------------------------------------------


def test_passages_go_in_ranked_order_with_labels(pf: ModuleType) -> None:
    context = pf.assemble(scripted([(0, 2.0), (5, 1.0)]), budget_chars=6000)
    assert [p.label for p in context.passages] == ["[1] returns", "[2] pay"]
    assert context.dropped == 0


def test_the_label_is_on_its_own_line_above_the_chunk(pf: ModuleType) -> None:
    context = pf.assemble(scripted([(5, 1.0)]), budget_chars=6000)
    assert context.text == f"[1] pay\n{CORPUS[5].text}"


def test_passages_are_joined_by_a_blank_line(pf: ModuleType) -> None:
    context = pf.assemble(scripted([(5, 1.0), (6, 0.5)]), budget_chars=6000)
    assert "\n\n[2] support\n" in context.text


def test_a_passage_locates_its_own_text_in_the_prompt(pf: ModuleType) -> None:
    context = pf.assemble(scripted([(0, 2.0), (1, 1.5), (5, 1.0)]), budget_chars=6000)
    for passage in context.passages:
        assert context.text[passage.start : passage.end] == passage.text


def test_a_chunk_that_does_not_fit_is_dropped_whole(pf: ModuleType) -> None:
    """Chunk 0 costs 81 characters with its label; chunk 1 costs another 73."""
    context = pf.assemble(scripted([(0, 2.0), (1, 1.0)]), budget_chars=120)
    assert [p.chunk.doc_id for p in context.passages] == ["returns"]
    assert context.dropped == 1
    assert CORPUS[1].text not in context.text


def test_nothing_is_truncated_mid_chunk(pf: ModuleType) -> None:
    whole = {chunk.text for chunk in CORPUS}
    for budget in (100, 120, 160, 200):
        context = pf.assemble(scripted([(0, 2.0), (1, 1.0), (5, 0.5)]), budget_chars=budget)
        for passage in context.passages:
            assert passage.text in whole


def test_dropping_is_per_hit_rather_than_a_stop(pf: ModuleType) -> None:
    """A small chunk behind a large one that did not fit still goes in.

    Bodies of 53, 83 and 47 characters, plus two characters of separator each.
    A budget of 105 takes the first and the third.
    """
    context = pf.assemble(scripted([(5, 3.0), (0, 2.0), (3, 1.0)]), budget_chars=105)
    assert [p.chunk.doc_id for p in context.passages] == ["pay", "fees"]
    assert context.dropped == 1


def test_the_budget_is_never_exceeded(pf: ModuleType) -> None:
    for budget in (60, 90, 140, 300, 6000):
        context = pf.assemble(scripted([(n, 1.0) for n in range(len(CORPUS))]), budget_chars=budget)
        assert len(context.text) <= budget


def test_the_budget_that_did_the_cutting_is_recorded(pf: ModuleType) -> None:
    assert pf.assemble(scripted([(0, 1.0)]), budget_chars=300).budget_chars == 300


def test_an_empty_ranking_assembles_to_nothing(pf: ModuleType) -> None:
    context = pf.assemble([], budget_chars=6000)
    assert context.text == ""
    assert context.passages == ()
    assert context.dropped == 0


def test_a_non_positive_budget_is_a_configuration_error(pf: ModuleType) -> None:
    with pytest.raises(ConfigError):
        pf.assemble(scripted([(0, 1.0)]), budget_chars=0)


# --- holds_answer -------------------------------------------------------------


def test_a_chunk_with_the_span_and_the_fact_can_answer(pf: ModuleType) -> None:
    assert pf.holds_answer(CORPUS[1], RETURNS, "sixty days", MIN_OVERLAP) is True


def test_covering_the_span_is_not_enough(pf: ModuleType) -> None:
    """Chunk 2 holds 65% of the surcharge table and not the surcharge."""
    assert covers(CORPUS[2], SURCHARGE, MIN_OVERLAP) is True
    assert pf.holds_answer(CORPUS[2], SURCHARGE, "14.00", MIN_OVERLAP) is False


def test_carrying_the_fact_is_not_enough_either(pf: ModuleType) -> None:
    """Chunk 3 is the table's tail: 14.00 with no header saying what it is."""
    assert "14.00" in CORPUS[3].text
    assert pf.holds_answer(CORPUS[3], SURCHARGE, "14.00", MIN_OVERLAP) is False


def test_no_chunk_in_this_corpus_can_answer_the_surcharge(pf: ModuleType) -> None:
    """The whole point: the chunker destroyed the answer and recall cannot see it."""
    assert any(covers(c, SURCHARGE, MIN_OVERLAP) for c in CORPUS)
    assert not any(pf.holds_answer(c, SURCHARGE, "14.00", MIN_OVERLAP) for c in CORPUS)


def test_a_chunk_from_another_document_never_answers(pf: ModuleType) -> None:
    assert pf.holds_answer(CORPUS[5], RETURNS, "sixty days", MIN_OVERLAP) is False


def test_the_fact_is_matched_on_token_boundaries(pf: ModuleType) -> None:
    assert pf.holds_answer(CORPUS[3], SURCHARGE, "4.00", 0.0) is False


# --- triage -------------------------------------------------------------------


def test_a_clean_turn_has_no_failure(pf: ModuleType) -> None:
    assert pf.triage(Evidence()) is None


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
def test_each_rung_is_reachable(pf: ModuleType, evidence: Evidence, expected: str) -> None:
    diagnosis = pf.triage(evidence)
    assert diagnosis is not None, f"nothing diagnosed for {expected}"
    assert diagnosis.id == expected


def test_chunking_outranks_retrieval(pf: ModuleType) -> None:
    """A span the chunker destroyed is also a span no retrieved chunk holds."""
    both = Evidence(chunk_holds_answer=False, retrieved_holds_answer=False)
    assert pf.triage(both).id == "boundary-damage"


def test_retrieval_outranks_assembly(pf: ModuleType) -> None:
    evidence = Evidence(retrieved_holds_answer=False, fact_in_context=False)
    assert pf.triage(evidence).id == "retrieval-miss"


def test_assembly_outranks_generation(pf: ModuleType) -> None:
    evidence = Evidence(fact_in_context=False, fact_in_answer=False, support=0.0)
    assert pf.triage(evidence).id == "assembly-loss"


def test_the_corpus_outranks_every_pipeline_stage(pf: ModuleType) -> None:
    everything = Evidence(
        in_corpus=False,
        chunk_holds_answer=False,
        retrieved_holds_answer=False,
        fact_in_context=False,
        fact_in_answer=False,
        support=0.0,
    )
    assert pf.triage(everything).id == "unanswerable"


def test_a_greeting_that_retrieved_outranks_the_corpus(pf: ModuleType) -> None:
    assert pf.triage(Evidence(query_bearing=False, in_corpus=False)).id == "needless-retrieval"


def test_refusing_a_greeting_is_not_a_failure(pf: ModuleType) -> None:
    assert pf.triage(Evidence(retrieved=False, query_bearing=False)) is None


def test_a_full_support_score_is_not_ungrounded(pf: ModuleType) -> None:
    assert pf.triage(Evidence(support=1.0)) is None


def test_every_stage_is_reachable_from_some_evidence(pf: ModuleType) -> None:
    """Eight rungs, eight distinct diagnoses. A ladder with an unreachable rung
    is a rung that will never be believed."""
    seen = {
        pf.triage(e).id
        for e in (
            Evidence(query_bearing=False),
            Evidence(retrieved=False),
            Evidence(in_corpus=False),
            Evidence(chunk_holds_answer=False),
            Evidence(retrieved_holds_answer=False),
            Evidence(fact_in_context=False),
            Evidence(fact_in_answer=False),
            Evidence(support=0.0),
        )
    }
    assert len(seen) == 8


# --- supported ----------------------------------------------------------------


def test_a_fabricated_figure_is_caught(pf: ModuleType) -> None:
    check = pf.supported("The window is 45 days.", "The window is thirty days.")
    assert check.unsupported == ("45",)
    assert check.share == 0.0
    assert check.checked == 1


def test_a_figure_that_is_in_the_context_passes(pf: ModuleType) -> None:
    assert pf.supported("The fee is 12.50 pounds.", CORPUS[4].text).share == 1.0


def test_a_fabricated_name_is_caught(pf: ModuleType) -> None:
    check = pf.supported("Pay with Klarna today.", CORPUS[5].text)
    assert "Klarna" in check.unsupported


def test_a_sentence_opener_is_not_read_as_a_name(pf: ModuleType) -> None:
    """Capitalisation at the start of a sentence is orthography, not a claim."""
    assert pf.supported("The window is thirty days.", "nothing at all").abstained is True


def test_nothing_checkable_abstains_rather_than_passing(pf: ModuleType) -> None:
    check = pf.supported("it depends on the courier", "anything")
    assert check.abstained is True
    assert check.checked == 0
    assert check.share == 0.0


def test_a_claim_is_charged_once_however_it_is_written(pf: ModuleType) -> None:
    check = pf.supported("It is 15.00 pounds, that is £15.00.", "nothing")
    assert check.checked == 1


def test_a_bare_digit_is_not_matched_inside_another_number(pf: ModuleType) -> None:
    check = pf.supported("It takes 2 working days.", "The surcharge is 250.00 pounds.")
    assert check.unsupported == ("2",)


def test_a_mixed_answer_scores_between(pf: ModuleType) -> None:
    check = pf.supported(
        "The fee is 12.50 pounds and takes 9 days.",
        CORPUS[4].text,
    )
    assert check.checked == 2
    assert check.share == 0.5


# --- score_gate ---------------------------------------------------------------


def one(pid: str, question: str, should: bool) -> Probe:
    return Probe(
        pid=pid,
        group="edge",
        question=question,
        fact="",
        doc_id="",
        start=0,
        end=0,
        answer="",
        expected="",
        should_retrieve=should,
    )


def test_a_perfect_gate_reports_no_errors(pf: ModuleType) -> None:
    report = pf.score_gate(
        [one("p1", "How long is the return window?", True), one("p2", "hello", False)],
        query_bearing,
    )
    assert report.missed == ()
    assert report.needless == ()
    assert report.accuracy == 1.0


def test_both_error_directions_are_reported_separately(pf: ModuleType) -> None:
    report = pf.score_gate(
        [
            one("p1", "hello", True),  # should retrieve; the gate refuses
            one("p2", "restocking fee", False),  # should not; the gate allows
            one("p3", "hello", False),  # correct refusal
        ],
        query_bearing,
    )
    assert report.missed == ("p1",)
    assert report.needless == ("p2",)
    assert report.total == 3
    assert report.accuracy == pytest.approx(1 / 3, abs=1e-4)


def test_an_empty_set_does_not_divide_by_zero(pf: ModuleType) -> None:
    assert pf.score_gate([], query_bearing).accuracy == 0.0


def test_the_shipped_gate_on_this_part_labelled_turns(pf: ModuleType) -> None:
    """One false positive out of twenty-six, and it is the honest one:
    "no thanks, the other one" carries an ordinary content word."""
    report = pf.score_gate(probes(), query_bearing)
    assert report.missed == ()
    assert report.needless == ("e02",)


# --- end to end ---------------------------------------------------------------


def run(pf: ModuleType, pid: str, arm: str) -> object:
    """One probe through the real pipeline under one chunker, then the ladder."""
    target = probe(pid)
    indexed = chunks(arm)
    dense = retriever(arm)
    hits = dense.search(target.question, K)
    context = pf.assemble(hits, budget_chars=6000)
    answer = ExtractiveReader().read(target.question, context.text)
    return pf.diagnose(
        target,
        hits=hits,
        context=context,
        answer=answer,
        chunks=indexed,
        corpus_text=corpus_text(),
    )


def test_a_fixed_window_cuts_the_escalation_clause_and_the_ladder_says_so(
    pf: ModuleType,
) -> None:
    """The check this whole part exists for.

    The same corpus, the same retriever and the same reader. A fixed window puts
    the response target in a different chunk from the clause that gives it
    meaning, and the answer loses it. An overlapping window does not.
    """
    assert run(pf, "b03", "fixed").id == "boundary-damage"
    assert run(pf, "b03", "sliding") is None


def test_the_structural_chunker_also_repairs_it(pf: ModuleType) -> None:
    assert run(pf, "b03", "structural") is None


def test_a_question_the_corpus_cannot_answer_is_named_at_the_corpus(pf: ModuleType) -> None:
    assert run(pf, "a01", "fixed").id == "unanswerable"


def test_a_control_question_survives_the_naive_pipeline(pf: ModuleType) -> None:
    assert run(pf, "k01", "fixed") is None


def test_a_near_duplicate_is_not_blamed_on_the_chunker(pf: ModuleType) -> None:
    """Twenty-six product pages differing by a name and a price. The right one is
    retrieved; the reader picks a neighbour's sentence. That is the generation
    rung, and calling it a retrieval failure sends you to fix the wrong thing."""
    assert run(pf, "d01", "fixed").id == "dilution"


def test_a_starved_top_k_moves_the_failure_to_retrieval(pf: ModuleType) -> None:
    target = probe("k02")
    indexed = chunks("fixed")
    dense = retriever("fixed")
    hits = dense.search(target.question, 1)
    context = pf.assemble(hits, budget_chars=6000)
    answer = ExtractiveReader().read(target.question, context.text)
    assert (
        pf.diagnose(
            target,
            hits=hits,
            context=context,
            answer=answer,
            chunks=indexed,
            corpus_text=corpus_text(),
        ).id
        == "retrieval-miss"
    )


def test_a_starved_budget_moves_the_failure_to_assembly(pf: ModuleType) -> None:
    """Same ranking, smaller prompt. The evidence must read the *ranking*, or
    this rung is unreachable and the budget never gets blamed for anything."""
    target = probe("k02")
    indexed = chunks("fixed")
    dense = retriever("fixed")
    hits = dense.search(target.question, K)
    context = pf.assemble(hits, budget_chars=400)
    assert context.dropped > 0
    answer = ExtractiveReader().read(target.question, context.text)
    assert (
        pf.diagnose(
            target,
            hits=hits,
            context=context,
            answer=answer,
            chunks=indexed,
            corpus_text=corpus_text(),
        ).id
        == "assembly-loss"
    )


def test_a_gated_greeting_is_not_a_failure(pf: ModuleType) -> None:
    target = probe("c01")
    assert (
        pf.diagnose(
            target,
            hits=[],
            context=pf.assemble([], budget_chars=6000),
            answer="",
            chunks=chunks("fixed"),
            corpus_text=corpus_text(),
            retrieved=False,
            query_bearing=query_bearing(target.question),
        )
        is None
    )
