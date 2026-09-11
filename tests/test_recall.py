"""What a memory policy remembered, and whether the thing that said so is sound."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.embed import BGE_SMALL, RecordedEncoder, VectorStore
from fsllm.errors import ConfigError
from fsllm.memory import (
    Conversation,
    EpisodicMemory,
    FullBuffer,
    GraphMemory,
    KeepEnds,
    Planted,
    Policy,
    RecordedSummariser,
    SemanticMemory,
    SlidingWindow,
    SummaryBuffer,
    Turn,
    load_conversation,
    load_relations,
    load_statements,
    load_summaries,
)
from fsllm.rag import ExtractiveReader
from fsllm.recall import (
    ANSWER_LAYERS,
    AlwaysForgotten,
    AlwaysRecalled,
    AuthoredGrader,
    GradeCase,
    Grader,
    LexicalGrader,
    MemoryLedger,
    ModelGrader,
    Oracle,
    Probe,
    answer_probe,
    classify,
    compare_policies,
    load_grades,
    load_probes,
    score_grader,
    separates,
)

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "parts" / "part-22-agent-memory" / "data"
PART07 = REPO / "parts" / "part-07-chunking-embeddings" / "data"
MODEL = "claude-opus-5"


def _convo() -> Conversation:
    return load_conversation(DATA / "conversation.json")


def _probes() -> tuple[Probe, ...]:
    return load_probes(DATA / "probes.json")


def _recorded() -> RecordedEncoder:
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    return RecordedEncoder(
        store=VectorStore.read(PART07 / stem), extra=(VectorStore.read(DATA / stem),)
    )


def _arms() -> tuple[Policy, ...]:
    summariser = load_summaries(DATA / "summaries.json")
    enc = _recorded()
    return (
        FullBuffer(),
        SlidingWindow(window=16),
        KeepEnds(budget_tokens=320),
        SummaryBuffer(summarise=summariser, keep=6, every=8),
        SemanticMemory(encoder=enc, extract=load_statements(DATA / "statements.json")),
        EpisodicMemory(summarise=summariser, encoder=enc, k=2),
        GraphMemory(extract=load_relations(DATA / "relations.json")),
    )


# --- the probe set ------------------------------------------------------------


def test_the_committed_probes_load_in_two_layers() -> None:
    probes = _probes()
    assert len(probes) == 20
    assert {p.layer for p in probes} == {"derived", "authored"}
    assert sum(1 for p in probes if p.layer == "derived") == 10


def test_a_probe_declaring_an_unknown_layer_is_refused() -> None:
    with pytest.raises(ConfigError, match="declares layer"):
        Probe(probe_id="P", question="q?", fact_id="F", answer="a", layer="vibes")


def test_an_empty_probe_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"probes": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="holds no probes"):
        load_probes(path)


# --- the class is measured ----------------------------------------------------


def test_classify_reports_which_probes_reached_the_request() -> None:
    convo, probes = _convo(), _probes()
    rows = classify(probes, FullBuffer(), convo)
    assert len(rows) == 20
    assert all(row.in_context for row in rows)
    assert {row.via for row in rows} == {"verbatim"}


def test_a_narrow_window_reaches_almost_none_of_them() -> None:
    convo, probes = _convo(), _probes()
    rows = classify(probes, SlidingWindow(window=4), convo)
    assert sum(row.in_context for row in rows) < 4


def test_a_retrieving_policy_assembles_a_different_request_per_question() -> None:
    """Which is why classify replays per probe rather than reusing one request."""
    convo, probes = _convo(), _probes()
    store = SemanticMemory(encoder=_recorded(), extract=load_statements(DATA / "statements.json"))
    rows = classify(probes, store, convo)
    assert {row.via for row in rows} == {"retrieved"}
    assert 0 < sum(row.in_context for row in rows) < 20


def test_separates_names_the_arms_a_fixture_cannot_tell_apart() -> None:
    convo, probes = _convo(), _probes()
    summariser = load_summaries(DATA / "summaries.json")
    pair = (
        SummaryBuffer(summarise=summariser, keep=6, every=8),
        SummaryBuffer(summarise=summariser, keep=0, every=8),
    )
    report = separates(pair, convo, probes)
    assert not report.separates
    assert report.identical == (("summary-buffer", "rolling-summary"),)
    assert "does not separate" in report.summarise()


def test_separates_passes_on_arms_the_fixture_does_distinguish() -> None:
    convo, probes = _convo(), _probes()
    report = separates((FullBuffer(), SlidingWindow(window=4)), convo, probes)
    assert report.separates
    assert "distinguishable" in report.summarise()


# --- answering, with the reader held fixed ------------------------------------


def test_the_reader_is_never_handed_the_question() -> None:
    """It ranks by overlap with the question, so the question would always win."""
    convo, probes = _convo(), _probes()
    probe = next(p for p in probes if p.probe_id == "P06d")
    got = answer_probe(FullBuffer(), convo, probe, reader=ExtractiveReader())
    assert probe.question not in got.answer
    assert "Devereux" in got.answer


def test_an_answer_records_whether_the_fact_was_available_at_all() -> None:
    convo, probes = _convo(), _probes()
    probe = next(p for p in probes if p.probe_id == "P01d")
    whole = answer_probe(FullBuffer(), convo, probe)
    narrow = answer_probe(SlidingWindow(window=4), convo, probe)
    assert whole.in_context
    assert not narrow.in_context


# --- the grader is a classifier ----------------------------------------------


def test_the_committed_grades_load_in_two_answer_layers() -> None:
    cases = load_grades(DATA / "grades.json")
    assert len(cases) == 111
    assert {c.layer for c in cases} == set(ANSWER_LAYERS)


def test_a_grade_case_declaring_an_unknown_layer_is_refused() -> None:
    with pytest.raises(ConfigError, match="declares layer"):
        GradeCase(probe_id="P", answer="a", remembered=True, layer="derived")


def test_an_empty_grade_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"cases": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="holds no grade cases"):
        load_grades(path)


def test_the_token_check_is_exact_on_verbatim_answers() -> None:
    probes, cases = _probes(), load_grades(DATA / "grades.json")
    score = score_grader(LexicalGrader(), cases, probes, layer="verbatim")
    assert score.kappa == 1.0
    assert score.false_recall_rate == 0.0
    assert score.false_forget_rate == 0.0


def test_and_barely_above_chance_on_paraphrased_ones() -> None:
    probes, cases = _probes(), load_grades(DATA / "grades.json")
    score = score_grader(LexicalGrader(), cases, probes, layer="paraphrase")
    assert score.kappa < 0.15
    assert score.false_recall_rate > 0.5
    assert score.false_forget_rate > 0.3


def test_the_blend_describes_neither_layer() -> None:
    probes, cases = _probes(), load_grades(DATA / "grades.json")
    grader = LexicalGrader()
    blend = score_grader(grader, cases, probes, layer="all")
    verbatim = score_grader(grader, cases, probes, layer="verbatim")
    paraphrase = score_grader(grader, cases, probes, layer="paraphrase")
    assert paraphrase.kappa < blend.kappa < verbatim.kappa


@pytest.mark.parametrize("grader", [AlwaysRecalled(), AlwaysForgotten()])
def test_a_constant_grader_scores_exactly_chance(grader: Grader) -> None:
    probes, cases = _probes(), load_grades(DATA / "grades.json")
    score = score_grader(grader, cases, probes, layer="all")
    assert score.kappa == 0.0
    assert 0.4 < score.accuracy < 0.6  # and accuracy does not notice


def test_the_best_lexical_grader_is_short_of_perfect_and_trades_errors() -> None:
    convo, probes = _convo(), _probes()
    cases = load_grades(DATA / "grades.json")
    statements = {f.fact_id: f.statement for f in convo.planted}
    oracle = score_grader(Oracle(statements=statements), cases, probes, layer="paraphrase")
    lexical = score_grader(LexicalGrader(), cases, probes, layer="paraphrase")
    assert 0.0 < oracle.kappa < 0.6
    assert oracle.false_recall_rate < lexical.false_recall_rate
    assert oracle.false_forget_rate > lexical.false_forget_rate


def test_score_grader_refuses_an_unknown_layer() -> None:
    probes, cases = _probes(), load_grades(DATA / "grades.json")
    with pytest.raises(ConfigError, match="layer must be"):
        score_grader(LexicalGrader(), cases, probes, layer="derived")


def test_score_grader_refuses_a_case_naming_an_unknown_probe() -> None:
    probes = _probes()
    cases = (GradeCase(probe_id="P99", answer="x", remembered=True, layer="verbatim"),)
    with pytest.raises(ConfigError, match="unknown probe"):
        score_grader(LexicalGrader(), cases, probes)


def test_an_authored_grader_raises_on_an_answer_it_never_read() -> None:
    probes = _probes()
    grader = AuthoredGrader(verdicts={("P01d", "yes"): True})
    assert grader.remembered(probes[0], "yes")
    with pytest.raises(KeyError, match="no authored verdict"):
        grader.remembered(probes[0], "something else")


def test_a_model_grader_counts_its_own_calls() -> None:
    probes = _probes()
    grader = ModelGrader(path="fake")
    grader.remembered(probes[0], "Priya Raghunathan.")
    assert grader.calls == 1


def test_every_grader_satisfies_the_protocol() -> None:
    convo = _convo()
    statements = {f.fact_id: f.statement for f in convo.planted}
    for grader in (
        LexicalGrader(),
        AlwaysRecalled(),
        AlwaysForgotten(),
        Oracle(statements=statements),
        AuthoredGrader(verdicts={}),
        ModelGrader(),
    ):
        assert isinstance(grader, Grader), grader.name


# --- the ledger ---------------------------------------------------------------


def test_the_ledger_puts_the_arms_side_by_side() -> None:
    convo, probes = _convo(), _probes()
    ledger = compare_policies(_arms(), convo, probes, model=MODEL, basis="cached", layer="derived")
    assert len(ledger.rows) == 7
    assert ledger.comparable() is None
    table = ledger.table()
    assert "full-buffer" in table
    assert "ctrl$" in table


def test_the_ledger_refuses_to_compare_two_bases() -> None:
    convo, probes = _convo(), _probes()
    cached = compare_policies(
        (FullBuffer(),), convo, probes, model=MODEL, basis="cached", layer="derived"
    )
    listed = compare_policies(
        (SlidingWindow(window=8),), convo, probes, model=MODEL, basis="list", layer="derived"
    )
    mixed = MemoryLedger(rows=(*cached.rows, *listed.rows))
    refusal = mixed.comparable()
    assert refusal is not None
    assert "priced without the cache" in refusal
    assert "NOT COMPARABLE" in mixed.table()


def test_the_ledger_refuses_to_mix_probe_layers() -> None:
    convo, probes = _convo(), _probes()
    derived = compare_policies((FullBuffer(),), convo, probes, model=MODEL, layer="derived")
    authored = compare_policies(
        (SlidingWindow(window=8),), convo, probes, model=MODEL, layer="authored"
    )
    mixed = MemoryLedger(rows=(*derived.rows, *authored.rows))
    refusal = mixed.comparable()
    assert refusal is not None
    assert "probe layers" in refusal


def test_nothing_dominates_keeping_the_whole_buffer() -> None:
    """Cheaper *and* no less complete. The honest form of 'which should I use'."""
    convo, probes = _convo(), _probes()
    ledger = compare_policies(_arms(), convo, probes, model=MODEL, basis="cached", layer="derived")
    assert "full-buffer" not in {loser for loser, _ in ledger.dominated()}


def test_the_cheapest_arm_is_chosen_on_what_a_policy_controls() -> None:
    convo, probes = _convo(), _probes()
    ledger = compare_policies(_arms(), convo, probes, model=MODEL, basis="cached", layer="derived")
    cheapest = ledger.cheapest()
    assert cheapest is not None
    assert cheapest.controlled_usd == min(r.controlled_usd for r in ledger.rows)


def test_a_row_reports_the_headroom_the_reader_left() -> None:
    convo, probes = _convo(), _probes()
    ledger = compare_policies((FullBuffer(),), convo, probes, model=MODEL, layer="derived")
    row = ledger.rows[0]
    assert row.ceiling == 1.0
    assert row.headroom == pytest.approx(row.ceiling - row.recalled)


def test_compare_policies_refuses_an_unknown_basis() -> None:
    convo, probes = _convo(), _probes()
    with pytest.raises(ConfigError, match="basis must be"):
        compare_policies((FullBuffer(),), convo, probes, model=MODEL, basis="hope")


def test_compare_policies_refuses_a_layer_with_no_probes() -> None:
    convo = _convo()
    probes = tuple(p for p in _probes() if p.layer == "derived")
    with pytest.raises(ConfigError, match="no probes on layer"):
        compare_policies((FullBuffer(),), convo, probes, model=MODEL, layer="authored")


def test_recall_never_exceeds_the_ceiling() -> None:
    convo, probes = _convo(), _probes()
    ledger = compare_policies(_arms(), convo, probes, model=MODEL, basis="cached", layer="derived")
    for row in ledger.rows:
        assert row.recalled <= row.ceiling, row.policy


def test_a_tiny_conversation_still_measures() -> None:
    """No property here should need eighty turns to hold."""
    turns = (
        Turn(0, "user", "My name is Hollis and I am in procurement.", 0),
        Turn(1, "assistant", "Hello Hollis.", 0),
        Turn(2, "user", "What do you need from me?", 0),
        Turn(3, "assistant", "A quantity and a date.", 0),
    )
    convo = Conversation(turns=turns, planted=(Planted("F01", 0, "Hollis", "The user is Hollis."),))
    probes = (Probe("P1", "Who is in procurement?", "F01", "Hollis", "derived"),)
    ledger = compare_policies((FullBuffer(),), convo, probes, model=MODEL, layer="derived")
    assert ledger.rows[0].ceiling == 1.0


def test_an_empty_summariser_entry_set_refuses_to_fold() -> None:
    summariser = RecordedSummariser(entries={})
    with pytest.raises(ConfigError, match="handed no turns"):
        summariser("", [])
