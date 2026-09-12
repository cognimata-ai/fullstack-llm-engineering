"""The benchmark, and the three things wrong with the instrument."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.errors import ConfigError
from fsllm.longmem import (
    ABSTENTIONS,
    CATEGORIES,
    DATE_INSTRUCTION,
    LAYERS,
    NOT_MENTIONED,
    NOTEBOOK_NAMES,
    Question,
    abstention_blind,
    ask,
    asked,
    audit_categories,
    bleu1,
    load_questions,
    load_transcripts,
    locomo_available,
    read_locomo,
    rewards_brevity,
    rouge_l,
    score,
    stratify,
    token_f1,
    tokens_of,
)
from fsllm.rag import fact_in

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-23-memory-benchmark" / "data"


@pytest.fixture(scope="module")
def transcripts():
    return load_transcripts(DATA / "transcripts.json")


@pytest.fixture(scope="module")
def questions():
    return load_questions(DATA / "questions.json")


def q(**kw):
    base = dict(
        question_id="q1",
        transcript_id="t",
        question="what?",
        reference="the answer is blue",
        answer="blue",
        category=4,
        evidence=("f1",),
    )
    base.update(kw)
    return Question(**base)


# -- the corpus -----------------------------------------------------------


def test_the_corpus_loads(transcripts, questions):
    assert len(transcripts) == 3
    assert len(questions) == 60


def test_every_transcript_has_seven_sessions(transcripts):
    assert {len(t.sessions) for t in transcripts} == {7}


def test_every_transcript_is_long_enough_for_the_cost_finding(transcripts):
    # Below roughly five times a store's per-question prompt the comparison is
    # a fact about the corpus rather than about long context. Part 09's rule.
    assert all(t.tokens >= 2000 for t in transcripts)


def test_turn_indices_are_contiguous_across_session_boundaries(transcripts):
    for t in transcripts:
        assert [turn.index for turn in t.turns] == list(range(len(t.turns)))


def test_gold_is_a_span_that_resolves_to_its_own_answer(transcripts):
    for t in transcripts:
        for f in t.facts:
            assert t.span(f.fact_id) == f.answer


def test_a_fact_is_stated_in_exactly_one_turn(transcripts):
    for t in transcripts:
        for f in t.facts:
            hits = sum(1 for turn in t.turns if fact_in(turn.text, f.answer))
            assert hits == 1, f"{f.fact_id} is stated {hits} times"


def test_rendering_without_headers_drops_the_dates(transcripts):
    t = transcripts[0]
    with_headers = t.render()
    without = t.render(headers=False)
    assert len(without) < len(with_headers)
    assert t.sessions[0].long_date in with_headers
    assert t.sessions[0].long_date not in without


def test_an_unknown_fact_raises(transcripts):
    with pytest.raises(KeyError):
        transcripts[0].fact("nope")


def test_an_unknown_turn_raises(transcripts):
    with pytest.raises(KeyError):
        transcripts[0].turn(10_000)


# -- questions ------------------------------------------------------------


def test_no_question_contains_its_own_answer(questions):
    # A question that leaks its key measures reading, not memory.
    for row in questions:
        if row.answer:
            assert not fact_in(row.question, row.answer), row.question_id


def test_every_answerable_question_is_answerable_from_the_transcript(transcripts, questions):
    by_id = {t.transcript_id: t for t in transcripts}
    for row in questions:
        if row.adversarial:
            continue
        assert fact_in(by_id[row.transcript_id].render(), row.answer), row.question_id


def test_adversarial_questions_carry_a_distractor_and_no_answer(questions):
    for row in questions:
        if row.adversarial:
            assert row.decoy and not row.answer and not row.evidence


def test_multi_hop_questions_cite_two_facts(questions):
    assert all(row.hops >= 2 for row in questions if row.category == 1)


def test_single_hop_questions_cite_one(questions):
    assert all(row.hops == 1 for row in questions if row.category == 4)


def test_both_measured_layers_are_present(questions):
    assert {row.layer for row in questions} == set(LAYERS)


def test_a_bad_category_is_refused():
    with pytest.raises(ConfigError):
        q(category=9)


def test_a_bad_layer_is_refused():
    with pytest.raises(ConfigError):
        q(layer="invented")


def test_a_fixture_without_declared_provenance_is_refused(tmp_path):
    bad = tmp_path / "q.json"
    bad.write_text(json.dumps({"questions": []}))
    with pytest.raises(ConfigError):
        load_questions(bad)


# -- the taxonomy ---------------------------------------------------------


def test_the_notebook_mapping_disagrees_on_three_of_five(questions):
    audit = audit_categories(questions)
    assert not audit.agrees
    assert len(audit.disagreements) == 3


def test_the_derivation_swaps_one_and_four(questions):
    derived = {o.number: o.derived for o in audit_categories(questions).observed}
    assert derived[1] == "multi-hop"
    assert derived[4] == "single-hop"
    assert NOTEBOOK_NAMES[1] == "single-hop"
    assert NOTEBOOK_NAMES[4] == "open-ended"


def test_multi_hop_is_separated_from_single_hop_by_the_evidence_column(questions):
    rows = {o.number: o for o in audit_categories(questions).observed}
    assert rows[1].multi_share > rows[4].multi_share


def test_temporal_is_separated_by_its_answers_naming_dates(questions):
    rows = {o.number: o for o in audit_categories(questions).observed}
    assert rows[2].date_share >= 0.5


def test_adversarial_is_separated_by_having_no_answer_at_all(questions):
    rows = {o.number: o for o in audit_categories(questions).observed}
    assert rows[5].empty_share == 1.0


def test_the_audit_agrees_with_a_correct_claim(questions):
    correct = {n: c.name for n, c in CATEGORIES.items()}
    assert audit_categories(questions, correct).agrees


def test_the_audit_table_marks_the_disagreements(questions):
    assert "<-" in audit_categories(questions).table()


def test_the_category_table_cannot_be_mutated():
    # A module-level Mapping that is still a dict is a table one test can empty
    # for every later test in the file. Part 21's regression, kept.
    with pytest.raises(TypeError):
        CATEGORIES[6] = CATEGORIES[1]  # type: ignore[index]


# -- the protocol ---------------------------------------------------------


def test_a_temporal_question_is_asked_with_the_date_instruction(questions):
    row = next(x for x in questions if x.category == 2)
    assert ask(row).prompt.endswith(DATE_INSTRUCTION)


def test_no_other_category_gets_the_date_instruction(questions):
    for row in questions:
        if row.category != 2:
            assert DATE_INSTRUCTION not in ask(row).prompt


def test_an_adversarial_question_becomes_a_forced_choice(questions):
    row = next(x for x in questions if x.adversarial)
    got = ask(row)
    assert NOT_MENTIONED in got.options and row.decoy in got.options
    assert got.correct == NOT_MENTIONED


def test_the_forced_choice_can_be_flipped_deterministically(questions):
    row = next(x for x in questions if x.adversarial)
    assert ask(row, flip=False).options == tuple(reversed(ask(row, flip=True).options))


def test_an_adversarial_question_without_a_distractor_is_refused():
    with pytest.raises(ConfigError):
        ask(q(category=5, answer="", reference="", evidence=(), decoy=""))


def test_protocol_false_asks_the_raw_question(questions):
    row = next(x for x in questions if x.category == 2)
    assert ask(row, protocol=False).prompt == row.question


def test_asked_covers_every_question(questions):
    assert len(asked(questions)) == len(questions)


# -- sampling -------------------------------------------------------------


def test_stratify_holds_the_category_proportions(questions):
    got = stratify(questions, 30)
    assert len(got) == 30
    assert {row.category for row in got} == {1, 2, 3, 4, 5}


def test_stratify_is_deterministic(questions):
    assert stratify(questions, 20) == stratify(questions, 20)


def test_stratify_never_repeats_a_question(questions):
    got = stratify(questions, 40)
    assert len({row.question_id for row in got}) == len(got)


def test_stratify_returns_everything_when_asked_for_more(questions):
    assert len(stratify(questions, 1000)) == len(questions)


def test_stratify_of_nothing_is_nothing(questions):
    assert stratify(questions, 0) == ()


# -- the scorers ----------------------------------------------------------


def test_a_perfect_prediction_scores_one():
    assert token_f1("the answer is blue", "the answer is blue") == 1.0
    assert bleu1("the answer is blue", "the answer is blue") == 1.0
    assert rouge_l("the answer is blue", "the answer is blue") == 1.0


def test_an_empty_prediction_scores_zero():
    assert token_f1("", "blue") == 0.0
    assert bleu1("", "blue") == 0.0
    assert rouge_l("", "blue") == 0.0


def test_a_disjoint_prediction_scores_zero():
    assert token_f1("green", "blue") == 0.0


def test_rouge_rewards_order_where_f1_does_not():
    assert token_f1("b a", "a b") == token_f1("a b", "a b")
    assert rouge_l("b a", "a b") < rouge_l("a b", "a b")


def test_the_key_check_survives_padding():
    got = score(q(), "The answer is blue, as stated in the third session.")
    assert got.key and got.correct


def test_the_key_check_matches_on_token_boundaries():
    # fact_in, sixth reuse: a fabricated 2 inside SKU-0902 is not a hit.
    assert not score(q(answer="2", reference="2"), "SKU-0902").key


def test_an_adversarial_question_is_correct_when_the_answer_abstains():
    row = q(category=5, answer="", reference="", evidence=(), decoy="HU3 4TQ")
    assert score(row, NOT_MENTIONED).correct
    assert not score(row, "HU3 4TQ").correct


def test_saying_nothing_counts_as_abstaining():
    row = q(category=5, answer="", reference="", evidence=(), decoy="x")
    assert score(row, "").abstained


def test_every_abstention_marker_is_recognised():
    row = q(category=5, answer="", reference="", evidence=(), decoy="x")
    for marker in ABSTENTIONS:
        assert score(row, marker).abstained


# -- auditing the metrics -------------------------------------------------


def test_the_overlap_metrics_punish_a_complete_answer():
    for name, metric in (("f1", token_f1), ("bleu1", bleu1), ("rouge", rouge_l)):
        got = rewards_brevity(
            metric, "It finished on 12 May 2025.", "The contractor was late.", name=name
        )
        assert got.rewards_brevity, name
        assert got.penalty > 0


def test_the_key_check_is_the_control_that_does_not_move():
    got = rewards_brevity(
        lambda p, r: float(fact_in(p, "12 May 2025")),
        "It finished on 12 May 2025.",
        "The contractor was late.",
        name="key",
    )
    assert not got.rewards_brevity
    assert got.penalty == 0.0


def test_brevity_summarises_both_directions():
    assert "rewards brevity" in rewards_brevity(token_f1, "a b c", "d e f").summarise()


def test_abstention_blind_counts_what_the_exclusion_removes(questions):
    got = abstention_blind(questions)
    assert got.excluded == 9
    assert got.scored == 51
    assert 0.0 < got.share < 1.0


def test_abstention_blind_counts_inventions(questions):
    adversarial = [row for row in questions if row.adversarial]
    scores = [score(row, row.decoy) for row in adversarial]
    got = abstention_blind(questions, scores)
    assert got.inventions == len(adversarial)
    assert got.invention_rate == 1.0


def test_abstention_blind_reports_no_inventions_when_every_arm_abstains(questions):
    scores = [score(row, NOT_MENTIONED) for row in questions if row.adversarial]
    assert abstention_blind(questions, scores).inventions == 0


# -- the LoCoMo reader ----------------------------------------------------


def test_a_missing_locomo_file_is_refused_with_the_licence_in_the_message(tmp_path):
    with pytest.raises(ConfigError) as caught:
        read_locomo(tmp_path / "nope.json")
    assert "CC BY-NC" in str(caught.value)


def test_locomo_available_is_false_for_a_missing_file(tmp_path):
    assert not locomo_available(tmp_path / "nope.json")


def test_locomo_available_is_false_for_an_empty_file(tmp_path):
    empty = tmp_path / "locomo10.json"
    empty.write_text("")
    assert not locomo_available(empty)


def test_the_reader_turns_a_locomo_shaped_file_into_this_modules_types(tmp_path):
    # The shape, not the content: LoCoMo is CC BY-NC and none of it is here.
    payload = [
        {
            "sample_id": "conv-x",
            "conversation": {
                "speaker_a": "Ann",
                "speaker_b": "Bo",
                "session_1_date_time": "1:00 pm on 8 May, 2023",
                "session_1": [
                    {"speaker": "Ann", "dia_id": "D1:1", "text": "I bought a red bicycle."},
                    {"speaker": "Bo", "dia_id": "D1:2", "text": "Good choice."},
                ],
            },
            "qa": [
                {"question": "What colour?", "answer": "red", "evidence": ["D1:1"], "category": 4},
                {
                    "question": "Her postcode?",
                    "adversarial_answer": "AB1 2CD",
                    "evidence": [],
                    "category": 5,
                },
            ],
        }
    ]
    path = tmp_path / "locomo10.json"
    path.write_text(json.dumps(payload))
    transcripts, questions = read_locomo(path)
    assert len(transcripts) == 1 and len(questions) == 2
    assert transcripts[0].speaker_a == "Ann"
    assert len(transcripts[0].turns) == 2


def test_the_reader_takes_the_distractor_from_adversarial_answer(tmp_path):
    # 444 of 446 adversarial rows in the published release have no `answer`
    # field at all, which is why the official harness raises on this category.
    payload = [
        {
            "sample_id": "conv-x",
            "conversation": {
                "speaker_a": "Ann",
                "speaker_b": "Bo",
                "session_1_date_time": "1:00 pm on 8 May, 2023",
                "session_1": [{"speaker": "Ann", "dia_id": "D1:1", "text": "Hello."}],
            },
            "qa": [
                {
                    "question": "Her postcode?",
                    "adversarial_answer": "AB1 2CD",
                    "evidence": [],
                    "category": 5,
                }
            ],
        }
    ]
    path = tmp_path / "locomo10.json"
    path.write_text(json.dumps(payload))
    _, questions = read_locomo(path)
    assert questions[0].decoy == "AB1 2CD"
    assert questions[0].reference == "" and questions[0].answer == ""


def test_tokens_of_is_an_estimate_and_never_zero():
    assert tokens_of("") == 1
    assert tokens_of("a" * 400) > 50
