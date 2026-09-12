"""The material: where the leak is, what it is worth, and what removing it costs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.contaminate import (
    CANARY_PREFIX,
    LEAKED,
    LEAKS,
    SCOPES,
    AlwaysClean,
    AlwaysLeaked,
    Item,
    LexicalSystem,
    LongestRunDetector,
    NgramDetector,
    Oracle,
    Study,
    canary_in,
    coverage,
    decontaminate,
    detector_baselines,
    inflate,
    load_items,
    longest_run,
    ngrams,
    overlap,
    rank_damage,
    score_detector,
    words,
)
from fsllm.errors import ConfigError
from fsllm.instrument import detectable

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "parts" / "part-24-evaluation-methodology" / "data"
CORPUS = ROOT / "parts" / "part-07-chunking-embeddings" / "data" / "corpus"


@pytest.fixture(scope="module")
def study():
    return Study.from_directory(CORPUS)


@pytest.fixture(scope="module")
def items():
    return load_items(DATA / "leaks.json")


@pytest.fixture(scope="module")
def authored(items):
    return [i for i in items if not i.lid.startswith("frozen-")]


@pytest.fixture(scope="module")
def frozen(items):
    return [i for i in items if i.lid.startswith("frozen-")]


@pytest.fixture(scope="module")
def system(study):
    return LexicalSystem(study)


def item(**kw):
    base = dict(lid="x", question="q", answer="a", leak="clean")
    base.update(kw)
    return Item(**base)


# --- the units ----------------------------------------------------------------


def test_words_are_lowercased_alphanumeric_runs():
    assert words("The VAT number is 428 7719 03.") == [
        "the",
        "vat",
        "number",
        "is",
        "428",
        "7719",
        "03",
    ]


def test_an_ngram_set_is_empty_when_the_text_is_shorter_than_n():
    assert ngrams(["a", "b"], 3) == set()
    assert len(ngrams(["a", "b", "c"], 2)) == 2


def test_an_ngram_needs_a_positive_n():
    with pytest.raises(ValueError, match="n >= 1"):
        ngrams(["a"], 0)


def test_the_four_leak_classes_and_which_two_count_as_leaked():
    assert set(LEAKS) == {"verbatim", "answer-only", "paraphrase", "clean"}
    assert set(LEAKED) == {"verbatim", "answer-only"}


def test_the_three_scopes():
    assert SCOPES == ("prompt", "answer", "both")


def test_an_item_renders_each_scope():
    row = item(question="q", answer="a")
    assert row.text("prompt") == "q"
    assert row.text("answer") == "a"
    assert row.text("both") == "q a"
    with pytest.raises(ValueError, match="scope"):
        row.text("everything")


# --- the corpus ---------------------------------------------------------------


def test_a_study_corpus_needs_documents():
    with pytest.raises(ValueError, match="at least one"):
        Study(documents={})


def test_a_missing_corpus_directory_refuses(tmp_path):
    with pytest.raises(ConfigError, match="no"):
        Study.from_directory(tmp_path)


def test_the_shared_corpus_is_the_fifty_four_documents(study):
    assert len(study.documents) == 54
    assert study.tokens > 5_000


def test_gram_sets_are_computed_once_and_reused(study):
    first = study.grams(8)
    assert study.grams(8) is first


def test_sentences_carry_the_document_they_came_from(study):
    pairs = study.sentences()
    assert pairs
    assert all(name in study.documents for name, _ in pairs)
    assert all(sentence.endswith((".", "!", "?")) for _, sentence in pairs)


# --- overlap ------------------------------------------------------------------


def test_a_verbatim_quotation_has_full_containment(study, authored):
    quoted = next(i for i in authored if i.leak == "verbatim")
    assert overlap(quoted, study, n=8, scope="prompt").containment > 0.0


def test_a_short_question_is_not_testable_and_that_is_not_a_negative(study):
    measured = overlap(item(question="how long?"), study, n=13, scope="prompt")
    assert not measured.testable
    assert measured.containment == 0.0
    assert "too short" in measured.summarise()


def test_longest_run_finds_the_longest_verbatim_stretch(study):
    sentence = "A customer may return any unused item within thirty days of delivery"
    assert longest_run(words(sentence), study) >= 12
    assert longest_run(words("elephants orbit saturn quietly"), study) == 0


def test_longest_run_is_zero_for_nothing():
    assert longest_run([], Study(documents={"d": "text"})) == 0


def test_overlap_refuses_an_unknown_scope(study):
    with pytest.raises(ValueError, match="scope"):
        overlap(item(), study, scope="middle")


# --- the frozen fifty ---------------------------------------------------------


def test_the_published_check_reports_nothing_on_a_wholly_leaked_eval_set(study, frozen):
    assert coverage(frozen, study, n=13, scope="prompt").flagged == 0


def test_and_most_of_it_was_never_testable(study, frozen):
    seen = coverage(frozen, study, n=13, scope="prompt")
    assert seen.abstained >= 40
    assert seen.blind > 0.80


def test_the_same_check_pointed_at_the_answer_flags_nearly_all_of_it(study, frozen):
    assert coverage(frozen, study, n=13, scope="answer").flagged >= 48


def test_a_shorter_n_flags_every_one_of_them(study, frozen):
    assert coverage(frozen, study, n=8, scope="answer").flagged == 50


def test_coverage_needs_items(study):
    with pytest.raises(ValueError, match="no items"):
        coverage([], study)


# --- the detector as a classifier ---------------------------------------------


def test_prompt_scope_detection_misses_half_the_leaks(study, authored):
    for detector in (NgramDetector(13, "prompt"), NgramDetector(8, "prompt")):
        scored = score_detector(detector, authored, study)
        assert scored.false_reject_rate >= 0.5
        assert scored.false_accept_rate == 0.0


def test_answer_scope_detection_at_eight_is_exact_on_this_set(study, authored):
    assert score_detector(NgramDetector(8, "answer"), authored, study).kappa == 1.0


def test_both_scopes_together_is_the_only_setting_that_is_right_either_way(study, authored):
    assert score_detector(NgramDetector(8, "both"), authored, study).kappa == 1.0


def test_the_published_n_is_too_long_for_a_short_gold_answer(study, authored):
    long_n = score_detector(NgramDetector(13, "answer"), authored, study)
    short_n = score_detector(NgramDetector(8, "answer"), authored, study)
    assert long_n.false_reject > short_n.false_reject


def test_too_short_an_n_starts_flagging_a_paraphrase(study, authored):
    assert score_detector(NgramDetector(3, "both"), authored, study).false_accept > 0


def test_the_two_constants_learn_nothing_and_say_so(authored):
    always_clean, always_leaked = detector_baselines(authored)
    assert always_clean.kappa == 0.0 and always_leaked.kappa == 0.0


def test_a_constant_detector_still_answers_every_item(study, authored):
    assert score_detector(AlwaysClean(), authored, study).false_reject == 24
    assert score_detector(AlwaysLeaked(), authored, study).false_accept == 24


def test_the_oracle_is_perfect_because_the_label_is_the_definition(study, items):
    assert score_detector(Oracle(), items, study).kappa == 1.0


def test_a_longest_run_detector_answers_on_an_item_too_short_for_a_gram(study):
    short = item(question="thirty days of delivery for a full refund", leak="verbatim")
    assert not NgramDetector(13, "prompt").flags(short, study)
    assert LongestRunDetector(6, "prompt").flags(short, study)


def test_a_detector_names_itself_by_what_it_does():
    assert NgramDetector(8, "both").name == "8-gram/both"
    assert LongestRunDetector(5, "answer").name == "run>=5/answer"


# --- the leak set ------------------------------------------------------------


def test_a_leak_set_must_declare_its_source(tmp_path):
    path = tmp_path / "l.json"
    path.write_text(json.dumps({"items": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_items(path)


def test_an_unknown_leak_class_is_refused(tmp_path):
    path = tmp_path / "l.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "items": [{"lid": "x", "question": "q", "answer": "a", "leak": "maybe"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="leak class"):
        load_items(path)


def test_the_authored_layer_is_balanced_and_the_derived_one_is_not(authored, frozen):
    assert sum(1 for i in authored if i.contaminated) == len(authored) // 2
    assert all(i.contaminated for i in frozen)


def test_every_fact_appears_in_three_surfaces(authored):
    facts = {i.fact for i in authored if i.fact}
    assert len(facts) == 12
    for fid in facts:
        assert {i.leak for i in authored if i.fact == fid} == {
            "verbatim",
            "answer-only",
            "paraphrase",
        }


# --- what the leak is worth ---------------------------------------------------


def test_a_quoted_question_is_answered_every_time_and_a_reworded_one_never(items, system):
    measured = inflate(items, system.answered, system="lexical")
    assert measured.leaked_score == 1.0
    assert measured.clean_score == 0.0
    assert measured.comparison.significant


def test_answer_side_leakage_buys_a_retrieval_system_almost_nothing(items, system):
    measured = inflate(
        items,
        system.answered,
        system="lexical",
        leaked_class="answer-only",
        clean_class="paraphrase",
    )
    assert measured.gap < 0.2
    assert not measured.comparison.significant


def test_inflation_is_paired_over_facts_present_in_both_surfaces(items, system):
    assert inflate(items, system.answered, system="lexical").facts == 12


def test_inflation_refuses_a_set_with_no_matched_facts(system):
    with pytest.raises(ValueError, match="asked two ways"):
        inflate([item(leak="verbatim", fact="f")], system.answered)


def test_the_lexical_system_returns_nothing_for_a_question_it_cannot_match(system):
    assert system.answer("zzzz qqqq")[1] == ""
    assert not system.answered(item(question="zzzz qqqq", answer="something"))


def test_the_lexical_system_finds_the_document_a_quoted_question_came_from(authored, system):
    quoted = [i for i in authored if i.leak == "verbatim"]
    assert all(system.answer(i.question)[0] == i.document for i in quoted)


# --- taking them out ----------------------------------------------------------


def test_decontamination_reports_both_sides_of_the_bill(study, authored, system):
    cleaned = decontaminate(NgramDetector(3, "both"), authored, study, system.answered)
    assert cleaned.wrongly_removed > 0
    assert cleaned.missed == 0
    assert cleaned.after < cleaned.before


def test_a_perfect_detector_loses_no_clean_item(study, authored, system):
    cleaned = decontaminate(Oracle(), authored, study, system.answered)
    assert cleaned.wrongly_removed == 0 and cleaned.missed == 0


def test_decontamination_lowers_the_headline_it_was_inflating(study, authored, system):
    cleaned = decontaminate(NgramDetector(8, "both"), authored, study, system.answered)
    assert cleaned.correction < 0.0


def test_a_decontaminated_suite_can_lose_the_power_to_conclude(study, authored, system):
    cleaned = decontaminate(NgramDetector(8, "both"), authored, study, system.answered)
    assert detectable(cleaned.after).detectable > detectable(cleaned.before).detectable


def test_decontamination_needs_items(study, system):
    with pytest.raises(ValueError, match="no items"):
        decontaminate(Oracle(), [], study, system.answered)


def test_rank_damage_reports_the_column_that_decides(study, authored, system):
    arms = {
        "lexical": system.answered,
        "constant": lambda i: i.leak == "verbatim",
    }
    damage = rank_damage(NgramDetector(13, "prompt"), authored, study, arms)
    assert damage.arms == ("lexical", "constant")
    assert set(damage.winner_before) <= set(damage.arms)


def test_a_correction_that_moves_both_arms_equally_leaves_the_winner_alone(study, authored):
    arms = {
        "always": lambda i: True,
        "never": lambda i: False,
    }
    damage = rank_damage(NgramDetector(8, "both"), authored, study, arms)
    assert not damage.changed
    assert "the winner held" in damage.summarise()


def test_a_tie_is_reported_as_a_tie_and_not_as_a_change_of_leadership(study, authored):
    arms = {"never-a": lambda i: False, "never-b": lambda i: False}
    damage = rank_damage(NgramDetector(8, "both"), authored, study, arms)
    assert damage.tied_after
    assert set(damage.winner_after) == {"never-a", "never-b"}
    assert not damage.changed
    assert "tie(" in damage.summarise()


def test_a_rank_needs_two_arms(study, authored, system):
    with pytest.raises(ValueError, match="at least two"):
        rank_damage(Oracle(), authored, study, {"only": system.answered})


# --- the canary ---------------------------------------------------------------


def test_the_canary_is_absent_from_the_corpus(study):
    assert canary_in("".join(study.documents.values())) == ()


def test_a_canary_is_found_when_it_is_there():
    found = canary_in(f"some text {CANARY_PREFIX}abc-123 more text")
    assert found == (f"{CANARY_PREFIX}abc-123",)


def test_a_canary_says_nothing_when_it_is_missing():
    assert canary_in("a corpus that was cleaned before training") == ()
