"""Citations: producing them for free, and checking the ones you did not."""

from __future__ import annotations

import pytest

from fsllm.chunk import Chunk
from fsllm.cite import (
    CitationReport,
    CitingReader,
    Claim,
    checkable_items,
    parse_citations,
    split_labelled,
    verify,
)
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.rag import assemble

RETURNS = "A customer may return any unused item within thirty days of delivery."
BUSINESS = "Business accounts have 60 days to return an unused item."
FEES = "The restocking fee is 12.50 pounds and Northgate waives it on a picking error."


def chunk(text: str, doc: str) -> Chunk:
    return Chunk(text=text, doc_id=doc, start=0, end=len(text), ordinal=0)


def context(*pairs: tuple[str, str]) -> object:
    hits = [Hit(chunk(text, doc), 1.0 - n / 10, n) for n, (text, doc) in enumerate(pairs)]
    return assemble(hits, budget_chars=6000)


CTX = context((RETURNS, "returns"), (BUSINESS, "business"), (FEES, "fees"))


# --- parsing ------------------------------------------------------------------


def test_markers_are_read_per_sentence() -> None:
    parsed = parse_citations("The window is 30 days [1]. Business gets 60 [2].")
    assert [markers for _, markers in parsed] == [(1,), (2,)]


def test_a_sentence_may_cite_several_passages() -> None:
    parsed = parse_citations("Both apply [1][3].")
    assert parsed[0][1] == (1, 3)


def test_a_repeated_marker_is_counted_once() -> None:
    assert parse_citations("See [2] and also [2].")[0][1] == (2,)


def test_a_sentence_with_no_marker_has_none() -> None:
    assert parse_citations("It depends.")[0][1] == ()


def test_the_labels_are_recoverable_from_the_assembled_string() -> None:
    """A citing reader must see exactly what a model sees -- the string."""
    found = split_labelled(CTX.text)  # type: ignore[attr-defined]
    assert [marker for marker, _ in found] == [1, 2, 3]
    assert found[1][1] == BUSINESS


def test_a_string_with_no_labels_yields_nothing() -> None:
    assert split_labelled("just some prose.") == []


# --- what is checkable --------------------------------------------------------


def test_marker_digits_are_not_read_as_claims() -> None:
    """`[2]` is a digit. Treat it as a claim and every cited sentence verifies."""
    assert checkable_items("The window is 30 days [2].") == ["30"]


def test_figures_and_names_are_checkable() -> None:
    assert checkable_items("Pay 12.50 to Northgate.") == ["12.50", "Northgate"]


def test_a_sentence_opener_is_not_a_name() -> None:
    assert checkable_items("The fee applies.") == []


def test_a_claim_is_counted_once_however_written() -> None:
    assert checkable_items("It is 15.00 pounds, that is £15.00.") == ["15.00"]


def test_a_figure_keeps_the_unit_stuck_to_it() -> None:
    """Extracting `5` out of `5m` makes the claim unfindable in its own source.

    `fact_in` matches on token boundaries, so a bare `5` is never found in a
    passage that says `5m`, and the answer's own sentence reports as
    unsupported. A claim has to be extracted in the shape it is looked for.
    """
    assert checkable_items("The Cable 5m has a 2-year warranty at 4K.") == [
        "5m",
        "2-year",
        "4K",
        "Cable",
    ]
    assert checkable_items("It sells for 17.49 pounds.") == ["17.49"]


# --- verification -------------------------------------------------------------


def test_a_correct_citation_verifies() -> None:
    report = verify("Business accounts have 60 days [2].", CTX.passages)  # type: ignore[attr-defined]
    assert report.verified == 1
    assert report.precision == 1.0
    assert report.misattributed == ()


def test_a_figure_lifted_from_another_passage_is_misattributed() -> None:
    """The failure a whole-prompt groundedness check scores as correct.

    60 is in the prompt, so Part 09's `supported` passes it. It is not in
    passage 1, which is what the answer claimed.
    """
    report = verify("Business accounts have 60 days [1].", CTX.passages)  # type: ignore[attr-defined]
    assert report.misattributed == ("60",)
    assert report.unsupported == ()
    assert report.verified == 0


def test_a_fabricated_figure_is_unsupported() -> None:
    report = verify("The window is 45 days [1].", CTX.passages)  # type: ignore[attr-defined]
    assert report.unsupported == ("45",)
    assert report.misattributed == ()


def test_a_marker_pointing_at_nothing_is_dangling() -> None:
    report = verify("The fee is 12.50 [9].", CTX.passages)  # type: ignore[attr-defined]
    assert report.dangling == (9,)
    assert report.verified == 0


def test_a_marker_is_one_based() -> None:
    """`[1]` is the first passage, matching what assemble() writes."""
    report = verify("A customer has thirty days [1].", CTX.passages)  # type: ignore[attr-defined]
    assert report.dangling == ()
    assert report.claims[0].markers == (1,)


def test_citing_several_passages_needs_only_one_to_support_it() -> None:
    report = verify("Business accounts have 60 days [1][2].", CTX.passages)  # type: ignore[attr-defined]
    assert report.verified == 1


def test_an_uncited_claim_is_counted_but_not_verified() -> None:
    report = verify("The fee is 12.50 pounds.", CTX.passages)  # type: ignore[attr-defined]
    assert report.checked == 1
    assert report.cited == 0
    assert report.coverage == 0.0
    assert report.verified == 0


def test_a_sentence_with_nothing_checkable_is_not_verified() -> None:
    """Unchecked is not verified. `checked` is where that shows up."""
    report = verify("It depends on the courier [1].", CTX.passages)  # type: ignore[attr-defined]
    assert report.checked == 0
    assert report.verified == 0
    assert report.precision == 0.0


def test_coverage_and_precision_are_different_questions() -> None:
    answer = "Business accounts have 60 days [1]. The fee is 12.50 pounds [3]."
    report = verify(answer, CTX.passages)  # type: ignore[attr-defined]
    assert report.coverage == 1.0  # both cited
    assert report.precision == 0.5  # one of them wrongly


def test_an_empty_answer_does_not_divide_by_zero() -> None:
    report = verify("", CTX.passages)  # type: ignore[attr-defined]
    assert report.precision == 0.0
    assert report.coverage == 0.0


def test_the_summary_says_all_four_numbers() -> None:
    report = verify("Business accounts have 60 days [1].", CTX.passages)  # type: ignore[attr-defined]
    text = report.summarise()
    assert "verified" in text and "misattributed" in text and "coverage" in text


def test_a_report_is_a_plain_dataclass() -> None:
    claim = Claim(
        text="x", markers=(1,), checkable=("30",), supported=("30",), elsewhere=(), missing=()
    )
    assert claim.verified is True
    assert CitationReport(claims=(claim,), dangling=(), passages=1).precision == 1.0


# --- the citing reader --------------------------------------------------------


def test_the_reader_cites_the_passage_it_took_the_sentence_from() -> None:
    answer = CitingReader().read("How long do business accounts have?", CTX.text)  # type: ignore[attr-defined]
    assert answer.endswith("[2]")
    assert "60 days" in answer


def test_the_reader_verifies_perfectly_against_its_own_context() -> None:
    """The floor. A citing model below this is failing at the easy part."""
    answer = CitingReader().read("What is the restocking fee?", CTX.text)  # type: ignore[attr-defined]
    report = verify(answer, CTX.passages)  # type: ignore[attr-defined]
    assert report.precision == 1.0
    assert report.dangling == ()


def test_the_reader_admits_it_when_nothing_matches() -> None:
    assert CitingReader().read("capital of Peru", CTX.text) == "I don't know."  # type: ignore[attr-defined]


def test_the_reader_never_cites_a_heading() -> None:
    """Same rule as Part 09: a candidate must end in terminal punctuation."""
    headed = context(("Returns policy\n\nA customer has thirty days.", "returns"))
    answer = CitingReader().read("returns policy", headed.text)  # type: ignore[attr-defined]
    assert "Returns policy" not in answer or answer.startswith("A customer")


def test_the_reader_is_deterministic() -> None:
    reader = CitingReader()
    first = reader.read("restocking fee", CTX.text)  # type: ignore[attr-defined]
    assert first == reader.read("restocking fee", CTX.text)  # type: ignore[attr-defined]


def test_reading_an_empty_context_is_an_admission_not_a_crash() -> None:
    assert CitingReader().read("anything", "") == "I don't know."


def test_a_reader_needs_labels_to_cite() -> None:
    """Unlabelled text has no passage numbers, so there is nothing to cite."""
    assert CitingReader().read("thirty days", RETURNS) == "I don't know."


def test_the_protocol_shape_is_the_plain_reader() -> None:
    from fsllm.rag import Reader

    assert isinstance(CitingReader(), Reader)


def test_config_error_is_importable_for_the_module() -> None:
    with pytest.raises(ConfigError):
        raise ConfigError("shape check")
