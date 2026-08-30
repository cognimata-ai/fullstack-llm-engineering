"""Grader for Exercise 06.

No model, no network, no randomness. Eight committed documents and a price
table, which is why this runs in milliseconds and gives the same verdict
everywhere.

Several tests are named after the specific mistake they catch. The last class
is the one worth reading twice: it checks that you noticed a ladder is a claim
about money, and that the claim can be false.
"""

from __future__ import annotations

import zipfile
from io import BytesIO

import pytest
from fixtures import (
    CORPUS,
    OCR_JUNK,
    PROSE,
    PROSE_POLICY,
    RECEIPT,
    VLM_PAGE_USD,
    Attempt,
    CannotExtract,
    LadderRun,
    Policy,
    Rung,
    always_unavailable,
    blank_reading,
    ocr_reading,
    raw,
    reading_of,
    rungs_for,
    source,
    text_reading,
)

from fsllm.ingest.types import Block, Reading, Source, Span


def ladder(pf, name: str, policy: Policy | None = None) -> LadderRun:
    return pf.run_ladder(source(name), rungs_for(name), policy)


def rung(name: str, *texts: str, cost: float = 0.0, pages: int = 1, **kwargs) -> Rung:
    def extract(item: Source) -> Reading:
        return Reading(tuple(Block(t) for t in texts), pages=pages, rung=name)

    return Rung(name, extract, cost_per_page_usd=cost, **kwargs)


def broken(name: str, *, cost: float = 0.0) -> Rung:
    def extract(item: Source) -> Reading:
        raise CannotExtract(f"{name} cannot read this")

    return Rung(name, extract, cost_per_page_usd=cost)


PDF = Source("doc.pdf", b"%PDF-1.4", "pdf")


# --- sniff ------------------------------------------------------------------


class TestSniff:
    def test_reads_the_corpus_correctly(self, pf) -> None:
        expected = {".pdf": "pdf", ".docx": "docx", ".html": "html"}
        for name in CORPUS:
            suffix = name[name.rfind(".") :]
            assert pf.sniff(name, raw(name)) == expected[suffix], name

    def test_the_extension_does_not_decide(self, pf) -> None:
        """A download that 404'd and was saved anyway. Every PDF library reads
        it as zero pages of zero characters and raises nothing."""
        page = b"<!DOCTYPE html><html><body><h1>404 Not Found</h1></body></html>"
        assert pf.sniff("quarterly-report.pdf", page) == "html"

    def test_a_pdf_called_anything_is_still_a_pdf(self, pf) -> None:
        assert pf.sniff("attachment.bin", raw("memo.pdf")) == "pdf"

    def test_office_formats_are_told_apart_by_their_parts(self, pf) -> None:
        """All three are the same zip container. The archive knows which."""
        assert pf.sniff("mystery.zip", raw("handbook.docx")) == "docx"

    def test_a_zip_that_is_not_office_is_unknown_rather_than_guessed(self, pf) -> None:
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("notes.txt", "hello")
        assert pf.sniff("report.docx", buffer.getvalue()) == "unknown"

    def test_images_are_recognised_by_magic(self, pf) -> None:
        assert pf.sniff("page", raw("receipt-01.png")) == "image"
        assert pf.sniff("scan", b"\xff\xd8\xff\xe0 jpeg") == "image"

    def test_markdown_and_text_are_the_same_bytes(self, pf) -> None:
        """The only place the file name is allowed a vote."""
        assert pf.sniff("notes.md", b"# Title\n\nbody") == "markdown"
        assert pf.sniff("notes.txt", b"# Title\n\nbody") == "text"

    def test_bytes_that_match_nothing_are_unknown(self, pf) -> None:
        assert pf.sniff("thing.dat", bytes(range(256))) == "unknown"


# --- assess -----------------------------------------------------------------


class TestAssess:
    def test_counts_pages_that_produced_nothing(self, pf) -> None:
        """An empty page is the signal. Dropping it hides the scan."""
        quality = pf.assess(Reading((Block(PROSE),), pages=4))
        assert quality.pages == 4
        assert quality.empty_page_rate == pytest.approx(0.75)
        assert quality.chars_per_page == pytest.approx(len(PROSE) / 4)

    def test_measures_a_clean_page(self, pf) -> None:
        quality = pf.assess(text_reading(PROSE))
        assert quality.chars == len(PROSE)
        assert quality.alpha_rate > 0.9
        assert quality.function_word_rate > 0.25
        assert quality.junk_rate == 0.0

    def test_boilerplate_is_not_part_of_the_document(self, pf) -> None:
        with_nav = Reading(
            (Block("Home Blog Support Basket", kind="boilerplate"), Block(PROSE)), pages=1
        )
        assert pf.assess(with_nav).chars == len(PROSE)

    def test_ocr_junk_scores_badly_although_it_looks_like_text(self, pf) -> None:
        quality = pf.assess(text_reading(OCR_JUNK))
        assert quality.chars > 100, "there is plenty of text"
        assert quality.junk_rate > 0.05, "and most of it is not characters a human typed"

    def test_a_rule_of_dashes_is_not_a_lost_word_space(self, pf) -> None:
        """Every receipt has five separator lines. Counting them escalates all of them."""
        assert pf.assess(text_reading(RECEIPT)).long_token_rate == 0.0

    def test_lost_word_spacing_is_caught(self, pf) -> None:
        glued = " ".join(["thequickbrownfoxjumped"] * 8) + " " + PROSE
        assert pf.assess(text_reading(glued)).long_token_rate > 0.05

    def test_columns_come_from_the_geometry(self, pf) -> None:
        quality = pf.assess(reading_of("paper-two-column.pdf"))
        assert quality.columns == 2

    def test_interleaving_is_a_property_of_the_reading_not_the_page(self, pf) -> None:
        """The same page, two rungs: same columns, opposite reading order."""
        naive = pf.assess(reading_of("paper-two-column.pdf"))
        ordered = pf.assess(reading_of("paper-two-column.pdf", rung="layout"))
        assert naive.columns == ordered.columns == 2
        assert naive.interleave_rate > 0.5
        assert ordered.interleave_rate < 0.25

    def test_nothing_was_lost_only_reordered(self, pf) -> None:
        """The failure a text-only check cannot see."""
        naive = reading_of("paper-two-column.pdf").text()
        ordered = reading_of("paper-two-column.pdf", rung="layout").text()
        assert sorted(naive.split()) == sorted(ordered.split())
        assert abs(pf.assess(text_reading(naive)).chars - len(ordered)) <= 2

    def test_no_geometry_is_unknown_rather_than_one_column(self, pf) -> None:
        """Reporting one column would be claiming to have looked."""
        assert pf.assess(text_reading(PROSE)).columns == 0

    def test_a_single_column_page_has_one_column(self, pf) -> None:
        assert pf.assess(reading_of("memo.pdf")).columns == 1

    def test_an_empty_reading_is_not_a_crash(self, pf) -> None:
        quality = pf.assess(blank_reading())
        assert quality.chars == 0
        assert quality.alpha_rate == 0.0


# --- verdict ----------------------------------------------------------------


def codes(verdict) -> set[str]:
    return set(verdict.failed)


class TestVerdict:
    def test_a_clean_document_is_accepted(self, pf) -> None:
        """A gate that always complains gets switched off."""
        for name in ("memo.pdf", "report.pdf", "handbook.docx", "article.html"):
            assert pf.verdict(pf.assess(reading_of(name))).action == "accept", name

    def test_no_text_at_all_is_reported_as_its_own_problem(self, pf) -> None:
        verdict = pf.verdict(pf.assess(blank_reading()))
        assert verdict.action == "escalate"
        assert verdict.failed == ("chars_per_page",), "not every check failing at once"

    def test_a_scan_escalates(self, pf) -> None:
        assert pf.verdict(pf.assess(reading_of("receipt-01.pdf"))).action == "escalate"

    def test_a_bad_ocr_layer_escalates_although_it_has_plenty_of_text(self, pf) -> None:
        quality = pf.assess(reading_of("receipt-02.pdf"))
        assert quality.chars_per_page > 400
        assert pf.verdict(quality).action == "escalate"
        assert "junk_rate" in codes(pf.verdict(quality))

    def test_a_two_column_page_escalates_on_the_order_alone(self, pf) -> None:
        verdict = pf.verdict(pf.assess(reading_of("paper-two-column.pdf")))
        assert codes(verdict) == {"interleave_rate"}, "every text metric is fine"

    def test_the_layout_reading_of_the_same_page_is_accepted(self, pf) -> None:
        assert pf.verdict(pf.assess(reading_of("paper-two-column.pdf", rung="layout"))).ok

    def test_a_number_heavy_document_is_not_garbage(self, pf) -> None:
        """The invoice. It is correctly extracted, and almost none of it is English."""
        quality = pf.assess(reading_of("invoice.pdf"))
        assert quality.function_word_rate < 0.15
        assert quality.words >= Policy().min_words_for_language, "so the check does apply"
        assert pf.verdict(quality).action == "accept"

    def test_a_prose_tuned_gate_escalates_every_invoice(self, pf) -> None:
        """Which is why the threshold is set where a table survives, not where
        prose sits. The escalation this would cause is 2.4 cents a page on
        every invoice in the corpus, forever, and nothing reports it."""
        verdict = pf.verdict(pf.assess(reading_of("invoice.pdf")), PROSE_POLICY)
        assert verdict.action == "escalate"
        assert codes(verdict) == {"function_word_rate"}

    def test_the_language_check_abstains_below_the_word_floor(self, pf) -> None:
        """A rate over twenty-eight tokens is not a measurement."""
        quality = pf.assess(text_reading(RECEIPT))
        assert quality.words < Policy().min_words_for_language
        assert "function_word_rate" not in codes(pf.verdict(quality))
        assert pf.verdict(quality).action == "accept", "a receipt is a correct extraction"

    def test_the_language_check_applies_once_there_are_enough_words(self, pf) -> None:
        gibberish = " ".join(f"zzq{n} xrbt fnly mprk" for n in range(30))
        assert "function_word_rate" in codes(pf.verdict(pf.assess(text_reading(gibberish))))

    def test_interleaving_is_ignored_when_there_is_no_geometry(self, pf) -> None:
        """A gate that reads "I could not look" as "one column" never checked."""
        assert pf.verdict(pf.assess(text_reading(PROSE))).ok

    def test_the_reason_is_a_sentence_not_a_code(self, pf) -> None:
        for reading in (
            blank_reading(),
            reading_of("receipt-02.pdf"),
            reading_of("paper-two-column.pdf"),
            text_reading(PROSE),
        ):
            verdict = pf.verdict(pf.assess(reading))
            assert len(verdict.reason.split()) >= 6, verdict.reason


# --- the ladder -------------------------------------------------------------


class TestLadder:
    def test_a_clean_document_never_leaves_the_free_rung(self, pf) -> None:
        run = ladder(pf, "memo.pdf")
        assert run.accepted and run.cost_usd == 0.0
        assert [a.rung for a in run.attempts] == ["pdf-text-layer"]

    def test_the_two_column_page_is_rescued_by_the_layout_rung(self, pf) -> None:
        run = ladder(pf, "paper-two-column.pdf")
        assert run.accepted and run.rung == "pdf-layout"
        assert run.cost_usd == 0.0, "the rescue was free"

    def test_the_scans_are_rescued_by_ocr_and_it_is_not_free(self, pf) -> None:
        for name in ("receipt-01.pdf", "receipt-02.pdf"):
            run = ladder(pf, name)
            assert run.accepted and run.rung == "ocr-recorded", name
            assert run.cost_usd == pytest.approx(VLM_PAGE_USD), name

    def test_rungs_run_cheapest_first_whatever_order_they_arrive_in(self, pf) -> None:
        run = pf.run_ladder(PDF, [rung("dear", "", cost=1.0), rung("cheap", "", cost=0.0)])
        assert [a.rung for a in run.attempts][:2] == ["cheap", "dear"]

    def test_a_rung_that_cannot_fix_the_failure_is_not_paid_for(self, pf) -> None:
        """OCR does not fix reading order. It reads across two columns too."""
        run = ladder(pf, "receipt-01.pdf")
        skipped = [a for a in run.attempts if a.outcome == "not_applicable"]
        assert [a.rung for a in skipped] == ["pdf-layout"]
        assert all(a.cost_usd == 0.0 for a in skipped)

    def test_a_rung_with_no_claim_always_runs(self, pf) -> None:
        run = pf.run_ladder(PDF, [rung("first", ""), rung("second", PROSE, cost=0.1)])
        assert run.accepted and run.rung == "second"

    def test_an_unavailable_rung_is_recorded_not_skipped_silently(self, pf) -> None:
        absent = Rung("layout-model", lambda s: text_reading(PROSE), available=always_unavailable)
        run = pf.run_ladder(PDF, [absent, rung("fallback", PROSE, cost=0.1)])
        assert run.attempts[0].outcome == "unavailable"
        assert run.attempts[0].cost_usd == 0.0
        assert run.accepted

    def test_the_budget_is_checked_before_the_rung_runs(self, pf) -> None:
        """Reserve, then spend. A budget checked afterwards is a report."""
        run = pf.run_ladder(
            PDF,
            [rung("cheap", ""), rung("ocr", PROSE, cost=10.0)],
            Policy(max_cost_usd=0.05),
        )
        assert run.attempts[-1].outcome == "over_budget"
        assert run.cost_usd == 0.0
        assert not run.accepted

    def test_the_climb_stops_at_the_first_refusal(self, pf) -> None:
        """Every later rung costs at least as much, so there is nothing to try."""
        run = pf.run_ladder(
            PDF,
            [rung("cheap", ""), rung("dear", "", cost=1.0), rung("dearer", PROSE, cost=2.0)],
            Policy(max_cost_usd=0.5),
        )
        assert [a.outcome for a in run.attempts] == ["escalated", "over_budget"]

    def test_a_rung_that_raises_does_not_lose_the_document(self, pf) -> None:
        run = pf.run_ladder(PDF, [broken("crashy"), rung("good", PROSE, cost=0.5)])
        assert run.attempts[0].outcome == "error"
        assert run.accepted and run.rung == "good"

    def test_cost_is_per_page(self, pf) -> None:
        run = pf.run_ladder(PDF, [rung("ocr", "x", cost=VLM_PAGE_USD, pages=4)])
        assert run.cost_usd == pytest.approx(4 * VLM_PAGE_USD)

    def test_when_everything_fails_the_best_attempt_comes_back_marked(self, pf) -> None:
        """Raising loses the document; returning quietly poisons the index."""
        run = pf.run_ladder(PDF, [rung("thin", "abc"), rung("thinner", "", cost=0.1)])
        assert not run.accepted
        assert run.reading is not None and run.reading.rung == "thin"

    def test_every_rung_considered_is_recorded(self, pf) -> None:
        """A log of only what ran cannot answer 'why did this cost four cents'."""
        run = ladder(pf, "receipt-02.pdf")
        assert [a.rung for a in run.attempts] == ["pdf-text-layer", "pdf-layout", "ocr-recorded"]

    def test_the_quality_that_decided_is_kept_on_the_attempt(self, pf) -> None:
        run = ladder(pf, "memo.pdf")
        assert run.attempts[0].quality is not None
        assert run.attempts[0].quality.chars_per_page > 500


# --- does it earn its keep --------------------------------------------------


class TestEarnsItsKeep:
    def corpus(self, pf) -> list[LadderRun]:
        return [ladder(pf, name) for name in CORPUS]

    def test_the_whole_corpus_is_read(self, pf) -> None:
        economics = pf.earns_its_keep(self.corpus(pf), top_cost_per_page=VLM_PAGE_USD)
        assert economics.documents == 8
        assert economics.unresolved == 0

    def test_three_documents_needed_the_ladder(self, pf) -> None:
        economics = pf.earns_its_keep(self.corpus(pf), top_cost_per_page=VLM_PAGE_USD)
        assert economics.escalations == 3
        assert economics.cheapest_only_failures == 3
        assert economics.rescued_by_climbing == 3

    def test_nothing_was_escalated_for_nothing(self, pf) -> None:
        assert pf.earns_its_keep(self.corpus(pf), top_cost_per_page=VLM_PAGE_USD).wasted == 0

    def test_only_the_two_scans_cost_money(self, pf) -> None:
        economics = pf.earns_its_keep(self.corpus(pf), top_cost_per_page=VLM_PAGE_USD)
        assert economics.cost_usd == pytest.approx(2 * VLM_PAGE_USD)
        assert economics.cheapest_only_usd == 0.0

    def test_the_top_rung_is_priced_over_every_page_not_every_document(self, pf) -> None:
        """The four-page report is four pages of OCR nobody needed."""
        economics = pf.earns_its_keep(self.corpus(pf), top_cost_per_page=VLM_PAGE_USD)
        assert economics.top_rung_only_usd == pytest.approx(11 * VLM_PAGE_USD)

    def test_the_verdict_is_that_it_paid(self, pf) -> None:
        economics = pf.earns_its_keep(self.corpus(pf), top_cost_per_page=VLM_PAGE_USD)
        assert economics.worth_it
        assert economics.saved_usd == pytest.approx(9 * VLM_PAGE_USD)

    def test_a_ladder_that_rescues_nothing_is_not_worth_having(self, pf) -> None:
        clean = [pf.run_ladder(PDF, [rung("text", PROSE)]) for _ in range(4)]
        assert not pf.earns_its_keep(clean, top_cost_per_page=VLM_PAGE_USD).worth_it

    def test_an_escalation_that_fixes_nothing_is_waste_not_saving(self, pf) -> None:
        futile = [pf.run_ladder(PDF, [rung("text", ""), rung("ocr", "", cost=0.024)])]
        economics = pf.earns_its_keep(futile, top_cost_per_page=0.024)
        assert economics.wasted == 1
        assert economics.saved_usd == pytest.approx(0.0)
        assert not economics.worth_it


# --- the two halves, together -----------------------------------------------


class TestTheLadderIsAClaim:
    """A fallback ladder asserts that escalating sometimes beats always doing
    the cheap thing and always doing the expensive thing. Both halves of that
    are one line of arithmetic, and almost nobody runs either."""

    def test_the_free_path_alone_would_be_wrong_three_times_in_eight(self, pf) -> None:
        wrong = [name for name in CORPUS if not pf.verdict(pf.assess(reading_of(name))).ok]
        assert sorted(wrong) == [
            "paper-two-column.pdf",
            "receipt-01.pdf",
            "receipt-02.pdf",
        ]

    def test_paying_for_ocr_everywhere_would_cost_five_times_as_much(self, pf) -> None:
        economics = pf.earns_its_keep(
            [ladder(pf, name) for name in CORPUS], top_cost_per_page=VLM_PAGE_USD
        )
        assert economics.top_rung_only_usd > 5 * economics.cost_usd

    def test_and_ocr_would_not_have_fixed_the_two_column_page_anyway(self, pf) -> None:
        """It reads across columns exactly as a text layer does. The rung that
        fixes reading order is the free one."""
        run = ladder(pf, "paper-two-column.pdf")
        assert run.rung == "pdf-layout"
        assert all(a.rung != "ocr-recorded" or a.outcome != "accepted" for a in run.attempts)

    def test_the_gate_is_what_makes_the_ladder_possible(self, pf) -> None:
        """Every rung is judged by the same function, because an extractor
        cannot judge its own output -- the two-column reading looks perfect
        from inside the extractor that produced it."""
        for name in CORPUS:
            run = ladder(pf, name)
            for attempt in run.attempts:
                if attempt.outcome == "accepted":
                    assert pf.verdict(attempt.quality).ok, name

    def test_a_document_that_cannot_be_read_is_marked_rather_than_dropped(self, pf) -> None:
        run = pf.run_ladder(PDF, [rung("only", "x" * 30)])
        assert not run.accepted
        assert run.reading is not None, "the text still comes back; the verdict travels with it"


@pytest.mark.parametrize("name", ["sniff", "assess", "verdict", "run_ladder", "earns_its_keep"])
def test_nothing_is_left_unimplemented(pf, name: str) -> None:
    import inspect

    assert "NotImplementedError" not in inspect.getsource(getattr(pf, name)), f"{name} is a stub"


def test_the_corpus_is_the_one_the_chapter_measures() -> None:
    """Guards every number above against a fixture edit."""
    assert len(CORPUS) == 8
    assert reading_of("report.pdf").pages == 4
    assert reading_of("receipt-01.pdf").text().strip() == ""
    assert "ORD-4417" in ocr_reading("receipt-01.pdf").text()
    assert sum(1 for name in CORPUS if name.endswith(".pdf")) == 6
    assert isinstance(Attempt("x", "accepted").cost_usd, float)
    assert Span(1, 0.0, 0.0, "x").page == 1
