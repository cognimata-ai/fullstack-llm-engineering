"""Turning messy sources into clean text, and knowing when it went wrong.

Everything here is offline and deterministic. The PDFs are built in this file
rather than loaded from the part's fixtures, so the parser is exercised against
bytes the part's generator did not produce and the library keeps no dependency
on curriculum content.
"""

from __future__ import annotations

import json
import re
import zipfile
import zlib
from io import BytesIO

import pytest

from fsllm.errors import ConfigError, ExtractError
from fsllm.ingest import (
    Block,
    ExtractPolicy,
    Reading,
    Rung,
    Source,
    Span,
    assess,
    columns_of,
    decide,
    default_rungs,
    docling_available,
    earns_its_keep,
    group_lines,
    ingest,
    interleave_of,
    markup,
    ooxml,
    pdf,
    recorded_ocr,
    run_ladder,
    sniff,
    transcriber_ocr,
    why,
)

PROSE = (
    "The returns desk should handle a customer who asks to send an item back "
    "within thirty days of delivery, and the thirty days run from the delivery "
    "scan rather than from the order date. A refund above two hundred pounds "
    "has to be approved by a supervisor before it is issued to the customer."
)


# --- building documents to read ---------------------------------------------


def make_pdf(pages: list[list[tuple[float, float, str]]], *, invisible: bool = False) -> bytes:
    """A minimal PDF carrying positioned text. One font, one content stream per page."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    objects.extend([b"", b""])  # 1 catalogue, 2 page tree
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids: list[int] = []
    for lines in pages:
        stream = bytearray()
        for x, y, text in lines:
            stream += b"BT\n"
            if invisible:
                stream += b"3 Tr\n"
            stream += b"/F1 10 Tf\n"
            stream += f"1 0 0 1 {x:g} {y:g} Tm\n".encode()
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream += b"(" + escaped.encode("latin-1") + b") Tj\nET\n"
        payload = zlib.compress(bytes(stream), 9)
        content = add(
            b"<< /Filter /FlateDecode /Length "
            + str(len(payload)).encode()
            + b" >>\nstream\n"
            + payload
            + b"\nendstream"
        )
        kids.append(
            add(
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources "
                b"<< /Font << /F1 "
                + f"{font} 0 R".encode()
                + b" >> >> /Contents "
                + f"{content} 0 R".encode()
                + b" >>"
            )
        )
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = (
        b"<< /Type /Pages /Kids ["
        + b" ".join(f"{k} 0 R".encode() for k in kids)
        + b"] /Count "
        + str(len(kids)).encode()
        + b" >>"
    )
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root 1 0 R >>\n"
    out += f"startxref\n{start}\n%%EOF\n".encode()
    return bytes(out)


def one_column(text: str = PROSE) -> bytes:
    words = text.split()
    lines = [" ".join(words[i : i + 9]) for i in range(0, len(words), 9)]
    return make_pdf([[(56.0, 760.0 - 13 * i, line) for i, line in enumerate(lines)]])


def two_column(text: str = PROSE) -> bytes:
    words = text.split()
    half = len(words) // 2
    left = [" ".join(words[i : i + 6]) for i in range(0, half, 6)]
    right = [" ".join(words[i : i + 6]) for i in range(half, len(words), 6)]
    placed = [(56.0, 700.0 - 12 * i, line) for i, line in enumerate(left)]
    placed += [(330.0, 700.0 - 12 * i, line) for i, line in enumerate(right)]
    return make_pdf([placed])


def make_docx(paragraphs: list[tuple[str, str]]) -> bytes:
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(
        f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
        f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
        for style, text in paragraphs
    )
    document = f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>'
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", document)
    return buffer.getvalue()


def make_xlsx(rows: list[list[str]]) -> bytes:
    S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    cells = "".join(
        "<row>" + "".join(f"<c><v>{value}</v></c>" for value in row) + "</row>" for row in rows
    )
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{S}"><sheetData>{cells}</sheetData></worksheet>',
        )
    return buffer.getvalue()


def make_pptx(slides: list[list[str]]) -> bytes:
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        for number, texts in enumerate(slides, start=1):
            body = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in texts)
            archive.writestr(f"ppt/slides/slide{number}.xml", f'<sld xmlns:a="{A}">{body}</sld>')
    return buffer.getvalue()


def reading(*texts: str, pages: int = 1) -> Reading:
    return Reading(tuple(Block(t) for t in texts), pages=pages)


# --- sniffing ---------------------------------------------------------------


class TestSniff:
    def test_a_pdf_is_a_pdf(self) -> None:
        assert sniff("anything.bin", one_column()) == "pdf"

    def test_the_extension_does_not_decide(self) -> None:
        """A download that 404'd and was saved anyway. Every PDF library returns nothing."""
        assert sniff("report.pdf", b"<!DOCTYPE html><html><body>Not found</body></html>") == "html"

    def test_an_office_archive_is_identified_by_its_parts(self) -> None:
        payload = make_docx([("Normal", "hello")])
        assert sniff("mystery.zip", payload) == "docx"
        assert sniff("also-wrong.docx", make_xlsx([["1"]])) == "xlsx"
        assert sniff("deck.bin", make_pptx([["hello"]])) == "pptx"

    def test_a_zip_that_is_not_office_is_unknown_rather_than_guessed(self) -> None:
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("notes.txt", "hello")
        assert sniff("archive.docx", buffer.getvalue()) == "unknown"

    def test_images_by_magic(self) -> None:
        assert sniff("scan", b"\x89PNG\r\n\x1a\nrest") == "image"
        assert sniff("scan", b"\xff\xd8\xff\xe0rest") == "image"

    def test_markdown_and_text_differ_only_by_name(self) -> None:
        assert sniff("notes.md", b"# Title\n\nbody") == "markdown"
        assert sniff("notes.txt", b"# Title\n\nbody") == "text"

    def test_binary_that_matches_nothing_is_unknown(self) -> None:
        assert sniff("thing.dat", bytes(range(256))) == "unknown"


# --- the PDF reader ---------------------------------------------------------


class TestPdfReader:
    def test_reads_positioned_runs(self) -> None:
        spans, pages = pdf.read_spans(one_column())
        assert pages == 1
        assert spans and all(s.page == 1 for s in spans)
        assert spans[0].x == 56.0

    def test_refuses_bytes_that_are_not_a_pdf(self) -> None:
        with pytest.raises(ExtractError):
            pdf.read_spans(b"<html></html>")

    def test_counts_every_page_including_empty_ones(self) -> None:
        """An empty page is the signal. Dropping it hides the scan."""
        data = make_pdf([[(56.0, 700.0, "page one")], []])
        _, pages = pdf.read_spans(data)
        assert pages == 2

    def test_an_invisible_text_layer_is_flagged(self) -> None:
        """Render mode 3 is how OCR-over-scan PDFs carry searchable text."""
        spans, _ = pdf.read_spans(
            one_column_invisible := make_pdf([[(56.0, 700.0, "scanned text")]], invisible=True)
        )
        assert all(s.invisible for s in spans)
        assert pdf.visible_ratio(one_column_invisible) == 0.0

    def test_a_clean_page_reads_correctly(self) -> None:
        text = pdf.text_layer(one_column()).text()
        assert "thirty days of delivery" in text

    def test_running_heads_are_marked_boilerplate_not_deleted(self) -> None:
        pages = [
            [
                (56.0, 800.0, "Northgate Electronics -- internal"),
                *[
                    (56.0, 700.0 - 13 * i, f"Section {n} line {i} discusses the numbers.")
                    for i in range(6)
                ],
                (56.0, 40.0, f"Page {n} of 4"),
            ]
            for n in range(1, 5)
        ]
        read = pdf.text_layer(make_pdf(pages))
        kinds = {b.text: b.kind for b in read.blocks}
        assert kinds["Northgate Electronics -- internal"] == "boilerplate"
        assert kinds["Page 1 of 4"] == "boilerplate", "digits should normalise before comparing"
        assert "Northgate Electronics -- internal" not in read.text()
        assert any(b.kind == "boilerplate" for b in read.blocks), "kept, not discarded"


class TestReadingOrder:
    def test_the_naive_rung_interleaves_two_columns(self) -> None:
        quality = assess(pdf.text_layer(two_column()))
        assert quality.columns == 2
        assert quality.interleave_rate > 0.5

    def test_the_layout_rung_does_not(self) -> None:
        quality = assess(pdf.layout(two_column()))
        assert quality.columns == 2, "the page still has two columns"
        assert quality.interleave_rate < 0.25, "the reading no longer crosses between them"

    def test_both_rungs_recover_the_same_characters(self) -> None:
        """The failure is order, not loss. A character check cannot see it."""
        naive = pdf.text_layer(two_column()).text()
        ordered = pdf.layout(two_column()).text()
        assert abs(len(naive) - len(ordered)) <= 2
        assert sorted(naive.split()) == sorted(ordered.split())

    def test_the_gate_escalates_one_and_accepts_the_other(self) -> None:
        assert decide(assess(pdf.text_layer(two_column()))).action == "escalate"
        assert decide(assess(pdf.layout(two_column()))).action == "accept"

    def test_a_single_column_page_is_left_alone(self) -> None:
        assert assess(pdf.layout(one_column())).columns == 1


class TestColumnDetection:
    def _spans(self, placed: list[tuple[float, float, str]]) -> list[list[Span]]:
        spans = [Span(1, x, y, text) for x, y, text in placed]
        return group_lines(spans, page=1)

    def test_a_table_is_not_two_columns(self) -> None:
        """Cells cluster left and right at the same heights, exactly like columns."""
        placed: list[tuple[float, float, str]] = []
        for row in range(6):
            y = 700.0 - 14 * row
            placed += [(56.0, y, "SKU-2201"), (300.0, y, "89.99"), (400.0, y, "1")]
        assert columns_of(self._spans(placed))[0] == 1

    def test_a_totals_block_is_not_a_second_column(self) -> None:
        """It sits far right on rows nothing else occupies."""
        placed = [(56.0, 700.0 - 14 * i, "A line of ordinary running prose here") for i in range(8)]
        placed += [(400.0, 560.0 - 14 * i, "Total due and then some more text") for i in range(3)]
        assert columns_of(self._spans(placed))[0] == 1

    def test_prose_in_two_columns_is_two_columns(self) -> None:
        placed: list[tuple[float, float, str]] = []
        for row in range(10):
            y = 700.0 - 12 * row
            placed += [
                (56.0, y, "a line of running prose in the left column"),
                (330.0, y, "a line of running prose in the right column"),
            ]
        columns, gutter = columns_of(self._spans(placed))
        assert columns == 2
        # The gutter is the left edge of the gap: a run at or below it is in the
        # left column, so the left column's own start position is the boundary.
        assert gutter == 56.0

    def test_interleave_is_a_property_of_the_order_not_the_page(self) -> None:
        left = [Span(1, 56.0, 700.0 - 12 * i, "x") for i in range(5)]
        right = [Span(1, 330.0, 700.0 - 12 * i, "y") for i in range(5)]
        crossing = [span for pair in zip(left, right, strict=True) for span in pair]
        assert interleave_of(crossing, gutter=200.0) == 1.0
        assert interleave_of([*left, *right], gutter=200.0) < 0.2


# --- the quality gate -------------------------------------------------------


class TestQuality:
    def test_a_page_with_no_text_escalates(self) -> None:
        verdict = decide(assess(Reading((), pages=1)))
        assert verdict.action == "escalate"
        assert "image" in verdict.reason

    def test_clean_prose_is_accepted(self) -> None:
        assert decide(assess(reading(PROSE))).action == "accept"

    def test_ocr_junk_is_caught_even_though_it_looks_like_text(self) -> None:
        junk = "N0RTHGATE ELECTR0NlCS ~~~~~~ T0TAL |85,38 ~~~~~~ |||| CA5H 30,00 ~~~~~~"
        assert "junk_rate" in decide(assess(reading(junk * 6))).failed

    def test_a_rule_of_dashes_is_not_a_lost_word_space(self) -> None:
        """Twenty-eight dashes is a separator, and every receipt has five of them."""
        receipt = "TOTAL 185.38\n" + "-" * 28 + "\nCARD 4417\n" + "-" * 28
        assert assess(reading(receipt)).long_token_rate == 0.0

    def test_the_language_check_abstains_on_too_few_words(self) -> None:
        """A rate over twenty-eight tokens is not a measurement."""
        receipt = reading("NORTHGATE ELECTRONICS\nTOTAL 185.38\nCARD 4417\nAUTH 083112")
        assert assess(receipt).words < ExtractPolicy().min_words_for_language
        assert "function_word_rate" not in decide(assess(receipt)).failed

    def test_the_language_check_applies_once_there_are_enough_words(self) -> None:
        gibberish = " ".join(f"zzq{n} xrbt fnly" for n in range(40))
        assert "function_word_rate" in decide(assess(reading(gibberish))).failed

    def test_a_number_heavy_document_is_not_garbage(self) -> None:
        """The invoice. A gate tuned to prose escalates every one of them."""
        invoice = reading(
            "INVOICE INV-90114 Order ORD-4417 Issued 2026-08-11\n"
            "SKU-2201 USB-C dock 1 89.99 89.99\nSKU-1140 Monitor arm 1 54.50 54.50\n"
            "SKU-0907 HDMI cable 2 9.99 19.98\nSubtotal 164.47 VAT at 20% 32.89 Total due 197.36\n"
            "Payment by bank transfer to 20-45-11, quoting the invoice number above."
        )
        assert decide(assess(invoice)).action == "accept"
        assert decide(assess(invoice), ExtractPolicy().prose()).action == "escalate"

    def test_boilerplate_is_excluded_from_the_measurement(self) -> None:
        with_nav = Reading(
            (Block("Home Blog Support Basket", kind="boilerplate"), Block(PROSE)), pages=1
        )
        assert assess(with_nav).chars == len(PROSE)

    def test_the_score_ranks_two_readings_of_the_same_file(self) -> None:
        assert assess(pdf.layout(two_column())).score > assess(pdf.text_layer(two_column())).score

    def test_no_geometry_reports_unknown_rather_than_one_column(self) -> None:
        assert assess(reading(PROSE)).columns == 0


# --- the ladder -------------------------------------------------------------


def rung(name: str, text: str, *, cost: float = 0.0, **kwargs: object) -> Rung:
    def extract(source: Source) -> Reading:
        return Reading((Block(text),), pages=1, rung=name)

    return Rung(name, extract, cost_per_page_usd=cost, **kwargs)  # type: ignore[arg-type]


def failing(name: str, *, cost: float = 0.0) -> Rung:
    def extract(source: Source) -> Reading:
        raise ExtractError(f"{name} could not read this")

    return Rung(name, extract, cost_per_page_usd=cost)


SOURCE = Source("doc.pdf", b"%PDF-1.4", "pdf")


class TestLadder:
    def test_it_stops_at_the_first_rung_that_passes(self) -> None:
        run = run_ladder(SOURCE, [rung("cheap", PROSE), rung("dear", PROSE, cost=1.0)])
        assert run.accepted and run.rung == "cheap"
        assert [a.rung for a in run.attempts] == ["cheap"]

    def test_it_runs_rungs_cheapest_first_whatever_order_they_arrive_in(self) -> None:
        run = run_ladder(
            SOURCE,
            [rung("dear", "", cost=1.0), rung("cheap", "", cost=0.0)],
        )
        assert [a.rung for a in run.attempts][:2] == ["cheap", "dear"]

    def test_an_unavailable_rung_is_recorded_not_skipped_silently(self) -> None:
        absent = Rung("layout-model", lambda s: reading(PROSE), available=lambda: False)
        run = run_ladder(SOURCE, [absent, rung("fallback", PROSE, cost=0.1)])
        assert run.attempts[0].outcome == "unavailable"
        assert run.accepted

    def test_a_rung_that_cannot_fix_the_failure_is_not_paid_for(self) -> None:
        """OCR does not fix reading order. It reads across two columns too."""
        run = run_ladder(
            SOURCE,
            [
                Rung("text", lambda s: pdf.text_layer(two_column()), cost_per_page_usd=0.0),
                rung("ocr", PROSE, cost=0.024, fixes=("chars_per_page", "junk_rate")),
            ],
        )
        assert run.attempts[1].outcome == "not_applicable"
        assert run.cost_usd == 0.0

    def test_a_rung_that_raises_does_not_lose_the_document(self) -> None:
        run = run_ladder(SOURCE, [failing("broken"), rung("good", PROSE, cost=0.5)])
        assert run.attempts[0].outcome == "error"
        assert run.accepted and run.rung == "good"

    def test_the_budget_is_checked_before_the_rung_runs(self) -> None:
        """Reserve, then spend. A budget checked afterwards is a report."""
        expensive = rung("ocr", PROSE, cost=10.0)
        run = run_ladder(
            SOURCE, [rung("cheap", "", cost=0.0), expensive], ExtractPolicy(max_cost_usd=0.05)
        )
        assert run.attempts[-1].outcome == "over_budget"
        assert run.cost_usd == 0.0
        assert not run.accepted

    def test_when_everything_fails_the_best_attempt_comes_back_marked(self) -> None:
        """Raising loses the document; returning quietly poisons the index."""
        run = run_ladder(SOURCE, [rung("thin", "abc"), rung("thinner", "")])
        assert run.reading is not None
        assert not run.accepted
        assert run.reading.rung == "thin"

    def test_a_rung_that_does_not_handle_the_format_is_never_considered(self) -> None:
        run = run_ladder(SOURCE, [rung("html-only", PROSE, formats=("html",))])
        assert run.attempts == ()

    def test_cost_is_per_page(self) -> None:
        four = Rung("ocr", lambda s: Reading((Block(PROSE),), pages=4), cost_per_page_usd=0.024)
        assert run_ladder(SOURCE, [four]).cost_usd == pytest.approx(0.096)


class TestEconomics:
    def test_the_ladder_beats_both_degenerate_policies(self) -> None:
        clean = [run_ladder(SOURCE, [rung("text", PROSE)]) for _ in range(5)]
        rescued = [
            run_ladder(SOURCE, [rung("text", ""), rung("ocr", PROSE, cost=0.024)]) for _ in range(2)
        ]
        economics = earns_its_keep([*clean, *rescued], top_cost_per_page=0.024)
        assert economics.worth_it
        assert economics.rescued_by_climbing == 2
        assert economics.cost_usd == pytest.approx(0.048)
        assert economics.top_rung_only_usd == pytest.approx(0.168)
        assert economics.saved_usd == pytest.approx(0.12)

    def test_escalations_that_fix_nothing_are_counted_as_waste(self) -> None:
        futile = [run_ladder(SOURCE, [rung("text", ""), rung("ocr", "", cost=0.024)])]
        economics = earns_its_keep(futile, top_cost_per_page=0.024)
        assert economics.wasted == 1
        assert not economics.worth_it, "it spent money and rescued nothing"

    def test_a_ladder_nobody_climbs_is_not_worth_having(self) -> None:
        clean = [run_ladder(SOURCE, [rung("text", PROSE)]) for _ in range(4)]
        assert not earns_its_keep(clean, top_cost_per_page=0.024).worth_it


# --- the OCR rungs ----------------------------------------------------------


class TestOcrRungs:
    def test_a_recording_stands_in_for_an_engine(self) -> None:
        ocr = recorded_ocr({"doc.pdf": ["TOTAL 185.38 " + PROSE]})
        run = run_ladder(SOURCE, [rung("text", ""), ocr])
        assert run.accepted and run.rung == "ocr-recorded"
        assert run.cost_usd == pytest.approx(0.024)

    def test_a_missing_recording_is_an_error_not_an_empty_document(self) -> None:
        run = run_ladder(SOURCE, [recorded_ocr({"other.pdf": ["text"]})])
        assert run.attempts[0].outcome == "error"

    def test_a_transcriber_is_called_per_page(self) -> None:
        seen: list[int] = []

        def transcribe(data: bytes, page: int) -> str:
            seen.append(page)
            return f"page {page}. {PROSE}"

        run = run_ladder(SOURCE, [transcriber_ocr(transcribe, pages=3)])
        assert seen == [1, 2, 3]
        assert run.cost_usd == pytest.approx(0.072)

    def test_docling_is_not_a_dependency_of_this_repository(self) -> None:
        """It brings a deep learning stack; `import fsllm` has to stay free of one."""
        assert docling_available() is False


# --- the other formats ------------------------------------------------------


class TestOoxml:
    def test_docx_headings_come_from_the_style_name(self) -> None:
        read = ooxml.docx(make_docx([("Heading1", "Escalation"), ("Normal", PROSE)]))
        assert [b.kind for b in read.blocks] == ["heading", "paragraph"]

    def test_an_archive_without_the_part_says_so(self) -> None:
        with pytest.raises(ExtractError, match=re.escape("word/document.xml")):
            ooxml.docx(make_xlsx([["1"]]))

    def test_xlsx_rows_become_lines(self) -> None:
        read = ooxml.xlsx(make_xlsx([["a", "b"], ["1", "2"]]))
        assert read.blocks[0].kind == "table"
        assert "a\tb" in read.blocks[0].text

    def test_pptx_counts_a_slide_as_a_page(self) -> None:
        read = ooxml.pptx(make_pptx([["Title one", "body"], ["Title two"]]))
        assert read.pages == 2
        assert read.blocks[0].kind == "heading"

    def test_not_an_office_file_at_all(self) -> None:
        with pytest.raises(ExtractError):
            ooxml.docx(b"%PDF-1.4 not a zip")


class TestMarkup:
    PAGE = (
        b"<html><head><title>Why we changed carrier</title>"
        b"<script>track()</script></head><body>"
        b"<nav><a href='/'>Home</a><a href='/basket'>Basket</a></nav>"
        b"<h1>Why we changed carrier</h1><p>Nine per cent of our contacts were "
        b"customers asking where a parcel was.</p>"
        b"<footer>Northgate Electronics Ltd. VAT 428 7719 03.</footer></body></html>"
    )

    def test_navigation_is_kept_but_excluded_from_the_text(self) -> None:
        read = markup.html(self.PAGE)
        assert "Home" not in read.text()
        assert any(b.kind == "boilerplate" and "Home" in b.text for b in read.blocks)

    def test_scripts_are_gone_entirely(self) -> None:
        assert "track()" not in "".join(b.text for b in markup.html(self.PAGE).blocks)

    def test_the_title_survives_being_inside_a_dropped_head(self) -> None:
        assert markup.html(self.PAGE).meta["title"] == "Why we changed carrier"

    def test_markdown_headings(self) -> None:
        read = markup.markdown(b"# Escalation\n\nAlways escalate when asked.\n\n- one\n- two")
        assert [b.kind for b in read.blocks] == ["heading", "paragraph", "list"]

    def test_plain_text_splits_on_blank_lines(self) -> None:
        assert len(markup.plain(b"one\n\ntwo\n\nthree").blocks) == 3


# --- the front door ---------------------------------------------------------


class TestIngest:
    def test_reads_a_file_and_reports_the_rung(self, tmp_path) -> None:
        path = tmp_path / "memo.pdf"
        path.write_bytes(one_column())
        document = ingest(path)
        assert document.ok and document.format == "pdf"
        assert document.extractor == "pdf-text-layer"
        assert "thirty days" in document.text()

    def test_bytes_can_be_passed_directly(self) -> None:
        assert ingest("memo.pdf", data=one_column()).ok

    def test_a_missing_file_is_an_error_not_an_empty_document(self, tmp_path) -> None:
        with pytest.raises(ExtractError, match="no such file"):
            ingest(tmp_path / "absent.pdf")

    def test_a_url_needs_an_injected_fetcher(self) -> None:
        """A library that reaches the network because a string began with https
        is a library you cannot test offline."""
        with pytest.raises(ConfigError, match="fetch"):
            ingest("https://example.com/report.pdf")

    def test_an_injected_fetcher_is_used(self) -> None:
        calls: list[str] = []

        def fetch(url: str) -> bytes:
            calls.append(url)
            return one_column()

        document = ingest("https://example.com/report.pdf", fetch=fetch)
        assert calls == ["https://example.com/report.pdf"]
        assert document.ok

    def test_the_format_comes_from_the_bytes(self, tmp_path) -> None:
        path = tmp_path / "report.pdf"
        path.write_bytes(b"<!DOCTYPE html><html><body><p>" + PROSE.encode() + b"</p></body></html>")
        document = ingest(path)
        assert document.format == "html"
        assert document.extractor == "html"

    def test_a_document_that_cannot_be_read_is_marked_not_silently_indexed(self) -> None:
        document = ingest("scan.pdf", data=make_pdf([[]]))
        assert not document.ok
        assert "UNRESOLVED" in why(document)

    def test_a_format_with_no_rung_refuses_rather_than_guessing(self) -> None:
        with pytest.raises(ExtractError, match="no rung"):
            ingest("thing.dat", data=bytes(range(256)))

    def test_the_ladder_climbs_and_the_document_records_it(self) -> None:
        document = ingest("paper.pdf", data=two_column())
        assert document.extractor == "pdf-layout"
        assert [a.outcome for a in document.attempts] == ["escalated", "accepted"]

    def test_default_rungs_give_non_pdf_formats_exactly_one(self) -> None:
        """Escalation cannot conjure a word/document.xml."""
        assert len(default_rungs("docx")) == 1
        assert len(default_rungs("pdf")) == 2

    def test_recordings_add_the_top_rung(self) -> None:
        assert [r.name for r in default_rungs("pdf", recordings={"a": ["b"]})][-1] == "ocr-recorded"

    def test_cost_and_provenance_survive_into_the_document(self) -> None:
        document = ingest(
            "scan.pdf", data=make_pdf([[]]), recordings={"scan.pdf": ["TOTAL 185.38 " + PROSE]}
        )
        assert document.ok and document.cost_usd == pytest.approx(0.024)
        assert document.blocks[0].page == 1
        assert json.loads(json.dumps(document.meta)) == document.meta
