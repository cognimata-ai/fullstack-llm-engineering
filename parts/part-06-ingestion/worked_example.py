"""Eight messy files, one interface, and the arithmetic that decides when to pay.

Six demonstrations, in the order the chapter makes them:

**The extension is a claim.** A router that dispatches on ``.pdf`` sends an HTML
error page to a PDF parser, which returns zero characters and no exception.

**The cheap rung is usually right.** Five of the eight files here are read
correctly, for nothing, by the free extractor. A pipeline that sends everything
to a vision model is paying 2.4 cents a page to be no more correct.

**Two failures are invisible in the text.** A scanned page returns nothing, which
is obvious. A two-column page returns *every character*, in an order no reader
can follow -- and a character-counting check calls it perfect.

**Escalate to the rung that fixes the failure.** OCR does not fix reading order;
it reads across two columns exactly as a text layer does. A ladder that climbs
one step at a time regardless of *why* it failed pays for that.

**Prove it earns its keep.** A ladder is a claim -- that escalating sometimes
beats always doing the cheap thing and always doing the expensive thing. Both
comparisons are one line of arithmetic and almost nobody runs them.

**Boilerplate is correct extraction of the wrong content.** Running heads and
navigation come out perfectly and are not the document.

Everything is offline and free:

    uv run python parts/part-06-ingestion/worked_example.py

The corpus is generated, deterministically, by ``data/make_fixtures.py``, and
the OCR rung is backed by a **recording** shipped beside the two scans. Both are
labelled as synthetic in their own metadata; see REFERENCES.md.
"""

from __future__ import annotations

import json
from pathlib import Path as FilePath

from fsllm.ingest import (
    VLM_PAGE_USD,
    Document,
    ExtractPolicy,
    LadderRun,
    assess,
    decide,
    default_rungs,
    earns_its_keep,
    ingest,
    run_ladder,
    sniff,
)
from fsllm.ingest import pdf as pdf_rungs
from fsllm.ingest.types import Source

DATA = FilePath(__file__).parent / "data"

CORPUS = (
    "memo.pdf",
    "invoice.pdf",
    "report.pdf",
    "paper-two-column.pdf",
    "receipt-01.pdf",
    "receipt-02.pdf",
    "handbook.docx",
    "article.html",
)


def recordings() -> dict[str, list[str]]:
    """The OCR recordings shipped beside the scans. Not an OCR run; see the docstring."""
    out: dict[str, list[str]] = {}
    for name in ("receipt-01", "receipt-02"):
        payload = json.loads((DATA / f"{name}.ocr.json").read_text(encoding="utf-8"))
        assert payload["recorded"] is True, "a recording that does not say so is a lie"
        out[f"{name}.pdf"] = list(payload["pages"])
    return out


def read(name: str) -> bytes:
    return (DATA / name).read_bytes()


def ladder_run(name: str) -> LadderRun:
    """Climb the ladder for one file, from bytes, exactly as `ingest` does."""
    data = read(name)
    fmt = sniff(name, data)
    return run_ladder(Source(name, data, fmt), default_rungs(fmt, recordings=recordings()))


def ingest_all() -> list[Document]:
    return [ingest(DATA / name, recordings=recordings()) for name in CORPUS]


# --- 1. the extension is a claim --------------------------------------------


def _sniffing() -> None:
    print("1. The extension is a claim; the bytes are evidence\n")
    print(f"   {'file':24} {'extension says':16} {'bytes say'}")
    for name in CORPUS:
        claimed = FilePath(name).suffix.lstrip(".")
        print(f"   {name:24} {claimed:16} {sniff(name, read(name))}")

    # The failure this exists for: a download that 404'd and was saved anyway.
    not_found = b"<!DOCTYPE html><html><body><h1>404 Not Found</h1></body></html>"
    print(f"\n   {'quarterly-report.pdf':24} {'pdf':16} {sniff('quarterly-report.pdf', not_found)}")
    print("\n   Every PDF library in the world reads that file as zero pages of")
    print("   zero characters and raises nothing. Dispatching on the extension")
    print("   is how a corpus acquires a hundred silently empty documents.\n")


# --- 2. what the cheap rung gets right --------------------------------------


def _the_cheap_rung() -> None:
    print("2. The free rung is right most of the time, and says so in numbers\n")
    print(f"   {'file':24} {'chars/pg':>9} {'alpha':>6} {'fn':>5} {'junk':>6} {'cols':>5}  verdict")
    for name in CORPUS:
        run = ladder_run(name)
        first = run.attempts[0]
        quality = first.quality
        if quality is None:
            print(f"   {name:24} {'-':>9}  {first.outcome}")
            continue
        print(
            f"   {name:24} {quality.chars_per_page:>9.0f} {quality.alpha_rate:>6.2f} "
            f"{quality.function_word_rate:>5.2f} {quality.junk_rate:>6.3f} "
            f"{quality.columns:>5}  {first.outcome}"
        )
    print("\n   Five accepted on the first rung, for nothing. The three that were")
    print("   not are the three the rest of this file is about.\n")

    # The threshold that is easiest to get wrong, and most expensive.
    invoice = assess(pdf_rungs.text_layer(read("invoice.pdf")))
    print(f"   The invoice is {invoice.words} words and {invoice.function_word_rate:.0%} of them")
    print("   are common English. It is correctly extracted and it is not prose:")
    print(f"     default policy      -> {decide(invoice).action}")
    print(f"     prose-tuned policy  -> {decide(invoice, ExtractPolicy().prose()).action}")
    print("   A gate tuned on paragraphs escalates every invoice you own, at 2.4")
    print("   cents a page, forever, and nothing anywhere reports it.\n")


# --- 3. the failure you cannot see in the text ------------------------------


def _reading_order() -> None:
    print("3. Every character, in an order nobody can read\n")
    data = read("paper-two-column.pdf")
    naive = pdf_rungs.text_layer(data)
    ordered = pdf_rungs.layout(data)

    body_naive = naive.text()[430:640].replace("\n", " ")
    body_ordered = ordered.text()[430:640].replace("\n", " ")
    print(f"   text layer, naive order:\n     ...{body_naive}...\n")
    print(f"   layout rung, column order:\n     ...{body_ordered}...\n")

    same = sorted(naive.text().split()) == sorted(ordered.text().split())
    print(f"   Same words in both readings: {same}")
    print(f"   Characters: {len(naive.text())} against {len(ordered.text())}")
    for label, reading in (("naive", naive), ("layout", ordered)):
        quality = assess(reading)
        verdict = decide(quality)
        print(
            f"   {label:7} columns={quality.columns} "
            f"interleave={quality.interleave_rate:.2f} -> {verdict.action}"
        )
    print("\n   Nothing was lost. Nothing was mis-decoded. A check that counts")
    print("   characters, or letters, or English words, passes both of these.")
    print("   The only thing that separates them is where the runs were, which")
    print("   is why an extractor has to return positions and not a string.\n")


# --- 4. the ladder ----------------------------------------------------------


def _the_ladder() -> None:
    print("4. The ladder, one document at a time\n")
    for name in CORPUS:
        run = ladder_run(name)
        state = "ok" if run.accepted else "UNRESOLVED"
        print(f"   {name}  ->  {run.rung or '-'} [{state}]  ${run.cost_usd:.4f}")
        for attempt in run.attempts:
            print(f"       {attempt.outcome:15} {attempt.reason[:96]}")
        print()
    print("   Read the receipts' second line. The layout rung is *skipped*, not")
    print("   run and discarded: re-ordering runs cannot help a page that has no")
    print("   runs. The same rule stops the two-column page being sent to OCR,")
    print("   which would have cost money and read across the columns anyway.\n")


# --- 5. does it earn its keep -----------------------------------------------


def _economics() -> None:
    print("5. Does the ladder earn its keep\n")
    runs = [ladder_run(name) for name in CORPUS]
    economics = earns_its_keep(runs, top_cost_per_page=VLM_PAGE_USD)
    pages = sum(max((a.pages for a in run.attempts), default=1) for run in runs)

    print(f"   {'policy':28} {'cost':>9}  correctness")
    print(
        f"   {'cheapest rung only':28} "
        f"${economics.cheapest_only_usd:>8.4f}  "
        f"{economics.cheapest_only_failures} of {economics.documents} wrong"
    )
    print(
        f"   {'top rung on every page':28} "
        f"${economics.top_rung_only_usd:>8.4f}  0 wrong, and {pages} pages paid for"
    )
    print(
        f"   {'the ladder':28} "
        f"${economics.cost_usd:>8.4f}  "
        f"{economics.unresolved} of {economics.documents} wrong"
    )
    print(
        f"\n   escalated {economics.escalations}/{economics.documents} "
        f"({economics.escalation_rate:.0%}), rescued {economics.rescued_by_climbing}, "
        f"wasted {economics.wasted}"
    )
    print(
        f"   worth it: {economics.worth_it}   saved against always-OCR: ${economics.saved_usd:.4f}"
    )

    scale = 10_000 / max(1, pages)
    print("\n   Scaled to ten thousand pages of the same mix:")
    print(f"     always OCR   ${economics.top_rung_only_usd * scale:>9.2f}")
    print(f"     the ladder   ${economics.cost_usd * scale:>9.2f}")
    print("\n   The 'wasted' column is the one to watch. A ladder that escalates")
    print("   and still fails has paid for nothing, and the fix is the threshold")
    print("   that sent it, not another rung.\n")


# --- 6. what a page costs a model -------------------------------------------


def _page_price() -> None:
    print("6. Where 2.4 cents a page comes from\n")
    width, height = 1275, 1650  # US Letter at 150 dpi
    patches = -(-width // 28) * -(-height // 28)
    text_tokens = 2000
    price = 5.00 / 1_000_000
    print(f"   a page at 150 dpi              {width} x {height} px")
    print(f"   visual tokens, 28x28 patches   ceil({width}/28) x ceil({height}/28) = {patches:,}")
    print(f"   text tokens Anthropic bills    1,500-3,000 per page; take {text_tokens:,}")
    print(f"   at Opus 5 input rates          ${(patches + text_tokens) * price:.4f} per page")
    print(f"   the constant this repo uses    ${VLM_PAGE_USD:.4f}")
    print("\n   Nothing on one document. A budget line on a corpus, every time")
    print("   you re-ingest it -- and most pages never needed it.\n")


# --- 7. correct extraction of the wrong content -----------------------------


def _boilerplate() -> None:
    print("7. Extracted perfectly, and not the document\n")
    article = ingest(DATA / "article.html")
    print(f"   {article.source.rsplit('/', 1)[-1]}: {article.meta.get('title', '')!r}")
    for block in article.boilerplate:
        print(f"     dropped [{block.label:6}] {block.text[:64]}")
    print(f"     kept {len(article.text())} characters of article\n")

    report = ingest(DATA / "report.pdf")
    for block in report.boilerplate[:2]:
        print(f"     dropped [p{block.page}] {block.text[:64]}")
    print(f"     kept {len(report.text())} characters across {report.pages} pages\n")
    print("   None of this is an extraction failure. Every character is right.")
    print("   It is furniture, it repeats on every page, and a chunk that is one")
    print("   third running head retrieves for the wrong queries in Part 08.\n")


def main() -> int:
    print("=" * 78)
    print("Ingestion: eight messy files, one interface, and when to pay for OCR")
    print("=" * 78)
    print()
    _sniffing()
    _the_cheap_rung()
    _reading_order()
    _the_ladder()
    _economics()
    _page_price()
    _boilerplate()

    documents = ingest_all()
    unresolved = [d for d in documents if not d.ok]
    print("What ingest() hands to Part 07:\n")
    for document in documents:
        print(f"   {document.summarise()}")
    print(f"\n   {len(documents) - len(unresolved)} of {len(documents)} safe to index.")
    if unresolved:
        for document in unresolved:
            print(f"   quarantined: {document.source.rsplit('/', 1)[-1]}")
    print("   A Document with ok=False is not an exception. It is a document that")
    print("   must not be silently indexed, and deciding what happens to it is a")
    print("   policy call rather than a parsing one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
