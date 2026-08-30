# Part 06 — references

Source attribution, and what we changed. Licence classes and the full obligation
list live in the root [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

## Adapted here

### `jamwithai/production-agentic-rag-course` — MIT

`src/services/pdf_parser/parser.py`, `src/services/pdf_parser/docling.py`,
`src/services/pdf_parser/factory.py`, `src/schemas/pdf_parser/models.py`

**Licence re-verified 2026-08-30** by reading the repository's `LICENSE`
directly: MIT, © 2025 Jam With AI. The four files above were read on the same
date; what follows describes what they actually contain rather than what the
table of contents predicted they would.

**Taken — the record says which parser produced it.** `PdfContent` carries
`parser_used: ParserType` alongside `raw_text` and `metadata`. That is a small
field and a good decision: an extraction that cannot say how it was produced
cannot be audited, compared or re-run. `Reading.rung`, `Document.extractor` and
the whole `Attempt` log are that idea, extended until it can answer "why did
this document cost four cents".

**Taken — validate before you parse.** `_validate_pdf()` checks the `b"%PDF-"`
header, a file-size limit and a page count before the parser is invoked. The
header check is the seed of `sniff()`, and the two limits are the seed of the
per-document ceiling in `ExtractPolicy.max_cost_usd` — the same instinct, priced
in money rather than megabytes because the expensive rung is the one that bills.

**Taken — OCR is off by default.** `PdfPipelineOptions(do_ocr=False)`, commented
"usually disabled for speed". The observation that OCR is the setting you do not
want on by default is theirs; this part generalises it from a flag into a rung
you climb to when a measurement says so.

**Changed — there is one parser, and no fallback.** `ParserType` is an enum with
a single member, `DOCLING`, and `make_pdf_parser_service()` returns one cached
service. There is nothing to fall back to, so a document Docling reads badly is
a document read badly. The three-rung ladder, its price ordering, and the rule
that a rung is skipped when it cannot fix what actually failed are all ours.

**Changed — it is PDF-only, so it is not a router.** The service exposes
`parse_pdf()` and validates a `%PDF-` header; there is no dispatch on format at
all. The format router over PDF / HTML / DOCX / PPTX / XLSX / image is written
here, which is what the table of contents predicted and what reading the files
confirmed.

**Changed — the significant one: there is no quality gate.** The pipeline calls
`doc.export_to_text()` and returns it. A blank scan, a bad OCR layer and a
two-column page all come back as a successful parse with a `raw_text` field, and
nothing anywhere distinguishes them from the memo. `fsllm.ingest.quality` is the
part of this repository with no counterpart in the source, and it is the part
this chapter is about.

**Changed — failure degrades instead of vanishing.** Their size and page limits
return `None`; a corrupt file raises `PDFParsingException` out of the service.
Ours records an `Attempt` and carries on, because one broken parser is not a
reason to lose a file, and returns the best reading obtained with `ok=False`
attached — so a caller can decide, rather than discovering an empty string three
stages downstream.

**Changed — sections have no page numbers.** `PaperSection` is
`title`/`content`/`level`. `Block` adds `page`, because Part 09 has to cite this
and a chunk that cannot say which page it came from cannot be checked.

**Not taken:** the `async` surface (nothing here needs it), the `arxiv`-specific
schemas, and the `pdfium` dependency for page counting — the page tree gives the
same number without a second parser.

## Read but not copied

All four are **unlicensed** repositories, which is the most restrictive state
and not the least: without a grant, default copyright reserves all rights. Each
was read on 2026-08-30 to establish what the pool does and does not do. Nothing
in this repository derives from any of them.

### `towardsai/ai-tutor-rag-system`

`notebooks/Crawl_a_Website.ipynb` uses Crawl4AI's `AsyncWebCrawler` and
Newspaper4k's `Article`, takes `result.markdown.raw_markdown`, and validates
with `word_count_threshold=50` plus `if result.success`. HTML only.

`notebooks/Firecrawl_Scraping.ipynb` calls a **paid** third-party scraping API
and checks `if not markdown_content: continue`.

Between them they are the pool's whole answer to ingestion quality: *trust the
library*, or *pay a service and trust it*. Neither asks whether the text that
came back is any good, and neither handles a second format.

### `curiousily/AI-Bootcamp`

`nanonets-ocr-s.ipynb` runs `nanonets/Nanonets-OCR-s` — a 7.5B vision-language
model — on every image it is given, unconditionally, at roughly **66 seconds per
page** on a GPU, with no quality metric and no cost tracking.

`MinerU2.5-2509-1.2B.ipynb` runs a layout model that genuinely does the hard
part: headers, body, lists, tables with captions, bounding boxes and rotation
angles. It also runs unconditionally, on an NVIDIA GPU, with no gate and no
measurement.

Both are good *extractors*. Neither contains a *decision*. That is the gap this
part fills, and the 66 seconds is worth keeping in mind: a top rung run on
everything is not only money, it is a corpus you cannot re-ingest in an
afternoon.

## Written here, with nothing to adapt

| Component | Evidence that it had to be |
|---|---|
| **The format router** | Nothing in the pool dispatches on format at all. The one PDF service validates a `%PDF-` header and stops there. |
| **`sniff()` on bytes** | Every source picks its parser from the extension or from the fact that it only handles one format. A failed download saved as `.pdf` is an HTML page that yields zero characters and no exception. |
| **The quality gate** | No source measures its own extraction. Four failure modes, three of which return a successful-looking result. |
| **The geometric signal** | A two-column page yields identical characters, letters and English words to the correct reading. Every text-only check passes both. Nothing in the pool records where a run was found. |
| **Metric abstention** | A function-word rate over twenty-eight tokens is not a measurement. No source has thresholds at all, so none has this problem, and any that adopts thresholds acquires it immediately. |
| **The fallback ladder** | One source has one parser; two run a top-rung model unconditionally. Nothing chooses. |
| **Escalating to the rung that fixes the failure** | OCR does not repair reading order and a layout pass cannot conjure text onto a blank page. Nothing in the pool escalates at all, so nothing has noticed. |
| **`earns_its_keep()`** | A ladder is a claim about money and correctness. Neither degenerate policy is ever priced anywhere in the pool. |
| **The per-page price of a vision rung** | Derived from Anthropic's own patch arithmetic and PDF billing, below. No source quotes a number. |

## Facts verified against primary sources, not memory

Read from Anthropic's vision and PDF-support documentation on 2026-08-30:

- Claude bills images in **28x28 pixel patches**: an image costs
  `ceil(width/28) * ceil(height/28)` visual tokens.
- Resolution tiers: **high-resolution** on Claude 4.7 and later — 2,576 px long
  edge, 4,784 visual tokens; **standard** on everything else — 1,568 px and
  1,568 tokens. Larger images are downscaled before processing, which caps the
  token cost rather than raising it.
- A US Letter page at 150 dpi is 1275x1650 px, so `46 * 59` = **2,714 visual
  tokens**, under both high-resolution limits and therefore not downscaled.
- Sending a **PDF** costs the visual tokens *and* the extracted text: each page
  is converted to an image and its text is extracted alongside, at **1,500-3,000
  text tokens per page**. At Opus 5's $5.00/MTok that is `(2714 + 2000) * 5 /
  1e6` = **$0.0236 per page**, which is where `VLM_PAGE_USD = 0.024` comes from.
- PDF request limits: **32 MB** per request, **600 pages** (100 when the
  request's context window is under 1M tokens).
- Document blocks support `citations: {enabled: true}`, and PDF citations carry
  a `page_location` with 1-indexed start and end page numbers — which is why
  `Block.page` exists now rather than in Part 09.

## Deliberate gaps, recorded rather than papered over

**Docling is not a dependency of this repository.** The table of contents names
it as the free path and it is the right tool for the layout rung — its detector
and TableFormer run on CPU, and with `do_ocr=False` a thirty-page document is
minutes of laptop time and no money. It is wired as `docling_rung()`, imports
lazily, and reports itself unavailable until somebody installs it:

```bash
uv run --with docling python parts/part-06-ingestion/worked_example.py
```

It is not in `pyproject.toml` for three reasons. It brings a deep learning stack
with it, and `import fsllm` has to stay free of one — the same rule that keeps
both provider SDKs out of the import path until their path is selected. CI runs
`uv sync --all-extras`, so an extra is not optional in the place it matters
most. And this part's subject is the router, the gate and the ladder, not the
parser: the seam is what is being taught, and the seam is testable without the
model behind it.

The layout rung shipped here is a gutter heuristic, and the chapter says so. It
gets columns right on the corpus and it does not get tables right; Docling does
both. What the tests verify is that swapping the implementation changes nothing
about the ladder's decisions.

**The default `docling_rung()` conversion path is not exercised by CI.** Its two
lines follow Docling's own documented usage — `DocumentConverter().convert(path)`
then `.document.export_to_markdown()`, read from the project's usage page on
2026-08-30 — and the pipeline options are left to an injected `convert` callable
rather than guessed, because this repository does not ship a configuration for a
library it cannot run. What *is* tested is the seam: an unavailable rung is
skipped and recorded rather than raising.

**There is no live VLM OCR rung, and that is a gap rather than a decision.** The
ToC's third rung is a vision model. Implementing it needs image input on
`llm_call()`, which this harness does not have, and no part of the curriculum
introduces multimodal requests — Part 06 is the only place the ToC mentions
them. Adding a provider surface across three adapters that this part could not
exercise offline would be shipping untested code to make a diagram look
complete, so instead:

- `transcriber_ocr(transcribe)` is the seam, and takes any
  `(bytes, page) -> str`;
- `VLM_PAGE_USD` is derived from the real rates, so the economics are honest
  even though the call is not implemented;
- **the gap is recorded here.** Image input on `llm_call()` is a harness change
  that belongs with the front end in Stage 6, or in a revision of Part 04 where
  the provider adapters are already open. It should not be smuggled into a part
  that cannot test it.

**Relevance-based context eviction stays deferred.** Part 05 deferred it to
Part 07 because it needs embeddings. Nothing here pulls it forward.

## What this part deliberately does not claim

**The corpus is synthetic.** All eight documents are generated by
`data/make_fixtures.py` from text in that file, with the standard library and
nothing else — no office suite, no scanner, no OCR engine — so they are
byte-identical on any machine and re-derivable with no network. `manifest.json`
records a SHA-256 for each and says `"synthetic": true`.

What is fabricated is the *content*. What is not fabricated is everything
measured from it: the character counts, the junk rates, the column detection and
the costs are computed from those exact bytes with the same code the library
ships.

**The scans are rasterised, not scanned.** The two receipts are rendered with a
5x7 bitmap font in the generator, then given a scanner's edge shadow and
seeded speckle. They are photographs of nothing, and they behave exactly as a
photograph does to an extractor: `receipt-01.pdf` has no text layer at all, and
`receipt-02.pdf` carries an invisible one in text render mode 3, which is how
every OCR-over-scan archive in the world is built.

**The OCR rung is a recording.** `receipt-01.ocr.json` and
`receipt-02.ocr.json` contain the text the pages were rasterised *from*, written
down at generation time, and each says `"recorded": true` in its own metadata.
This is the same discipline as Part 03's synthetic eval log and Part 05's
synthetic session: it makes the ladder demonstrable offline, the arithmetic
around it is exact, and no claim is made anywhere that an OCR engine produced
it.

**The PDF reader is a reader, not a library.** It does not resolve a subset
font's encoding through `/Differences` or `/ToUnicode`; it ignores the graphics
matrix, so text placed by `cm` rather than `Tm` lands at the wrong coordinate;
it does not follow nested page trees; and it does not decrypt. Its module
docstring lists all four. Every one of them produces a *measurably* bad reading
rather than a wrong one that looks fine, which is the contract the quality gate
depends on — and it is the reason the gate is not optional.

**The thresholds were set from this corpus.** Eight documents is enough to catch
the two mistakes the chapter describes and nowhere near enough to tune a gate
for somebody else's archive. The numbers in `ExtractPolicy` are a starting point
with margin, and the part that matters is the method: measure the corpus, find
the document each threshold would misjudge, and move it.
