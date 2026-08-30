---
title: "Ingestion: messy sources to clean text"
subtitle: "Part 06 · Stage 2 — Giving it your data"
author: "Cognimata · Fullstack LLM Engineering"
---

# Everything downstream eats what this produces

Stage 1 ended with a chat product that knows nothing except the conversation.
Stage 2 gives it your documents, and it opens here because every part that
follows — chunking, embeddings, retrieval, reranking, citations — takes as input
whatever ingestion hands over. If ingestion hands over the wrong thing, nothing
downstream can tell. A chunker cannot know that its paragraph is two columns
glued together. An embedding model cheerfully embeds nonsense. A reranker ranks
it. A citation points at it.

This is the part where a retrieval system is quietly ruined, and the ruin is
invisible for weeks, because every stage after this one reports success.

Twelve hours, and it is free end to end. The corpus is eight documents generated
by a script in this part's `data/` directory: three born-digital PDFs, two
scanned receipts, a two-column paper page, a DOCX and an HTML article. Every
number in this chapter is measured from those exact bytes.

## The extension is a claim; the bytes are evidence

Start with the smallest mistake, because it is the most common one. A router
that picks its parser from the file extension is wrong the first time somebody
saves a failed download:

```
quarterly-report.pdf   ->   <!DOCTYPE html><html>… 404 Not Found
```

Every PDF library in the world reads that file as zero pages of zero characters
and **raises nothing**. It is not an error condition; it is an empty document.
A hundred of them in a corpus look exactly like a hundred documents.

So `sniff()` reads the bytes. `%PDF` is a PDF. `\x89PNG` is an image. And the
zip-based Office formats are the interesting case, because `.docx`, `.pptx` and
`.xlsx` are all the same container — a zip of XML parts — and differ only by
which parts they hold:

| Bytes | Look for | Format |
|---|---|---|
| `%PDF` | — | pdf |
| `PK\x03\x04` | `word/document.xml` | docx |
| `PK\x03\x04` | `ppt/slides/…` | pptx |
| `PK\x03\x04` | `xl/worksheets/…` | xlsx |
| `<!doctype html` | — | html |

The archive can simply be asked. A `.docx` that is really a spreadsheet is not
exotic — it is what happens when somebody renames a file so an upload form will
accept it — and the parts inside settle it in three lines.

There is exactly one place the file name is allowed a vote: Markdown and plain
text are the same bytes. Everything else that decodes as UTF-8 is text, and
everything that does not decode and matches no signature is `unknown`, which is
a much better answer than a guess.

## A PDF does not contain paragraphs

It contains instructions for painting glyphs at coordinates. Any text you get
out of one is a **reconstruction**, and that single fact is what makes this part
necessary. The reconstruction is a guess; the guess is usually right; and when
it is wrong, nothing raises.

The cheapest reconstruction sorts the runs by descending vertical position, then
by horizontal position within a line. On a single-column page that is exactly
right. On a two-column page it is exactly wrong, and it is wrong in a way no
character-level check can detect, because every character is present and
correctly decoded.

## Four ways extraction fails, and only one is loud

**Nothing came out.** The page is a photograph. Obvious, cheap to detect,
and the failure everybody plans for.

**Something came out and it is garbage.** A cheap OCR pass ran over a noisy scan
years ago and left a text layer of `T0TAL` and `l85,38` and stray pipes. Every
character-counting check passes. This is more common than blank pages in any
archive older than about a decade.

**Everything came out and the order is wrong.** The two-column page. Invisible
in the text.

**Everything came out and some of it is not the document.** Navigation, cookie
banners, running heads, a footer with the company registration number. All of it
extracted perfectly; none of it what the reader came for.

Here is the corpus, measured by the free rung:

| File | chars/pg | junk | cols | verdict |
|---|---|---|---|---|
| memo.pdf | 1,384 | 0.000 | 1 | accepted |
| invoice.pdf | 784 | 0.000 | 1 | accepted |
| report.pdf | 504 | 0.000 | 1 | accepted |
| paper.pdf | 1,728 | 0.000 | 2 | escalated |
| receipt-01 | 0 | 0.000 | 1 | escalated |
| receipt-02 | 505 | 0.160 | 1 | escalated |

Five of the eight are read correctly, for nothing. A pipeline that sends
everything to a vision model is paying 2.4 cents a page to be no more correct on
five documents out of eight.

## The quality gate

The gate is six text metrics and one geometric one, and it has to be cheap
enough that running it on everything is free — a pass over the text and a sort
of the line positions. No model call, no tokenizer. A gate that costs what the
escalation costs is not a gate.

| Metric | Catches |
|---|---|
| `chars_per_page` | a scan |
| `empty_page_rate` | a scan, mixed in |
| `alpha_rate` | mojibake |
| `function_word_rate` | text that is not language |
| `junk_rate` | a bad OCR layer |
| `long_token_rate` | lost word spacing |
| `interleave_rate` | wrong reading order |

Two of these were harder to get right than they look, and both mistakes cost
money rather than correctness — which is why nobody notices them.

### The invoice, and the threshold tuned on prose

`function_word_rate` is the share of words that are on a short list of words
English prose cannot avoid: *the*, *of*, *and*, *to*, *is*. Running English is
30–45% function words. Mojibake and OCR garbage score near zero, because
whatever they are, they are not English.

The invoice in this corpus is 88 words and **9%** of them are function words.
It is correctly extracted, completely legible, and nothing like prose. Tune the
threshold where prose sits — 20%, say — and the gate escalates it:

| Policy | Invoice verdict |
|---|---|
| default (2%) | accept |
| prose-tuned (20%) | escalate |

That escalation costs 2.4 cents a page on every invoice, every purchase order
and every price list you own, forever, and nothing reports it. The gate looks
like it is working: it is escalating documents and the escalations are
succeeding. It is only wrong about which documents needed it.

The fix is to tune the gate against a corpus rather than a paragraph, and to set
the threshold at the level a *table* survives rather than the level prose sits
at.

### A rate over twenty-eight tokens is not a measurement

The receipt is a harder version of the same problem. It is 30 words, almost none
of them English, and it is a *perfect* extraction — the ground truth of a
scanned till receipt looks exactly like that.

No threshold solves this. Set it low enough for the receipt and it catches
nothing; set it high enough to catch garbage and it fails the receipt. The
answer is not a number, it is an **abstention**: below sixty words, the
function-word check does not apply, and the gate says so rather than guessing.

That is worth generalising. A metric has a domain of validity, and a gate that
applies every metric to every document has confused *having a number* with
*knowing something*.

### The one metric that needs geometry

The two-column page extracts every glyph correctly. Same characters, same
letters, same English words as the correct reading — the only difference is
order. The naive rung sorts by height, which glues the two columns together a
line at a time:

```
1 The problem 2 A test The first section of this
paper sets out the The second section proposes a
```

Reading each column in turn gives the sentence back:

```
1 The problem The first section of this paper sets
out the problem. A page carries a reading order
```

Both readings contain the same 1,728 characters and the same multiset of words.
Sorting the words of each gives identical lists. **No metric over the text can
separate them.**

What separates them is where the runs were. Cluster the horizontal start
positions; if there is a real gutter, if both sides hold runs of prose length,
and if both sides are occupied at the same heights, the page has two columns.
Then ask how often the *reading order* crosses that gutter:

| Rung | Columns | Interleave | Verdict |
|---|---|---|---|
| text layer | 2 | 0.74 | escalate |
| layout | 2 | 0.03 | accept |

Note that `columns` is identical. Whether a page *has* columns is a fact about
the page; whether a reading respected them is a fact about the reading. The
metric has to be computed on the runs in the order the rung produced them, which
means **an extractor has to return where it found the text, not only the text**.
An extractor that returns a string cannot be audited, and the two failures that
matter most are invisible in a string.

The three-part column test earns each of its parts. A gutter alone calls an
invoice's line items two columns. Adding "both sides must be prose length" rules
out cells of five characters. Adding "both sides occupied at the same heights"
rules out a totals block sitting far right on rows nothing else uses. Drop any
one and a document in this corpus is misread.

## The ladder

Three rungs, in the order their prices demand: a text layer that is free, a
layout pass that costs arithmetic, and OCR that costs real money on every page
it touches. Four rules, and each is a mistake somebody has shipped.

**Sorted by price, always.** A ladder that runs in declaration order pays for
OCR on a document whose text layer was fine.

**The gate decides, not the rung.** An extractor cannot judge its own output —
the two-column reading looks perfect from inside the extractor that produced it.
Every rung is measured by the same function, so "good enough" means one thing
across the whole ladder.

**Reserve before you spend.** The budget check happens before a rung runs,
priced on the pages already known, exactly as `llm_call()` reserves against the
cost meter before any network traffic. A budget checked afterwards is a report.

**Never return garbage silently.** When every rung fails, the ladder returns the
best attempt it made *and says it failed*. Raising loses the document; returning
quietly poisons every chunk downstream, because nothing after this point will
look at the page again.

### Escalate to the rung that fixes the failure

This is the rule that is usually missing, and it is worth more than the other
three put together.

A ladder that climbs one step at a time, regardless of *why* the last step
failed, is a ladder that pays for irrelevant work. OCR does not fix reading
order — an OCR engine reads across two columns exactly as a text layer does — so
escalating the two-column page to OCR would have cost 2.4 cents and returned the
same interleaved nonsense. Going the other way, a layout pass cannot conjure
text onto a page that has none, so running it on a scan is wasted CPU.

So a rung declares which of the gate's checks it can repair, and the ladder skips
it when the failure is something else:

```
receipt-01.pdf
    escalated       found no usable text; the page is an image
    not_applicable  pdf-layout does not address chars_per_page
    accepted        522 chars per page, clean on every check
```

The gate already names what failed. Using that name to choose the next rung is
free, and it is the difference between a ladder and a queue.

## What a page costs a model

The top rung's price is not a guess, and it is worth deriving because it decides
the whole design.

A page rendered at 150 dpi is 1275 × 1650 pixels. Claude bills images in 28 × 28
pixel patches, so that page costs `ceil(1275/28) × ceil(1650/28)` = 46 × 59 =
**2,714 visual tokens**. It is under both limits of the high-resolution tier
(2,576 px long edge, 4,784 visual tokens on Claude 4.7 and later), so it is not
downscaled.

Sending the PDF itself rather than an image costs those visual tokens **plus**
the text, because the API converts each page to an image *and* extracts its
text, and bills for both — 1,500 to 3,000 tokens per page depending on density.
Taking 2,000:

```
(2714 + 2000) tokens x $5.00 / 1,000,000 = $0.0236 per page
```

Round to **2.4 cents**. A hundred-page report is $2.40 to read once. Ten
thousand pages is $240, every time you re-ingest — and you will re-ingest, every
time you change the chunker.

That number is the entire argument for a ladder. It is nothing on one document
and a budget line on a corpus, and most pages never needed it.

It also answers the question this part invites: *why not just send the PDF to
the model?* For one document, do. For a corpus you intend to retrieve over, the
answer is that you need text with provenance — blocks, pages, an order you can
cite — and a model's summary of a page is neither cheap enough to run on
everything nor structured enough to chunk. The two are not competing; the VLM is
the top rung of the ladder, and the ladder exists so you rarely reach it.

## Prove the ladder earns its keep

A fallback ladder is a *claim*: that escalating sometimes beats always doing the
cheap thing and always doing the expensive thing. Both comparisons are one line
of arithmetic, and almost nobody runs them. Over this corpus of eight documents
and eleven pages:

| Policy | Cost | Wrong |
|---|---|---|
| cheapest rung only | $0.0000 | 3 of 8 |
| top rung, every page | $0.2640 | 0 of 8 |
| the ladder | $0.0480 | 0 of 8 |

Scaled to ten thousand pages of the same mix, that is **$240 against $43.64**,
for the same correctness.

Four numbers are worth reporting alongside the cost, and one of them is the one
that matters:

- **escalations** — how many documents climbed past the first rung. Here, 3 of 8.
- **rescued** — documents the cheap rung would have got wrong and the ladder got
  right. Here, 3. If this is zero, you have one rung and a lot of machinery.
- **unresolved** — documents no rung could read acceptably. Here, 0.
- **wasted** — escalations that spent money and still failed. Here, 0, and this
  is the number to watch. A ladder that escalates and still fails has bought
  nothing, and the fix is the threshold that sent it rather than another rung.

A ladder is worth having only when it beats *both* degenerate policies. Cheaper
than always paying, and more correct than never paying. One comparison on its
own always flatters.

## The formats that do not need a ladder

An Office file is a zip of XML. `zipfile` opens it, `ElementTree` reads it, and
the text is in elements whose names are the only thing that differs between
Word, PowerPoint and Excel. There is no parser to install and no service to
call.

That changes the shape of the problem. For OOXML there is no cheap rung and
expensive rung: either the archive has `word/document.xml` or the file is not
what it claimed, and no amount of escalation invents one. So those formats get
exactly one rung, and a ladder there would be machinery pretending to be
insurance.

Three things are worth knowing about the Office path. A `.docx` has **no pages**
until it is laid out — pagination depends on the printer and the font
substitutions — so reporting "page 1" for the whole document is honest and
inventing page numbers is not. A heading is a paragraph whose style name starts
with `Heading`, which is what the format says and what every writer emits. And a
spreadsheet is the format where extraction is least like reading: the cells come
out, the formulas and the merges and the meaning do not, and treating the result
as computable is how a system starts quoting the wrong quarter.

HTML has the opposite problem. Nothing is missing and too much is present:

```
dropped [nav]     Home  Blog  Support  Basket (0)
dropped [aside]   Related: Our returns policy
dropped [footer]  Northgate Electronics Ltd … VAT 428 7719 03
kept              1,207 characters of article
```

Dropping by tag is crude and it is the technique that survives contact with real
pages, because `<nav>` and `<footer>` mean what they say far more reliably than
any heuristic over text length. What matters is that the dropped text is
**kept and labelled** rather than discarded: discarding it loses the evidence
that a judgement was made, and keeping it unlabelled poisons every chunk.

## What Part 07 actually receives

Not a string. Blocks, in reading order, each knowing its page and what kind of
thing it is:

```
p1 boilerplate  Northgate Electronics -- Support operations
p1 heading      Support volume, week 33
p1 paragraph    Contacts fell four per cent against week 32 …
p1 boilerplate  Confidential -- internal only  Page 1 of 4
```

The running head is correct extraction of the wrong content. Nobody reading the
report notices it; every chunker does, and a chunk that is one third running
head retrieves for the wrong queries. Detecting it is a one-line rule — a line
that appears in the same shape on most pages is furniture — with one refinement
that matters: normalise the digits before comparing, or `Page 1 of 4` and
`Page 2 of 4` look like different lines and none of them is caught.

And a flag: `Document.ok`. `False` means every rung failed the gate and what
came back is the best of a bad set. A pipeline that ignores that field will
answer questions from OCR garbage, confidently, with a citation — and the
citation is what makes people stop checking.

## Things that will bite you

**Encrypted and damaged files.** A password-protected PDF is not a parsing
problem, and a damaged stream in page 9 is not a reason to lose pages 1–8. Both
should degrade to a measurable shortfall the gate can see, not an exception that
loses the document.

**Hostile archives.** `ElementTree` does not expand external entities, so the
classic billion-laughs attack does not land, but a zip bomb still decompresses.
Ingesting files that arrive from outside your organisation is Part 30's problem,
and the answer there is a limit on decompressed size *before* the parse, not a
cleverer parser.

**URLs.** `ingest()` takes a path or a URL, and refuses a URL unless you hand it
a fetcher. A library that reaches the network because a string began with
`https` is a library you cannot test offline — and following a URL that a
*document* handed you is a prompt-injection surface Part 30 has a great deal to
say about.

**Re-ingestion.** The cost that matters is not the first pass. It is the fourth,
when you change the chunker and re-read the corpus, and the ladder is what makes
that affordable.

## What to actually do

1. **Sniff the bytes.** The extension is a claim; a failed download is an HTML
   page with a `.pdf` name and no error.
2. **Return positions, not a string.** Two of the four failure modes are
   invisible without geometry.
3. **Gate every rung with the same function.** An extractor cannot judge its own
   output.
4. **Tune thresholds against a corpus**, not a paragraph. A prose-tuned gate
   escalates every invoice you own.
5. **Let a metric abstain** when there is not enough text to compute it. A rate
   over twenty-eight tokens is not a measurement.
6. **Sort the rungs by price**, and skip the ones that cannot fix what actually
   failed. OCR does not fix reading order.
7. **Reserve the money before spending it**, per document, with a ceiling.
8. **Never return garbage silently.** Return the best attempt, marked, and let
   the caller decide.
9. **Keep boilerplate, labelled.** Deleting it loses the evidence of a
   judgement.
10. **Price the ladder against both degenerate policies**, and watch `wasted`
    before you look at `saved`.

## What you have at the end

`ingest(path_or_url) -> Document`: one interface over PDF, DOCX, PPTX, XLSX,
HTML, Markdown, plain text and scanned images, dispatching on the bytes. A
three-rung fallback ladder that starts free and climbs only when a measurement
says to, and only to a rung that addresses the measurement. A quality gate whose
thresholds were set from a corpus and which knows when its own metrics do not
apply. And an economics report that can defend the whole arrangement in three
numbers.

And **v0.6**: a product that can read a document, refuses one it could not read,
refuses one that would not fit, and reports what reading cost separately from
what answering cost.

What it still does badly is everything Stage 2 has left. It can hold one small
document because its only strategy is to send all of it. It cannot find the
relevant paragraph, cannot answer across forty files, and has no way to say
which sentence its answer came from.

Next: Part 07 chunks this, embeds it, and — against an eval set frozen *once*,
before any of the choices are made — finds out whether any of those choices
actually helped.
