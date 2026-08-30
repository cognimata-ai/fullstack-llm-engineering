% Ingestion: messy sources to clean text
% Part 06 · Stage 2 — Giving it your data
% Cognimata · Fullstack LLM Engineering

## Everything downstream eats what this produces

Chunking, embeddings, retrieval, reranking, citations — all of it takes
whatever ingestion hands over.

- A chunker cannot know its paragraph is **two columns glued together**
- An embedding model cheerfully embeds nonsense
- A reranker ranks it, and a citation points at it

This is where a retrieval system is quietly ruined, and every stage after
this one reports success.

## The extension is a claim

```
quarterly-report.pdf  ->  <html>404 Not Found</html>
```

Every PDF library reads that as zero pages of zero
characters and **raises nothing**.

A hundred of them look exactly like a hundred documents.

::: notes
Sniff the bytes. %PDF is a PDF, \x89PNG is an image, and the zip-based Office
formats are all the same container — docx, pptx and xlsx differ only by which
parts are inside, so open the archive and look. The one place the file name is
allowed a vote is Markdown versus plain text, because those are the same bytes.
:::

## A PDF does not contain paragraphs

It contains instructions for painting glyphs at coordinates.

Any text you get out is a **reconstruction**.

- The cheapest one sorts by height, then by horizontal position
- On one column that is exactly right
- On two columns it is exactly wrong
- And nothing raises

# Four ways extraction fails

## Only one of them is loud

- **Nothing came out** — the page is a photograph
- **Something came out and it is garbage** — a cheap OCR pass from years ago
- **Everything came out, wrong order** — the two-column page
- **Everything came out, some is not the document** — nav, running heads

::: notes
The second is more common than blank pages in any archive older than a decade,
and it passes every character-counting check. The third is invisible in the
text entirely. The fourth is correct extraction of the wrong content.
:::

## The corpus, read by the free rung

| File | chars/pg | junk | cols | verdict |
|---|---|---|---|---|
| memo.pdf | 1,384 | 0.000 | 1 | accepted |
| invoice.pdf | 784 | 0.000 | 1 | accepted |
| report.pdf | 504 | 0.000 | 1 | accepted |
| paper.pdf | 1,728 | 0.000 | 2 | escalated |
| receipt-01 | 0 | 0.000 | 1 | escalated |
| receipt-02 | 505 | 0.160 | 1 | escalated |

::: notes
Five of eight are read correctly, for nothing. A pipeline that sends everything
to a vision model pays 2.4 cents a page to be no more correct on those five.
:::

# The quality gate

## Six text metrics and one from geometry

| Metric | Catches |
|---|---|
| `chars_per_page` | a scan |
| `alpha_rate` | mojibake |
| `function_word_rate` | text that is not language |
| `junk_rate` | a bad OCR layer |
| `long_token_rate` | lost word spacing |
| `interleave_rate` | wrong reading order |

::: notes
It has to be cheap enough to run on everything: a pass over the text and a sort
of the line positions. No model call, no tokenizer. A gate that costs what the
escalation costs is not a gate.
:::

## The invoice: 88 words, 9% English

| Policy | Verdict |
|---|---|
| default, 2% floor | accept |
| prose-tuned, 20% floor | escalate |

::: notes
The invoice is correctly extracted and nothing like prose. A gate tuned where
prose sits escalates it — and every purchase order and price list you own — at
2.4 cents a page, forever. The gate looks like it is working: it escalates, and
the escalations succeed. It is only wrong about which documents needed it.
:::

## A rate over 28 tokens is not a measurement

The receipt is **30 words**, almost none of them English, and it is a
*perfect* extraction.

- Threshold low enough for it catches nothing
- Threshold high enough to catch garbage fails it
- The answer is not a number — it is an **abstention**

Below sixty words, the language check does not apply, and says so.

## The failure you cannot see in the text

```
naive:  1 The problem 2 A test The first
        section of this paper sets out the

layout: 1 The problem The first section of
        this paper sets out the problem. A
```

Same 1,728 characters. Same multiset of words. Sorted, identical.

## Only the geometry separates them

| Rung | Columns | Interleave | Verdict |
|---|---|---|---|
| text layer | 2 | 0.74 | escalate |
| layout | 2 | 0.03 | accept |

::: notes
Columns is identical: whether a page HAS columns is a fact about the page,
whether a reading respected them is a fact about the reading. So the metric is
computed on the runs in the order the rung produced them — which means an
extractor has to return where it found the text, not only the text.
:::

# The ladder

## Four rules, each a shipped mistake

- **Sorted by price** — or you pay for OCR on a clean text layer
- **The gate decides, not the rung** — an extractor cannot judge itself
- **Reserve before you spend** — a budget checked after is a report
- **Never return garbage silently** — return the best attempt, marked

## Escalate to the rung that fixes the failure

```
receipt-01.pdf
  escalated       no usable text; an image
  not_applicable  layout cannot fix that
  accepted        522 chars/page, clean
```

OCR does not fix reading order. A layout pass cannot conjure text onto a
blank page.

::: notes
This is the rule usually missing and it is worth more than the other three
together. The gate already names what failed; using that name to choose the
next rung is free, and it is the difference between a ladder and a queue.
:::

## What a page costs a model

```
1275 x 1650 px at 150 dpi
ceil(1275/28) x ceil(1650/28) = 2,714 visual tokens
plus 1,500-3,000 text tokens; take 2,000
(2714 + 2000) x $5.00 / 1e6 = $0.0236
```

**2.4 cents a page.** $2.40 for a report. $240 for ten thousand pages,
every time you re-ingest.

## Prove the ladder earns its keep

| Policy | Cost | Wrong |
|---|---|---|
| cheapest rung only | $0.0000 | 3 of 8 |
| top rung, every page | $0.2640 | 0 of 8 |
| the ladder | $0.0480 | 0 of 8 |

::: notes
Ten thousand pages of the same mix: $240 against $43.64, same correctness. A
ladder is worth having only when it beats BOTH degenerate policies — cheaper
than always paying, more correct than never paying. One comparison on its own
always flatters.
:::

## Watch `wasted` before you look at `saved`

- **escalations** — how many climbed past the first rung
- **rescued** — what the cheap rung would have got wrong
- **unresolved** — what no rung could read
- **wasted** — escalations that spent money and still failed

A ladder that escalates and still fails has bought nothing. The fix is the
threshold that sent it, not another rung.

## Formats that do not need a ladder

An Office file is a zip of XML. Either the archive has
`word/document.xml` or the file is not what it claimed.

- No cheap rung and expensive rung — **one rung**
- A `.docx` has no pages until it is laid out
- A spreadsheet's cells come out; the meaning does not

::: notes
A ladder there would be machinery pretending to be insurance. HTML has the
opposite problem: nothing missing, too much present. Drop nav, aside and footer
by tag — crude, and it survives contact with real pages — but keep what you
dropped, labelled, or you lose the evidence that a judgement was made.
:::

## What Part 07 receives

```
p1 boilerplate  Northgate Electronics -- Support ops
p1 heading      Support volume, week 33
p1 paragraph    Contacts fell four per cent against
p1 boilerplate  Confidential -- internal  Page 1 of 4
```

Blocks, in reading order, each knowing its page — and `ok`, which says
whether this is safe to index at all.

::: notes
Normalise digits before comparing running heads, or Page 1 of 4 and Page 2 of 4
look like different lines and none is caught. And a pipeline that ignores ok
will answer from OCR garbage, confidently, with a citation — which is what makes
people stop checking.
:::

## What to actually do

1. Sniff the bytes; the extension is a claim
2. Return positions, not a string
3. Gate every rung with the **same** function
4. Tune thresholds against a corpus, not a paragraph
5. Let a metric **abstain** when it cannot be computed
6. Sort rungs by price; skip ones that cannot fix the failure
7. Reserve the money before spending it
8. Never return garbage silently

## v0.6

A product that can read a document — one, and not a large one.

- refuses an extraction the gate could not resolve
- refuses a document that would not fit, with the number
- reports **ingestion cost** separately from model cost

Next: Part 07 chunks it, embeds it, and finds out against a frozen eval set
whether any of those choices actually helped.
