# Exercise 06 — Build the ladder, then prove it earns its keep

Eight documents. Five of them the free extractor reads correctly. Two are
photographs. One returns **every character** in an order nobody can follow.

Five functions. The first four are the ladder. The fifth is the one almost
nobody writes, and it is the one that tells you whether the other four were
worth having.

## What to build

Edit `starter.py`. Nothing calls a model or opens a socket.

| Function | Does |
|---|---|
| `sniff(name, data)` | what the bytes are, whatever the file is called |
| `assess(reading)` | six text metrics and one from the geometry |
| `verdict(quality, policy)` | accept or escalate, and which check decided |
| `run_ladder(source, rungs, ...)` | climb, cheaply, only when it helps |
| `earns_its_keep(runs, ...)` | did any of that pay for itself |

`fixtures.py` holds the corpus, the record types and the column detector. You do
not edit it.

## Seven mistakes the grader is looking for

**Dispatching on the file extension.** A download that 404'd and was saved as
`report.pdf` is an HTML error page. Every PDF library reads it as zero pages of
zero characters and raises nothing, so a hundred of them look exactly like a
hundred documents.

**Reporting a string.** Two of the four failure modes are invisible in the text.
The two-column page yields the same characters, the same letters and the same
English words as the correct reading; the only difference is order, and order is
geometry.

**Measuring the page instead of the reading.** Whether a page *has* columns is a
fact about the page — both rungs report two. Whether a reading crossed between
them is a fact about the reading. If you sort the runs before measuring, you
have measured your own sort.

**Tuning a threshold on prose.** The invoice is 88 words and 9% of them are
common English. It is correctly extracted. A gate tuned where prose sits
escalates it, and every purchase order and price list you own, at 2.4 cents a
page, forever, and nothing reports it.

**Applying a metric that cannot be computed.** The receipt is 30 words. No
threshold works: low enough for the receipt catches nothing, high enough to
catch garbage fails the receipt. The answer is not a number, it is an
abstention.

**Climbing one rung at a time regardless of why the last one failed.** OCR does
not fix reading order — an OCR engine reads across two columns exactly as a text
layer does. A layout pass cannot conjure text onto a blank page. The gate
already names what failed; use it.

**Raising, or returning quietly.** When no rung passes, raising loses the
document and returning silently poisons every chunk downstream, because nothing
after this point will look at the page again. Return the best attempt *and* the
verdict, and let the caller decide.

## The arithmetic you need

```
cheapest only    = the first rung that ran, on every document
top rung only    = top_cost_per_page x every page of every document
the ladder       = what it actually spent
rescued          = cheapest_only_failures - unresolved
```

A ladder is worth having only when it beats **both** degenerate policies:
cheaper than always paying for the top rung, and more correct than never paying
for it. One comparison on its own always flatters.

`VLM_PAGE_USD` is 2.4 cents, and `fixtures.py` shows where it comes from.

## Run it

```bash
make grade PART=part-06-ingestion
```

Then see the whole corpus measured end to end:

```bash
uv run python parts/part-06-ingestion/worked_example.py
```

And the product that uses it:

```bash
FSLLM_PATH=fake uv run python parts/part-06-ingestion/capstone/app.py --demo
```

## Done when

The grader passes, and you can answer this: a corpus of ten thousand pages is
ingested nightly. Somebody proposes sending every page to a vision model,
because it is the most accurate rung and the accuracy of the pipeline is what
matters.

What does that cost per night, what does the ladder cost, and — the part people
miss — what is the argument for the ladder that has nothing to do with money?

(One source in this part's references runs a 7.5B OCR model on every page at 66
seconds a page. Ten thousand pages is a week.)
