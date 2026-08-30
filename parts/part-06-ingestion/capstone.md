# Capstone increment — v0.5 → v0.6

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=local uv run python parts/part-06-ingestion/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-06-ingestion/capstone/app.py --demo
```

## What changed

| | v0.5 (Part 05) | v0.6 |
|---|---|---|
| Knowledge | the conversation | the conversation **and one document** |
| Reading a file | impossible | `/load`, through the router and ladder |
| A bad extraction | n/a | **refused**, with the reason |
| A document too large | n/a | **refused**, with the number |
| Window | history only | history **minus what the document takes** |
| Cost reported | model calls | model calls **and ingestion, separately** |

```diff
 def ask(self, prompt: str) -> Completion:
     self.history.append(Message("user", prompt))
     self._maybe_trim()
     for hop in range(MAX_TOOL_HOPS + 1):
         completion = llm_call(
-            self.history,
+            self.prompt(),          # documents first, then the conversation
             system=self.system,
             tools=self.tools,
             cache=self.cache,
```

## The two refusals

Both are one line of code and both are the version.

**An extraction the gate could not resolve is not context.**

```python
if not document.ok and not force:
    return f"refused: {why(document)}\n    ..."
```

`Document.ok` is `False` when every rung failed the quality gate and what came
back is the best of a bad set. The tempting thing is to load it anyway — there
is *text*, after all, and the pipeline runs. What happens next is that the
product answers a question from OCR garbage, fluently, and cites a page number.
A wrong answer with provenance is worse than no answer, because the provenance
is what makes people stop checking.

`--force` exists, and printing what it is overriding is the point of it.

**A document that does not fit is not loadable.**

```
refused: memo.pdf is 363 tokens and only 23 are free.
    v0.6 sends the whole document every turn, so this is a hard
    ceiling rather than a tuning problem.
```

This is the honest boundary of the version. v0.6 has exactly one strategy for a
document — *all of it, in the prompt, every turn* — and that strategy has a
ceiling you reach on the second file. It is not a bug to be tuned around, and
pretending otherwise by silently truncating would reproduce the failure Part 05
spent a chapter on.

## The document is not free

```python
def history_policy(self) -> ContextPolicy:
    if not self.documents:
        return self.policy
    return replace(
        self.policy, limit_tokens=max(2048, self.policy.limit_tokens - self.document_tokens)
    )
```

Loading a document does not make the window bigger. It makes the *history*
smaller, and the trim cadence from Part 05 finds out on the next turn. The demo
prints both numbers:

```
loaded report.pdf [pdf] via pdf-text-layer: 4 page(s), 521 tokens
the history now has 6248 tokens of room rather than 7168
```

Systems that keep those two budgets separate — a window for the conversation and
a window for retrieved context — discover the interaction the first time a long
session meets a long document. There is one window.

## Where the document sits in the prompt

After the cached prefix. Never inside it.

```python
def prompt(self) -> list[Message]:
    document = self.document_message()
    return [document, *self.history] if document else list(self.history)
```

Part 05's rule, applied to the new thing: the frozen system prompt and the
sorted tool list are the cacheable prefix, and a document interpolated into the
system prompt changes that prefix the moment somebody loads a different file.
One `cache_control` marker, one full cache write per load, and a hit rate that
looks broken for reasons nothing reports.

The document is also rebuilt each request rather than appended to `history`, so
`fit()` cannot trim it away. A trimmer that knows nothing about documents would
otherwise drop the thing the user just loaded, in the middle, silently.

## Two budgets, reported separately

```
1 turns | 1 calls | 210 in / 12 out | $0.0000 of $0.25
ingestion: $0.0240 over 1 document(s)
```

Ingestion is paid once per document; model calls are paid every turn. A single
total hides which one is the problem, and on a corpus of any size it is
ingestion — 2.4 cents a page is nothing on a memo and $240 on ten thousand
pages, every time you re-index.

## The ladder is configured, not assumed

```python
session.recordings = load_recordings()
```

The OCR rung in this product is a **recording** shipped beside the two scanned
fixtures, so the whole thing runs with no key and no model. In production the
same slot takes Docling with `do_ocr=True` or a vision model, and nothing else
changes: the rung still costs 2.4 cents a page and the ladder still climbs to it
only when the gate says the cheaper rungs failed.

The demo shows both states, which is the more useful demonstration:

```
2. with no OCR rung configured, a photograph is refused, not degraded
3. give the ladder its top rung and the same file loads, for 2.4 cents
```

A pipeline with no top rung is not broken. It is a pipeline that cannot read
scans, and the difference between knowing that and finding out later is the
`refused` line.

## What v0.6 still does badly

It can hold one small document. It cannot pick the relevant paragraph out of a
long one, so it must send all of it, so the second document does not fit. It has
no way to answer "which of these forty files says anything about returns", and
no way to tell you *where* in a document its answer came from beyond the page
the block records.

That is Parts 07 through 11, and it is the largest run of the curriculum for a
reason: chunking, embeddings, retrieval, reranking, and the evaluation that
tells you whether any of it helped. **v1 is the version that can prove the
retrieval got better rather than feel it.**

## Try this

```bash
FSLLM_PATH=fake uv run python parts/part-06-ingestion/capstone/app.py --demo
```

Then interactively:

```
you> /load parts/part-06-ingestion/data/receipt-02.pdf
you> /why
you> /docs
you> /context
you> /load parts/part-06-ingestion/data/report.pdf
you> what does the returns policy say?
```

## Done when

`--demo` loads a DOCX, refuses a scan with no OCR rung configured, loads the
same scan for $0.0240 once the rung exists, shows the window shrinking as
documents are added, and refuses a document that would not fit with the exact
number of tokens free; and a live session's closing lines report ingestion cost
separately from model cost.
