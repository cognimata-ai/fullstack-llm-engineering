# Capstone increment — v0.6 → v0.7

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=local uv run python parts/part-07-chunking-embeddings/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-07-chunking-embeddings/capstone/app.py --demo
```

## What changed

| | v0.6 (Part 06) | v0.7 |
|---|---|---|
| Knowledge | one document you loaded | 54 articles, indexed at startup |
| Per turn | the whole document | ~350 words of retrieved chunks |
| Ceiling | the second document | none reached |
| No answer | answered anyway | **refuses, and says where to look** |
| Provenance | the document | article, chunk and score |
| Cost report | ingestion, model | ingestion, model, retrieval |

```diff
 def ask(self, prompt: str) -> Completion:
     self.history.append(Message("user", prompt))
+    self.retrieve(prompt)          # evidence for this turn only
     self._maybe_trim()
     for hop in range(MAX_TOOL_HOPS + 1):
         completion = llm_call(
-            self.prompt(),          # documents + conversation
+            self.prompt(),          # documents + evidence + conversation
```

## The sentence Part 05 said it could not say

Part 05's capstone closed by naming what v0 could not do: *"it has no way to say
'I don't know, but here is where to look'."* That is now four lines:

```python
hits = self.knowledge.search(question)
if not hits or hits[0].score < floor:
    nearby = ", ".join(sorted({h.chunk.doc_id for h in hits[:3]}))
    return f"nothing scored above the {floor:g} floor for that … Closest articles: {nearby}."
```

```
'what is the airspeed velocity of an unladen swallow?'
nothing scored above the 6 floor for that (best was 4.16).
Closest articles: account-vat, billing-failed-payment, warranty-extended.
```

**And the floor is the interesting part, because it is not a confidence.** The
two constants in the file are on different scales and neither transfers:

| Retriever | Floor | Where it came from |
|---|---|---|
| dense | 0.55 cosine | below the eval set's lowest answerable score, 0.61 |
| bm25 | 6.0 | eval set's 10th percentile; refuses ~1 answerable question in 10 |

BM25 scores are unbounded and uncalibrated. On this corpus an answerable
question scores 8 to 22 and an unanswerable one scores 1 to 4.2 — ranges close
enough to touch. A cosine is at least bounded. Neither is a probability, and
treating one as a confidence is how a system answers fluently from the wrong
article. The real relevance check is Part 10's.

## Why the recording cannot serve the product

The vectors committed beside the corpus make the *bake-off* reproducible: they
cover the corpus and the fifty frozen questions. An interactive product takes
questions nobody wrote down, so the recording cannot serve it, and the app says
which retriever it actually used:

```
kb: 54 articles, 131 chunks (54 words median),
    bm25 (install fastembed for the dense path), floor 6
```

With `fastembed` installed it is the dense encoder at 0.94 recall; without it,
BM25 at 0.86. **Recording makes a measurement reproducible. It does not make a
product**, and pretending otherwise would have meant shipping something that
only answers fifty questions.

## The arm it ships is not the highest-scoring one

```python
CHUNKER = "structural"
```

`sliding x bge` and `structural x bge` both scored 0.940. The paired comparison
is `+0.000 [-0.060, +0.060]` — the measurement cannot separate them. So the
choice falls to cost, and structural indexes 131 chunks against sliding's 150:
13% less to store, to search and to rebuild, for a difference of zero questions
out of fifty.

Choosing the cheaper of two arms a measurement cannot tell apart is the entire
return on having run the comparison. A bake-off that reports the top row and
stops has not made a decision, it has sorted a table.

## Evidence is not conversation

```python
def retrieved_message(self) -> Message | None: ...  # rebuilt per turn, never appended to history
```

The retrieved chunks go into the prompt after the cached prefix and are *not*
appended to `self.history`. Two reasons, both from Part 05:

- history is trimmed, and a trimmer that knows nothing about evidence would drop
  the chunks the current question depends on;
- history accumulates, so appending k chunks per turn grows the window by
  hundreds of words a turn for evidence that is already stale.

The document header from v0.6 sits in the same place for the same reason: after
the frozen prefix, so loading a file does not invalidate the cache.

## The near-duplicate trap, live

```
you> what is the returns window?
   cited: returns-business#0 (7.105)
   cited: returns-window#0 (6.421)
```

The business returns article outranked the consumer one for a question about
neither in particular. Both say "returns", "window" and "days"; they differ in
whether the answer is thirty or sixty. This is what a corpus of near-duplicates
does to a retriever, it is not a bug in the retriever, and no amount of chunking
fixes it — Part 08's hybrid search and Part 10's reranking are the answers.

## Try this

```bash
FSLLM_PATH=fake uv run python parts/part-07-chunking-embeddings/capstone/app.py --demo
```

Then interactively:

```
you> /kb
you> /search how long do I have to send something back
you> /search what is the airspeed velocity of an unladen swallow
you> how long does a business account have to return an item?
you> /context
```

## Done when

`--demo` builds the index at startup and says which retriever it chose, answers
a corpus question with provenance, shows the consumer/business near-duplicate
competing for the same query, refuses a question the corpus cannot answer and
names the closest articles, and prints the three-line prompt-cost comparison
that makes v0.6's ceiling go away.

## What v0.7 still does badly

It retrieves on **every** turn, including "hello" and "thanks" — there is no
decision about *whether* retrieval is needed, which is Part 13's. It has no way
to tell a good chunk from a plausible one beyond a similarity floor, which is
Part 09's failure catalogue. It cannot combine the lexical and dense signals it
has already been shown to need, which is Part 08. And it cannot yet prove that
any of the next four parts improved anything — except that now, uniquely, it
has the frozen eval set that would let it.
