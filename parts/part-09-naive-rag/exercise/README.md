# Exercise 09 — Blame the right stage

A wrong answer from a RAG pipeline is one symptom with eight causes, at five
stages, with fixes in four different parts of this curriculum. Guessing which
one it is, from the answer text, is how retrieval systems get tuned by feel.

This exercise builds the instruments that stop the guessing.

## What to build

Edit `starter.py`. Nothing calls a model or opens a socket.

| Function | Does |
|---|---|
| `assemble(...)` | a ranking becomes one prompt, cut at chunk boundaries |
| `holds_answer(...)` | whether a chunk can *actually* answer |
| `triage(...)` | the ladder: one symptom, one stage |
| `supported(...)` | a groundedness check that knows what it cannot see |
| `score_gate(...)` | a retrieval gate's two error rates |
| `diagnose(...)` | all of the above, over the real corpus |

`fixtures.py` holds a small hand-written corpus with known spans, this part's
26 probes, the 57-article knowledge base and the recorded encoder. You do not
edit it.

## Six mistakes the grader is looking for

**Truncating the last chunk to fit the budget.** It saves a few hundred
characters and produces a passage that reads as complete and is not — the same
damage a chunker does at a boundary, applied a second time to text that already
survived it once. Drop whole chunks, and count what you dropped: that count is
the difference between a mysterious wrong answer and `assembly-loss`.

**Stopping at the first chunk that does not fit.** Dropping is per hit. A short
chunk at rank three still goes in when a long one at rank two did not.

**Believing span coverage means the answer arrived.** At `min_overlap = 0.5` a
single chunk boundary **can never fail** `covers()` — cut a span in two and one
side keeps at least half of it. So the chunk holding the larger half scores as
a hit while the figure sits in the other one, and every recall number in Parts
07 and 08 is blind to it. `holds_answer` is where you write down that a chunk
needs the span *and* the fact.

**Reading the assembled passages instead of the ranking.** `diagnose` takes
both. If `retrieved_holds_answer` is computed from what survived the context
budget, then `assembly-loss` can never fire and the budget is never blamed for
anything — it silently becomes a retrieval failure instead.

**Getting the ladder's order wrong.** Several rungs are true of the same turn.
A span the chunker destroyed is also a span no retrieved chunk holds, so
`retrieval-miss` is true — and reporting it sends you to spend a sprint on
reranking to fix a chunk size. Earliest stage wins. The first pair also
short-circuits: a greeting a gate correctly refused is not a failure, and a
ladder that falls through reports every "hello" as a coverage gap.

**Returning 1.0 from a groundedness check that saw nothing to check.** An
answer with no figures and no names has no checkable claims, and "fully
grounded" is the wrong thing to say about it. Abstain instead, and say so —
this is Part 06's function-word gate arriving from a different direction.

## Running it

```bash
make grade PART=part-09-naive-rag     # red until you finish
```

54 assertions over six functions, in about two seconds. The last eight run the
real pipeline over 145 chunks with the recorded encoder, so nothing here needs
a model, a GPU or a network.

Stuck on `triage`? Write the eight conditions out as a list first and ask, for
each pair, *which one would I have to fix first* — that ordering is the
function.
