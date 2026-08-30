# Exercise 10 — Fuse, rerank, cite, and decide what to ship

Five upgrades, and the discipline is that each one has to earn its place. This
exercise builds four of them and then writes down the rule that says whether the
most expensive one is worth having at all.

## What to build

Edit `starter.py`. Nothing calls a model or opens a socket.

| Function | Does |
|---|---|
| `fuse(...)` | reciprocal rank fusion, written properly |
| `rescued(...)` | whether the second arm earned its keep |
| `rerank(...)` | rescore the head with a cross-encoder |
| `promotion(...)` | whether the reranker did anything |
| `verify(...)` | check a citation instead of trusting it |
| `choose_depth(...)` | how deep to rerank, including not at all |

`fixtures.py` holds scripted rankings with known documents, this curriculum's
57-article corpus under both of Part 07's chunkers, and the recorded
cross-encoder. You do not edit it.

## Six mistakes the grader is looking for

**Adding two score arrays that are in different orders.** The only from-scratch
fusion in the audited pool min-max normalises BM25 scores in *corpus* order and
vector scores in *similarity* order and adds them elementwise. Same length, no
error, every result the wrong document. You cannot write that bug here, because
a `Ranked` holds `Hit` objects and a `Hit` holds its chunk — and that is the
lesson. The fix for a class of bug is a shape that cannot express it.

**Giving a missing document a large rank instead of leaving it out.** "Not in
the top twenty" is not a rank. Fill one in and every document one arm missed
gets a consolation score, which is exactly the signal fusion exists to preserve,
inverted.

**Intersecting the arms.** A document only one arm found keeps its place. Drop
it and you have thrown away the case for running two arms.

**Keeping the un-rescored tail.** `rerank` returns the best `k` of the first
`depth`; everything past `depth` is gone, not appended at its old rank. A list
half rescored and half not is two scales in one column and nothing marks the
join.

**Scoring a citation against the whole prompt.** Part 09's groundedness check
asked whether a claim appeared anywhere in the context, and passed a sentence
that lifted a figure out of an unrelated passage. `verify` has to tell
`elsewhere` from `missing`: the first is a *misattribution*, which is the
failure a citation exists to catch, and the second is an invention.

**Choosing the depth with the best score.** Quality flattens; cost does not.
Every candidate is a cross-encoder forward pass, per query, on every request,
forever. The rule needs a floor *and* the option of answering "do not rerank" —
which on this corpus is a real answer more often than the audited pool's zero
examples suggest.

## Running it

```bash
make grade PART=part-10-production-rag     # red until you finish
```

Around 50 assertions. Most run in milliseconds on scripted rankings; the last
five run the real pipeline over 145 chunks with two recordings, and two of them
are the finding this part exists for — the same cross-encoder, the same six
questions, right on one chunker's output and wrong on another's.

Stuck on `fuse`? Write the score first and the ordering second, then ask what
happens when two arms return the same document as two different objects.
