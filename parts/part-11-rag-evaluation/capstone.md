# Capstone v0.11 — the product measures itself, and revises a decision

v0.10 shipped five upgrades behind five flags. v0.11 ships the thing that says
whether any of them helped, and the first answer it gave was that one of them
did not.

```bash
FSLLM_PATH=fake uv run python parts/part-11-rag-evaluation/capstone/app.py --demo
FSLLM_PATH=local uv run python parts/part-11-rag-evaluation/capstone/app.py
```

## What changed

| | v0.10 | v0.11 |
|---|---|---|
| scoring the live config | probe tally only | `/eval` — six metrics, settings quoted |
| comparing two configs | by hand | `/regress` — paired, with an interval |
| judging an answer | lexical, figures only | `/judge` — two dimensions, names its judge |
| eval-set health | a hash that raises | `/audit` — which questions rotted |
| fusion | RRF by default | weighted sum by default, **measured** |

## The four commands

**`/eval`** scores whatever this session actually built — whichever arms,
whichever flags — against Part 07's frozen fifty and this part's graded judgment
set. It prints `k`, the relevance threshold, the gain convention and the judgment
fingerprint above the table, because a metric without those four is not
reproducible and will be quoted anyway.

It also refuses. A relevance judgment is a character offset into a document; run
against a corpus whose text has moved, every grade is about a different sentence
and the report is confident nonsense. So `Judgments.verify` runs before anything
is computed, and a failure prints one sentence and a pointer to `/audit`.

**`/regress`** compares against a committed baseline with `fsllm.stats.compare`
— a paired bootstrap interval, and an exact McNemar test where the measurement
is binary. It refuses to compare across a different judgment fingerprint: two
runs quoting different fingerprints are two experiments whatever the table says.

`/regress save` freezes the current configuration. The committed baseline is
**v0.10's own shipped configuration**, so the first thing the command reports is
what v0.11 changed.

**`/judge`** grades the last answer on two dimensions that must not be
collapsed: is it *right*, and is it *supported by the passages it was shown*. An
answer can be right and ungrounded — the model knew it without the corpus, and
will be wrong the next time it does not.

On a real path the judge is a model through `call_structured`. Offline it is the
lexical one, and the command prints what that is worth rather than hiding it:
accuracy exactly at the majority baseline, a lift of +0.000, and six of eight
fluent wrong answers graded right. `/judge report` shows both error rates and
the kappa on the part's labelled answer set.

`ModelJudge` **raises** on a malformed reply rather than degrading, which is the
opposite of `ModelRewriter`. A failed rewrite costs a worse ranking; a failed
judgement that quietly returns "right" turns the whole evaluation into a rubber
stamp. Degrade where the fallback is safe, raise where it is not.

**`/audit`** reports drift between the frozen eval set and the corpus in front
of it: how many cases still point at their own sentences, which have rotted,
which name a document that is gone, and how much of the corpus fifty questions
reach at all. The last number is 41%.

## The decision v0.11 reversed

Part 10 chose reciprocal rank fusion over Part 08's weighted score sum. Its
reasoning is on the record and it was not careless: the two arms were "two
questions apart with an interval that touches zero", so the choice was between a
tuned weight and no weight rather than between two quality levels, and the
version without a tuned parameter won.

That interval was computed on **presence at k**. Scored on rank instead, over the
same fifty questions, the same corpus and the same recorded encoder:

```
mrr   rrf - weighted: -0.087 [-0.153, -0.033]  significant
ndcg  rrf - weighted: -0.071 [-0.124, -0.028]  significant
hit   rrf - weighted: -0.040 [-0.100, +0.000]  inside the noise
```

The mechanism is not subtle. The weighted sum puts the answering chunk **first**
on 46 of 50 questions; RRF on 40. Six answers moved down the list, and every
number Part 10 looked at was blind to that by construction — presence at five
does not change when a result slides from rank one to rank three.

Part 10's own reference notes say *measure the order, never presence at k* —
about the reranker, one section after choosing the fusion on presence at k. The
lesson generalises past this repository: **a metric you chose for one comparison
will get reused for the next one, where it may be the wrong instrument.**

So `FUSE_BY_DEFAULT` is now `False`. Nothing is deleted: on a corpus where the
two arms disagree far more often than these do, a constant-free fusion may well
win, and `/fuse` plus `/regress` is how that gets retaken on someone else's
corpus rather than inherited from this one.

This is what the **v1** milestone means. Not "retrieval that is better" — that
was v0.8. *Retrieval you can prove is better*, where "prove" is narrow and worth
stating: a paired interval over fifty questions, against labels this repository
wrote and can re-derive from a committed script. It is not a claim about your
corpus, and the commands exist so it does not have to be.

## Two paths that were quietly wrong

The app moved directory, and two constants that resolved relative to it did not.
`PART10` pointed at Part 11's own `data/`, so the cross-encoder recording and the
authored rewrites vanished and `/ablate` silently dropped four of its eight rows
— no error, a shorter table. The OCR recordings had the same shape of bug
**already in v0.10**, resolving to a directory that has never held them.

Both are fixed here. The class is worth naming, because it is the one this
repository keeps meeting: *a path that resolves to a directory with nothing in
it fails by producing less output, and less output does not look like a
failure.* The same reasoning is why `load_judgments` and `load_answers` refuse a
file that does not declare its source instead of defaulting one.

## What it still cannot do

The offline judge is lexical and the part measures exactly how far that gets:
nowhere. A real judge needs a model, and this machine has neither a key nor a
local one, so `ModelJudge` is exercised only through its failure path.

The ceiling `/judge report` compares against is two readings of the same rubric
by the same author, which is optimistic. Two independent annotators disagree
more, and the gap between them is the real ceiling on any judge.

And `/eval` scores retrieval. Whether the answer was right is `/judge`'s
question, and on the free path the honest answer is that nothing here can tell
you.
