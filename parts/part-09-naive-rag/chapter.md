---
title: "Naive RAG: the smallest pipeline, and the eight ways it lies"
subtitle: "Part 09 · Stage 2 — Giving it your data"
author: "Cognimata · Fullstack LLM Engineering"
---

# One symptom, eight causes

Parts 06 to 08 built the pieces: ingestion that knows when it failed, three
chunkers that keep the span they came from, two retrieval arms with measured
recall, and an index decision made on numbers rather than on habit. Putting them
together is three lines.

```python
hits = retriever.search(question, k=5)
context = assemble(hits, budget_chars=6000)
answer = reader.read(question, context.text)
```

That is retrieval-augmented generation. `fsllm.rag` is 133 lines of code around
those three — prompt assembly, two interchangeable readers, a gate seam and the
records that make a failure legible — and no framework. Everything else anyone
adds is a refinement of one of the three lines, and this part is about what they
get wrong before any refinement is applied.

They get a lot wrong. On this curriculum's own corpus, with a frozen probe set
and a deterministic reader, the naive pipeline answers **seven questions out of
twenty-two**. That is not a scandal — a first draft is allowed to be a first
draft. What matters is that those fifteen failures arrive as one symptom, *a
wrong answer*, and have **eight different causes at five different stages**,
with fixes in four different parts of this curriculum. Some are fixed by
changing a chunker. One is fixed by not retrieving at all. Three are not fixed
in this part or the next.

Guessing which is which, from the answer text, is how retrieval systems get
tuned by feel. This part builds the thing that stops the guessing.

## What no source in the pool has

Across forty-one audited repositories there are many working RAG pipelines and
several good ones. `ed-donner/llm_engineering`'s `week5` is a clean, honest
implementation; `oxbshw/LLM-Agents-Ecosystem-Handbook`'s `rag_doc_qa` is a
compact single-file version of the same shape. Both build the pipeline. Neither
takes it apart.

What is missing everywhere is the diagnostic step. A tutorial shows a question
that works, and sometimes a paragraph on "common pitfalls" — chunk size, prompt
wording, "try a reranker". None of them has a corpus engineered to fail in a
named way, a probe that triggers the failure every time, and a procedure that
takes a wrong answer and returns the stage responsible.

So that is what Part 09 authors: a **catalogue** of eight failures with a
reproducible demonstration of each, and a **ladder** that assigns a wrong
answer to a stage from evidence the pipeline already has.

## Hold the reader fixed and stupid

One decision shapes everything else here. The reader in the labs is not a
language model. It is an extractive reader: it splits the assembled context into
sentences and returns the one sharing the most content words with the question.

```python
score = len(question_words & sentence_words) / len(sentence_words) ** 0.5
```

That is worse than anything you would ship. It is also the only way the numbers
in this chapter mean what they say.

A failure catalogue run against a frontier model measures the model and the
pipeline at once and cannot say which one failed. It is also not reproducible:
the numbers move every time a vendor ships a checkpoint, and a reader that
sometimes recovers from a bad chunk turns "the chunker cost us four points" into
"the chunker cost us four points on Tuesday". Holding the reader fixed makes
every failure the pipeline's, which is the claim this part needs to be able to
make.

`ModelReader` is the same seam with `llm_call()` behind it, so the identical
pipeline runs on Ollama or on a frontier model, and the last lab runs the
catalogue both ways. The rung the ladder lands on *changes*, which is itself the
argument for having a ladder.

The reader's own two limits are worth stating, because they show up in the
results. It cannot answer from a table or a numbered list, since neither is a
sentence. And it returns text verbatim, so it can be wrong and can never be
ungrounded — the last rung of the ladder is unreachable for it by construction.

## The finding that reorganised this part

Part 07 froze fifty questions against document *spans*, and scores a chunk as a
hit when it covers at least half the answering span. Part 08 inherited that. The
first draft of Part 09 built a document with a fee table, cut it with a 70-word
window, and expected the recall number to fall.

It did not move. Not by a little — at all, on every probe, under every chunker.

The reason is arithmetic, and once seen it cannot be unseen. **At
`min_overlap = 0.5`, one boundary can never fail the check.** Cut a span of
length *L* at any point *j* and the two pieces are *j* and *L−j*; the larger is
at least *L/2*; so some chunk always covers at least half and always counts as a
hit. The notebook checks all 86 cut positions on one span and finds a hit at
every one of them.

So span-overlap recall is *structurally blind* to exactly the damage the
chunker does most often. A chunk holding 51% of a sentence scores identically to
one holding all of it, and the figure is in the other 49%.

That is not an argument against the metric — Part 07 needed a chunker-independent
score and this is one. It is an argument that **retrieval recall is a ceiling on
answer quality and not a measurement of it**, and that a failure catalogue needs
a different instrument.

### Pin a fact, not a similarity

The instrument is a **fact**: one figure, code or name per probe that the answer
has to carry. `14.00`, `SKU-0908`, `5 working day`.

A fact beats a similarity score for three reasons. It says *which* part of the
answer went missing, so a failure can be read rather than inferred. It needs no
model, so a grader runs offline in a second. And it can be checked at every
stage of the pipeline with the same call, which is what makes a ladder possible
at all.

The matching is on token boundaries rather than substrings, which sounds
pedantic and is not: a plain `in` finds a fabricated `2` inside `SKU-0902` and
inside `150.00`, and passes every single-digit invention there is. That bug was
in the first version of the groundedness check and reported a made-up two-day
delivery estimate as supported.

With the fact in hand, "can this chunk answer?" becomes a conjunction, and both
halves are load-bearing:

```python
def holds_answer(chunk, case, fact, overlap):
    covered = covers(chunk, case, overlap)
    return covered and fact_in(chunk.text, fact)
```

The span alone is not enough, for the reason above. The fact alone is not enough
either, and for the mirror reason: the chunk holding the tail of a cut table
contains `14.00` and does not contain the header row that says `14.00` is a
surcharge. A number without the sentence around it is not an answer. It is a
number.

## The catalogue

Eight failures, in pipeline order. Each is an information loss at one of the
arrows in `chunk → embed → top-k → assemble → generate`, plus one at the turn
that should never have entered the pipeline.

| Stage | Failure | Tell | Fixed in |
|---|---|---|---|
| before | needless-retrieval | no content word | Part 09 |
| before | gate-miss | gate refused it | Part 09 |
| corpus | unanswerable | not in corpus | Part 11 |
| chunking | boundary-damage | no chunk has it | Part 07 |
| retrieval | retrieval-miss | not in top-k | Part 10 |
| assembly | assembly-loss | cut by budget | Part 05 |
| generation | dilution | in prompt, unused | Part 10 |
| generation | ungrounded | claim invented | Part 10 |

**needless-retrieval.** The pipeline retrieved for a turn that was not asking
the corpus anything. "hello" costs an encode, a scan and two thousand tokens of
context whose only possible effect is to steer the reply away from the greeting
it is answering. v0.8 did this on every turn.

**gate-miss.** Its mirror, and the reason the gate ships with numbers rather
than with confidence. A gate is a classifier; a classifier has two error rates;
and the expensive one here is a refused question, which is a worse failure than
the one the gate was added to prevent.

**unanswerable.** Nothing in the corpus answers it, and the retriever returned
five chunks anyway, because a dense retriever always returns *k*. There is no
zero. BM25 sometimes returns nothing, which looks like a gate and is a
coincidence — it fails the moment the question shares one token with anything.

**boundary-damage.** No chunk holds the answer, because the chunker cut the fact
away from the context that gives it meaning. Nothing downstream can repair this:
the ceiling is below 1.0 before a single query is issued.

**retrieval-miss.** A chunk holds the answer and top-*k* did not return it.

**assembly-loss.** A retrieved chunk holds the answer and the context budget cut
it before the prompt. Distinct from the one above and with a different fix, and
a pipeline that reports what it dropped is the only one that can tell them
apart.

**dilution.** The answer was in the prompt and the reader used something else.
On this corpus that is most often the near-duplicate case: twenty-six product
pages differing by a name, a price and a warranty term, five of them in the
prompt, and the differentiating token is exactly what an embedding compresses
away.

**ungrounded.** The answer carries figures or names the context does not
support.

### The ladder, and why order is the whole design

```python
if not evidence.query_bearing:
    return NEEDLESS if evidence.retrieved else None
if not evidence.retrieved:
    return GATE_MISS
if not evidence.in_corpus:
    return UNANSWERABLE
if not evidence.chunk_holds:
    return BOUNDARY_DAMAGE
if not evidence.hit_holds:
    return RETRIEVAL_MISS
if not evidence.fact_in_prompt:
    return ASSEMBLY_LOSS
if not evidence.fact_in_answer:
    return DILUTION
if evidence.support < 1.0:
    return UNGROUNDED
return None
```

Several rungs are true of the same turn, and reporting the wrong one costs a
sprint. A span the chunker destroyed is *also* a span no retrieved chunk holds,
so `retrieval-miss` is true — and acting on it means tuning a reranker to
recover a chunk that does not exist. Earliest stage wins.

The rungs are dependent rather than independent, too. `fact_in_context` means
nothing until something was retrieved; `support` means nothing until there is an
answer. The order encodes those dependencies, which is why this is a ladder and
not a set of flags.

The first rung **short-circuits**, and that is not cosmetic. A greeting a gate
correctly refused has no fact, so the fact is not in the corpus, so a ladder
that merely skipped the first rung would report `unanswerable` — and every
"hello" in the log would show up as a coverage gap. Behaving correctly is not a
failure with a different name.

## Running it

Twenty-two probes: three boundary, six near-duplicate, three unanswerable, four
greetings, six controls from Part 07's frozen fifty. Fifty-seven documents, 124
chunks under a fixed word window, one dense arm, `k=5`, no gate. The naive
configuration, in other words — what the ToC asks this part to build and what
everybody writes first.

```
stage             failure               n
before retrieval  needless-retrieval    4
before retrieval  gate-miss             0
corpus            unanswerable          3
chunking          boundary-damage       3
retrieval         retrieval-miss        0
assembly          assembly-loss         0
generation        dilution              5
generation        ungrounded            0
—                 answered              7
```

Every probe lands on the rung it was written for. That is worth a sentence of
suspicion rather than satisfaction: a catalogue that always confirms itself is
a catalogue that was fitted to its own examples. Two things guard against it
here. The boundary documents are generated against a *property* — the generator
grows a padding paragraph one sentence at a time until a fixed window cuts the
fact away from its header and a structural chunker does not, and refuses to
write a file if no length works. And the six controls come out of Part 07's
frozen set unmodified, so a change that broke the pipeline would move them.

Two rungs read zero in that run, and neither is unreachable. Change one
parameter each:

```
configuration    ok   miss  assembly  dilution
k=5, 6000 chars   7      0         0         5
k=1, 6000 chars   7      2         0         3
k=5,  700 chars   7      0         2         3
```

The four columns not shown do not move: four needless retrievals, three
unanswerable and three boundary-damaged in every configuration, because none of
them is a function of *k* or of the budget.

Same corpus, same questions, same seven right answers, same fifteen wrong ones —
and a different thing to go and fix. Starving *k* moves three failures into
retrieval; starving the context budget moves two into assembly. That
redistribution is the whole product of this part. "Recall fell two points" tells
you to worry. "Three failures moved from generation into chunking" tells you
which commit to look at.

## Boundary damage, priced

Three engineered documents — a surcharge table, a numbered clause list, a long
conditional sentence — each built so a 70-word window separates the fact from
the text that explains it.

| probe | arm | span recall | can answer |
|---|---|---|---|
| b01 | fixed | 1.000 | 0.000 |
| b01 | sliding | 1.000 | 1.000 |
| b01 | structural | 1.000 | 1.000 |
| b03 | fixed | 1.000 | 0.000 |
| b03 | sliding | 1.000 | 1.000 |

Nine rows in the full table, every one of them 1.000 on span recall. The chunker
decides whether the retrieved chunk can answer and the retrieval metric never
moves. This is the price of Part 07's structural and sliding arms, expressed in
the only currency that shows it.

There is a footnote worth more than most main text. Run those same three probes
against a corpus of *only* the three engineered documents — eleven chunks — and
`fixed` looks almost as good, because `top_k=5` retrieves 45% of the corpus
including the chunk holding the other half of the table. The damage is real and
the demonstration is not. **A failure shown on a toy corpus is a property of the
corpus size.** The fixtures go into the 54-article knowledge base for that
reason, not beside it.

## Recall is a ceiling, not an estimate

Sweep `top_k` over the fifteen answerable probes:

| top_k | span recall | answered | signal share | chars |
|---|---|---|---|---|
| 1 | 0.667 | 0.467 | 0.2379 | 371 |
| 3 | 0.800 | 0.400 | 0.0947 | 1,159 |
| 5 | 0.933 | 0.467 | 0.0670 | 1,933 |
| 10 | 1.000 | 0.467 | 0.0359 | 3,922 |
| 20 | 1.000 | 0.467 | 0.0235 | 5,811 |

The fact reaches the prompt on every one of the fifteen probes from `k=5`
onward, so the middle column is not being held down by a retrieval problem.

Read the first and third columns together. Span recall climbs from 0.667 to
1.000. The answer rate ends exactly where it started, having dipped in the
middle. Every question this pipeline gets wrong at `k=5` was retrieved
perfectly, and no amount of further *k* fixes one of them.

Meanwhile the prompt grows fifteenfold and the answering span's share of it
falls by a factor of ten — `signal_share`, the fraction of the assembled context
that is the sentence you actually needed. At `k=20` the answer is 2.35% of what
the model reads and the other 97.65% is text the retriever also thought was
relevant.

Report recall alone and a larger *k* is free. Report all five columns and it is
a purchase, with the price on the ticket.

## Two things a gate is, and one it is not

v0.9 stops retrieving for turns that are not asking the corpus anything. The
rule is as cheap as it gets — a content word outside a closed greeting
vocabulary — and it is deliberately not a classifier you would have to train,
because the point is that a cheap rule *with a measured error rate* beats an
expensive one without.

Against twenty-six labelled turns: **nought refused questions, one needless
retrieval.** The one is `"no thanks, the other one"`, which carries the ordinary
content word "other". That single number is the honest half of the feature, and
it is printed by `/gate` rather than asserted in a docstring.

It is worth being precise about why the expensive direction is expensive. A
needless retrieval costs an encode and some tokens. A refused question returns
nothing to a user who asked something the corpus could answer — a strictly worse
outcome than the noise the gate was added to remove. Shipping the first number
and not the second is how a fix becomes a new failure.

And one thing the gate is not: a fix for `"what about those?"`. That turn passes
— "about" is a content word — and retrieving for it is still useless, because
the referent is in the previous turn rather than in the words. That is query
rewriting, and it is Part 10's. Keeping the two apart is why the probe set
labels a turn's *should-retrieve* separately from whether the pipeline can
answer it.

## A groundedness check that knows what it cannot see

The last rung needs to know whether an answer said something its context did
not. Without a model, that means checking what a lexical scan can check:

- every **figure** in the answer, and
- every **name** — a capitalised term that is not the first word of its
  sentence, because capitalisation there is orthography and no regular
  expression tells "The" from "Klarna" in that position.

Each is looked for in the context on token boundaries. On a constructed answer:

```
answer:      Delivery to the Channel Islands takes 12 working days and Evri handles it.
checked:     4 claims, 50% supported
unsupported: 12, Evri
```

Two properties make it usable and one makes it honest.

The floor is **1.0**, not something softer. A single fabricated number is the
whole failure; a threshold of 0.8 on a two-figure answer permits one invention.

The check **abstains** when nothing is checkable. An answer with no figures and
no names has no claims this instrument can see, and returning 1.0 would report
"fully grounded" for a fluent paragraph of invention. That is the same mistake
Part 06's quality gate exists to avoid, arriving from a different direction, and
the fix is the same: a metric has a domain of validity and a metric that returns
a number for every input has confused having a number with knowing something.

The honest part is what it misses. A fluent, wrong, entirely **qualitative**
answer scores as fine, because there is nothing in it to check. Sentence-initial
inventions are invisible. Structural citations are Part 10 and a judged
groundedness score is Part 11; this is the cheap check that runs on every turn
in between, and its limits are printed next to its results.

## What the ladder cannot do live

`/blame` in v0.9 puts the last answer on the ladder, and running it on real
traffic exposes an asymmetry worth understanding before you build a dashboard
around it.

Live, only the bottom of the ladder is decidable. Whether retrieval ran, and
whether the answer's claims are in the context, are facts about the turn. The
five rungs above them — is it in the corpus, did the chunker keep it, did top-*k*
return it, did the budget cut it, did the reader use it — all need to know what
the answer *should have been*, and production traffic does not come with a gold
label.

So the command reports what it can and says what it cannot, and takes an
expected fact as an argument for the rest: `/blame 14.00` runs the whole ladder.
That is a realistic workflow — a support engineer knows the answer should have
been 14.00 — and it is the honest shape of the tool rather than a diagnosis
invented to fill a field.

`/catalogue` is the other half: the committed probes, offline, on every build.
It reaches the rungs `/blame` cannot because the probes carry gold spans, and it
deliberately does **not** call a model, so the two generation rungs read zero.
What it measures is the ceiling — whether the pipeline put the answer in front
of the model at all. That is the half you can check on every commit for nothing,
and the half no amount of prompting recovers.

## What is not in this catalogue

Three failures are real, common and absent here, and saying so is part of the
work.

**Conflicting sources.** Two documents disagree; both are retrieved; nothing
says which wins. A pipeline with no notion of recency or authority presents one
of them and the choice is arbitrary.

**Multi-span answers.** The general rule is in one document and the exception in
another, and `top_k` has no notion of *enough*.

**Staleness.** The corpus was right when it was indexed.

Each needs a judgement the pipeline's own evidence cannot supply — which
document is authoritative, how many spans this question needs, what the world
looks like now. A reproducible catalogue is built from checks a machine can run
offline against committed data, and those three are outside that boundary. They
belong to Part 11's judged evaluation and to the operational parts in Stage 5.
The boundary is not a gap; knowing where it is is what stops the catalogue from
becoming a list of things somebody once worried about.

## What Part 10 gets

A pipeline, a probe set, eight named failures with reproducible demonstrations,
and a procedure that says which of them fired. The catalogue is the argument for
everything in Part 10 — and, more usefully, it is the way you will find out
afterwards whether any of it worked.

Three rows of that tally are Part 10's directly. `retrieval-miss` is what query
rewriting and rank fusion are for. `dilution` is what a cross-encoder reranker
is for: the answer was in the prompt and something else outranked it. And
`ungrounded` is what citations are for — not a lexical scan after the fact, but
a structural requirement that every claim name the passage it came from.

Two things to carry into it. The first is that Part 10's techniques will each be
measured against the same twenty-two probes and the same tally, so "the reranker
helped" becomes "four failures moved out of generation". The second is the
warning the audited pool provides for free: `NirDiamant/RAG_Techniques` adds BM25
scores in **corpus-index order** to vector scores in **similarity order**, which
is a fusion that reliably produces a plausible ranking of the wrong documents.
Part 10 writes reciprocal rank fusion properly, and now has a catalogue that
would have caught that bug.
