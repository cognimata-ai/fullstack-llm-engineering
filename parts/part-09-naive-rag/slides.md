% Part 09 — Naive RAG and its failure catalogue
% Fullstack LLM Engineering

# The pipeline, and what it hides

## Naive RAG is three lines

```python
hits = search(question, k=5)
context = assemble(hits, budget=6000)
answer = read(question, context.text)
```

- everything else refines one of them
- 7 of 22 probes answered on our corpus
- 15 failures, **one symptom**

::: notes
Parts 06-08 built every piece. Putting them together is forty lines. The rest of
this part is about taking it apart again.
:::

## One symptom, eight causes

- a wrong answer is not a diagnosis
- 8 causes, 5 stages, fixes in 4 parts
- some fixed by a chunker
- one fixed by not retrieving at all
- three not fixed in Part 09 or 10

::: notes
Guessing which, from the answer text, is how retrieval systems get tuned by
feel. This part builds the thing that stops the guessing.
:::

## What the pool does not have

- many working pipelines, several good
- none takes one apart
- no engineered failure corpus
- no probe that fails every time
- no procedure from symptom to stage

# Holding the reader fixed

## The reader is deliberately stupid

```python
shared = question_words & sentence_words
score = len(shared) / len(words) ** 0.5
```

- returns a context sentence, verbatim
- worse than anything you would ship
- and the only reproducible choice

::: notes
A catalogue run against a frontier model measures the model and the pipeline at
once and cannot say which failed. It also moves every time a vendor ships a
checkpoint.
:::

## What that buys

- every failure is the pipeline's
- offline, deterministic, no key
- `ModelReader` is the same seam
- run both: the rung **changes**

::: notes
That the diagnosis changes with the reader is the argument for having a ladder
rather than a hunch.
:::

# The finding that reorganised the part

## One cut can never fail recall

- gold is a span, threshold is 0.5
- cut at *j*: pieces are *j* and *L−j*
- the larger is always ≥ *L*/2
- so some chunk always counts as a hit
- 86 of 86 cut positions, measured

::: notes
Span-overlap recall is structurally blind to the damage a chunker does most
often. Not an argument against the metric — an argument that recall is a ceiling.
:::

## So pin a fact, not a similarity

- one figure, code or name per probe
- `14.00`, `SKU-0908`, `5 working day`
- says *which* part went missing
- needs no model, runs in a second
- checkable at every stage

::: notes
Match on token boundaries. A plain `in` finds a fabricated 2 inside SKU-0902 and
passes every single-digit invention there is. That was a real bug here.
:::

## A chunk answers only if both hold

```
covers(chunk, case, overlap)
    and fact_in(chunk.text, fact)

```

- span alone: 51% of a sentence scores 1.0
- fact alone: `14.00` with no header row
- a number without its sentence is a number

# The catalogue

## Eight failures, in pipeline order

| Stage | Failure | Fixed in |
|---|---|---|
| before | needless-retrieval | 09 |
| before | gate-miss | 09 |
| corpus | unanswerable | 11 |
| chunking | boundary-damage | 07 |
| retrieval | retrieval-miss | 10 |
| assembly | assembly-loss | 05 |
| generation | dilution | 10 |
| generation | ungrounded | 10 |

## The ladder

```
not query_bearing  -> NEEDLESS or None
not retrieved      -> GATE_MISS
not in_corpus      -> UNANSWERABLE
not chunk_holds    -> BOUNDARY_DAMAGE
not hit_holds      -> RETRIEVAL_MISS
not fact_in_prompt -> ASSEMBLY_LOSS
not fact_in_answer -> DILUTION
support < 1.0      -> UNGROUNDED

```

## Order is the whole design

- several rungs true at once
- destroyed span ⇒ no hit holds it
- report that and you tune a reranker
- to recover a chunk that does not exist
- **earliest stage wins**

::: notes
The rungs are dependent, not independent. fact_in_context means nothing until
something was retrieved. That is why it is a ladder.
:::

## The first rung short-circuits

- a refused greeting has no fact
- fall through and it is "unanswerable"
- every hello becomes a coverage gap
- behaving correctly is not a failure
  with a different name

# What it measures

## Twenty-two probes, naive config

```
needless-retrieval    4
gate-miss             0
unanswerable          3
boundary-damage       3
retrieval-miss        0
assembly-loss         0
dilution              5
answered              7

```

## Change one parameter each

| config | miss | assembly | dilution |
|---|---|---|---|
| k=5, 6000 | 0 | 0 | 5 |
| k=1, 6000 | 2 | 0 | 3 |
| k=5, 700 | 0 | 2 | 3 |

::: notes
Same corpus, same questions, same seven right answers. A different thing to go
and fix. That redistribution is the product of this part.
:::

## Recall is a ceiling, not an estimate

| k | recall | answered | signal |
|---|---|---|---|
| 1 | 0.667 | 0.467 | 0.238 |
| 5 | 0.933 | 0.467 | 0.067 |
| 10 | 1.000 | 0.467 | 0.036 |
| 20 | 1.000 | 0.467 | 0.024 |

::: notes
Recall climbs to 1.000. The answer rate ends where it started. The prompt grows
fifteenfold. Report recall alone and a larger k is free.
:::

## Boundary damage, priced

| probe | arm | recall | answers |
|---|---|---|---|
| b01 | fixed | 1.000 | 0.000 |
| b01 | sliding | 1.000 | 1.000 |
| b03 | fixed | 1.000 | 0.000 |
| b03 | structural | 1.000 | 1.000 |

::: notes
Nine rows in the full table, all 1.000 on span recall. This is the price of Part
07's structural and sliding arms in the only currency that shows it.
:::

## A toy corpus lies

- 3 documents, 11 chunks
- `top_k=5` is 45% of the corpus
- it retrieves the other half of the table
- damage real, demonstration not
- fixtures go **into** the 54-article base

# Gates and grounding

## A gate has two error rates

- 0 refused questions
- 1 needless retrieval, of 26 turns
- `"no thanks, the other one"`
- cheap error: a wasted scan
- expensive error: a refused question

::: notes
The expensive direction is strictly worse than the failure the gate was added
to prevent. Ship both numbers.
:::

## Not a fix for a pronoun

- `"what about those?"` passes the gate
- and should — it is a question
- retrieving for it is still useless
- the referent is in the previous turn
- that is Part 10's query rewriting

## Grounding, lexically

```
answer:  ...takes 12 working days and
         Evri handles it.
checked: 4 claims, 50% supported
missing: 12, Evri

```

- figures, and names not sentence-initial
- floor is 1.0, not 0.8

## And what it abstains on

- nothing checkable ⇒ **abstain**
- 1.0 there means "trust a check
  that did not run"
- fluent, wrong, qualitative: passes
- citations are Part 10; judged, Part 11

::: notes
Part 06's function-word gate arriving from a different direction. A metric has a
domain of validity.
:::

# Shipping it

## v0.9 knows when it failed

- retrieval gate, measured both ways
- grounding check on every answer
- `/blame` — the ladder on the last turn
- `/catalogue` — 22 probes per build
- `/gate` — the two error rates

## Live, the ladder is half blind

- decidable: did it retrieve, is it grounded
- undecidable: the other five rungs
- they need to know the right answer
- `/blame 14.00` runs the whole ladder
- production has no gold labels

::: notes
The command reports the asymmetry rather than inventing a diagnosis to fill a
field.
:::

## Not in the catalogue

- conflicting sources
- multi-span answers
- staleness

::: notes
Each needs a judgement the pipeline's own evidence cannot supply. A reproducible
catalogue is built from checks a machine can run offline. Knowing where the
boundary is stops the catalogue becoming a worry list.
:::

## What Part 10 gets

- `retrieval-miss` → rewrite, fuse
- `dilution` → rerank
- `ungrounded` → citations
- and the tally to prove it worked
- "four failures left generation"
