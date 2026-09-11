# Part 19 — Agentic RAG: retrieval as a decision

Parts 09 to 12 built a retrieval pipeline that always retrieves. A question
arrives, five passages are fetched, an answer comes back. Part 13 changed that
without much ceremony: it registered `search_docs` as a tool the model may
choose, and from that moment the product had agentic RAG. Nothing since has
asked what the choice was worth.

That is not an oversight peculiar to this curriculum. Of the forty-one audited
repositories, not one measures an agentic retrieval loop against single-shot
RAG on the same question set. There are excellent implementations — the primary
source for this part is a production LangGraph service with a guardrail, a
document grader, a query rewriter and an attempt cap, and its cap is checked
*before* the request is built, which Part 15 found exactly one third-party agent
runtime doing. What there is not, anywhere, is a table with both arms in it.

This part is that table, arranged so that as much of it as possible is settled
before a token is spent. That arrangement is not fastidiousness. *"The agent
retrieved better"* is an accuracy claim, and accuracy moves when a vendor ships
a checkpoint; so a negative result resting on accuracy has a shelf life. Three
of the four things measured here need no model at all.

## Four decisions, and three of them are made silently

Start by naming what is being decided, because the word "agentic" usually
attaches to one of these and the other three happen anyway.

| point | the question |
|---|---|
| `scope` | answer this turn at all? |
| `retrieve` | does it need retrieval? |
| `enough` | does this context answer? |
| `again` | retrieve once more, or stop? |

A pipeline that always retrieves has answered `retrieve` with *"yes, always"*
and has not written the classifier down, so nobody has measured how often that
is wrong. On the labelled set used here, six of thirty turns need nothing from
the corpus — a greeting, a closing, a question about the conversation, a sum —
and retrieving for them anyway costs thirty passages and eleven thousand
characters of prompt that nothing reads, because there is nothing in any of it
to read. Part 09 built the classifier for that decision and scored it with both
error rates. The point here is only that a decision nobody wrote down is a
decision nobody measured.

`enough` is the one everybody means. It is a **classifier**, which means it has
two error rates, a cost per error that is not symmetric, and a break-even.

## Before the loop: what is there to win?

Part 10 established a rule the hard way: *a reranker is worth exactly the
headroom the retriever left it.* On seventy-word chunks a cross-encoder changed
three of fifteen probes and two of the changes were wrong; at twenty-five words
it took the same questions from 0.333 to 1.000. Neither half is a property of
the reranker.

The same rule applies to a second retrieval, and the headroom is computable from
the corpus with **no model and no loop**. Classify each question by what reaches
its answer: `single` when the first narrow retrieval already holds it, `join`
when it does not and a differently-worded second query does, `absent` when
nothing does at any depth.

On the fifty-eight-document corpus, at `k=5`, hybrid retrieval:

| class | n | share |
|---|---|---|
| already | 13 | 0.542 |
| reachable | 6 | 0.250 |
| unreachable | 5 | 0.208 |

More than half the set is already answered, where a loop can only lose — every
extra decision is a chance to reject a context that was fine. A fifth is
answered by nothing, where every retry is pure cost. The contested ground is a
quarter of the set, and that quarter is the ceiling on everything a retrieval
loop can ever add here.

Then the column that stops the quarter being read as the loop's: **one retrieval
at twice the depth reaches four of those six on its own**, for one call instead
of four.

There is a second finding buried in the labelling. Part 12 wrote twelve two-hop
questions and needed a knowledge graph for them. Measured at `k=5` on the hybrid
arm, **six of the twelve are answered by one retrieval**. Nothing about the
questions changed; the label was a property of the arm Part 12 was comparing
against. A question's class is a property of the corpus *and* of `k`, and this
part's question set records the `k` it was labelled at, along with the six
identifiers that moved.

## The grader is a classifier, and two of them are constants

The `enough` decision is made by a grader: given the question and what came
back, is this good enough to answer from? Here are five, scored over fifty-four
labelled `(question, context)` pairs in two declared layers. The gold label is
*can this context actually answer*, not *does it look related* — a passage on
the right topic that does not contain the figure is a false accept, and the loop
will answer from it.

| grader | acc | kappa | FA rate |
|---|---|---|---|
| always-relevant | 0.352 | +0.000 | 1.000 |
| never-relevant | 0.648 | +0.000 | 0.000 |
| length | 0.370 | +0.020 | 0.971 |
| overlap | 0.519 | +0.196 | 0.743 |
| oracle | 0.981 | +0.960 | 0.029 |

Read the kappa, not the accuracy. Two of the five rows are constants:

`always-relevant` **is single-shot RAG**. Every non-agentic pipeline in Parts 09
to 12 contains it implicitly — retrieve, then answer, whatever came back. Making
it an object is not a joke; it is what lets the baseline and the loop be one
program with one constructor argument different, so that a difference between
them is about the decision rather than about two codebases.

`length` is the audited production loop's `except` branch, reproduced from its
own code. It grades any context longer than fifty characters as relevant, which
is nine words, so it is `always-relevant` for any retrieval that returned
anything at all. Two things make that worth a row of its own. A broken grader
silently degrades an agentic loop to single-shot RAG and every number downstream
still looks like an agentic number. And the branch is reached by a bare
`except Exception`, so a rate limit, a malformed schema and a missing credential
all land there and all answer *"relevant"* — Part 15's rule about classifying a
fault before acting on it, one layer up.

The ceiling is **0.981, not 1.000**, and that matters. The oracle is handed the
gold fact and still fails an authored trap: a passage saying *Halloway Precision
units are certified to BS-4419* contains the fact and is about the wrong
supplier. A lexical check does not read subjects. Part 11 settled that a judge's
ceiling is two readings of the same rubric agreeing at κ +0.907, never 1.000;
the same discipline applies to an instrument you built yourself. Quote a ceiling
you measured.

### The two errors are not the same thing

A confusion matrix has no units. Supplying them is the whole reason to write
them down, because the two directions are not symmetric:

- a **false reject** buys one trip round the loop — a rewrite call, another
  retrieval, another pass through the answerer;
- a **false accept** buys a wrong answer, and only you know what that is worth.

`GradeCost.wrong` therefore defaults to zero, deliberately. A default that
quietly made one error direction free would be the flattering reading again, and
the arithmetic would then always recommend the grader that never rejects.

## The line nobody names

When a loop retrieves a second time, does it keep the first attempt's passages
or answer from the newest alone? Both are shipped designs, and no source in the
pool names the choice.

The audited loop **replaces**. Its `get_latest_context` walks the message list
backwards and returns the most recent tool message, so the answerer never sees
attempt one — while `add_messages` keeps every attempt in the graph state and
checkpoints it. It pays to store passages that nothing reads.

Replacing is cheaper and it breaks chains. On six two-hop questions:

| policy | held | whole | sent |
|---|---|---|---|
| replace | 1.000 | 0.833 | 15.0 |
| accumulate | 1.000 | 1.000 | 22.0 |

Both put the figure in front of the reader. Only one of them also carries the
reason it applies to the question. Asked *which certification covers the
Northgate Monitor Arm Dual*, the replacing loop retrieves the product page,
rejects it, retrieves the supplier's certification terms and answers from those
alone — and the context it answered from never mentions the monitor arm. The
answer is right and ungrounded.

Part 10 drew exactly this line with `fsllm.cite.verify`, separating a
*misattributed* claim from an *invented* one. That check runs after the answer
exists. `chain` runs before the reader is called, which is cheaper and blames
the right component: this is a retrieval-assembly failure, not a reader failure.

Accumulating cannot break a chain and is quadratic in attempts — attempt three
re-sends attempts one and two, including passages the loop's own grader has
already rejected. Neither policy is wrong. Not knowing which one you shipped is.

## Five arms, one corpus, three refusal columns

Everything except the decision is held fixed: the same corpus, the same hybrid
retriever, the same reader, the same chunker. Twenty-four questions, the six
no-retrieval turns excluded and the exclusion stated.

| arm | held | calls | sent | budget |
|---|---|---|---|---|
| single k=5 | 0.542 | 1.00 | 5.00 | 5 |
| single k=10 | 0.708 | 1.00 | 10.00 | 10 |
| loop replace | 0.792 | 2.92 | 12.29 | 10 |
| loop accum. | 0.792 | 2.92 | 14.04 | 10 |
| agentic loop | 0.792 | 2.50 | 8.88 | 15 |

`held` is *measured* — the real retriever, no model anywhere. `calls` and `sent`
are measured. `budget` is arithmetic. Whether the reader produced the answer is
a *fixture* column, a fact about an authored behaviour file that declares
itself, and it moves only because the retrieval moved.

Part 14's ledger refuses to average across `tools`; Part 18's refuses to average
across `bound`. This one adds a third: **`budget`**, the passages an arm was
allowed to see. *"The same k"* is ambiguous for a loop in precisely the way
*"the same bound"* was ambiguous for a team, and the ambiguous reading is the
flattering one again. An arm that retrieves twice at `k=5` has read ten
passages; its honest baseline is one call at ten, not one call at five. Without
that row the headline is a context-budget comparison wearing an agency costume.

The refusal on `bound` fires on the **unit**, not the value. One retrieval
against two is the treatment — it is what the comparison is about. Two
retrievals against three steps is an ambiguity, and refusing on the value would
fire the refusal on the only question this part answers.

The two intervals, both paired and binary:

- against `single k=5`: **+0.250 [+0.083, +0.417]**, significant, at 2.92x the
  calls and 2.81x the passage-sends — and *not comparable*, on two counts;
- against `single k=10`: **+0.083 [+0.000, +0.208]**, inside the noise, at 2.92x
  the calls and 1.40x the passage-sends.

The first is the comparison every published agentic-RAG post makes. The second
is the honest one.

On the joins alone, at an equal budget of ten passages, `single k=10` holds four
of six and the loop holds six of six. That difference is the loop's only real
product, and it has a mechanism: **a targeted second query beats a wider first
one at the same passage count, because the second query names the bridge and the
question does not.** On twenty-four questions the interval around it is
+0.333 [+0.000, +0.667] and shrugs, which is what six events buy.

One caveat travels with the last row. The agentic arm runs an **oracle
trajectory**: its script searches a second time on exactly the questions
labelled `join` and nowhere else. Its row is what a perfect decider would score,
not what a model scored. Read it beside the grader table — the best grader
available on this corpus reaches κ +0.196 against that oracle's +0.960.

## The break-even

Here is the arithmetic the whole part exists to produce.

Two arms end up with the same passages in front of the answerer. They differ in
*when they commit*. One wide call fetches its context and answers, paying the
wide context on every question including the ones a narrow retrieval would have
settled. A loop fetches narrowly, spends a whole call asking whether that was
enough, and on some share `p` of questions spends two more — a rewrite and a
re-grade — before answering.

So the loop is buying the right **not** to pay for a wide context on `1 - p` of
the questions, and paying a per-call overhead on all of them to exercise that
right. There is a crossing point in `p`.

Measured on this corpus, one tool definition, estimated tokens:

```
prefix     86   system prompt + tools
question   13   re-sent every call
passage    87   one retrieved chunk
```

At an **equal budget** — `k=5` twice against one call at `k=10` — one wide call
is cheaper at every retry rate, because the loop pays two calls before it pays
for a single extra passage. Against the wide call that actually matches the loop
on the joins (`k=20`), the two cross at **0.513**. This corpus's measured retry
rate under the best grader available is **0.630**, which puts the wide call
ahead by about 9.5%.

Read the sign rather than the size. **The loop is cheaper when it is rarely
needed.** A team that reaches for an agentic loop *because* half its questions
need a second hop has reached for the arm that is losing at that rate — the
opposite of the intuition that motivates building one.

Three details make the number reproducible rather than decorative.

The **prefix** is the term nobody quotes. Part 17 measured a 1.44x spread in
tool-block size across eight runtimes for the identical three functions, so a
prefix taken from somebody else's table is a prefix about somebody else's
encoding. On this part's worked example the crossing is 0.513; on the capstone,
which registers two tools and a longer system prompt, the identical corpus
crosses at **0.322**. Nothing about the retrieval changed.

The **cap is not the cost**. At a retry rate of 0.630 under a cap of two, the
loop averages 1.63 retrievals. Quoting the cap is Part 15's `horizon` mistake —
the edge of a simulation read as a bound that fired.

And **the average of a quadratic is not the quadratic of an average**. Under an
accumulating policy the passage-sends grow quadratically in the attempt count,
so the expected cost has to be summed over the attempt-count distribution rather
than computed from the expected attempt count. Part 12 paid for that once
already, subtracting two modularities scored at two resolutions and reporting a
gain that was an artefact of the scale.

### Passages are prompt

The term that makes the arithmetic bite is one every published comparison
leaves out. A retrieval **happens once**; the passages it returned are re-sent
on every call after it that carries any. Each grade call carries the context it
is grading, the answer call carries the final one, and an accumulating loop
carries the earlier attempts again.

So `sent` is above `fetched` in every arm, including single-shot. A cost model
that counts retrievals is counting the cheap half.

## The rewrite that cannot change its mind

One last measurement, and it needs no corpus at all.

When the grade comes back bad, the loop rewrites the query. What is the rewriter
told? The audited implementation computes, on every attempt: the original
question, the query that actually failed, the grader's own stated reason, the
passages that came back, which attempt this is, and every query already tried.
Its rewrite node sends one of them.

```python
original_question = state.get("original_query")
prompt = REWRITE_PROMPT.format(question=original_question)
```

(the elided fallback is `or state["messages"][0].content`, which is the
same string by a different route)

`GradingResult` carries a `reasoning` field, the grader fills it in every time,
and the only consumer is the tracer.

This is not a quality judgement about a prompt. It is counting placeholders in a
string — Part 18's `structural` and Part 17's `losses` at a third boundary,
between a loop's own evidence and its next query. The template has a slot for
one of six, and the consequence is mechanical rather than aesthetic: **a rewrite
that is a function of the original question alone is the same rewrite on attempt
two and attempt three.** A deterministic rewriter re-issues one query until the
cap stops it, and the loop terminates by exhaustion rather than by converging.
Nothing reports the difference.

Adding one field fixes the mechanism. A template that carries `attempt` is no
longer a constant function of the attempt, and every field it could carry is
already computed one node away.

## What to do with this

Agentic RAG is not a mistake. It is a lever with a price, and the price is
knowable in advance:

1. **Compute the headroom first.** It is a property of your corpus and your
   retriever, it costs nothing, and it bounds everything a loop can add. If it
   is zero the budget is free money.
2. **Try a bigger `k` before you try a loop.** On this corpus a wider single
   call reaches two thirds of the headroom for one call instead of four.
3. **Score your grader against "can this answer", not "is this related".** Both
   error rates, kappa beside accuracy, and a price on each direction.
4. **Decide the context policy on purpose,** and check the chain rather than the
   fact. A right, ungrounded answer passes every retrieval metric in Part 11.
5. **Compute the break-even with your own prefix,** and put your measured retry
   rate on it.

And the column that makes any of it publishable: an arm that read more passages
is not an arm that decided better. Write the budget down.

## What this part does not measure

Three gaps, stated rather than papered over.

**No model produced any of this.** The graders are deterministic, the second-hop
queries are authored, the reader is an authored behaviour file that declares
itself, and the agentic arm's trajectory is an oracle. Every number here is
either arithmetic or a measurement of the retrieval, and the one accuracy-shaped
column is labelled as a fact about a fixture. What is deliberately absent is
what a real model decides — which is the number that moves when a vendor ships,
and is exactly why the weight sits elsewhere.

**Twenty-four questions cannot separate two arms on accuracy,** and the
intervals say so. The honest result is not an accuracy comparison; it is a cost
model with both arms' terms written out.

**A wide context has a cost this part cannot price.** One call at `k=20` puts
twenty passages in front of a reader, and whether that degrades the answer is a
property of the model reading it. The reader here is deterministic, so it
cannot. That is the one column where the loop might yet earn its keep, and
measuring it needs the thing this part deliberately does without.
