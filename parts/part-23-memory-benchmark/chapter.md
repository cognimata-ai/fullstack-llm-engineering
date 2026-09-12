# Memory systems in practice, and how to benchmark them

Part 22 built four kinds of memory and priced them over one conversation. This
part hands the decision to somebody else's questions, which is what a benchmark
is for. The benchmark in question is **LoCoMo** — ten multi-session
conversations, about two thousand questions, five categories — and it is the
standard reference for conversational memory.

The notebook that popularised it does not benchmark a memory system.

It builds the full conversation text, sends the whole thing to the model with
each question, and prints that column under the heading **Memory**. It then
sends no context at all and prints that column under **No-Memory**. Neither
column contains a memory system. The first is a long-context baseline and the
second is a control, and between them sits the entire space of things that
actually remember: a window, a summary, a store you retrieve from. The notebook
does not run any of them. Its own closing exercise says so, and asks the reader
to.

This part is that experiment, and the first half of it is an audit of the
instrument — because three of the things wrong with the benchmark are findable
before any arm runs, with no model and no key.

## LoCoMo is not in this repository, and that is a licence rather than a choice

LoCoMo is published under **Creative Commons Attribution-NonCommercial 4.0**,
read from `snap-research/locomo/LICENSE.txt` at source. This curriculum is a
commercial work, so redistributing any of it here would be a licensing defect —
the same class of mistake this repository's source list exists to prevent. It
therefore joins the reference-only table: read it, characterise it, re-implement
independently, commit none of it.

`fsllm.longmem.read_locomo` reads a path *you* supply, and everything this part
publishes about LoCoMo is a measurement or a characterisation, which is a fact
about a published artifact rather than its expression. The corpus below is
authored for this curriculum: three conversations of seven sessions each, 366
turns, 48 facts stated exactly once, 60 questions across all five categories.
It shares LoCoMo's *shape* and none of its text, and it is what makes the
bake-off run offline and in CI.

Two notes for anyone following the popular notebook as written. Its
`load_dataset("snap-stanford/LoCoMo")` names a dataset that does not exist — the
request returns 401. The correct Hugging Face identifier, `adymaharana/locomo`,
declares `cc-by-nc-4.0` and contains a README and nothing else. The data is
`data/locomo10.json` in the GitHub repository.

## Three of the five category names are wrong

The five categories are integers in the data. They are named nowhere in it. So
every name in circulation is somebody's reading, and the reading that circulates
has categories 1 and 4 swapped and category 3 mislabelled.

The evidence is in the data and needs no model. Each question cites the turns
that answer it, so the share of questions citing *more than one* is a measurable
property of each category. On the published LoCoMo release:

| cat | ev/q | multi | derived |
|---|---|---|---|
| 1 | 3.12 | 0.98 | multi-hop |
| 2 | 1.17 | 0.12 | temporal |
| 3 | 2.05 | 0.49 | open-domain |
| 4 | 1.06 | 0.05 | single-hop |
| 5 | 0.00 | 0.00 | adversarial |

The categories are not the same size — category 4 is the largest at 841
questions and category 3 the smallest at 96 — which is its own reason to sample
a benchmark proportionally rather than flat.

Category 1 cites more than one evidence turn in 98% of its questions; category 4
does so in 5%. The circulated mapping calls the first *single-hop* and the second
*open-ended*. The dataset's own evaluation script settles it without any
arithmetic at all. Directly above the branch for category 1 it says:

```
# multi-hop eval by splitting entire phrase into
# sub-answers and computing partial F1 for each
elif line['category'] in [1]:
```

Category 2 is fixed just as firmly: the harness appends a date instruction to it
and to nothing else.

`fsllm.longmem.audit_categories` derives the names rather than asserting them, so
a reader on a different release gets their own answer instead of ours. It fires
on our corpus and on the real file identically.

This is not pedantry about labels. Per-category scores are the **entire**
diagnostic claim a benchmark of this shape makes; a single overall number is
what the per-category breakdown is supposed to improve on. With the names wrong,
a system that is weak at multi-hop reads as weak at single-hop, and the team
reaches for a better retriever when what they needed was a second hop.

## A benchmark is a dataset *and* a protocol, and only one of them ships

LoCoMo's harness does not ask its questions the way the data stores them. Two
categories get rewritten first:

```
as stored:  When did the bay refurbishment finish?
as asked:   When did the bay refurbishment finish? Use DATE of
            CONVERSATION to answer with an approximate date.
```

and every adversarial question becomes a forced two-way choice between the
stated distractor and *"Not mentioned in the conversation"*.

Ask the raw question instead — as the popular notebook does — and the temporal
column scores a date the model was never told to produce. What that column then
measures is partly instruction-following. Two people scoring "the same
benchmark" from the same file are running two different experiments, and neither
reports which.

`fsllm.longmem.ask` carries the protocol. It takes `flip` as an argument rather
than randomising, because a benchmark that randomises silently cannot report its
own position bias.

## Dropping the adversarial category drops the only abstention test

The popular notebook filters to categories 1 through 4, with the comment that
category 5 is *"adversarial and typically excluded from scoring"*. Category 5 is
the one where the answer is **not in the conversation**. It is therefore the only
category that can punish a system for inventing — and inventing a fact it used to
hold is a memory system's characteristic failure.

The exclusion is also doing more work than a convention should. On the published
release, **444 of 446** adversarial rows carry a field called
`adversarial_answer` and **no `answer` field at all**, while both
`task_eval/evaluation.py` and `task_eval/gpt_utils.py` index `line['answer']`
unconditionally. Running that expression over the published file raises
`KeyError` on 444 rows. Excluding the category is the only reason the official
harness runs. That is a defect with a convention standing in front of it.

Our corpus stores the distractor under a key the scorer reads, so the category is
scoreable here. It is worth the trouble, as the bake-off will show.

## Two of the three metrics pay a model to stop talking

Take a prediction that is already perfect — the reference answer itself — and add
one more clause that is true and relevant. Re-score:

```
token_f1:  1.000 -> 0.667
bleu1:     1.000 -> 0.500
rouge_l:   1.000 -> 0.667
key check: 1.000 -> 1.000
```

All three overlap metrics divide by the length of the **prediction**, so
completeness is a penalty. The notebook then instructs its model to answer in
*"1-2 sentences max"*, which is that incentive written down as a prompt.

This is Part 11's `rewards_truncation` at a new boundary and it is the same
mistake: **normalising by the thing you are measuring**. There it was an nDCG
whose ideal came from the retrieved list, so a system improved it by returning
less. Here it is a metric a system improves by saying less.
`fsllm.longmem.rewards_brevity` takes the metric as a function, because the
defect lives in the denominator and a check that only sees a number cannot find
it. The presence check is the control: it asks whether the answer is there rather
than what fraction of the words are, so it cannot fall.

## The ceiling comes first, and it is not what you would guess

Before scoring any arm, ask what each arm *could* get right. That is set
membership — is the answer in this arm's context at all — and it needs no reader
and no model, so it cannot move when a vendor ships a checkpoint. Part 19's
`headroom` and Part 22's `reach`, at a third boundary.

The reader is held fixed and deliberately stupid throughout: Part 09's
`ExtractiveReader`, which returns the context sentence sharing the most content
words with the question. It cannot paraphrase and cannot fabricate, so every
difference between two arms is the arm's.

| arm | ceiling | score | gap |
|---|---|---|---|
| full-context | 1.000 | 0.183 | 0.817 |
| bm25-16 | 0.883 | 0.383 | 0.500 |
| bm25-8 | 0.850 | 0.367 | 0.483 |
| window-16 | 0.150 | 0.050 | 0.100 |
| no-context | 0.150 | 0.150 | 0.000 |

Sending everything reaches **1.000** of the answers by construction and returns
**0.183** of them. Retrieving eight turns reaches 0.850 and returns **0.367** —
twice as many answers, on a ninth of the tokens.

So the column the notebook labels *Memory* is the upper bound for *information*
and is not an upper bound for *answers*. Its two published columns bracket
nothing: the middle column it never runs beats its top one, twice over.

The gap between an arm's ceiling and its score belongs to the reader rather than
the memory, and it is **not a constant across arms**. It grows with the amount
of context handed over, because a reader ranking four hundred candidate sentences
is choosing among four hundred distractors. *More context* and *better answers*
are two axes, and a benchmark reporting only the second cannot say which one
moved. A stronger reader would narrow this gap; it would not make the two axes
one.

The ceiling earns its place a second way. Strip the session headers — the one
line per session carrying its date — and the score does not move at all, because
the fixed reader could never use a header anyway. The *ceiling* falls from 1.000
to 0.950, and names the three questions lost, all temporal. **The instrument sees
a loss the score cannot.** Dropping session dates is the commonest thing a
memory store does to a transcript, because a store remembers what was said and a
date is metadata.

## The column nobody publishes

| arm | score | ceiling | prompt | usd |
|---|---|---|---|---|
| bm25-16 | 0.383 | 0.883 | 29,122 | 0.182 |
| bm25-8 | 0.367 | 0.850 | 16,234 | 0.101 |
| full-context | 0.183 | 1.000 | 143,236 | 0.118 |
| no-context | 0.150 | 0.150 | 3,249 | 0.020 |
| window-32 | 0.033 | 0.167 | 40,272 | 0.037 |

Five of the eight arms are beaten outright — at least as accurate *and* strictly
cheaper — and `full-context` is one of them. The pool publishes two rows, one of
which is dominated by an arm it never runs.

Now the adversarial column, the one the convention excludes. `full-context`
scores **0.000** on it. `no-context` scores **1.000**. The arm with everything in
front of it never once says *"that was never said"*; the arm with nothing is
perfect at it, because it has nothing to invent from. Excluding the category
removes the one column where having no memory scores well — which is information,
and it is the column a team shipping a memory system most needs to see.

The bounded working-memory arms are a distinct kind of bad. `window-16` and
`window-32` reach 0.150 and 0.167 — barely above no context at all — because the
facts in this corpus were stated early and a window keeps the end. Part 22
measured this and it holds unchanged: four of five audited policies evict from
the front, and none of them keeps turn zero, which is where a person says who
they are. The seventh session of every transcript here carries **no facts at
all**, precisely so that a recency-biased arm cannot win by accident.

## The bill, and the answer flips

Now price it, both ways, with Part 22's cost model unchanged.

| basis | full-context | bm25-8 | ratio |
|---|---|---|---|
| list | 0.71618 | 0.08117 | 8.82x |
| cached | 0.11843 | 0.10146 | 1.17x |

Priced at list, the store is nearly nine times cheaper. Priced with the prompt
cache, the same runs put it **1.17x** ahead — and the slopes cross at about
thirty-nine questions per transcript.

The reason is structural and is a fact about benchmarks rather than about memory.
A benchmark asks many questions of **one frozen transcript**, so that transcript
is a stable prefix shared by every question on it: the best case a prompt cache
has. A store injects different turns for every question, so its prefix moves
every time — and being short, it sits below `ModelSpec.cache_min_tokens` and
cannot cache at all. The marker is ignored with no error.

LoCoMo asks about **two hundred** questions per conversation. Priced with the
cache, long context is decisively the cheaper arm there. Nobody has noticed
because the benchmark reports no cost column at all.

The practical consequence is the one worth carrying away: **a benchmark's cost
profile is not a product's cost profile.** The thing that makes a benchmark
convenient — one transcript, many questions — is exactly the thing that flatters
long context. A product's conversation grows and is never asked twice.

Part 22's sharpest finding survives the move intact, and is worth restating
because it looks like an error every time:

```
window-16:  22,786 tokens   $0.14241
window-32:  40,272 tokens   $0.03740
```

Fewer tokens, **3.8x** the money. The smaller window's prefix is under the cache
floor, so it pays the 1.25x write premium on every request and reads nothing
back. Caching it costs a quarter more than not caching it.

## The order nobody specifies

Ask the same questions in a different sequence:

```
full-context   grouped $0.11843   interleaved $0.89523   7.56x
window-32      grouped $0.03740   interleaved $0.25170   6.73x
bm25-8         grouped $0.10146   interleaved $0.10146   1.00x
```

Nothing about the benchmark changed. Same questions, same answers, identical
accuracy — the answers do not depend on the sequence. Only how much of each
request the previous request had already paid for changed.

No benchmark in the pool says which order it means. Whoever sorts by question id
gets one bill; whoever shuffles gets another, seven and a half times larger.
A cost figure from a benchmark needs its order quoted beside it, the way Part
11's graded numbers need `k` and the gain convention. The retrieving arm is
unmoved because it had nothing to lose.

## The four frameworks, measured rather than run

mem0, Letta, Zep and Graphiti are the memory products the sources reach for. None
of them is an arm above and none is a dependency here, and the reason is not
size.

Every one of them needs a network **and a model** to do the thing a bake-off
compares, because the write path *is* a model call — mem0's `add()` runs an LLM
extraction, and `infer=True` is its default. Admitting one to CI would not make
a check real; it would make CI require somebody's credit card. That is the exact
opposite of why `langgraph` and `mcp` were admitted, which was that installing
them made a conformance check real with no network and no key.

What is measurable offline is what each costs and what it can tell you
afterwards:

| framework | MB | imports | reports |
|---|---|---|---|
| letta | 10 | yes | 6 of 7 |
| graphiti | 78 | **no** | 2 of 7 |
| zep | 10 | yes | 1 of 7 |
| mem0 | 113 | yes | 0 of 7 |

Three things fall out. The ordering does not follow popularity: the most widely
used of the four carries no measurement of what an operation cost, while Letta
carries prompt tokens, completion tokens, cache reads, cache writes and a
compaction stat — the only one that can answer Part 22's cache questions at all.
Zep's two accounting fields are both stopwatches, and Part 17's rule holds: a
stopwatch bounds how long you wait, not what you spend. And **no framework
reports a cost in money**, though one gives you enough tokens to work it out.

A client SDK's size is also not the system's size. Letta's client is 10 MB; its
server resolves to 252 wheels and **596 MB**, including an ONNX runtime. The
number you would put in a dependency table is wrong by a factor of sixty.

Finally, `graphiti-core` 0.30.2 does not import on a clean install.
`graphiti_core/llm_client/client.py` does `import httpx`; the package never
declares httpx, having relied on getting it transitively from `openai` — and
`openai>=1.91.0` now resolves to openai 2.x, which depends on `httpx2`. Part 21's
rule fires again with a second mechanism: a bare lower bound is a promise about
somebody else's release schedule, and an *undeclared* transitive dependency is a
promise you did not know you had made.

## Running this on your own conversations

The corpus here exists so the bake-off runs in CI. The procedure is the point,
and it transfers to a transcript of your own with nothing installed:

1. Derive the category names from the evidence rather than accepting them, and
   check the derivation against whatever mapping you inherited.
2. Write down the protocol — exactly what string is sent for each category —
   and keep it beside the dataset, because it is half the benchmark.
3. Compute each arm's information ceiling before scoring anything.
4. Score with a fixed, weak, offline reader so the differences are the arms'.
5. Price every arm on both bases, quote the question order, and report the
   ceiling beside the score.

Step three is the one teams skip and the one that pays. A ceiling costs a set
membership test per question, needs no model, and converts *"our memory system
scores 0.61"* into two numbers that point at different teams: how much of the
answer set the store is holding, and how much of what it holds the reader gets
out. Without it, a retrieval regression and a prompt regression look identical.

Step five is the one that changes decisions. On this corpus the arm that wins on
accuracy and the arm that wins on price are the same arm at list rates and
different arms once the prompt cache is priced — and the crossing point moves
with the number of questions asked per transcript, which is a property of your
evaluation harness rather than of your product.

## What a team should take from the numbers

Three things, in order of how much money they are worth.

**Retrieve rather than stuff, and measure both.** On this corpus eight retrieved
turns beat the whole transcript on answers and on tokens. That result depends on
the reader and the direction is the one long-context evaluations keep finding;
what does not depend on the reader is that the experiment is cheap and nobody in
the pool ran it.

**Price the cache before choosing a memory architecture.** The prompt cache is
worth more here than the entire retrieval strategy: it closes an 8.8x gap to
1.17x. A memory design that moves the prefix every turn has opted out of it,
and the opt-out is silent.

**Keep the adversarial category.** It is the only column that sees a system
inventing, it is free to score once a distractor is stored under a key the
scorer reads, and it is the one place a memory system's characteristic failure
shows up as a number rather than as a support ticket.

## What this part did not do

The accuracy numbers here are low in absolute terms, because the reader is
deliberately weak. That is the right trade for comparing arms and the wrong one
for quoting a headline: 0.367 is a fact about `ExtractiveReader` on this corpus,
not a claim about retrieval. What transfers is the *ordering*, the ceilings, and
every column on the cost side, none of which involves the reader at all.

The corpus is five to ten times smaller than LoCoMo's, so every cost ratio here
is a **lower bound** on the one a reader would measure there. No framework was
run, so the framework table has no accuracy column and says so. And the crossing
past depth twenty is an extrapolation from measured slopes, labelled as one.

What the part does establish is that the experiment the pool left undone takes an
afternoon, needs no key, and changes the answer.
