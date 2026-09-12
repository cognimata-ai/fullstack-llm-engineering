# Capstone v0.23 — the memory is benchmarked rather than assumed

v0.22 gave the product a memory policy and printed what it cost over one
conversation. That was the right first step and it left the decision open: five
policies, one fixed conversation, and no outside evidence about which to keep.

v0.23 hands the decision to somebody else's questions. Eight arms, sixty
questions across five categories, two cost bases — and an audit of the benchmark
before any of it runs, because three of the things wrong with the standard
harness are findable with no model at all.

Seven commands, and `/bakeoff` is the increment.

## `/bakeoff` — the column the standard benchmark never runs

The reference benchmark for conversational memory sends the **whole transcript**
with each question and calls that column *Memory*, then sends nothing and calls
that *No-Memory*. Neither contains a memory system. This runs the eight arms
between them:

```
arm             kind          score  ceil   gap   prompt      usd
bm25-16         retrieval     0.383 0.883 0.500   29,122  0.18201
bm25-8          retrieval     0.367 0.850 0.483   16,234  0.10146
full-context    long-context  0.183 1.000 0.817  143,236  0.11843
no-context      none          0.150 0.150 0.000    3,249  0.02031
window-32       working       0.033 0.167 0.133   40,272  0.03740
```

Five of the eight are beaten outright — at least as accurate and strictly
cheaper — and `full-context` is one of them. **The product publishes one row that
is dominated by an arm it never runs**, scoring twice as well on a ninth of the
tokens.

The adversarial column is the other half of the increment. `full-context` scores
**0.000** on it and `no-context` scores **1.000**: the arm with everything in
front of it never once says *"that was never said"*. For a product that answers
from memory, that is the column that matters most, and it is the one the
standard convention excludes.

## `/ceiling` — what each arm is holding, before a reader runs

Set membership. Is the answer in this arm's context at all? No model, no reader,
nothing that moves when a vendor ships a checkpoint.

Full context reaches **1.000** of the answers and returns **0.183** of them. The
gap is the *reader's* and no memory policy moves it. Publishing a score without
this number attributes the reader's failures to the memory — and the two are
repaired by different teams.

The gap is also **not a constant**: it is 0.817 at full context and 0.483 at
eight retrieved turns, because a reader ranking four hundred candidate sentences
is choosing among four hundred distractors. More context and better answers are
two axes.

The command earns its place a second way. Strip the session dates and the
*score* does not move at all — the fixed reader could never use a header. The
ceiling falls from 1.000 to 0.950 and names the three questions lost, all
temporal. **The instrument sees a loss the score cannot**, and dropping session
dates is the commonest thing a memory store does to a transcript.

## `/locomo` — three of five category names are wrong

The benchmark's five categories are integers in the data and are named nowhere
in it, so every name in circulation is somebody's reading. This derives one from
the evidence each question cites and reports the disagreements:

```
category 1: circulated 'single-hop',  derives 'multi-hop'
category 3: circulated 'multi-hop',   derives 'open-domain'
category 4: circulated 'open-ended',  derives 'single-hop'
```

Per-category scores are the whole diagnostic claim a benchmark of this shape
makes. With the names wrong, a product weak at multi-hop reads as weak at
single-hop and the team reaches for a better retriever when what they needed was
a second hop.

## `/protocol` — the half of a benchmark that does not ship

A benchmark is a dataset **and** a protocol. Two categories are rewritten before
they are asked: the temporal one gains an instruction that the conversation's
own dates are the evidence, and the adversarial one becomes a forced two-way
choice. Ask the raw question and the temporal column measures
instruction-following.

The command also prices the exclusion convention. On the published release, 444
of 446 adversarial rows carry `adversarial_answer` and no `answer` field while
the official harness indexes `line['answer']` unconditionally — so excluding the
category is the only reason that harness runs at all.

## `/brevity` — two of the three metrics charge for a complete answer

Add one more true, relevant clause to an answer that was already perfect:

```
token_f1   1.000 -> 0.667
bleu1      1.000 -> 0.500
key check  1.000 -> 1.000
```

All three overlap metrics divide by the length of the prediction, and the
harness that uses them then tells its model to answer in one or two sentences —
that incentive written down as a prompt. Part 11's rule at a new boundary:
normalising by the thing you are measuring. The presence check is the control and
it cannot fall.

## `/order` — the sequence nobody specifies

```
full-context  grouped $0.11843  interleaved $0.89523  7.56x
bm25-8        grouped $0.10146  interleaved $0.10146  1.00x
```

Same questions, same answers, identical accuracy. Only the sequence changed, and
with it how much of each request the previous one had already paid for. The
command also runs both cost bases, which disagree about who is cheaper: at list
the store is 8.8x ahead and never crosses; with the prompt cache it is 1.17x
ahead and the slopes cross at about thirty-nine questions per transcript.

A benchmark asks many questions of one frozen transcript, so the transcript is a
stable prefix — the best case a cache has. **A benchmark's cost profile is not
this product's cost profile**, because a real conversation grows and is never
asked twice.

## `/stores` — should this product adopt a memory framework?

mem0, Letta, Zep and Graphiti, measured rather than run. None is an arm above and
none is a dependency, and the reason is not size: every one needs a network *and*
a model to do the thing a bake-off compares, because the write path **is** a
model call. Admitting one to CI would not make a check real; it would make CI
require somebody's credit card — the opposite of why `langgraph` and `mcp` were
admitted as extras.

The table does not follow popularity. The most widely used of the four reports
nothing about what an operation cost; the one that reports six of seven numbers
has a 10 MB client and a **596 MB** server. No framework reports a cost in money.
And `graphiti-core` 0.30.2 does not import on a clean install.

## What did not change

No existing module. `fsllm.longmem` and `fsllm.bakeoff` are new and nothing
imports them from the main line, exactly as `fsllm.memory` and `fsllm.recall`
were in v0.22. The retriever, the agent loop, the governor and the team are
untouched, and `/regress` reports what it reported under v0.22.

`DATA22` was re-pointed from `parents[1]` to the part that owns it — the
**thirteenth** occurrence of that bug, and the first where the failure would have
been split: `/remember` and `/retain` would have raised on a missing
`conversation.json` while `/forget` and `/episode` went quiet behind their
guards. `DATA23` is now the one relative path in the file. Both docstrings were
re-read on the way past, per the rule Part 18 wrote.
