---
title: "Agent memory: working, episodic, semantic, graph"
subtitle: "Part 22 — what remembering costs, and who pays for it"
---

# Four kinds of memory, and one thing nobody counts

Part 05 built a trimmer. `fsllm.context.fit()` takes a conversation and a budget,
cuts only where a tool result keeps its call, protects the turns at both ends, and
takes the smallest cut that *works* rather than the smallest possible. Every
version of this curriculum's product since v0.1 has run it every few turns and
nobody has asked what it buys.

This part asks. The answer is arithmetic, it needs no model, and it inverts the
premise of every source in the pool: **on a forty-turn conversation, every bounded
memory policy costs more than keeping everything.**

That sentence is not a paradox and it is not about this conversation being short.
It is about a prompt cache being a prefix match.

Four kinds of memory are usually taught as four techniques. They are better
understood as answers to one question — *what do you pay to re-read?* — at four
places.

| kind | lives in | bounded by |
|---|---|---|
| working | the request | the window |
| episodic | stored sessions | nothing |
| semantic | stored facts | nothing |
| graph | stored relations | nothing |

The first of those is not a store. It is a **policy** over the trimmer Part 05
already shipped, and the four techniques the sources reimplement — conversation
buffer, sliding window, summary, summary-plus-buffer — are four configurations of
it. The other three genuinely are stores: they hold what the window gave up, and
they need a retrieval step and a write cost to do it.

Everything below is measured over one fixed conversation: eighty messages in four
sessions, ten facts each stated exactly once, one of which the user later
corrects. Placement is the experiment. Put every fact in the last six turns and
every policy scores 1.000, which is Part 09's rule about a failure that is really
a property of the corpus.

# Retention is a function, and the ceiling follows

A memory policy is a function from a turn index to whether that turn reaches the
model. Write it down and recall acquires a ceiling you can compute with no model,
no embedding and no judgement: the fact's answer is in the assembled request or
it is not.

| policy | verbatim | ceiling |
|---|---|---|
| full buffer | 80/80 | 1.000 |
| window, 16 msgs | 16/80 | 0.200 |
| window, 320 tok | 13/80 | 0.100 |
| keep the ends | 14/80 | 0.200 |
| rolling summary | 0/80 | 0.800 |
| semantic store | 0/80 | 0.800 |
| episodic store | 20/80 | 0.600 |
| graph store | 0/80 | 0.700 |

Three things in that table are worth more than the numbers.

**Only keep-the-ends protects turn zero, and no audited source implements it.**
All four of theirs evict from the front — `deque(maxlen=k)`, `self.messages.pop(0)`
— and turn zero is where a user says who they are. Part 05's trimmer keeps the
first two turns for exactly this reason, and the consequence is measurable: it is
the only bounded arm that can answer *"who has just taken over procurement?"*

**A token budget and a message count are the same policy until a turn is long.**
Technique 05's whole case against technique 02 is that "one message with a code
block might cost thousands of tokens, while a short yes costs one". On a
conversation of even turns the two arms reach the same facts and the claim is
untestable. One long assistant turn separates them — 13 messages against 16 — and
a fixture without one cannot measure the thing the source is arguing about.

**The ceiling is not the recall.** A compressed summary holds the fact and loses
the *words*: a telegraphic line reading `Doncaster, 47 positions, 18,400 ceiling,
Devereux, bay closes 15:30` carries eight facts and shares almost no vocabulary
with any of the eight questions. Measured with an extractive reader held fixed,
the summary arms reach 0.800 and recall 0.300. Part 12's rule — every component
that scores text against the query inherits this — arrives here unchanged.

# The finding: the ordering by tokens is not the ordering by dollars

A prompt cache is a prefix match over the serialised request. That single fact
decides the whole comparison.

A full buffer is append-only. The request at turn *t+1* has the request at turn
*t* as a literal prefix, so everything but the newest block is a cache read at a
tenth of the input rate. A sliding window evicts from the **front**, so the
prefix moves on every single turn and nothing ever matches. A rolling summary is
worse again, because the summary goes in the system prompt — the first bytes of
the request — so every fold invalidates everything. And a retrieving store is
worst of all: the injected text is chosen by the *query*, so the prefix is
different on every turn by construction.

That is not a subtlety. It is the largest term in the bill.

| policy | tokens | realised | ctrl$ |
|---|---|---|---|
| full buffer | 32,205 | 0.844 | 0.0449 |
| window, 16 msgs | 12,512 | 0.000 | 0.0782 |
| keep the ends | 13,587 | 0.000 | 0.0849 |
| rolling summary | 3,207 | 0.000 | 0.0403 |
| semantic store | 5,031 | 0.000 | 0.0871 |

The full buffer sends 2.6 times the tokens of a sixteen-message window and costs
1.74 times less. And the zeros in that column are exact rather than rounded.
Every moving-prefix arm has a *possible* hit rate — the prefix it genuinely shares
with the request before it — of between 0.15 and 0.85, and realises none of it,
because the matched prefix never reaches Opus 5's cache floor of 512 tokens.
Below that floor a `cache_control` marker is ignored with **no error** and
`cache_creation_input_tokens` comes back zero. So those arms pay the 1.25x write
premium on every request and read nothing back: caching them costs 25% more than
not caching them. Part 05 wrote that a hit rate is not a saving. This is the same
arithmetic with the hit rate at zero.

One column in that table needs naming. `ctrl$` is prompt plus maintenance —
everything a memory policy decides. It is deliberately not the total, because
forty-one answering calls at a hundred and twenty output tokens is 73% of the bill
on Opus 5 and no memory policy changes a token of it. Ranking these nine arms by
total cost compresses every difference between them by a factor of four and makes
the worst look within ten per cent of the best. Part 19 hit the same distortion
from the other side: a cost model that counts retrievals counts the cheap half.

# Every source prices the read; none prices the write

A store earns its place by shrinking the prompt. It pays for that by maintaining
itself, and the maintenance is model calls.

Counted against the full buffer — *no memory policy at all*, which is the honest
baseline — on a conversation of eighty messages:

| store | writes | maint$ | saved$ |
|---|---|---|---|
| rolling summary | 10 | 0.0203 | 0.0249 |
| semantic store | 95 | 0.0556 | 0.0135 |
| graph store | 80 | 0.0483 | 0.0362 |
| episodic store | 3 | 0.0088 | -0.0317 |

The semantic store spends more maintaining itself than its entire prompt bill
comes to, because the audited design runs an extraction call on **every turn** —
the same order as the conversation it is compressing — plus a contradiction check
per near match. `langchain-academy`'s profile agent does the same: `write_memory`
is a node in the graph and it runs unconditionally. Not one of the notebooks in
the pool reports that number.

It also means a store whose maintenance depends on what was said **cannot be
priced from its constructor**. Every other arm here can: a full buffer is one call
per turn and zero writes, a rolling summary at `every=8, keep=6` folds exactly
nine times over eighty turns. The semantic store's write count is a *floor*, and
`Shape.writes_floor` says so rather than pretending otherwise. That is not a
shortcoming of the arithmetic. It is the half nobody budgets for, named.

Comparing a store against a *window* instead of against the full buffer is how all
four of these come to look like savings. Two of them have a negative saving
against the real baseline, which simply means their injected memory is larger than
the history it replaced.

# A fixed-size summary has a fact capacity

The audited summariser is recursive: it is handed the previous summary *and* the
new turns and returns a replacement. So a fact stated once has to survive every
fold between then and now: if one fold keeps it with probability *p*, nine folds
keep it with *p* raised to the ninth, and nine is what the audited cadence gives
over eighty turns. Part 12 found the same exponent in a two-hop join — 0.817 per
edge is 0.667 over two — and the remedy is the same: report the per-step number
and the power, never only the end-to-end rate.

The fixtures here use **authored** summaries, two sentences each, because a
summariser is a generative call and this repository records what is deterministic
and authors what is not. That makes every number computed with them a **ceiling**,
written by somebody who knew which facts the probes would ask about. Even at that
ceiling, two of the ten facts are gone — and which two is the interesting part.

The first is the earliest: the user's name, stated at turn zero, compressed out by
the time the fifth fold arrives because it stopped being salient. The second is
the one the user **corrected**. A cumulative summary that kept both the old
courier and the new one would be contradicting itself, so it keeps the current
state. Which is the right behaviour, and it means a summary cannot answer *"what
did I say first?"*

That is the distinction worth carrying out of this part. **A summary is a state.
An episodic store is a history.** Neither answers the other's question, and no
amount of tuning makes one do the other's job.

# Storing is not recalling

The episodic store is the only arm besides the full buffer that still *holds* the
superseded courier — session one's summary names it. At `k=2` it does not retrieve
it. The episode carrying it ranks **last of three** under both recency modes,
because recency is three tenths of the blended score and that episode is the
oldest under any definition of old.

At `k=3` — every episode it has — the ceiling goes to 1.000 on 41% of the full
buffer's tokens. And it still costs 1.84 times as much, because its prefix moves.
That is the whole result in one row: the cache is worth more than the tokens.

The recency term itself is worth a paragraph, because it is a defect you can see
in two lines. The audited `Episode` carries two ISO timestamps and the retrieval
scorer reads neither. Its recency is `i / (n - 1)` over the episode *list*, so the
oldest is always exactly 0.0 and the newest always exactly 1.0, whatever the real
gap. Store two unrelated episodes at the same instant — no time passes — and an
older episode's recency moves from 0.500 to 0.250. A score that changes when you
store something unrelated is scoring the size of the store, and cannot be
thresholded or compared across sessions. Part 08 wrote that rule about per-query
normalisation destroying a downstream threshold; this is it one altitude up.

The blend is the same mistake in miniature. A `bge-small` cosine on English prose
sits in roughly [0.3, 0.95] and the recency term spans [0, 1], so the weights 0.7
and 0.3 do not mean what they look like they mean.

# The band decides which contradictions you can see

A semantic store's hardest job is an arriving statement that disagrees with one it
holds. The audited flow is five steps:

1. Embed the arriving statement.
2. Find the single most similar stored fact.
3. At or above cosine 0.85, call it a **duplicate**: bump the stored fact's
   mention count and *raise* its confidence.
4. Otherwise, at or above 0.50, ask whether the two conflict.
5. Otherwise store it as new.

Step three returns before step four can run. So the conflicts the store is
structurally incapable of noticing are exactly the ones most similar to what it
already holds — and two statements that differ only in the word that reverses them
are very similar indeed.

Measured with `BAAI/bge-small-en-v1.5` over twelve hand-labelled conflicting
pairs, **six of twelve land at or above 0.85** and are absorbed without any test.
And the split is uncorrelated with the size of the conflict:

| conflict | cosine | tested? |
|---|---|---|
| 1.12 m vs no limit | 0.828 | yes |
| Doncaster / London | 0.805 | yes |
| BS-4419 vs BS-7671 | 0.902 | no |
| dark vs light mode | 0.934 | no |

A total reversal is tested. A one-digit standard swap is not. You cannot reason
your way to a threshold here, which is why `band_blind` takes the labelled pairs
and reports the three buckets rather than leaving you to argue about 0.85.

Two further things follow. First, only the *nearest* stored fact is ever
consulted, so a statement can duplicate one fact and contradict a different one
and the argmax only ever sees one of them. Second — and this is the one that
matters in production — an absorbed conflict does not merely go unnoticed. The
stale fact's confidence goes **up**, by 0.05, with no path down in the whole
design. Repetition is treated as evidence, so saying the same wrong thing twice
makes the store more certain of it.

Part 12 recorded that a false merge is worse than a missed merge and that no
retrieval metric can see it. In a product catalogue a false merge gives one cable
two prices. In a conversation the entities are people.

# The grader is a classifier — the eighth

After a retrieval gate (Part 09), a judge (11), a router (12), a stop rule (14), a
stuck detector (15), a relevance grader (19) and a catalogue selector (21). The
drill is the same: both error rates on their own populations, a kappa rather than
an accuracy, and constants bracketing the table.

What is new is the **layer**. Score the same token check on answers an extractive
reader produced and on answers written the way a model would write them:

| grader | layer | kappa | false-recall |
|---|---|---|---|
| token check | verbatim | +1.000 | 0.000 |
| token check | paraphrase | +0.071 | 0.571 |
| best lexical | paraphrase | +0.429 | 0.071 |
| constant | either | +0.000 | — |

The same grader, the same probes, the same facts. On verbatim answers it is
*exact*, because a reader that returns a sentence unchanged cannot paraphrase a
figure away and cannot answer about the wrong subject. On paraphrased answers it
is kappa +0.071, which is barely distinguishable from a constant — Part 11
measured the pool's substring judge at +0.115 and called it the majority baseline.

Every memory demo in the pool is made of the first layer. **A grader validated
against a verbatim reader is not validated.** And the blend of the two, +0.766, is
the number to publish under no circumstances: it describes neither layer and the
gap between them is the finding.

The ceiling to compare against is the one you measured. The best lexical grader
here — handed each fact's gold statement and required to find half its content
words in the answer — reaches kappa +0.429 on paraphrase, not 1.000. It buys that
by trading one error direction for the other: false recalls fall from 0.571 to
0.071 while false forgets rise from 0.357 to 0.500. Neither direction is free. A
false recall says the memory kept a fact it lost, which is how a memory system
ships with a number nobody downstream can reproduce; a false forget says it lost
one it has, which costs an engineering week rebuilding a store that worked.

# What nothing dominates

Put the nine arms side by side and ask the only question that settles anything:
is there an arm that is **cheaper and no less complete**?

On this conversation there is not. Seven of the nine are beaten outright by
something. The full buffer is beaten by nothing — not by the windows, which cost
more for a fifth of the completeness; not by the stores, whose maintenance exceeds
their saving; not even by the episodic store at the depth where it matches the
ceiling, because it costs 1.84 times as much to do it.

A policy that is cheaper and reaches fewer facts has not won an argument. It has
made a trade, and the trade is yours. What would settle the question is
domination, and nothing here dominates.

Three things would change that answer, and the arithmetic says exactly which:

- **A longer conversation.** The full buffer is *O(T²)* and the windows are
  *O(T·w)*. At some length the quadratic wins even at a tenth of the rate. The
  crossing is computable from the closed forms and it is well past forty turns.
- **A smaller cache floor, or none.** Every zero in the realised column is the
  512-token floor. A provider without one, or turns long enough to clear it
  sooner, moves the window arms off zero.
- **A conversation nobody re-reads.** A cache entry has a five-minute TTL. A
  product whose sessions are one turn long has no prefix to read back, and then
  the token counts *are* the bill.

None of those is a reason to skip the measurement. All three are reasons to state
what you measured it at — which is the form every result in this repository takes.

# What this part did not do

It did not decide which memory system to use. That needs a benchmark against real
implementations, and Part 23 is that part: Mem0, Letta, Zep and Graphiti, scored
the way Part 17 scored the agent frameworks — installed into a throwaway
environment, recorded, and not adopted.

What this part did was build the instruments Part 23 will need, and most of the
work was the instruments. `reach` is a ceiling. `shape` is a closed form you can
check. `price` runs both bases and refuses to average across them. `earns_its_keep`
puts the write side against the read side. `band_blind` says which contradictions
a threshold can see. `recency_drift` says whether a score is about the episode.
`score_grader` says whether the thing reporting your recall rate can be trusted
to.

None of those needs a model. The one number that does — whether an answer is
right — is bounded above by one that does not, and a recall rate published without
its ceiling cannot tell you which half you are looking at.
