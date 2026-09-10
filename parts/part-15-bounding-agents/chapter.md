---
title: "How agents fail, and how to bound them"
subtitle: "Part 15 · Break it, then bound it"
author: "Cognimata · Fullstack LLM Engineering"
---

# The loop that would not stop

Here is a run from the product this curriculum has been building. Twenty-four
model calls, twenty-four tool calls, twenty-four failures, no answer.

```
[native] step_limit in 24 step(s) | 24 tool call(s), 24 failed
tool calls 24, all failed: 24, repeats: 23
answer: (none)
```

Nothing exotic happened. One tool in the registry needs a credential that is not
set, so it fails identically every time it is called. The model kept calling it,
which is *correct behaviour*: Part 13 established that a tool failure comes back
as an ordinary result the model can read, because an agent that cannot read its
own errors cannot correct them. The model read the error, decided to try again,
and read the same error.

The run ended because a step ceiling happened to be set. Not because anything
noticed.

Look at what that record already knows. Every result has `ok=False`. Twenty-three
of the twenty-four signatures were already in the ring buffer when they were
issued. Part 13 counted both and deliberately acted on neither, and its
docstring says why:

> `repeat_window` — how many recent tool calls the ring buffer holds. Counted
> and reported, **not** acted on — deciding what a repeat means is Part 15's
> subject.

This chapter is that decision. It has two halves, and they are different kinds
of thing. The first is a **detector**: something that reads a trajectory and
says whether the agent is making progress. The second is a **bound**: something
that stops the run whether or not anything understood why. You need both, and
the reason you need both is the most useful finding in the part.

# Nobody implements this

Three sources in the audited pool describe doom-loop detection. `bryanyzhu`'s
Ch.02 states the rule people use:

> *"If the last three tool calls have identical names and identical arguments,
> pause and ask for permission to continue."*

It then names the case that rule misses — `read(f, offset=0)` →
`read(f, offset=100)` → `read(f, offset=200)`, where the shape changes and
nothing is found — and lists *"the loop is stuck but the doom-loop filter never
trips"* among its failure cases. Then it hands both halves to you as a prompt to
give your assistant. `rohitg00` and `WenyuChiou` mention the phenomenon and
implement nothing.

So the code here is ours, and the ToC says so in as many words: *doom-loop
detection — several repos describe it; none implement it. We write both the
ring-buffer equality check and the no-progress heuristic that catches
offset-walking.*

Everything in this chapter is measured with **no model running**. That is not a
compromise. A detector is a pure function of a trajectory and a cap is a pure
function of a state, which is precisely why both can be scored offline — and why
nothing in the pool has scored either.

# One line apart

Start with the rule as it is usually stated, and the rule one line away from it.

**Consecutive.** The last *k* calls are byte-identical.

**Window.** Some call occurs *k* times inside the trailing *w* calls.

The second is Part 13's ring buffer given a threshold. They look like the same
idea and they are not the same classifier.

Consider an agent oscillating between two tools — check the price, check the
lead time, check the price, check the lead time — getting the same answer each
time and never concluding anything. Written out:

```
lookup(SKU-0907) -> quote(SKU-0907) -> lookup(SKU-0907)
-> quote(SKU-0907) -> lookup(SKU-0907) -> quote(SKU-0907)
```

There are never three consecutive identical calls in that sequence. There are
never three consecutive identical calls in it at *any* length. The rule
`bryanyzhu` states never fires on it, and no amount of running longer helps.

The window version does fire — if the window is wide enough. Three occurrences
of a period-two cycle span five calls:

| window | fires at |
|---|---|
| 4 | never |
| 5 | call 4 |
| 6 | call 4 |

`fsllm.agent.Limits.repeat_window` defaults to **4**. Part 13 built the better
mechanism and shipped it one call short of being able to use it. That is not a
criticism of Part 13 — it was counting, and for counting the width barely
matters — but it is exactly the sort of off-by-one that a config file makes
invisible. The default in `fsllm.stuck.RepeatDetector` is 6.

Now the other side. Here is a trajectory a person labelled **healthy**:

```
read(cfg) -> write(cfg, v1) -> read(cfg)
          -> write(cfg, v2) -> read(cfg)
```

Edit, verify, edit, verify. The same read three times inside five calls, and
every one of them correct, because the file was different each time. The window
detector fires on it. The consecutive detector does not.

This is `bryanyzhu`'s own Ch.03 observation about idempotency keys, arriving from
the other direction: *the key encodes intent, not delivery attempts, so a
deliberate repeat at a different turn must be allowed through.* A doom-loop
detector has the same problem and no downstream system to defer to.

On the twenty-six labelled trajectories this part ships, the two rules disagree
on **exactly two rows** — the oscillation and the edit loop. One event bought,
one event paid:

| rule | recall | fp-rate |
|---|---|---|
| consecutive | 0.333 | 0.000 |
| window | 0.444 | 0.059 |

That is what a classifier trade looks like when somebody has labelled a set. It
is invisible otherwise, and every implementation in the pool is invisible in
exactly this way.

# The walk equality cannot see

The offset walk is the case `bryanyzhu` names and nobody writes. Every call is
different, so a ring buffer sees a busy, healthy agent.

The shape is: the same tool, the same argument **keys**, exactly one key whose
value changes, and that value moving monotonically. Fifteen lines.

One decision inside it is worth arguing about. Is `"SKU-0907"` a number? The
obvious generalisation says yes — pull the digits out — and that generalisation
turns three lookups of three different stock codes, in ascending order, into a
doom loop. `fsllm.stuck.marching` requires the **whole** value to be numeric, so
`200` and `"200"` qualify and `"SKU-0907"` does not.

That refusal has a cost, and it lands on a decision from Part 13. A one-slot
text dialect — `read[report.txt, offset 200]` — carries every argument as one
string, so the offset arrives with no type and this detector cannot see it. Add
it to the ledger of what a bracket grammar costs.

Now the part that matters. This part's fixture carries two walks, generated from
the same corpus by the same function:

| | walk-absent | walk-found |
|---|---|---|
| label | stuck | healthy |
| offsets | 0, 200 … 1000 | 0, 200 … 1000 |
| novelty | .65 .68 .51 … | .66 .64 .51 … |
| walk check | fires at 2 | fires at 2 |

They are identical in shape. Every page of both is genuinely new text. The only
difference is whether the string being looked for is in the file — which the
generator verifies, in both directions, before writing the fixture — and the
run that finds it goes on to do three more useful pages *after* the detector has
already fired on it.

**Nothing in the trajectory distinguishes them.** Not a cleverer heuristic, not
an embedding, not a bigger window. The information is not there. That is the
reason the second half of this chapter exists: some stuck states are not
detectable, and for those the answer is a budget rather than an instrument.

# No progress in what came back

The third detector reads the *results* rather than the calls. Novelty is the
share of a result's words that no earlier result contained — one regex, no
model, no embedding.

It catches a case the other two cannot: a model that rewords its query every
time and gets the same passage every time. Four different searches, one answer,
byte-for-byte equality silent throughout.

Three conventions, each a decision worth stating. The first result scores 1.0,
because everything is new when nothing has been seen. An empty result scores 0.0,
because a tool that returned nothing added nothing. And it is a **share** over
word sets, not characters — a JSON envelope repeats the same punctuation in
every result and would drag a character measure toward zero regardless of
content.

Then the domain of validity, which is not yours to set. The fixture carries the
same four-query loop twice: once from a search tool returning **one** passage,
once returning **three**. The answering passage is identical in both. The tail
varies in the second.

| | k=1 | k=3 |
|---|---|---|
| novelty | .00 .00 .00 | .17 .24 .33 |
| stall check | fires at 3 | silent |

Same failure, same loop, invisible to the same instrument, because of a setting
on somebody else's tool. Part 06 said a metric abstains below sixty words; Part
11 said a lexical check's domain is partly a property of the prose. This is the
third instance and the mechanism is the same one every time.

Raising the floor to reach the k=3 case is available. Here is the bill:

| floor | stuck caught | healthy killed |
|---|---|---|
| 0.10 | 4 | none |
| 0.20 | 4 | the edit loop |
| 0.35 | 5 | the edit loop |

The floor that reaches the reworded loop also refuses an edit-and-verify loop —
and so does every loosening of the equality check. **The same healthy run is the
price of both.** That is not a coincidence: an edit loop is a legitimate
repetition, and every way of catching more repetition catches it.

# A detector is a classifier

This repository has now said it about a retrieval gate (Part 09), an LLM judge
(Part 11), a router (Part 12) and a stop rule (Part 14). It is true here too and
the consequences are sharper, because when a detector fires the run **ends**.

Twenty-six labelled trajectories, in two declared layers. Eighteen derived from
the shared corpus with the real tools — every page a byte-exact slice of a real
document, every search the real retriever's real output. Eight authored, because
no corpus produces an agent oscillating between two tools or an edit-verify
loop. The labels are one person's reading of whether the agent was making
progress; **no detector produced them**, which is the trap Part 11 named when a
judge reporting 0.98 turned out to have been tuned on its labels.

Over all twenty-six:

| detector | recall | fp-rate | lead | wasted |
|---|---|---|---|---|
| repeat | 0.444 | 0.059 | 0.8 | 3.6 |
| walk | 0.333 | 0.118 | 4.3 | 1.5 |
| stall | 0.444 | 0.000 | 0.2 | 3.6 |
| union | 0.889 | 0.176 | 2.0 | 1.0 |

And the same detectors scored one layer at a time, as chance-corrected
agreement with the labels:

| detector | derived | authored | blend |
|---|---|---|---|
| repeat | +0.265 | +0.500 | +0.431 |
| walk | +0.368 | **+0.000** | +0.241 |
| stall | +0.491 | +0.500 | +0.511 |
| union | +0.723 | +0.500 | +0.677 |

Four things in those tables, and only one of them is about recall.

**The union is the best detector here and it aborts one working run in six.**
Over the whole set it catches eight of nine stuck runs at a false-positive rate
of 0.176. That is not a bug in the union — a union's precision is the price of
its recall, and its false positives are the union of its members'. It is the
number you have to be willing to say out loud before you wire one into a
product.

**`lead` is a column precision and recall do not contain.** The stall detector
has a false-positive rate of zero, the highest kappa in the table, and a lead of
**0.2 calls**. It is right, and it is right too late to save anything. Every
summary statistic likes it except the one that asks what it bought. The walk
detector, with worse numbers everywhere else, saves 4.3 calls per firing. A
detector that fires on the last call of a run is a true positive that prevented
nothing, and nothing in a confusion matrix can say so.

**The layers disagree, so publish them.** The walk detector's kappa is `+0.000`
on the authored layer — exactly chance — and `+0.368` on the derived one. The
blend is `+0.241` and describes neither. Part 13 shipped 1.000 and 0.800 side by
side rather than 0.941 for this reason; the rule has not changed.

**The expensive direction is not the obvious one.** A false negative costs the
tail of the bill in the first section, and that bill is quadratic in the step
count because a loop re-sends its whole conversation every step. A false
positive costs the *answer*. A user who gets an expensive answer is annoyed; a
user who gets no answer because a heuristic decided the agent was going in
circles is not a user any more.

And the three lose **disjoint** cases. Equality and the walk check disagree on
ten of twenty-six rows. That is the shape Part 13 found measuring two text
dialects that scored an identical 0.800 and lost entirely different cases, and it
forces the same reporting rule: publish the members, never only the blend.

# Five layers, one of which fires

The other half. `rohitg00`'s `13-cost-governors` is the pool's one attempt at a
*stack* of bounds: per request, per iteration, session dollars, a rolling
velocity limit, a monthly cap. Its docstring says caps must layer because
failure modes differ by time scale, which is true.

Run the file verbatim and it prints this:

```
                      turns  dollars  stopped_by
no caps (iter 10k)    10000  $239.52  max_turns
monthly cap only      10000  $239.52  ran out of turns
layered stack           200  $  4.32  max_turns
```

Read the columns rather than the headline.

The per-request cap is 10,000 tokens against a runaway turn of 8,000, so it
never clips. The velocity limit is $5/min against a loop burning $0.048/min, so
it never trips. The monthly cap is $500 against a run that reaches $239.52 in
the turns available, so it never fires. **Three of the five layers do nothing**,
and every configuration that stops at all stops on `max_turns` — the plain
iteration cap, the weakest of the five by its own account.

Rows one and two are the same run: identical turns, tokens and dollars. Only
`stopped_by` differs, because the iteration cap was re-enabled by hand two lines
above. And the headline under the table says *"monthly cap fires late: the
wallet is already half-gone"* — the wallet is half-gone precisely because the
cap never fired.

One more, structural. Its per-request cap is:

```python
if tok > gov.max_tokens_per_request:
    tok = gov.max_tokens_per_request
run.tokens += tok
```

It clips the **number**, not the request. The turn happens, the tokens are
spent, and the ledger records the cap instead of the truth. That is Part 14's
truncated plan wearing different clothes: a cap that edits the accounting is a
cap that makes the graph look better.

Every cap in that file is also consulted *after* the turn has been billed.

## The column it needs

`fsllm.govern` reproduces the stack with two changes. Caps are consulted with
the pending step **priced and not yet spent** — the same discipline
`CostMeter.reserve` already keeps for a single call. And `attribution` reports,
per cap, how many runs it bound and how many it bound that **no other cap
would have**:

```
request<10000   fired 0/201  marginal 0   <- never fires
steps<200       fired 1/201  marginal 1
spend<$50       fired 0/201  marginal 0   <- never fires
velocity<$5/min fired 0/201  marginal 0   <- never fires
spend<$500      fired 0/201  marginal 0   <- never fires
```

Four zeros. This is `fsllm.rerank.rescued` and `fsllm.patterns.contributions` in
a third costume, and Part 11's rule applies unchanged: **an instrument that has
never fired is an assertion.** A cap you cannot show firing is a line in a
config file that a reviewer will read as a bound.

A cap with `marginal = 0` is not automatically deletable — it may be there for a
workload this set does not contain — but it *is* a cap you must stop claiming is
doing something.

## Where the layers do work

The argument for layering is right; the settings were wrong. Set the same caps
where they can reach this workload:

| stack | turns | spend | stopped by |
|---|---|---|---|
| five layers | 200 | $4.31 | steps<200 |
| request < 4k | 30 | $0.23 | request |
| velocity 3c/min | 39 | $0.44 | velocity |

The request cap catches the runaway at the exact turn it begins, for one
eighteenth of the money. The velocity cap is the more interesting one: normal
traffic burns $0.015/min and the runaway burns $0.048/min, so a rate set between
the two catches the loop within minutes and never touches the traffic. A $50
session cap would need roughly two thousand more turns to reach the same run.

That is the layering argument, and it needed numbers rather than a diagram. A
session cap is a distance; a velocity cap is a speed; a request cap is a
ceiling on one step. They fail differently because they measure differently.

# One counter over two populations

`Limits.max_tool_errors` gives every failed tool call the same three attempts. A
rate limit deserves three. A missing credential deserves **none**, because it
will fail identically forever — Part 13's own docstring calls that the most
common infinite agent in production.

`fsllm.govern.classify_fault` splits them, and it does so by reading a field
rather than parsing prose: `ToolRegistry.run` already sets `ToolResult.error` to
one of four distinguishable values — `unknown tool`, `invalid arguments`,
`undecodable arguments`, or the raised exception's type name. Three of those
four are contract failures that cannot succeed on a retry.

An **unrecognised** failure is classified permanent. That is the rule
`fsllm.retry` already keeps one layer down: only a classified transient is
retried, and anything else propagates on attempt one. Treating the unknown as
transient is what turns one misconfigured tool into the twenty-four-step run
this chapter opened with.

`WenyuChiou`'s `05-error-handling` gets the hard part right and then throws it
away. Its `execute_tool` returns three values — the arguments, the observation,
and whether it was an error — and the loop unpacks them like this:

```
args, obs, _ = execute_tool(
    tc.function.name, tc.function.arguments
)
```

The classification is computed and discarded, on one line, into an underscore.
Part 13's rule — *a tool failure must be data **and** counted* — caught in the
act.

Two smaller things in the same file, both worth naming because they are the kind
of thing that survives a code review. Its failure fixture is a module-level list
mutated with `pop(0)`, so the tool's behaviour depends on how many times the
process has called it and a second run in one interpreter behaves differently.
And its assertion `assert result["steps"] <= max_iter` cannot fail, because the
loop is `for step in range(max_iter)`. An instrument that has never fired,
again.

# Where a bound attaches

Both halves need somewhere to live inside the loop. `bryanyzhu`'s Ch.02 puts it
exactly right:

> *The transition between Act and Reflect — after results are collected, before
> they are appended — is the natural checkpoint. At that moment the loop holds a
> complete unit of work.*

So `fsllm.agent.BaseLoop` gained one optional field:

```python
class Supervisor(Protocol):
    def review(self, state, results) -> Intervention | None: ...
```

One hook rather than the five that chapter lists, because everything Part 15
needs — a cap stack, a detector, a grace call — is one decision made from facts
the loop already holds. `None` reproduces Part 13's behaviour exactly, which is
the point: the bounds that were there are still there, and this is a seam rather
than a rewrite.

An `Intervention` has three shapes and the middle one is the interesting one. It
can **stop** the run, with a reason. It can **nudge** — say something to the
model and keep going, which is how a doom loop gets *broken* rather than merely
ended. Or it returns `None`, because there is no such thing as an intervention
that intervenes in nothing.

`StopReason` gained two values, `stuck` and `governed`. Part 13 argued that
seven values exist so that "the model answered" and "I gave up after five steps"
are never the same event; the same argument makes "a supervisor decided this was
going nowhere" its own ending rather than a step limit in disguise.

One ordering decision, stated because it could reasonably go the other way:
**`Limits` stays the outer bound.** A supervisor tightens it and can never
loosen it, so a run already past a ceiling is not consulted. Otherwise a grace
call could spend a step the caller's own `max_steps` had refused, and two bounds
would disagree about what a bound is.

# The grace call

One last thing the pool describes and nobody implements. `bryanyzhu` credits
OpenClaw: when the budget is one short, tell the model to answer from what it
has rather than cutting it off mid-investigation.

Part 13's loop ends a step-capped run with `stop="step_limit"` and **no answer at
all**. For a run that already paid for three steps of evidence, that is the worst
outcome available — the money is spent and there is nothing to show for it.

```
without grace: 3 steps, stop='step_limit', answer=(none)
with    grace: 4 steps, stop='answer',     answer=...
```

One call. It fires once per run, and not on `tool_errors` — a run whose tools are
broken has nothing to summarise.

What the best effort is *worth* is the model's business, and this part cannot
measure that: everything here runs on a scripted model, so the answer that comes
back is the fixture's. What is measured is the loop. Three steps of evidence and
nothing to show for them, against three steps of evidence and an answer, for the
price of one call.

# What this part cannot tell you

Said plainly rather than in a footnote.

**No real model produced these trajectories.** Every rate in the detector table
is a fact about `data/trajectories.json`, which declares its two layers and says
so in its own header. What a frontier model's doom loops actually look like —
how often they oscillate rather than repeat, whether they walk — is not
measured here and cannot be, offline.

What *is* measured is the arithmetic: which rule fires on which shape, what a
window width costs, what a floor costs, what a cap stack does and does not
catch. Those are properties of the code, and a vendor's next checkpoint cannot
move them.

**The twenty-six rows are a small set.** Nine stuck runs is enough to show that
two rules differ and not enough to put an interval on the difference. The two
rows the repeat modes disagree on are one event each way; McNemar would shrug at
that, and the mechanism is the evidence rather than the p-value — the same
position Part 14 took on `reflect` versus `reflect-pool`.

**Nothing here defends against an adversary.** `bryanyzhu`'s Ch.18 lists
unbounded consumption as an attack — token flooding, expensive-output loops,
cache amplification — and the bounds in this chapter are the right defences for
it. The exfiltration half of that chapter, and prompt injection, are Part 28's.

# What to take from this

- **A detector is a classifier**, and the expensive direction is aborting a run
  that was working. Score it against a labelled set with both rates, per
  declared layer, before you wire it to anything that stops a run.
- **`lead` belongs beside precision and recall.** A detector that is right too
  late is an assertion, and no confusion matrix can see it.
- **Three detectors, disjoint losses.** Publish the members. A single rate calls
  two different instruments equivalent.
- **Some stuck states are not detectable from the trajectory**, and the doomed
  page-through is the proof. For those the answer is a budget.
- **A cap is consulted before the spend, or it is a report.**
- **A layer that has never fired is not a layer.** `attribution` is two dozen
  lines and it is the difference between a stack and a list.
- **Classify a fault or do not retry it.** One counter over two populations
  gives a missing credential the budget a rate limit deserves.

Part 16 rebuilds this loop in LangGraph, and the bounds are the first thing a
framework hides. Knowing what they cost by hand is what makes the abstraction
legible rather than magical.
