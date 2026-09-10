---
title: "Agentic patterns, implemented by hand"
subtitle: "Part 14 · Four patterns, one benchmark, one ledger"
author: "Cognimata · Fullstack LLM Engineering"
---

# Four ideas, or four ways of spending money

Search for "agentic design patterns" and you will find the same four everywhere:
**Reflection**, **Plan-and-Solve**, **ReAct**, and some flavour of **multi-agent
debate**. They are usually presented as ideas — reflection is about
self-improvement, planning is about decomposition, debate is about diverse
perspectives — and then each is demonstrated on one task it happens to do well.

That is not a comparison. It is four demos.

Written out as code, the four stop being ideas and become something you can put
side by side: **a fixed number of model calls, arranged so that each call's
prompt is assembled from earlier calls' outputs.** That is all any of them is.
Reflection is generate, criticise, revise. Plan-and-Solve is plan, then execute
each step. Debate is propose, rebut, judge. ReAct is act, observe, repeat.

Once they are the same kind of object, three things fall out that nothing in the
audited pool says, and none of them requires a model to establish.

**The bill is decided before the task is seen** — and in exactly one of the four,
it is decided by the model.

**Three of the four cannot call a tool.** So "which pattern is best" has no
answer until you say what a step is allowed to do.

**Only one of them can be told it was wrong** — and what it then does with the
verdict is a two-line decision that no source gets right.

This part builds all four by hand, puts them on one benchmark, and prints the
cost beside the result. Part 16 will do the same work in LangGraph; the point of
doing it by hand first is that a framework hides exactly the arithmetic this
chapter is about.

# The bill, before the task

Here is every pattern in this part, priced from its configuration:

| pattern | calls | prompt total | set by |
|---|---|---|---|
| direct | `1` | `O(1)` | you |
| reflect | `1 + 2k` | `O(k)` | you |
| debate | `r·p + 1` | `O(r·p²)` | you |
| react | `≤ max_steps` | `O(n²)` | you |
| plan-and-solve | `1 + len(plan)` | `O(n²)` | **the model** |

Four of those five rows you can compute at construction time, before anything
runs. The fifth you cannot, because `len(plan)` is the *output of the first
call*. `hello-agents`' `PlanAndSolveAgent` has no cap on it at all: a planner
that emits forty steps costs forty-one model calls, and nothing in the code
notices.

The obvious fix — cap the plan — does not fix it. It **truncates** the plan, and
`Executor.execute` runs the steps it was given and returns whatever the last one
said. So a run that planned eleven steps and was allowed three answers step
three, confidently, with no indication that eight steps did not happen. Part 12
met the same shape in a partial knowledge graph: *a partial graph reports wrong
counts, not partial ones.* A truncated plan reports a wrong answer, not a partial
one.

`fsllm.patterns.PlanAndSolve` reports `stop="plan_truncated"` and says how many
of how many steps ran. That is the smallest honest version. There is no version
where the number is right.

## The column a step cap does not reach

The prompt column matters more than the call column and almost nobody prints it.

A ReAct loop re-sends its whole conversation every step, which Part 13 priced:
3,200 / 11,520 / 43,520 tokens at `max_steps` 4 / 8 / 16. The cap is linear, the
prompt is quadratic, and doubling the ceiling roughly quadruples the bill.

A debate is worse in a way that surprises people. Three participants over two
rounds is six calls — but if participants read each other, every one of those six
prompts carries the other two's claims. The token total goes as `r·p²`, so
adding a fourth voice to a three-voice debate does not add a third to the bill,
it adds three quarters of it.

And if participants *don't* read each other, the prompt is only `O(r·p)` — and
the extra rounds have bought nothing at all, for reasons the debate section
below makes structural rather than empirical.

# Three of the four cannot call a tool

`hello-agents`' `Executor.execute` looks like this, stripped:

```python
for i, step in enumerate(plan, 1):
    prompt = EXECUTOR_PROMPT.format(...)
    response_text = self.llm_client.think(messages)
    history += f"步骤 {i}: {step}\nResult: {response_text}\n"
    final_answer = response_text
```

There is no tool call anywhere in it. Each planned step is answered by a bare
model call with the plan and the history in the prompt. So "Plan-and-Solve" as
the pool ships it is chain-of-thought with extra prompt overhead — every step
costs a full round trip and none of them can look anything up.

`ReflectionAgent` is the same story from the other side: its critique prompt asks
about *algorithmic efficiency* and the loop never runs the code it is criticising.
A wrong answer that is fast passes.

This part's benchmark makes that visible instead of arguing about it. Ten tasks:
five arithmetic-plus-lookup questions whose answers are numbers in a catalogue,
five short code-generation tasks with hidden tests. Six arms. One column that no
source in the pool has:

```
pattern          tools  tasks  passed  calls   tokens
direct              no      5       0      5      393
reflect             no      5       0     25     2872
reflect-pool        no      5       0     25     2872
plan-and-solve      no      5       0     17     2018
debate              no      5       0     35     3967
react              yes      5       5     19     2149
```

Five arms score zero, and the two that look most sophisticated fail most
expensively — thirty-five calls for a debate that argues about a price none of
its participants can read.

That is not a measurement of reasoning. The model is scripted; it is the same
"model" in every row. It is a measurement of what each pattern is *able* to do,
and no amount of prompting changes it.

The honest conclusion is not "ReAct wins". It is that **the rows are not
comparable**, and a benchmark that prints them without the `tools` column is
comparing an agent with a chatbot. You can of course give Plan-and-Solve a tool
loop under each step — the worked example does — and then its cost stops being
`1 + len(plan)` and becomes `1 +` the sum of each step's own loop, which is a
number nobody set. Two bounds nobody quoted together is how an agent bill
surprises people, and neither of them is wrong on its own.

# What a verifier changes about reflection

Reflection's critic is the same model that just produced the answer. So what
reflection can catch is bounded by what that model can detect in its own work,
and Part 11 already measured what this pool's judge is worth: against a
hand-labelled set, the LLM-judge-as-substring-check scored Cohen's kappa
**+0.115** — statistically indistinguishable from a majority baseline.

The code half of this benchmark has something different: hidden tests. They run,
offline, deterministically, and they can tell a pattern it was wrong without a
model being involved at all. Reflection over that and reflection over a gold
string are **different algorithms wearing one name**, and no source separates
them.

`fsllm.patterns.Reflect` makes the difference explicit rather than implicit. Ask
for `keep="best"` with `NoVerifier` and it refuses to be constructed:

> `Reflect(keep='best')` over `NoVerifier` cannot work: keeping the best of
> candidates nothing scored is picking at random with extra steps.

Unrepresentable beats tested-for — the same move as Part 10's `Hit` objects
carrying their own chunk, one layer up.

## The two lines that decide what gets shipped

`ReflectionAgent.run` ends:

```python
final_code = self.memory.get_last_execution()
```

The **last** revision. Not the best one. With a verifier present, that can hand
back a candidate the loop has already measured as worse than one it produced
three calls earlier.

Here is the part's `code-bulk-price` task, whose authored trajectory goes
2/4 → 4/4 → 1/4 tests passing:

| stop rule | keep | calls | score |
|---|---|---|---|
| verifier | best | 4 | 1.00 |
| sentinel | last | 2 | 0.50 |
| never | last | 5 | 0.25 |
| never | best | 5 | 1.00 |

Row three is the pool's loop with its early stop disabled: five model calls to
return the worst of the three candidates it produced. The loop *computed* the
number that would have told it and threw it away.

Row two is worse and needs its own section.

## A stop rule is a classifier

`ReflectionAgent` decides it is finished like this:

```python
if "no need for improvement" in feedback.lower():
    break
```

That is one of two branches; the other looks for the same phrase in Chinese. A
substring test either way, against free prose the same prompt invited the critic
to write. Two failures follow, and both are measurable with **no model running at
all**.

**A substring is not a claim.** A critic writing *"I would not say there is no
need for improvement here — the discount tiers are the wrong way round"*
terminates the loop. The negation contains the sentinel. So does a critic who
quotes the phrase from the code comment they are objecting to.

Token boundaries do not help. This repository has been matching on token
boundaries since `fsllm.rag.fact_in` in Part 09, and here the phrase really is
there, standing on its own, meaning the opposite. What is wrong is not the
matching. It is asking prose a yes-or-no question.

**A sentinel in one language never fires in another.** The other branch is
`"无需改进" in feedback`, and the prompt that invites it is Chinese too. Point the
same agent at an English critic and neither branch is reachable. The
loop runs `max_iterations` every time and nothing reports that the early exit
never once fired.

Against eight labelled critic replies — approvals, rejections, the negation, the
quotation, the same pair in Chinese — all three variants of the rule agree with
the label on **4 of 8**. A coin.

More useful than the accuracy is the split, because a stop rule is a classifier
and its two errors are not symmetrical:

- **Stopping on unfinished work** (2 of 8): you ship a draft the critic had just
  told you to rewrite. This is the failure reflection was added to prevent.
- **Missing plain approval** (2 of 8): a wasted round. Cheap.

Part 09 said this about a retrieval gate and Part 11 said it about a judge. It
holds here for the same reason: *a gate is a classifier and ships both error
rates, scored against a labelled set that includes the turns it gets wrong.*

# Did it do what it said it would?

`bryanyzhu`'s planning chapter lists three measurements worth logging from day
one. The second is *plan-versus-execution divergence*: at session end, compare
the plan the agent proposed with what actually happened. The chapter is right
that it matters and, like the rest of the pool, implements none of it.

Both halves are already on the record. The plan is a string the model produced.
The trace is `AgentRun.tools_used()`, which Part 13 built. Comparing them is
arithmetic, and needs no model.

`fsllm.patterns.followed` returns a normalised edit distance — **order counts**,
because a run that priced before it searched did not follow a plan that said
search first, and a set comparison says it did — plus the tools the plan named
and the run skipped, and the tools the run made that no step named.

The rate alone says nothing. Read with the outcome it makes four cells:

| | plan followed | plan ignored |
|---|---|---|
| **right** | it worked | planning bought nothing |
| **wrong** | the plan was wrong | off plan and wrong |

The diagonal is unsurprising. The two off it are the reason to compute this.

*Followed exactly to a wrong answer* is a **planner** failure. No amount of
executor work fixes it, and every debugging hour spent on the executor is wasted.

*Ignored on the way to a right answer* means the planning call bought nothing.
That is one model call on every single request, and it is invisible to every
metric that reads only the answer — which is every metric most teams have.

On this part's ten runs that wrote a plan and called a tool, 3 followed it. The
striking row is Plan-and-Solve: it diverges from its own plan on **five of
five**, because its plan names tools its executor cannot call. A
planner-executor mismatch, reported by nothing else in the system.

One more thing the instrument does, which is the harder half of building one: it
**abstains**. A plan that names no tool, run by a pattern that called none,
scores a flawless `0.000` and has said nothing at all. `Divergence.applicable` is
`False` there and the ledger records `None` rather than a number. Part 06 put it
first: *a metric has a domain of validity, and a gate that applies every metric
to every document has confused having a number with knowing something.*

# A debate, or a pipeline with more steps

The table of contents' authored line for this part is blunt: **every**
multi-agent implementation in the audited pool is either a fixed pipeline,
parent-child delegation, or framework-managed. None of them is collaboration.

The distinction turns out to be one flag, and it is structural rather than
stylistic.

With `share=False`, each participant is asked the question alone and a judge
picks between the answers. No participant is shown anything the others said. So
**no participant can change position** — not "usually doesn't", *cannot*, because
each round hands the same role the identical prompt and a deterministic model
returns the identical reply. `changed_minds()` on such a run is empty by
construction. Three participants over two rounds is six model calls producing
three claims.

With `share=True`, each participant reads the board before speaking, a round can
move somebody, and whether it did is a fact on the record:

```
share=False  6 calls -> 'about 195 pounds'
    r0 analyst   about 195 pounds
    r0 sceptic   nearer 190 pounds
    r0 pricer    about 200 pounds
    r1 analyst   about 195 pounds
    r1 sceptic   nearer 190 pounds
    r1 pricer    about 200 pounds
    changed minds: nobody

share=True   6 calls -> 'about 195 pounds'
    r1 pricer    about 195 pounds  <- changed
    changed minds: ['pricer']
```

That is a column worth having whichever way it comes out. A debate where nobody
moves is `r·p` calls producing what one round would have produced, and you should
find that out from a log rather than from a bill.

## Which voice mattered

The second instrument is an ablation: mute a participant, re-count, did the
answer move? It is deterministic when the verdict is a count rather than a judge
call, which is why `Debate(majority=True)` exists — with a model judge on a
scripted run the ablation would compare two authored replies and report nothing
however decisive the muted voice was. Part 11's rule: *a control that cannot
fire is an assertion.*

On this part's debate it reports something genuinely counter-intuitive:

```
without analyst   changed the answer
without sceptic   changed nothing
without pricer    changed nothing
```

The **pricer** is the one who changed their mind. The **analyst** is the one who
decides the outcome. Persuading somebody and being load-bearing are different
properties and this run has them in different people.

It also has a limit, stated rather than hidden: this measures **aggregation, not
persuasion**, so it is a lower bound. Muting somebody removes their vote; it
cannot remove the effect they had on what the others said, because a scripted
model's replies are fixed. That is exactly why `changed_minds` and
`contributions` belong in the same table rather than one replacing the other.

The comparison this part does *not* make is one agent with `N` tools against `N`
agents with one each. That is Part 18's, along with the negative result it is
built to demonstrate.

# What may run

The code half of the benchmark needs a verifier, and a verifier needs to run
code a model wrote. Part 13 established the rule — *allowlist the grammar (an AST
walk), not a denylist of scary substrings* — after reading a source that guards
`shell=True` with a list of five dangerous strings and then applies its workspace
boundary to the three tools that did not need it.

Part 13 also recorded the half it did not implement: **a closed grammar is not a
closed cost.** `2 ** 10 ** 10` is four tokens of perfectly valid arithmetic and
it does not return.

An expression grammar can be bounded by checking the exponent. A generated
*function* adds loops, so the bound has to be on **work** — and the only place
work can be counted exactly is inside the thing performing it. So
`fsllm.bench.run_python` is a tree-walking interpreter over an allowlisted
subset, not a validated `exec`. It ticks an operation counter per node, bounds
the exponent and the integer width and the sequence length, and returns a
`Sandboxed` record rather than raising:

| submission | gate | ops |
|---|---|---|
| `n * 2` | ran | 4 |
| `while True: n += 1` | budget | 20001 |
| `2 ** 10 ** 10` | budget | 6 |
| `import os` | grammar | 0 |
| `().__class__` | grammar | 0 |

The load-bearing line is refusing `ast.Attribute`. `().__class__.__bases__[0]` is
the first move of every sandbox escape ever published and it contains nothing a
denylist would flag; with no attribute access at all there is nothing to reach
*through*, including in the escapes nobody has published yet. That is what an
allowlist buys and a denylist cannot.

It costs something too, and the benchmark pays it openly: a submission cannot
write `out.append(x)`, so the tasks say so in their own prompts. And the module's
docstring says what it is — **a budget, not a security boundary**, written for
code your own model produced, not code a stranger supplied.

# The ledger, and which columns may be quoted

Everything above runs on a **scripted** model: one authored behaviour per task,
rendered into whatever shape each pattern asks for. Holding the model fixed is
what makes a difference between two patterns a property of the patterns — Part 09
held the reader fixed and stupid for the same reason, and Part 13 scripted the
loop one layer down.

It also decides what the ledger's columns mean, and this is the discipline the
whole part turns on:

**The cost columns are facts about the patterns.** A closed form, checked against
the measurement, that no vendor's next checkpoint can move. Debate spent seventy
calls to Direct's ten on every task, before anyone knew whether it was right.

**The accuracy column is a fact about `behaviours.json`.** A person decided that
the tool-free arms guess and the ReAct arm looks the price up. `react − direct:
+1.000 [+1.000, +1.000]` is arithmetic over that decision, not evidence about
ReAct.

There is one accuracy comparison in the ledger that *is* about the code, and it
is worth isolating because it shows the difference. `reflect` and `reflect-pool`
were handed the **same** authored candidates and differ only in a stop rule and a
choice of which candidate to keep. They differ on one task of ten:
`+0.100 [+0.000, +0.300]`, which the interval correctly refuses to call a result.

But the *mechanism* is deterministic and visible: on `code-bulk-price` the pool
arm stopped after two calls and kept a candidate scoring 0.50, because the
critic's rejection contained the phrase the loop watches for. One event is not a
rate. It is a demonstration, and on ten tasks a demonstration is the only kind of
evidence available — which is a good reason to build patterns whose failures are
demonstrable rather than statistical.

# What to take from this

Reflection, planning and debate are not techniques that work or don't. They are
control flows with prices, and the price is knowable before the task.

Six things worth keeping:

**Price the pattern at construction time.** If the number depends on a model's
output, say so out loud, and understand that capping it truncates rather than
fixes.

**Print the `tools` column.** Two patterns are not two arms of one experiment if
only one of them can look something up.

**A reflection loop without a verifier is the model marking its own homework.**
Where a verifier exists — tests, a compiler, a schema, a lookup — reflection is a
different and much better algorithm, and it should keep the best candidate rather
than the last one.

**Never ask free prose a yes-or-no question.** If you need a boolean out of a
model, get it from a structured output or from something that is not a model.
Score whatever you use against labelled cases and report both error rates.

**Compare the plan with the trace.** It is arithmetic over records you already
have, and it is the only thing that separates a planner failure from an executor
failure — or tells you the planning call was pure cost.

**Ask whether the debate was a debate.** If nobody read anyone, nobody changed,
and you paid `r*p` calls for one round's worth of information.

Part 15 takes the next question: these loops all end because a bound stopped
them, and Part 13 deliberately counted repeated tool calls without acting on
them. What to *do* when the last four calls were the same call — and what an
agent's failure modes actually look like when you go looking — is next.
