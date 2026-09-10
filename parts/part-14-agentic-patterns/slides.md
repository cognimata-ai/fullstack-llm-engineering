% Part 14 — Agentic patterns, implemented by hand
% Fullstack LLM Engineering

# Four ideas, or four ways of spending money

## The four you always see

- **Reflection** — generate, criticise, revise
- **Plan-and-Solve** — plan, then execute each step
- **ReAct** — act, observe, repeat
- **Debate** — propose, rebut, judge

Each is usually shown on one task it happens to do well.
That is four demos, not a comparison.

::: notes
The framing that makes them comparable: all four are a fixed number of model
calls, arranged so each call's prompt is assembled from earlier calls' outputs.
Once they are the same kind of object you can put them side by side.
:::

## Three things fall out, none needing a model

- the **bill** is decided before the task is seen
- three of the four **cannot call a tool**
- only one can be **told it was wrong**

::: notes
And each is structural rather than statistical — a property of the control flow,
not of a checkpoint. That is Part 13's move repeated: find the claim a scripted
model can establish.
:::

# The bill, before the task

## Priced from the constructor

| pattern | calls | prompt | set by |
|---|---|---|---|
| direct | `1` | `O(1)` | you |
| reflect | `1 + 2k` | `O(k)` | you |
| debate | `r·p + 1` | `O(r·p²)` | you |
| react | `≤ max_steps` | `O(n²)` | you |
| plan | `1 + len(plan)` | `O(n²)` | the model |

::: notes
Four rows you can compute before anything runs. The fifth you cannot, because
len(plan) is the output of the first call, and hello-agents has no cap on it.
:::

## Capping the plan does not fix it

```
for i, step in enumerate(plan, 1):
    result = llm(step_prompt)
    final_answer = result   # last one wins

```

- a cap **truncates**, it does not bound
- step 3 of 11 answers, confidently
- a partial plan gives a wrong answer,
  not a partial one

::: notes
Same shape as Part 12's partial graph: where the filter binds on three of five
edges, the aggregate runs and answers a confident 3. And note final_answer is
assigned inside the loop — a plan ending in "verify" returns the verification.
:::

## The column a step cap misses

- ReAct: cap linear, prompt **quadratic**
  (Part 13: 3,200 → 43,520 tokens, cap 4 → 16)
- debate: `r·p` calls but `r·p²` tokens
- a fourth voice adds ¾ of a three-voice bill

::: notes
If participants don't read each other the prompt is only O(r·p) — and the extra
rounds bought nothing, which the debate section makes structural.
:::

# Three of the four cannot call a tool

## hello-agents' executor, in full

```
for i, step in enumerate(plan, 1):
    response = self.llm.think(messages)
    history += f"{i}: {step}\n{response}\n"
    final_answer = response

```

No tool call anywhere. "Plan-and-Solve" as
shipped is chain-of-thought with overhead.

::: notes
ReflectionAgent is the same from the other side: its critique prompt asks about
algorithmic efficiency and the loop never runs the code. A wrong answer that is
fast passes.
:::

## Ten tasks, six arms, the lookup half

| pattern | tools | passed | calls |
|---|---|---|---|
| direct | no | 0/5 | 5 |
| reflect | no | 0/5 | 25 |
| plan-and-solve | no | 0/5 | 17 |
| debate | no | 0/5 | 35 |
| react | **yes** | **5/5** | 19 |

::: notes
The conclusion is not "ReAct wins". It is that the rows are not comparable, and
a benchmark printing them without the tools column compares an agent with a
chatbot. Give plan-and-solve a loop per step and its cost stops being 1+len(plan)
and becomes 1 + the sum of each step's own loop — a number nobody set.
:::

# Reflection, with a verifier and without

## The critic is the model that just answered

- Part 11 measured this pool's judge: **κ +0.115**
- that is the majority baseline
- hidden tests can say *wrong* with no model
- same loop, two different algorithms

::: notes
Reflection over a gold string and reflection over a test suite are not the same
technique. No source in the pool separates them.
:::

## Keep the best, not the last

| stop | keep | calls | score |
|---|---|---|---|
| verifier | best | 4 | 1.00 |
| sentinel | last | 2 | 0.50 |
| never | last | 5 | 0.25 |
| never | best | 5 | 1.00 |

::: notes
Candidates score 2/4, 4/4, 1/4. hello-agents returns get_last_execution() — the
last revision. Row three is five calls to return the worst of three candidates
the loop had already scored. Reflect(keep="best") over NoVerifier refuses to be
constructed: unrepresentable beats tested-for.
:::

## A stop rule is a classifier

```
if "no need for improvement" in feedback:
    break

```

- *"I would not say there is **no need for
  improvement** here"* → stops the loop
- token boundaries do not help
- 4/8 against labelled critiques

::: notes
Two errors, not symmetrical. Stopping on unfinished work ships a draft the critic
rejected — the failure reflection was added to prevent. Missing approval costs a
round. Also: a Chinese sentinel never fires on an English critic, so the
converged branch is unreachable and nothing says so.
:::

# Did it do what it said it would?

## Plan versus execution

- bryanyzhu names it; nobody implements it
- plan = a string the model produced
- trace = `AgentRun.tools_used()`
- comparing them is **arithmetic**

::: notes
Order counts, so it is an edit distance rather than a set comparison: a run that
priced before it searched did not follow a plan that said search first.
:::

## Four cells, two of them interesting

| | followed | ignored |
|---|---|---|
| **right** | it worked | planning bought nothing |
| **wrong** | the plan was wrong | off plan, wrong |

::: notes
Followed exactly to a wrong answer is a planner failure — no executor work fixes
it. Ignored on the way to a right answer means one model call per request bought
nothing, invisible to every metric that reads only the answer. On our ten planned
runs, 3 followed. Plan-and-Solve diverges 5 of 5: its plan names tools its
executor cannot call.
:::

## And it abstains

- empty plan + empty trace = `0.000`
- a flawless score that means nothing
- `Divergence.applicable` is `False` there
- the ledger records `None`, not a number

::: notes
Part 06's rule: a metric has a domain of validity. A gate that applies every
metric to every document has confused having a number with knowing something.
:::

# A debate, or a pipeline with more steps

## One flag, and it is structural

- `share=False` → nobody reads anyone
- so nobody **can** change position
- `changed_minds()` is empty by construction
- 6 calls to produce 3 claims

::: notes
Not "usually doesn't" — cannot. Each round hands the same role the identical
prompt, so a deterministic model returns the identical reply. Every multi-agent
implementation in the audited pool is this, a delegation tree, or framework-
managed.
:::

## Which voice mattered

```text
without analyst   changed the answer
without sceptic   changed nothing
without pricer    changed nothing

```

The **pricer** changed their mind.
The **analyst** decided the outcome.

::: notes
Mute a participant, re-count, did the answer move? Deterministic only when the
verdict is a count rather than a judge call — with a scripted judge the ablation
would compare two authored replies and report nothing however decisive the voice.
A control that cannot fire is an assertion. It measures aggregation, not
persuasion, so it is a lower bound: both columns belong in one table.
:::

# What may run

## A closed grammar is not a closed cost

| submission | gate | ops |
|---|---|---|
| `n * 2` | ran | 4 |
| `while True:` | budget | 20001 |
| `2 ** 10 ** 10` | budget | 6 |
| `import os` | grammar | 0 |
| `().__class__` | grammar | 0 |

::: notes
Part 13 allowlisted an expression grammar and recorded this gap. A generated
function adds loops, so the bound has to be on work — and the only place work is
countable exactly is inside the thing performing it. Hence an interpreter, not a
validated exec.
:::

## Why the allowlist wins

- refusing `ast.Attribute` is load-bearing
- `().__class__.__bases__[0]` flags nothing
- no attribute access = nothing to reach through
- including escapes nobody has published

::: notes
It costs something too: a submission cannot write out.append(x), so the tasks say
so in their own prompts. And the docstring says what it is — a budget, not a
security boundary, for code your own model produced.
:::

# Which columns may be quoted

## The split the whole part turns on

- cost columns → facts about the **patterns**
- accuracy column → a fact about the **fixture**
- `react − direct: +1.000` measures a decision
  a person made in `behaviours.json`
- debate spent 70 calls to direct's 10, always

::: notes
Everything runs on a scripted model — one authored behaviour per task, rendered
per pattern. Holding the model fixed makes a difference between two patterns the
pattern's. It does not make an accuracy an accuracy.
:::

## One comparison that is about the code

- `reflect` vs `reflect-pool`: same candidates
- differ only in stop rule + which to keep
- `+0.100 [+0.000, +0.300]` — interval shrugs
- the **mechanism** is deterministic and visible

::: notes
On code-bulk-price the pool arm stopped after two calls and kept a candidate
scoring 0.50, because the critic's rejection contained the watched phrase. One
event is not a rate — it is a demonstration, and on ten tasks that is the only
evidence available. Build patterns whose failures are demonstrable.
:::

## Six things to keep

- price the pattern at construction time
- print the `tools` column
- no verifier = marking your own homework
- never ask free prose a yes-or-no question
- compare the plan with the trace
- ask whether the debate was a debate

::: notes
Part 15 takes the next question: Part 13 counted repeated tool calls and
deliberately did not act. What to do when the last four calls were the same call
is next.
:::
