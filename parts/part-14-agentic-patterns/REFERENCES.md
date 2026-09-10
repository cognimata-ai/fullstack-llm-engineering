# Part 14 — references, and what we changed

## Sources the ToC names

| Source | Files read | Licence | What we did |
|---|---|---|---|
| [`datawhalechina/hello-agents`](https://github.com/datawhalechina/hello-agents) | `code/chapter4/Reflection.py`, `Plan_and_solve.py`, `ReAct.py`, `llm_client.py`, `tools.py` | **CC BY-NC-SA 4.0** | **Avoid list.** Read 2026-09-10, described in prose below, **no code taken**. Share-alike is viral and would relicense this repository. It is the source of the Reflection and Plan-and-Solve shapes, both of which are re-implemented here from the description of the pattern rather than from the file. |
| [`keyuchen21/agentic-engineering-handbook`](https://github.com/keyuchen21/agentic-engineering-handbook) | `tutorials/agent-loop/v2_todo_agent.py`, `tutorials/agent-loop/v2-structured-planning.md` | **MIT — verified at source 2026-09-10** (Part 13) | Adaptable, and nothing was adapted: its planning is a `TodoWrite` *tool* over a module-level global, and this part's plan is a record on `PatternRun`. Read for the plan-as-tool-result design and three defects recorded below. |
| [`bryanyzhu/agentic-ai-system-course`](https://github.com/bryanyzhu/agentic-ai-system-course) | `course/09-planning-patterns.md`, `course/10-multi-agent-delegation.md` | Adapt-freely list | Read 2026-09-10. Prose, TypeScript sketches and mermaid diagrams; no runnable Python to adapt. **Took one idea and implemented it**: plan-versus-execution divergence, which Ch.09 names as a metric worth logging from day one and does not implement. The four planning shapes and the replan triggers inform the chapter's framing and are credited there. |

## What the sources actually do, verified

A claim about a source gets checked before a chapter repeats it. Eight claims,
checked by reading the files.

**`ReflectionAgent` never runs the code it is reflecting on.** `Reflection.py`
has three prompts and no execution anywhere. The critique prompt is explicitly
scoped to *algorithmic efficiency* — "专注于找出其在**算法效率**上的主要瓶颈" — so
a wrong answer that is fast passes review. This is the source of this part's
central split: reflection over a verifier and reflection over the same model's
opinion are different algorithms wearing one name, and `fsllm.bench.TestVerifier`
is the half the pool has no equivalent of.

**Its stop rule is a substring test on free prose.**
`if "无需改进" in feedback or "no need for improvement" in feedback.lower(): break`.
Two consequences, both measurable here with no model running:

1. A negation containing the sentinel terminates the loop. So does the sentinel
   quoted from the code under review. `data/critiques.json` carries both, labelled.
2. The prompt that invites the phrase is Chinese, so on an English critic the
   converged branch is unreachable and nothing reports that it never fired.

All three variants of the rule (substring, token-boundary, the Chinese sentinel)
agree with the label on 4 of 8. Token boundaries do not help, and the chapter
says why: the phrase really is there, meaning the opposite.

**It returns the last revision, not the best one.**
`final_code = self.memory.get_last_execution()`. With a verifier present that can
hand back a candidate already measured as worse. On `code-bulk-price`
(2/4 → 4/4 → 1/4 tests) the pool's shape returns 0.25 where `keep="best"` returns
1.00, for the same five calls.

**`Memory.get_trajectory()` is written and never called.** It formats every
attempt and every critique into one string — exactly the history a loop would
need to notice it had already tried and rejected an approach — and neither
`REFLECT_PROMPT_TEMPLATE` nor `REFINE_PROMPT_TEMPLATE` uses it. Both read only
the last attempt, so the loop can oscillate A → B → A indefinitely.
`Reflect(carry_history=True)` is the option, off by default so the ablation is
available.

**`PlanAndSolveAgent` has no tools.** `Executor.execute` answers each planned
step with a bare `llm_client.think(messages)`. So on a question whose answer is a
number in a catalogue the pattern is guessing, at one model call per step. This
is the `tools` column on `fsllm.bench.Row`, and the reason the chapter says
"which pattern is best" has no answer until you say what a step may do.

**Its final answer is whatever the last step said.** `final_answer = response_text`
is assigned inside the loop, so a plan whose last step is *"verify the result"*
returns the verification rather than the number. Lab 5b in the worked example
demonstrates it deliberately: step 1 reaches `179.98` and the pattern returns
*"Checked: that is in the right range."*

**Its plan extractor is more brittle than its evaluator.**
`response_text.split("```python")[1].split("```")[0]` then `ast.literal_eval`.
The evaluator is right — a literal is not an expression — and the extractor
returns `[]` for a reply with a stray fence or a numbered list, at which point
the agent terminates with "无法生成有效的行动计划" while the plan is sitting in the
string. `fsllm.patterns.parse_plan` tries the fenced literal, then any bracketed
literal, then a numbered or bulleted list, on the same argument
`fsllm.react.parse_action` makes for being generous with a format the model was
merely *asked* to produce.

**`keyuchen21`'s v2 tracks todo usage in a module-level global.**
`rounds_without_todo` is a `global`, incremented inside `agent_loop` and read in
`main()` — so the nag can only be injected between *user* messages, and a single
long agent loop that never touches the todo list runs to completion without one.
`TODO` is a module-level `TodoManager`, so two agents in one process share a list.
The validation failures come back as `f"Error: {e}"` result strings, which is the
defect `ToolResult.ok` was added for in Part 13. The `while True:` with no bound
and the five-substring `dangerous` denylist are both unchanged from v1 and were
already recorded in Part 13's references.

## The decisions this part had to make

**The ToC's "You build" field is truncated in the artifact's own stored HTML.**
It reads: *"'Four patterns, one benchmark, one ledger.' Fix a 10-task benchmark
students author once (5 arithmetic-plus-lookup questions needing tools, 5 short
code-generation tasks with hidden unit…"*. The ellipsis is in the source; this is
recorded in the session memory and re-confirmed rather than re-fetched. So the
detail is a design decision. What we chose:

*The five lookup tasks are **derived**, not authored.* `data/make_fixtures.py`
computes each gold from what the tools actually return, and refuses to write a
task whose answer already appears in the result of a single call. Part 13's
discipline, applied to a benchmark rather than a scenario set.

*The hidden tests are `(args, expected)` pairs run by a tree-walking
interpreter,* not a subprocess and not `exec`. A graded check may not open a
socket or spawn a process, and — more to the point — the only way to bound the
*work* a generated function does is to be the thing doing it. See below.

*The five code tasks state their own constraint.* Because the interpreter has no
attribute access, a submission cannot write `out.append(x)`, so every code task's
`question` says "no imports and no method calls" in the prompt the model reads.
A benchmark whose verifier rejects correct code without telling anyone is a
benchmark measuring instruction-following by accident.

**The fourth pattern is debate, and the authored contribution is the
distinction between a debate and a pipeline.** The ToC's "we author" line is
*"Genuine multi-agent COLLABORATION — every implementation in the pool is either
a fixed pipeline, parent-child delegation, or framework-managed."* We implement
that as one flag with a structural consequence: with `share=False` no participant
is shown anything the others said, so `changed_minds()` is empty **by
construction** rather than by measurement. Plus `contributions()`, the ablation
nobody runs.

We deliberately did **not** build one-agent-with-N-tools against N-agents over a
shared board. That is Part 18's, whose "we author" line is the negative result
itself, and taking it here would leave that part with an instrument and no
question.

**`Debate(majority=True)` exists so the ablation can fire.** With a model judge
on a scripted run, muting a participant changes the judge's prompt but not its
authored reply — so `contributions()` would report zero for every participant
however decisive they were, and the instrument would be an assertion. Part 11's
rule about `LengthBiasedJudge`: *a positive control that saturates is not a
control.* `contributions()` raises on a non-majority debate rather than reporting
a clean-looking null.

**An unshared participant's script repeats round zero.** `script_for` renders the
same claim for every round when `share=False`, because that participant is handed
the identical prompt each round and a deterministic model returns the identical
reply. Rendering a different claim there would let the fixture contradict the
mechanism the pattern is being measured for. Found by running the worked example:
the first version reported `changed minds: ['sceptic']` on a debate where nobody
could have seen anything.

**The verifier is an interpreter rather than a validated `exec`.** Part 13
allowlisted an expression grammar and recorded the gap: *a closed grammar is not
a closed cost.* An expression can be bounded by checking the exponent; a
generated function adds loops, and a validating walk followed by `exec` can tell
you the program contains a `while` but not that the `while` will not return.
`fsllm.bench.run_python` counts operations per node, bounds the exponent, the
integer width, the sequence length and the call depth, and returns a record
rather than raising. Its docstring states plainly that it is **a budget, not a
security boundary**, and names what it does not stop.

**`Divergence.applicable` is the domain-of-validity half.** A plan naming no tool
against a run calling none scores a flawless `0.000`. `PatternRun.row()` records
`None` there, so the ledger never prints a number that means nothing — Part 06's
rule about the function-word check abstaining below sixty words.

## What is a fact about the fixture, and what is not

Stated here because it is the part's governing discipline and it is easy to
misread the ledger without it.

**Facts about the patterns** — reproducible, and unmoved by any vendor's next
checkpoint:

- the closed-form call counts, checked against the measured runs by
  `tests/test_patterns.py::test_the_measured_call_count_falls_inside_the_closed_form`
- the prompt-growth orders
- that three of six arms cannot call a tool
- that `keep="last"` can ship a candidate already scored worse
- the stop rule's 4/8 against labelled critiques, and both error rates
- that an unshared debate cannot change a position
- what the sandbox accepts and refuses

**Facts about `data/behaviours.json`** — authored, declared, and not evidence
about a pattern's reasoning:

- every `passed` column in the ledger
- `react − direct: +1.000 [+1.000, +1.000]`

The one accuracy comparison that is about the code rather than the fixture is
`reflect` against `reflect-pool`: both arms are handed the **same** authored
candidates and differ only in a stop rule and a choice of which candidate to
keep. They differ on one task of ten — `+0.100 [+0.000, +0.300]`, which the
interval correctly refuses to call a result — and the mechanism behind that one
event is deterministic and printed.

## Fixtures

| File | Kind | How it is verified |
|---|---|---|
| `data/tasks.json` | derived + authored, two declared layers | five golds recomputed from the tools; no gold appears in any single tool result; every code task's reference solution passes its own hidden tests |
| `data/behaviours.json` | authored, declared | every scripted ReAct run replays to the gold with the declared tool sequence; at least one candidate trajectory gets worse; at least one plan diverges from its actions and at least one does not |
| `data/critiques.json` | authored, declared | the set contains at least one reply the sentinel fires on that the label calls unfinished, and at least one it misses that the label calls finished |

`make_fixtures.py` refuses to write any file that fails a property, and
regenerates byte-identically.

## Known gaps

Recorded rather than papered over.

**No real model ran a pattern.** Everything is scripted, so nothing here measures
whether a frontier model's self-critique is useful, whether it writes plans at
the right granularity, or whether debate participants actually persuade one
another. The chapter says so in its own words rather than in a footnote. What is
measured instead is control flow, which is the part of a pattern that a
checkpoint cannot move.

**`contributions()` measures aggregation, not persuasion.** Muting a participant
removes their vote; on a scripted model it cannot remove the effect they had on
what the others said. It is a lower bound and the docstring says so.

**The interpreter's subset is narrower than Python.** No attribute access means
no method calls, so the benchmark's code tasks are written around it and say so.
A real evaluation harness would want a container.

**Replan is not implemented.** `bryanyzhu`'s Ch.09 lists four replan triggers and
a consecutive-replan cap. `PlanAndSolve` here plans once, which is what the
audited implementation does and what makes its cost closed-form. Replanning makes
the call count unbounded in a second way and belongs with Part 15's bounding
material.

**The `tools` column is per pattern, not per step.** A pattern that has a tool
loop under one step and not another would need a finer record. Nothing in this
part needs one.

## Where this lands next

- **Part 15** takes the doom loop. Part 13 counted `repeats` without acting;
  this part left the threshold alone for the same reason.
- **Part 16** ports these patterns to LangGraph. Doing them by hand first is what
  makes the framework's abstractions legible — and a framework hides exactly the
  call arithmetic this part is about.
- **Part 18** builds one agent with N tools against N agents with one each, over
  a shared board, and measures the multi-agent version losing. `changed_minds`
  and `contributions` are the instruments it will need; the architecture
  comparison is deliberately not made here.
