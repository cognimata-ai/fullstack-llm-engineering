# Exercise 15 — catch a doom loop, then bound the run it was in

Eleven functions in `starter.py`. Eighty-five graded checks.

```bash
make grade PART=part-15-bounding-agents     # red until you finish
```

Everything runs offline. No model, no socket, no clock, no environment: every
check takes the facts it needs as arguments, and the handful that use this
part's real fixture read committed JSON through `fixtures.py`.

That is not a limitation of the exercise, it is the whole point. **A detector is
a pure function of a trajectory and a cap is a pure function of a state**, which
is the only reason either can be scored at all. Nothing in the audited pool
implements a doom-loop detector, and nothing in the audited pool can tell you
what one of theirs would cost you.

## What you are building

**Group one — is this the same call?** `call_signature`, `repeated`.

The check every source describes and none writes. Two rules, one line apart:
the last *k* calls being byte-identical, and some call occurring *k* times
inside a window. They are not the same classifier. `A → B → A → B → A → B` never
has three consecutive identical calls at any length, so the rule as the audited
course states it never fires on it — and the window version does, provided the
window is wide enough. Three occurrences of a period-two cycle span five calls,
so a window of four misses it by exactly one. `fsllm.agent.Limits.repeat_window`
defaults to 4.

Return the **earliest** index the rule holds at, not the last. A detector runs
at every step boundary, so "does it fire" and "when would it have fired" are one
question, and only the second says what it saved.

**Group two — the walk equality cannot see.** `marching`, `walking`.

`read(f, offset=0)` → `read(f, offset=100)` → `read(f, offset=200)`, where the
model keeps looking and never finds. Every call is different, so a ring buffer
sees a busy, healthy agent. The shape is: same tool, same argument keys, exactly
one key moving, and that key marching monotonically.

`marching` has one decision in it worth arguing about. `"200"` is a number and
`"SKU-0907"` is not, and the obvious generalisation — pull the digits out of the
string — turns three lookups of three stock codes in ascending order into a
doom loop. Refusing to dig also means this detector cannot see an offset that
arrived inside a string, which is what a one-slot text dialect does to every
argument it carries (Part 13).

**Group three — no progress in what came back.** `novelty`, `stalling`.

The other half: a model that rewords its query every time and gets the same
passage every time is issuing calls that are never identical and learning
nothing. Novelty is the share of a result's words that no earlier result
contained — no model, no embedding, one regex.

It has a domain of validity that is not yours to set. The same loop from a
search tool returning three passages instead of one keeps the share above any
floor that does not also fire on working runs. `data/trajectories.json` carries
both, generated from the same corpus by the same code.

**Group four — a detector is a classifier.** `score`.

This repository has said it about a retrieval gate (Part 09), an LLM judge
(Part 11), a router (Part 12) and a stop rule (Part 14). Both error rates,
against a labelled set, per declared layer.

Plus the two columns precision and recall cannot express:

- **`lead`** — how many more calls the run would have made after the detector
  fired. A detector that fires on the last call is a true positive that saved
  nothing, and every summary statistic will call it excellent.
- **`wasted`** — how many calls happened after the labelled onset with nothing
  noticing.

And the direction that costs more is not the obvious one. Missing a stuck run
costs the tail of a bill that is quadratic in the step count. Firing on a
working run costs the answer.

**Group five — faults are two populations.** `classify`, `fault_cap`.

`Limits.max_tool_errors` gives every failed tool call the same three attempts. A
rate limit deserves three; a missing credential deserves **none**, because it
will fail identically forever. The classification reads
`ToolResult.error`, which `ToolRegistry.run` already sets to one of four
distinguishable values — so this is reading a field, not parsing prose.

An **unrecognised** failure is permanent. That is the rule `fsllm.retry` already
keeps one layer down: only a classified transient is retried. Treating the
unknown as transient is what turns one misconfigured tool into a run that ends
at the step cap.

The audited error-handling example computes exactly this boolean and discards it
at the call site, into an underscore: `args, obs, _ = execute_tool(...)`.

**Group six — the stack, and whether it earns its place.** `admit`, `marginal`.

`admit` takes the run so far **and the projected cost of the step about to be
taken**. That is what makes it a gate rather than a report, and it is the
structural fix to a source that adds the turn's tokens and dollars to the run
and *then* asks whether the run is over budget.

`marginal` is the column nobody has: per cap, how many runs it refused that **no
other cap would have**. Point it at the audited five-layer cost governor on its
own runaway profile and four of the five layers come back zero — while the
paragraph under its table explains what each of the five is for. The last check
in the grader is exactly that.

Report the zeros. A stack listing only the caps that fired is a stack you cannot
audit.

## Where to look when you are stuck

- `fixtures.py` — the records, the trajectory builders, the cap stack, the
  loader for the real fixture.
- `../worked_example.py` — the same instruments, run, with the output printed.
- `../chapter.md` — the reasoning, and the numbers these produce.
- `fsllm.agent` — `ToolResult`, `RunState`, `Limits`, `AgentRun`. Part 13 built
  the record; this exercise is the decision it declined to make.

## What you have not built here

The reference implementations are `fsllm.stuck` and `fsllm.govern`, and they go
a little further than this: three detectors behind one protocol, a union that
reports which member fired, chance-corrected agreement, a supervisor hook on the
loop, and a grace call. Read them after you are green, not before.
