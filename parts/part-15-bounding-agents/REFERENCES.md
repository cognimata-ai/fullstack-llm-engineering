# Part 15 — references, and what we changed

## Sources the ToC names

| Source | Files read | Licence | What we did |
|---|---|---|---|
| [`bryanyzhu/agentic-ai-system-course`](https://github.com/bryanyzhu/agentic-ai-system-course) | `course/02-the-agent-loop.md`, `03-tools-validation.md`, `17-cost-latency-model-strategy.md`, `18-safety-adversarial-inputs.md` | Adapt-freely list (MIT) | Read 2026-09-10. Prose, mermaid and TypeScript sketches; **no runnable Python to adapt**. Four ideas taken and implemented, all four of which it names and none of which it writes: doom-loop detection, the no-progress heuristic, the grace call, and the step boundary as the place a bound attaches. Its `classify_error → action` shape informs `classify_fault`. Not taken: streaming, parallel-call concurrency, compaction (Part 05's), and the exfiltration half of Ch.18 (Part 28's). |
| [`rohitg00/ai-engineering-from-scratch`](https://github.com/rohitg00/ai-engineering-from-scratch) | `phases/15-autonomous-systems/13-cost-governors/code/main.py`, `docs/en.md` | Adapt-freely list (MIT) | **Fetched and run, 2026-09-10.** Its runaway *profile* is adapted — 2,500 tokens a turn until turn 30, then 8,000 forever, at a blended rate — because the shape is right and it makes the comparison reproducible. Its `velocity_exceeded` gets one detail right that is worth keeping and is credited below. **Nothing else was taken**: the accounting, the check order and the layer set were rewritten, for the four reasons below. |
| [`WenyuChiou/awesome-agentic-ai-zh`](https://github.com/WenyuChiou/awesome-agentic-ai-zh) | `examples/stage-3/05-error-handling/starter.py`, `README.en.md` | Adapt-freely list (MIT) | **Fetched and read, 2026-09-10.** Its structured-error contract — `{"error": ..., "retry_hint": ...}` as a tool result rather than an exception — was already adopted in Part 13 and is credited there. Nothing further taken; three defects recorded below, one of which is the exact motivation for `classify_fault`. |

## What the sources actually do, verified

A claim about a source gets checked before a chapter repeats it. The two code
sources were **run**, not read.

### `rohitg00`'s layered cost governor prints the opposite of its headline

`main.py`, executed verbatim:

```
no caps (iter 10k sim)  turns=10000  tokens=79,840,500  dollars=$239.52  stopped_by=max_turns
monthly cap only        turns=10000  tokens=79,840,500  dollars=$239.52  stopped_by=ran out of simulated turns
layered stack           turns=  200  tokens=1,440,500   dollars=$  4.32  stopped_by=max_turns
```

**Three of the five layers never fire.** The per-request cap is 10,000 tokens
against a runaway turn of 8,000, so it never clips. The velocity limit is $5/min
against a loop burning $0.048/min, so it never trips. The monthly cap is $500
against a run that reaches $239.52 in the turns the simulator allows, so it never
fires. Every configuration that stops at all stops on `max_turns` — the plain
iteration cap the file's own headline calls the weakest of the five.

**Rows one and two are the same run.** Identical turns, tokens and dollars. Only
`stopped_by` differs, and it differs because the iteration cap was re-enabled by
hand two lines above the call.

**The headline contradicts the program.** *"Monthly cap fires late: the wallet is
already half-gone."* The wallet is half-gone precisely because the cap never
fired.

**The per-request cap edits the accounting rather than the request.**

```python
if gov.enable_request_cap and tok > gov.max_tokens_per_request:
    tok = gov.max_tokens_per_request
run.turns = turn
run.tokens += tok
```

It clips the number and then adds the clipped number. The turn happens, the
tokens are spent, and the ledger records the cap instead of the truth. Part 14
found the same shape in a step cap that truncated a plan rather than bounding it.

And structurally, every cap is consulted *after* the turn has been billed:
`run.tokens += tok` and `run.dollars += ...` precede every `if gov.enable_*`
check in the loop body.

**What we kept.** Two things. The runaway profile, because a shared shape makes
the comparison reproducible. And one line of `velocity_exceeded`:

```python
elapsed = max(now_min - start_min, EPSILON_MIN)
rate = window_dollars / elapsed
```

Dividing by the *elapsed* time inside the window rather than the nominal window
width is correct and easy to get wrong: a run three minutes into a ten-minute
window would otherwise have its rate under-reported by a factor of three, and the
cap would not fire during exactly the period it exists for. `VelocityCap.rate`
keeps it and says so.

### `WenyuChiou`'s error handler computes the classification and discards it

The good half is real and was adopted in Part 13: a tool error is a structured
dict with a `retry_hint`, returned as a result the model can read, not an
exception thrown through the loop.

**`execute_tool` returns three values and the loop unpacks the third into `_`.**

```python
args, obs, _ = execute_tool(tc.function.name, tc.function.arguments)
```

The function computes `"error" in observation` — precisely the fact that
separates a configuration failure from an answer — and the call site throws it
away on one line. This is Part 13's rule (*a tool failure must be data **and**
counted*) caught in the act, and it is the motivating example for
`fsllm.govern.classify_fault`.

**The failure fixture is a module-level list mutated with `pop(0)`.**
`_failure_plan` is a `global`, so the tool's behaviour depends on how many times
the process has called it and a second run in one interpreter behaves
differently. Part 14 recorded the same shape in `keyuchen21`'s module-level
`TODO`.

**Its assertion cannot fail.** `assert result["steps"] <= 5` sits under a loop
written `for step in range(max_iter)` with `max_iter=5`. An instrument that has
never fired is an assertion — Part 11's rule, and this one is literally an
assertion.

**Two failures share one field.** The loop returns `truncated=True` both when
`finish_reason == "length"` and when the iteration cap is reached, so "the model
was cut off mid-reply" and "I gave up" are the same value to the caller. Part
13's argument for having seven `StopReason` values rather than two.

### `bryanyzhu` names four things and implements none of them

Read Ch.02, Ch.03, Ch.17 and Ch.18 at source. All four are prose with mermaid
diagrams and occasional TypeScript sketches; there is no runnable Python.

**Doom-loop detection.** Ch.02 states the rule — *"if the last three tool calls
have identical names and identical arguments, pause and ask for permission to
continue"* — attributes it to two named systems, and stops. The chapter then
lists *"the loop is stuck but the doom-loop filter never trips"* among its
failure cases and prescribes *"a no-progress heuristic alongside the equality
check"*, with no definition of progress. Both halves are `fsllm.stuck`.

One correction the chapter earns: the rule as stated is about **consecutive**
calls, and an `A → B → A → B` oscillation never satisfies it at any length.
Part 13's `AgentRun.repeats` already used a ring buffer, which does catch it —
given a window wider than `threshold × the cycle length`. `Limits.repeat_window`
defaults to 4 and three occurrences of a period-two cycle span five calls, so the
default is one short. `RepeatDetector` defaults to 6 and carries both modes so
the difference is measurable rather than argued.

**The grace call.** Ch.02 credits OpenClaw with counting iterations, giving the
model a grace call when the budget is one shy, and only then forcing a hard stop.
`fsllm.govern.GraceCall` is that, and it is the only thing in this part that
changes what a run *returns* rather than when it stops.

**The step boundary.** *"The transition between Act and Reflect — after results
are collected, before they are appended — is the natural checkpoint."* The
chapter lists five capabilities that hang off it. `BaseLoop` exposes **one**
hook, because everything this part needs is one decision made from facts the loop
already holds, and five half-specified callbacks would be five things to get
wrong.

**Classify before you retry.** Ch.02's `classify_error(err) → action` is
prescribed and never written. `classify_fault` implements the two-class version
against `ToolResult.error`, which `ToolRegistry.run` already fills with one of
four distinguishable values.

Ch.03's idempotency section supplies the counter-example this part needed:
*the key encodes intent, not delivery attempts, so a deliberate repeat at a
different turn must go through.* That is `healthy-editloop` in the fixture, and
it is why the equality check ships a false-positive rate rather than a claim.

Ch.17 and Ch.18 supply framing rather than mechanism. Ch.17's
token-estimate-before-send is the reason `Trace` carries `next_tokens`; Ch.18's
*unbounded consumption* is the adversarial reading of the same four bounds, and
its **exfiltration** half is Part 28's and deliberately absent here.

## What we wrote, and why

`fsllm.stuck` — three detectors behind one protocol, `novelty`, `marching`,
`AnyOf`, `Trajectory`/`load_trajectories`, `DetectorScore`/`score_detector`,
`disagreements`, `report`. Nothing in the pool implements any of it.

`fsllm.govern` — `classify_fault`/`faults`, `Trace`/`Admission`/`Cap`, six caps,
`Governor`, `LayerReport`/`attribution`, `Profile`/`simulate`, `Guard`,
`GraceCall`, `relax`.

`fsllm.agent` gained `Intervention`, the `Supervisor` protocol, one optional
`BaseLoop.supervisor` field, `AgentRun.interventions`, and two `StopReason`
values. Additive: nothing in this repository matches exhaustively on
`StopReason`, checked before the change, and a `None` supervisor reproduces Part
13's behaviour exactly.

Three decisions worth recording because they could reasonably have gone the other
way.

**`marching` refuses to dig digits out of a string.** `"200"` is a number and
`"SKU-0907"` is not. The generalisation that extracts `907` turns three lookups
of three stock codes in ascending order into a doom loop. The cost is that an
offset arriving inside a one-slot text dialect's single string argument is
invisible to this detector — one more entry on the ledger Part 13 opened.

**An unrecognised fault is permanent.** The alternative — unknown means retry —
is what produces the run this chapter opens with. It matches `fsllm.retry`, which
propagates anything not classified `TransientError` on attempt one.

**`Limits` stays the outer bound.** A supervisor tightens it and can never loosen
it, so a run already past a ceiling is not consulted. Otherwise a grace call
could spend a step the caller's own `max_steps` had refused, and two bounds would
disagree about what a bound is.

## The fixture

`data/trajectories.json` — 26 labelled trajectories, **two declared layers**,
generated by `data/make_fixtures.py`, which verifies eight properties before
writing and regenerates byte-identically.

Eighteen **derived**: every page a byte-exact slice of a real corpus document,
every search the real BM25 retriever's real output, and twelve correct runs
replayed from Part 13's `scenarios.json`. Eight **authored**, because no corpus
produces an agent oscillating between two tools, an edit-and-verify loop, a
transient failure recovered from, or a credential that is missing and will stay
missing.

Six of the eight properties are about content: pages re-derive, the doomed walk's
target is genuinely absent, the healthy walk's target is genuinely present and
only on the page it stops at, the reworded queries genuinely share a top passage
at both `k=1` and `k=3`, every declared onset indexes into its own calls, and
every row loads back through the real loader.

Two are about **coverage**, and coverage is not correctness: each detector fires
on at least one row, at least one healthy row is a deliberate false positive, and
the two repeat modes disagree in both directions. Without those the error rates
would be assertions.

**The labels are one person's reading of whether the agent was making progress.
No detector produced them.** A set labelled by a detector measures that
detector's self-consistency and nothing else — the trap Part 11 named when a
judge reporting 0.98 turned out to have been tuned on its labels.

## Known gaps

Recorded rather than papered over.

**No real model produced a trajectory here.** Every rate is a fact about
`trajectories.json`. What a frontier model's doom loops actually look like — how
often they oscillate rather than repeat, whether they walk, how they respond to a
nudge — is not measured and cannot be measured offline. What is measured is the
arithmetic, which is the half a vendor's checkpoint cannot move.

**Twenty-six rows is a small set.** Nine stuck runs is enough to show that two
rules differ and not enough to put an interval on the difference. The two rows
the repeat modes disagree on are one event each way; the mechanism is the
evidence, not a p-value — the same position Part 14 took on `reflect` versus
`reflect-pool`.

**A nudge cannot be measured against a scripted model.** `GraceCall` changes what
a run returns, and on a scripted model what comes back is the fixture's. The
chapter says so where it says it.

**A guard cannot price the step it is about to allow.** `Trace.next_tokens` and
`next_usd` are zero inside `Guard`, because at the step boundary the size of the
next call depends on a reply that has not arrived. `Limits` has the same property
and Part 13 said so. It is less of a hole than it looks: the money is already
gated worst-case by `CostMeter.reserve` inside `llm_call`, one layer down and
before any network traffic. `simulate` passes a real projection, which is why
the governor half of this part can demonstrate a pre-spend gate at all.

**A guard is per-run state.** The record accumulates and the grace call fires
once, so reusing one across two runs silently gives the second no grace call.
`reset()` exists and there is a regression test; a fresh guard per run is better.

**No concurrency.** `bryanyzhu`'s Ch.02 discusses parallel tool calls with a
`concurrency_safe` flag and a worker pool. `BaseLoop` runs tool calls in order,
so nothing here bounds a fan-out. A `Trace` would need a different shape for it.

**`attribution` is over the runs you have.** A cap with `marginal = 0` on this
profile may be the only thing standing between you and a workload this profile
does not contain. The function says which layers fired; it cannot say which are
unnecessary.

**No per-tenant anything.** Ch.17's forecasting, cost-anomaly response and
operator override are all per tenant, and this product has one user. They belong
with Part 30's operations material.

## Where this lands next

- **Part 16** rebuilds this loop in LangGraph. The bounds are the first thing a
  framework hides, and knowing what they cost by hand is what makes the
  abstraction legible.
- **Part 18** compares one agent with N tools against N agents with one each. The
  fault classification and the cap stack are per-run here; a supervisor over
  several agents is a different object.
- **Part 26** turns an `AgentRun` into spans. `Intervention` is already the
  record a trace would want at the step boundary.
- **Part 28** takes the other half of `bryanyzhu`'s Ch.18: prompt injection,
  egress allowlists, entropy on tool arguments, trace-boundary redaction. This
  part bounds consumption and deliberately does not touch exfiltration.
