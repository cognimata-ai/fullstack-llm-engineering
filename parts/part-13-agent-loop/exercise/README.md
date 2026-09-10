# Exercise 13 — two loops, one task

Twelve functions in `starter.py`. Seventy-eight graded checks.

```bash
make grade PART=part-13-agent-loop     # red until you finish
```

Everything runs offline. No model, no socket, no environment: every check takes
the facts it needs as arguments, and the six that use this part's real fixtures
read committed JSON.

## What you are building

An agent loop, twice — once speaking a provider's tool-calling API and once
speaking prose — plus the four things around it that decide whether you can
operate the thing: a registry that validates, a bound that is checked before the
call, a record that says why the run ended, and the arithmetic that says what it
cost.

**Group one — the format.** `render_action`, `parse_action`, `survives`,
`cut_at_stop`. Write a request the way a perfectly compliant model would, read it
back, and find out what the grammar lost. No model is involved, which is the
point: a failure here is a property of the format, and no prompt fixes it.

Write the *forgiving* parser — accept a bare object where a fenced one was
asked for, ignore prose after the action, scan for a balanced brace rather than
`json.loads`-ing the whole reply, be greedy to the last `]`. The interesting
part of this exercise is what is still broken after all of that.

**Group two — the registry.** `tool_specs`, `run_tool`, `prefix_sha`. Validate
before you execute, and return a failure as data that is *still marked as a
failure*. Both audited implementations return their errors as ordinary result
strings, which is right — the model has to be able to read and recover from
them — and neither records that it happened, which is not. A missing credential
and a real answer then have the same type, and an agent retrying a permanently
broken tool looks exactly like an agent working.

`tool_specs` sorts, and that is load-bearing rather than tidy. Tools render at
position 0 of a prompt, so a list assembled from a set is a cache prefix that
differs between two runs of the same program — with no error and no symptom
except a hit rate of zero.

**Group three — the bounds.** `exceeded`, `count_repeats`. `exceeded` is a
function of facts, so it can be tested without running an agent. `max_steps` is
the weakest of the four axes and the only one the pool has, because **a step is
not a unit of anything**: one step that searches costs more than ten steps of
arithmetic.

`count_repeats` is a ring buffer over the last few tool calls. Part 13 counts
them and does not act on them; what a repeat *means* is Part 15's subject, and
deciding it here would settle it by accident.

**Group four — the loop.** `run_loop`, `divergence`. Thirty lines, and the two
things that make it an engineering artifact rather than a `while True:`:

- the gate goes **before** the call, so a breach costs nothing;
- it returns a record in **every** case, including the failures. A run that hit
  its ceiling with no answer is the result you most need to see.

**Group five — the bill.** `price_steps`. A loop re-sends its whole conversation
every step, so the prompt is quadratic in the step count while the step cap is
linear in it. Price one trajectory four ways and the caching decision stops
being a matter of taste — including the one that costs *more* than not caching.

## Provided

`fixtures.py` holds the records you return, a three-tool registry with real
schemas, a seven-case labelled set, two scripted trajectories, and loaders for
this part's real fixtures. Do not edit it.

`ask(turns, dialect=...)` is how your loop reaches a model: the real
`fsllm.llm_call` with an offline provider replaying a script behind it. Holding
the model fixed is the method — every difference you then measure between two
loops belongs to the loops.

## The checks that matter most

| Check | Why |
|---|---|
| both dialects lose **2 of 10** authored cases | Same rate, **different cases**. A rate alone says they are equivalent. |
| the blended rate is **0.941** for both | Which is why you report the layers and not the blend. |
| a quoted `Observation:` is destroyed by the defence against a fake one | Cut and you lose the argument; do not cut and the model writes its own results. One channel. |
| the three dialects agree on the eight clean scenarios | The honest null. Native tool calling is a failure-mode upgrade, not a capability one. |
| a lost tool call with the right answer is still a divergence | Read the trace, not the answer. |
| an unstable prefix costs **more** than no cache | Writes at 1.25x, reads never. No error; the hit rate is the only symptom. |

## Hints

- The bracket dialect's slot arrives with no key. When the tool has **exactly
  one** parameter, rename the slot to it before comparing — otherwise every
  named single-argument call fails and you have measured your own harshness. A
  tool with two parameters gets no rescue: one value arrived for two names.
- Take the **first** marker, not the last. Taking the last one moves the failure
  to a different reply rather than removing it. That is the finding.
- `cut_at_stop` returns text that goes into the **transcript** as well as into
  the parser. A loop that truncates only what it parses, and then writes the
  full reply back into the conversation, has performed the check and kept the
  thing it was checking for.
- Append **both halves** of a native tool turn — the assistant turn carrying the
  calls, then the results — and in that order. `check_tool_turns` in the
  provider layer rejects an orphan result, and so do both real providers.
- `exceeded` returns a *detail* as well as a reason. "Reached the 8-step
  ceiling" and "spent $0.51 of $0.50" lead to different reactions.
- In `price_steps`, step *i* of the rolling plan reads everything step *i-1*
  sent and writes only what is new. The first step has nothing to read.
