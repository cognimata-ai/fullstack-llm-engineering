# Exercise 25 — the trajectory-assertion runner, and the gate that reads it

Twelve functions in `starter.py`, graded by 116 checks. Not one of them needs a
model, a key or a network: every number is arithmetic over six trajectories and
six labelled releases.

```bash
make grade PART=part-25-agent-eval-gates      # your work — starts red
```

One repository in the pool writes the assertion schema down in full —
`must_call`, `forbidden`, `order`, `max_steps`, `args_match`, a cost cap — and
nobody implements it. You are implementing it, and the interesting part is not
the `for` loop.

## Group one — read the schema without losing an assertion

`canonical_key`, `read_case`, `match_arg`.

The eight-row example file that documents this schema spells the same assertion
three ways (`forbidden`, `forbidden_tools`, `forbidden_calls`) and gives one of
those spellings two different meanings: tool names in the tool-call row, answer
substrings in both memory rows. A loader keyed on one spelling ignores the
others without complaint, and **an assertion nobody parsed is an assertion that
passes**. Both functions here raise rather than guess.

`match_arg` is where the published guidance is at its most brittle: *"`query`
contains 'alembic NOT NULL backfill'"*, over a string a model wrote. Measured on
fifty published trajectories, none of the fifty-two search queries is the
question verbatim and only fourteen contain every content word of their own
question.

## Group two — three outcomes, and two questions that look like one

`check_calls`, `check_order`, `outcome_of`, `reach`, `coverage_of`.

Two questions that are easy to run together and must not be:

- **Applicability** belongs to the *run*. `order("search", "fetch")` over a run
  that called neither was never exercised. Reporting that as a pass is the
  defect this exercise exists for.
- **Reachability** belongs to the *harness*, and is decidable before anything
  runs. `forbidden_calls("gh.pr.merge")` against a registry with no `gh` tool
  can never fail. `max_steps=8` under a loop that stops at six can never fail.
  And `must_call` naming a tool somebody renamed last release can never *pass* —
  which is a rotted suite, not a broken agent, and the two have different owners.

`check_calls` carries the one assertion this repository had to add. The published
`must_call` passes when the tool's **name** is in the trace, and a call to a
tool that no longer exists still carries its name — so deleting a tool from the
registry is invisible to all six published assertions. `succeed=True` is the
version that looks at whether the call worked.

## Group three — the gate

`realised`, `false_block`, `decide`, `gate`, `score_gate`.

A percentage threshold over a finite suite is not the percentage you wrote:
`>= 95%` of twenty-five cases is 23.75, so the suite is really held to 24/25.

Then the arithmetic that decides everything else. The published pass policy is
*"Hard fail: any regression case that previously passed. Period."* Apply it to
that document's own plan — 135 cases — at a per-case flake rate of one per cent
and `false_block` returns **0.7425**. Three clean releases in four, blocked by a
suite working exactly as specified. That is not an argument against zero
tolerance; it is an argument that **zero tolerance is only sound over
deterministic assertions**, which is what you have just built.

`gate` adds the third verdict. A suite too small to resolve the change, a suite
whose assertions have gone vacuous, a suite whose items leak — each is a gate
that *cannot decide*, and every audited implementation turns that into shipping.
There is no safe default, which is why `on_undecided` is an argument.

`score_gate` closes it: a gate is a classifier over releases, and its two error
rates are *ship a broken release* and *revert a good one*.

## What the grader will not let you do

- Treat an unexercised assertion as a pass.
- Read a case key you did not recognise, or guess which population `forbidden`
  meant.
- Report an accuracy without both error rates on their own populations.
- Call a cap unreachable when the harness never declared the matching bound.

## The one you should read twice

`test_declaring_the_rename_undecided_does_not_fix_the_error_rate`. The third
verdict is worth having and it moves neither number: what it changes is *which
artefact you go and fix*. A gate that says "eleven cases that passed now fail"
sends you to debug an agent that is working; one that says "eleven assertions
can never pass under this harness" sends you to the suite.
