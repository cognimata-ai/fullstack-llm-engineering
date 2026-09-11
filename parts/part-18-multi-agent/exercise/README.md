# Exercise 18 — prove the supervisor earns its keep

Fifteen functions in `starter.py`. Not one of them needs a model, a key or a
network, and that is the point rather than a limitation of the exercise: what a
delegation boundary loses is settled before the first token, and what a topology
costs is settled before the first task. Both are arithmetic, and arithmetic can
be graded.

```bash
make grade PART=part-18-multi-agent      # red until you fill them in
```

The grader reads `../data/packets.json` — ten delegation packets in two declared
layers, four of them the ones the topologies actually build and six written to be
awkward in ways a real supervisor is awkward.

## What you are building

A team is one agent per box on a diagram plus a **boundary** between every pair
of boxes. The diagram is the part you can draw in thirty seconds; the boundary is
the part that costs money and loses information, and nobody measures it.

**Group one — what the boundary loses.** `render` and `parse` are given to you in
`fixtures.py`, so a packet that does not survive them was not lost by a model.
`structural_loss` is the distinction the rest hangs on: a field a dialect has
*no slot for* cannot be rescued by writing more carefully, and a field it does
have can be lost when the content runs into the framing. One of those is an
argument about design and the other is an argument about escaping.

**Group two — what the shape costs before it runs.** Four closed forms, a prefix
count and a prompt order. The prefix count is the column a single-agent cost
model does not have: a solo agent pays one system-plus-tools block on every step
of one conversation, and a team pays one per member. `context_tax` splits the
bill by which boundary charged it, because two of the four are structural and two
are things a result contract would fix.

**Group three — what the record can say.** `opaque` computes, rather than
asserts, which of Part 13's nine numbers a team's record can answer. `blame`
returns a member's *name*. Part 17 handed seven third-party agent runtimes the
same three functions and found `tool_errors`, `parse_errors` and `repeats` absent
from all seven, so that name is the thing you lose when you port the org chart.

**Group four — whether any of it was worth it.** `comparable` is the refusal, and
it is two refusals. One of them this curriculum has paid for before: Part 14
found three of four patterns scoring 0/5 on lookup tasks for want of a tool loop.
The other is new here and is the one nobody states — *"the same bound"* is
ambiguous for a team, and the ambiguous reading is the flattering one.

## Three traps, all of them recorded rather than invented

**An unpopulated field is not a loss.** If `crossing_losses` counts fields the
supervisor never filled in, an under-specified delegation scores as a lossless
one. The denominator is what was *sent*.

**Report the layers, never the blend.** `crossing_rate` returns `(kept, total)`
rather than a rate so that you cannot accidentally average the derived layer
(the happy path) against the authored one (the awkward packets). Part 13 settled
this on its grammar cases; Part 11 settled it again on its judgment layers.

**`blame` returns the earliest member, not every one that fires.** A supervisor
that keeps re-delegating to a stuck worker lights up both, and the earlier one is
the one to act on. Part 09's blame-the-earliest-stage at a new boundary.

## Checking your work

```bash
make grade PART=part-18-multi-agent                      # your starter
FSLLM_PATH=fake uv run python parts/part-18-multi-agent/worked_example.py
```

The worked example runs the same measurements against the library's own version.
Its lab three is the one to read if `structural_loss` is not making sense: the
same team, the same tools, the same scripted model and the same bound, answering
four joins out of four or none of them depending on nothing but how the
supervisor wrote the packet.
