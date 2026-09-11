# Capstone v0.18 — the org chart is priced before it is drawn

v0.17 asked what a *runtime* would do to the tools we wrote, and put the answer
on the banner before the first question. v0.18 asks the same kind of question one
level up: what would happen if this product stopped being one agent and became a
team?

The answer costs nothing to get. Three of the four things that change are
arithmetic, and the fourth is a property of a text format.

```bash
FSLLM_PATH=fake uv run python parts/part-18-multi-agent/capstone/app.py
FSLLM_PATH=fake uv run python parts/part-18-multi-agent/capstone/app.py --demo
```

## What changed

**Six commands**, and two of them never touch a model.

| command | what it does | model? |
|---|---|---|
| `/topology` | four shapes, priced as closed forms | no |
| `/packet [dialect]` | what a delegation loses crossing | no |
| `/delegate <q>` | one question, one agent and two teams | yes |
| `/tax` | what the org chart charged, and where | no |
| `/rollup` | every member's nine numbers | no |
| `/earn` | the verdict, with the caveat attached | no |

**One banner line**, in the place v0.17 put `survive_note`:

```
delegation: a packet has 9 fields; the prose boundary the pool
            ships has a slot for 2 of them
```

## The four specialists

v0.13 gave this product a tool loop with four tools. v0.18 gives each tool a
specialist:

| specialist | tool |
|---|---|
| `orders` | `lookup_order` |
| `docs` | `search_docs` |
| `links` | `walk_graph` |
| `units` | `convert_temperature` |

Their union is exactly the solo agent's registry, which is the condition that
makes `/delegate` a comparison of topology rather than of wiring. v0.14 measured
what happens otherwise: three of four patterns scoring 0/5 on lookup tasks
because they could not call a tool at all.

## `/topology` — the increment

```
solo        <= max_steps, 6        1..6   O(n^2)         1 prefix
pipeline    sum of 4 stage caps    4..24  O(m*n^2)       4 prefixes
delegated   1 + d*(1+max_steps)    2..29  O(d^2+d*n^2)   5 prefixes
blackboard  r*p runs, r=1 p=4      4..24  O(r*p^2)       4 prefixes
```

Three readings, none of which needs a token spent.

**`prefixes` is the column a single-agent cost model does not have.** A prefix
sits at the front of every request and a loop re-sends its whole conversation
every step, so it is paid on every step of *every member's* conversation. v0.13
priced a stable prefix at 0.76x of no cache and an unstable one at **1.24x** —
dearer than not caching at all, with no error and no symptom but a hit rate
nobody checks. A team has that many to keep byte-stable rather than one.

**A blackboard's prompt is quadratic in its members while its call count is
linear.** Doubling the team quadruples the bill and the call count says it
doubled.

**Only `delegated` has its budget set by the model.** The delegation count is the
output of the coordinator's own first call, so no constructor prices it. Capping
it does not bound the work — it truncates the list, and the coordinator answers
from whichever specialists it reached first. v0.14's Plan-and-Solve finding, one
level up.

## `/packet` — the boundary, with no model in it

It renders a packet this product would actually send and crosses it through all
three dialects:

```
  dialect    no slot for     kept  losses
  prose                7    2/7    bound_dropped, field_missing,
                                   schema_dropped
 *labelled             0    7/7    --
  json                 0    7/7    --
```

A field the format has **no slot for** cannot be rescued by writing the
delegation more carefully; a field it does have can be lost when the content runs
into the framing, and that one is an escaping bug. `/packet <dialect>` switches
the session, and `/delegate` then uses it — so the loss is a setting you can turn
on and watch cost you answers.

## `/delegate` — three arms, and a routing failure that shows

```
arm            bound agents calls prefix tokens lost  answer
solo        per-team      1     1      1     94    0  …
pipeline  per-member      4     8      4    592    0  …
delegated per-member      1     1      1     65    0  …
```

Three arms rather than two, because the delegated one can legitimately decline to
delegate. A coordinator that names no specialist routes to **nobody**, which is a
zero in the agents column and is the right behaviour. Falling back to "everybody"
would turn a routing failure into a pipeline and hide it in the cost column,
where it looks like an expensive success — v0.12's rule that a partial answer
must be visible rather than a confident wrong one. `/delegate` says so in words
when it happens, which is what the offline path does every time.

## `/tax` — which boundary charged what

```
arm          prefix restated reports interpret      =
solo              0        0       0         0      0
pipeline        293       78      43        43    457
delegated         0        0       0         0      0
```

The solo row is zero **by construction rather than by measurement**: there is one
prefix, no packet and no report, so there is nothing to attribute. That is the
comparison.

Two of the four are structural and two are fixable. `prefix` is what having more
than one agent means. `restated` is the price of a worker not sharing your
conversation. `reports` and `interpret` are what a result contract is *for* —
every packet this product sends asks for an `answer` field, and a worker that
replies in prose costs the coordinator another model call to read it.

`/tax` also prints the distinct prefix fingerprints, so two specialists that
could have shared a cache prefix and do not are visible rather than inferred.

## `/rollup` — nine numbers, per member

```
member  steps calls errors repeats
orders      1     0      0       0
docs        1     0      0       0
links       1     0      0       0
units       1     0      0       0

opaque:   nothing -- the run keeps every member
stuck:    nobody is repeating
returns:  {'orders': 'recoverable', 'docs': 'recoverable', …}
```

The team total is the number every framework reports. The **name** is the one you
can act on, and it exists only because the run keeps each member's record instead
of flattening them into a sum.

v0.17 measured `tool_errors`, `parse_errors` and `repeats` as absent from **all
seven** third-party agent runtimes — not hidden, absent. Those three are what
`classify_fault` and every v0.15 detector read, so porting this org chart to any
of them keeps the diagram and loses the instrument.

`returns` is `classify_return` over every crossing. Everything comes back
`recoverable` here, and that is accurate: the worker ran, and answered in prose
against a packet that asked for a field. The source says to retry those once with
a corrective prompt. Nobody in the pool does, because nobody checks — a report is
a string and a string always looks like an answer. The same missing boolean v0.13
found on `ToolResult.ok`, one boundary up.

## `/earn` — the verdict, with the caveat attached

```
pipeline vs solo: accuracy -1.000, 6.42x the tokens,
                  4 agents against 1, 0 fields lost
  caveat: solo is bounded per-team and pipeline per-member,
          so pipeline was given up to 4x the budget
```

The caveat travels with the multiple rather than beside it, because a multiple
quoted without it is the number that makes the supervisor look good.

*"The same bound"* is ambiguous for a team and the ambiguous reading is the
flattering one: `max_steps` given per member instead of per team is `agents`
times the budget. Nobody writes "we gave the team four times the budget", and
everybody does it, because `max_steps` is a per-loop setting and a team is
several loops.

The accuracy column in `/earn` is one question graded against the solo agent's
own answer. That is a comparison of two arms, not a measurement of either, and
the command says so under the table. Part 18's chapter keeps the arithmetic and
the accuracy in separate columns; so should any report of this.

## The eighth firing of the path rule

`DATA17` was `parents[1] / "data"` in v0.17 and was correct there. Copied
forward, it resolves to Part 18's delegation packets, so `contracts.json` would
simply be absent — and v0.17's own guard turns that into
`ports: no contract recording found` on the banner of **every run**. Quiet, from
startup, and nothing raises.

Its docstring had rotted the same way: it described *"ten graph specs and what
LangGraph did with them"*, which is Part 16's fixture, because the sentence was
copied forward with the line and never re-read.

Eight occurrences now. **Name a shared fixture by the part that owns it; exactly
one path per capstone may be relative, and it is that part's own.**

## What did not change

Retrieval, the graph arm, the router, the detectors, the cap stack, the tool
lint and the graph runtime are all as v0.17 shipped them. `baseline.json` is
unchanged from Part 12 and `/regress` still passes — v0.18 touched nothing that
retrieves.
