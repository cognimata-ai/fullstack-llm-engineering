# Exercise 17 — one task, eight ways, and the four columns that decide

Eight runtimes were handed **the identical three Python functions**, with the
identical Google-style docstrings, and each one's answer was read back out of
it. Your job is the arithmetic that turns those eight answers into a decision.

```bash
make grade PART=part-17-framework-landscape     # red until you finish
```

Fourteen functions in `starter.py`. Not one of them needs a model, a key, a
network or a framework — which is the point rather than a limitation of the
exercise. What a runtime does to your tool contract is settled **before the
first token**, so it can be checked, and because it can be checked it can be got
wrong on purpose and caught.

## What you are given

| File | Holds |
|---|---|
| `fixtures.py` | The record types, the authored contract, and the loaders. |
| `../data/contracts.json` | What each runtime derived, recorded at a pinned version. |
| `../data/facts.json` | Version-level facts every number is quoted at. |
| `../data/footprint.json` | What each runtime costs to install, from `uv`'s own resolution. |

`AUTHORED` in `fixtures.py` is the reference: what the three functions actually
claim. It is deliberately **not** any runtime's answer — if one of them were the
reference, this exercise would only measure how far the other seven are from
that one.

## The four groups

**What survived** — `dropped`, `leaks`, `invented`, `losses`, `portable`.
Subtraction against the authored contract. Watch two traps: a description that
merely *differs* is not a loss (two runtimes rewrap the summary and rewrapping
is not dropping), and leaking a docstring section is **independent** of dropping
the parameter descriptions — this recording has an example of each combination.

**The docstring you did not finish writing** — `on_incomplete`. Three
behaviours, and the dangerous one is not the one that raises.

**When the model breaks the contract** — `handling`, `on_failure`, `actionable`.
Three separate questions that a single "handles errors" tick mark would merge.
Note that `handling` and `on_failure` classify on different fields, and the
docstrings say why.

**The record and the bound** — `accounting`, `absent`, `bounds_a_resource`.
`fsllm.pregel.accounting` from Part 16, one level up: compute the answer from
what was introspected rather than asserting it from a table, so a field moves
from `none` to `field` the moment somebody records it.

Then `prefix_chars` and `shortlist`. The last one is what the other thirteen are
for: given eight candidates, say which ones you would ship these three tools on
today, with three bars written down so that somebody who disagrees can point at
the line they would change.

## Hints

- `losses` has a fixed order and the grader checks it. A parameter that vanished
  reports **once**, not five times.
- `portable` is one line if you already have `losses`.
- In `accounting`, a name that is in both `ALIASES` and `DERIVABLE` is a
  `"derived"` path, not a `"field"` — read the numbered steps in the docstring.
- `prefix_chars` is `json_payload` plus one `json.dumps` with
  `sort_keys=True, separators=(",", ":")`.
- In `shortlist`, a runtime with no recorded `bad_argument` or `failing_tool`
  fails those bars. A measurement nobody took is not a pass.

## What you should be able to say afterwards

Which runtime you would ship on, and **which column ruled out each of the
others** — not a ranking, a decision with its criteria in the open. Two of the
eight clear all three bars, and one of the two is not a framework.
