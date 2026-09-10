# Exercise 14 — four patterns, one benchmark, one ledger

Fourteen functions in `starter.py`. Ninety-two graded checks.

```bash
make grade PART=part-14-agentic-patterns     # red until you finish
```

Everything runs offline. No model, no socket, no environment: every check takes
the facts it needs as arguments, and the three that use this part's real
fixtures read committed JSON through `fixtures.py`.

That is not a limitation of the exercise. It is the finding. Almost everything
worth knowing about an agentic pattern is a property of its **control flow**,
and control flow can be measured with nothing running.

## What you are building

The instruments that make four patterns comparable, plus the two that no source
in the pool has.

**Group one — the bill, before the task.** `call_count`, `prompt_order`. A
pattern is a spending shape. Write the closed form out and something falls out
of the arithmetic: three of the four shapes are priced from their constructor,
and Plan-and-Solve is priced from `len(plan)` — which is the *output of the
first call*. There is no cap in the source, and adding one does not fix it, it
truncates the plan.

`prompt_order` is the column a step cap does not reach. A loop that re-sends its
conversation every step has a linear cap over a quadratic prompt; a debate whose
participants read each other is worse, because every one of `r × p` prompts
carries `p` claims.

**Group two — the stop rule.** `fires`, `score_stop_rule`. `hello-agents` stops
a reflection loop when a phrase appears in the critic's free prose. Write the
matcher, then score it against the eight labelled critiques in
`data/critiques.json` — and notice that the token-boundary version fixes the
accidental-substring case and does nothing for the case that matters, because in
*"I would not say there is no need for improvement here"* the phrase really is
there, standing alone, meaning the opposite.

A stop rule is a classifier and ships **both** error rates. The cheap direction
is a wasted round. The expensive one ships a first draft the critic had just
told you to rewrite.

**Group three — which candidate gets shipped.** `choose`, `regresses`.
`hello-agents` returns `self.memory.get_last_execution()` — the final revision.
With a verifier present that can hand back a candidate the loop has *already
measured as worse* than one it produced three calls ago. It is a two-line
difference and it costs a whole round.

`choose(keep="best")` over candidates that carry no score raises, rather than
picking one. Keeping the best of things nothing scored is picking at random with
extra steps, and making that unrepresentable beats testing for it.

**Group four — the plan, and what happened.** `tools_named`, `divergence`,
`reading`. `bryanyzhu` lists plan-versus-execution divergence among three
planning measurements worth logging from day one and implements none of them.
Both halves are records the agent already keeps.

Order counts, so it is an edit distance rather than a set comparison. And the
number alone says nothing: read with the outcome it makes four cells, and the
two off the diagonal are the reason to compute it at all. Followed exactly to a
wrong answer is a **planner** failure that no executor work fixes. Ignored on
the way to a right answer means the planning call — one model call on every
single request — bought nothing.

`divergence` also reports `applicable`. A plan naming no tool against a run
calling none scores a flawless `0.0` and has said nothing. A metric has a domain
of validity; a table printing `0.000` there has confused having a number with
knowing something.

**Group five — did the collaboration collaborate?** `changed_minds`, `decide`,
`decisive`. A debate where nobody moves is `r × p` calls producing the `p`
claims one round would have produced. Whether anyone moved is one pass over the
record.

`decisive` is the ablation: mute a participant, re-count, did the answer move?
Watch what it reports on the committed claims — the participant who changed
nobody's mind is the decisive vote, and the one who moved was not. It measures
**aggregation, not persuasion**, so it is a lower bound, which is why it belongs
beside `changed_minds` rather than instead of it.

**Group six — what may run.** `refuse`. An allowlist walk over the parse tree
of a submitted function. Part 13 recorded the rule after reading a source that
guards `shell=True` with a denylist of five scary substrings: *a denylist over a
free-form string is a guess about what an attacker will type.*

Refusing `ast.Attribute` is the load-bearing line. `().__class__.__bases__[0]`
is the first move of every sandbox escape ever written and contains nothing a
denylist would flag; with no attribute access there is nothing to reach through,
including in the attacks nobody has published yet. Notice what it costs, too: a
submission cannot write `out.append(x)`, so the benchmark's tasks have to say
so, and they do.

One check in this group passes on `while True: pass`. That is correct and it is
the point — a closed grammar is not a closed **cost**. Bounding the work is a
separate job, and `fsllm.bench.run_python` does it by being an interpreter
rather than a validated `exec`, because the only place work can be counted
exactly is inside the thing performing it.

**Group seven — the ledger.** `summarise`. One summary per pattern, with the
column no source has: whether the pattern could call a tool at all. It exists so
that a tool-free pattern scoring zero on the lookup half cannot be read as a
result about its reasoning.

## Hints

- `re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text)` is the token-boundary
  match this repository uses everywhere, from `fsllm.rag.fact_in` onwards.
- The edit distance is the ordinary two-row Levenshtein. Ten lines.
- `ast.walk` visits every node; `isinstance(node, ast.stmt)` is how you ask
  whether something is a statement.
- `decisive` is `decide` called once per participant over a smaller debate.
  `fixtures.positions_from` builds the positions for you.
- A `dict` preserves insertion order, which is all `summarise` needs to return
  patterns in the order they first appear.

## What this exercise does not cover

Whether reflection *improves an answer*. It cannot: that is a generative
behaviour, and a fixed set of authored candidates measures the fixture. What
these functions measure is what a pattern **costs** and what it **does with a
verdict once it has one** — and both of those are facts about the pattern that
no vendor's next checkpoint can move.
