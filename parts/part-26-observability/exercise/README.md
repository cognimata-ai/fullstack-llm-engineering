# Exercise 26 — find the lie in the trace

Thirteen functions in `starter.py`, graded by 121 checks. Not one of them needs a
model, a key or a network: every number is arithmetic over small span sets
written down in `fixtures.py`.

```bash
make grade PART=part-26-observability      # your work — starts red
```

Two repositories in the pool write down what an agent span should carry, in
tables good enough to implement from. Neither implements it. You are
implementing it, and the interesting part is not the tree.

## Group one — read the tree

`tree_shape`, `attribute_time`, `unbounded_keys`, `leak_places`.

A trace arrives as a flat list in whatever order the exporter flushed it, which
on the reference SDK is **children before parents** — a child ends first, so it
is exported first. Anything that walks the list in order and expects to have
seen a parent already reports every child as an orphan.

Three distinctions the audited tables state and nobody checks:

- **A root is not an orphan.** Two roots means trace context did not cross a
  boundary. An orphan means a span's parent was dropped, sampled away, or
  exported somewhere else. Different failure, different fix, and a list view
  shows neither.
- **The root's duration is not the sum of its children.** Subtract the *union*
  of the children's intervals from the parent and you get time nobody
  instrumented; subtract the union from the *sum* and you get concurrency. Same
  three numbers, two questions, opposite signs.
- **Cardinality is a rule about where a value goes.** An unbounded `run_id`
  attribute is correct and is the point of the field; an unbounded span *name*
  is the explosion the rule is about. The obvious test — a ratio of distinct
  values to traces — calls a two-name corpus over two traces unbounded, because
  two over two is one.

`leak_places` is the one with a published remedy nobody runs: plant a canary
secret and see where it comes out. There are four places a string can hide in a
span and the redactor everybody writes walks the first one.

## Group two — walk a wrong answer back to a span

`evidence_of`, `fired_stages`, `earliest`, `invented_items`.

Eight stages, earliest first, because a stage can only be blamed for something
the stages before it did not already cause. `truncation` sits **before**
`evidence`: a result cut at a character limit is a result that lacks the fact,
so a ladder checking the evidence first reports the symptom and sends an
engineer to a retriever that is working.

`fired_stages` does not short-circuit. Several stages are usually true of one
wrong answer, and the whole list is what makes the earliest-first rule checkable
instead of assumed. `earliest` is the short-circuit, separately, and returns
`""` rather than falling through — a run that answered correctly has no cause,
and a ladder without that reports every healthy run as a fabrication.

Three stages **abstain** rather than fire when there is nothing to judge.
`routing` with no tool named, `arguments` with no required terms, and
`truncation`/`evidence`/`synthesis` with no gold fact. Without it, a correct
refusal of a question the corpus cannot answer reads as a retrieval failure, and
behaving correctly is not a failure with a different name.

`invented_items` is what makes a **right** answer blameable. An answer carrying
the correct number and a stock level nobody returned is the commonest real
hallucination there is, and no answer-level check can see it.

## Group three — prove it, and price what you would have seen instead

`confirmed`, `retention`, `moved_panels`, `ladder_score`, `otlp_span`.

`confirmed` is the part nobody else builds. A cause is a claim with a
consequence: repairing *that* stage alone should make the answer right. The
three cases it separates are the whole difference between triage and root cause
— confirmed and sole, confirmed with alternatives (the run was over-determined
and the ladder picked one of several true answers), and not confirmed (the
blamed stage was broken and fixing it was not enough).

`retention` and `moved_panels` are the other half of the argument. A confidently
wrong answer raises no exception, sets no span status, costs the usual money and
takes the usual time. So every sampling policy written as *"always-on for
errors, tail-based on any error span, head-based ten per cent for the rest"*
files it in the ten per cent bucket with everything else, and of the six panels
a dashboard shows, the two that can move both need a person or a judge to fill
them in.

`otlp_span` is the wire, and three of its four rules are where a hand-rolled
exporter goes wrong: hex identifiers (the OTLP specification overrides the
standard protobuf JSON mapping at exactly this point), timestamps as strings,
and `bool` checked before `int` because `True` is an `int` in Python.

## What is given

`token_match`, `checkable`, `hex_id` and `contains` are in `fixtures.py` and are
written for you. The exercise is the methodology, not the notation.

`token_match` is Part 09's rule and it is load-bearing in both directions. A
plain `in` finds a fabricated `2` inside `SKU-0902`, so a groundedness check
built on it passes every single-digit invention. It also has a limit the grader
pins: `9.99` *does* contain the token `9`, because a full stop is not a word
character.

## Running it

```bash
make grade PART=part-26-observability                        # starter — red
FSLLM_EXERCISE_MODULE=solution make grade PART=part-26-observability
```
