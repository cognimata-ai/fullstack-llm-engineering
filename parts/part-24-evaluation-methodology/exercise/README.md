# Exercise 24 — audit an evaluation, not the thing it evaluates

Thirteen functions in three groups, in `starter.py`. None of them needs a model,
a key or a network: every number is arithmetic over four judge readings, fourteen
replies and sixteen labelled items, all of them literals in `fixtures.py`.

```bash
make grade PART=part-24-evaluation-methodology      # your work; must go green
```

The grader picks its module from `FSLLM_EXERCISE_MODULE`, defaulting to
`starter`. Ninety-four checks.

## What you are given

`fixtures.py` holds every record and five helpers — `words`, `grams`, `ranks`,
`pearson` and `mcnemar_exact`. The exercise is the methodology, not the notation.

The four readings are real. `STRONG` and `WEAK` are GPT-4 and Llama 3 8B grading
the same hundred instruction-following answers on a hundred-point scale,
published under Apache-2.0 by `rasbt/LLMs-from-scratch`. `HUMAN` and
`HUMAN_AGAIN` are one reader grading the same hundred on a three-point scale,
twice — which is an *upper* bound on what two readers would reach, not a
stand-in for one.

## Group one — is the instrument an instrument?

`used_points` counts what an assessor did with the scale rather than what the
scale offered. `bin_grades` folds a wide scale onto a narrow one, which is a
decision and not a presentation. `weighted_kappa` and `rank_correlation` are the
two statistics people quote about agreement; only one of them is one, and the
graded checks make you show it on the shipped data.

## Group two — the decision

`confusion` scores any yes/no instrument with each error rate over its own
population. `choose_threshold` picks an operating point against a **stated**
price for each kind of mistake — there is no default, because a false accept
ships a wrong answer behind a green suite and a false reject reverts a real
improvement, and a default would quietly make one of them free.
`carry_threshold` then applies that choice to a different judge, which is where
you find out that the decision does not travel with the number.

`read_score` and `apply_policy` are the harness: what to do with a reply you
cannot read. Two of the three policies here are shipped in audited code. One of
the fourteen replies defeats all three.

## Group three — the material, and what the suite can resolve

`misalignment` prices a positional reading that lost a grade to a parse failure.
The cost is not the grade.

`containment` and `leak_scopes` are contamination, which is a property of two
strings and is exactly measurable — once you say which half of the item you are
looking at. The checks ask you to show that the scope every published script
uses is the one that misses.

`smallest_detectable` and `inflation` are the floor. Six items must change hands
before a paired comparison can clear the conventional bar, at any suite size, and
the four matched facts in `fixtures.py` cannot get there however large the effect
is. That is the point of the last check.

## Rules

- **Take the facts as arguments.** No file reads, no environment, no network.
- **Round where the docstring says to round.** The graded checks compare exact
  values.
- **Raise the exception the docstring names.** `apply_policy("raise")` uses a
  plain `assert` — the policy working is not an error in your code.
