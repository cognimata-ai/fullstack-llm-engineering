% Prompting as an empirical discipline
% Part 03 · Stage 1 — Talking to models
% Cognimata · Fullstack LLM Engineering

## Twenty points, and a changelog entry

- Router prompt v1 over 30 cases: **73.3%**
- Read the failures, write better rules, run again: **93.3%**
- Ship it

Everything in that story is competent except the last line.

::: notes
The measurement was made once, on thirty cases, against a model that does not
return the same answer twice. Run the *old* prompt again and you might get 80%.
:::

## The half everyone teaches

- **System prompt** carries role, constraints, output contract — and is the
  unit you version and cache
- **Delimiters** stop the model guessing where your document ends. The failure
  is intermittent, so it survives your testing
- **Few-shot** teaches format brilliantly, judgement barely. Four BILLING
  examples buy you more BILLING
- **"Think step by step" is obsolete.** Thinking is a request parameter with
  its own billing. Set `output_config.effort` instead

## The half almost nobody teaches

The prompt is disposable. You will rewrite it a dozen times.

**The eval is the artifact.**

- Freeze it before you tune — otherwise you are measuring agreement with your
  own current opinion
- Cover clear, ambiguous, adversarial and negative cases
- Hold a third back and do not look at it

# Is the ground truth even real?

## Raw agreement is not agreement

```
kappa = (p_observed - p_chance) / (1 - p_chance)
```

- Two reviewers, 100 borderline routings, agree **88 times**
- Both say "acceptable" ~9 times in 10, so chance agreement is **83.6%**
- Cohen's kappa: **0.27** — "fair" at best

::: notes
Label noise is a hard ceiling on measured accuracy. At kappa 0.27 every
improvement you measure is partly an improvement at predicting one annotator's
mood. Fix the labels before tuning anything. Across all 41 audited repos,
"kappa" and "inter-annotator" appear only as passing mentions — no worked example.
:::

## Run each case more than once

- Part 02: `temperature=0` is **low variance, not no variance**
- Current Claude models do not accept `temperature` at all
- So a case is a **success rate over repeats**, not a boolean

In this part's log, **14 of 30 cases** changed answer between repeats —
ordinary support messages sitting near a boundary.

## Same 300 calls, three views

| View | sp-001 | sp-002 | Δ | *p* |
|---|---|---|---|---|
| one pass | 73.3% | 93.3% | +20.0 | 0.109 |
| majority of 5 | 80.0% | 83.3% | +3.3 | 1.000 |
| mean rate | 77.3% | 86.7% | +9.3 | CI spans 0 |

::: notes
Row one is the changelog entry. Row three is what happened. Nothing was
re-run between these rows — it is the same three hundred calls, read three ways.
:::

# The arithmetic

## Only the disagreements carry evidence

|  | sp-002 right | sp-002 wrong |
|---|---|---|
| **sp-001 right** | *a* — both | *b* — baseline only |
| **sp-001 wrong** | *c* — candidate only | *d* — neither |

::: notes
Cases in a and d tell you nothing about which prompt is better — both got them
right, or both got them wrong. Every scrap of evidence lives in b and c. This
is why a 30-case eval has far less evidence in it than 30 suggests.
:::

## McNemar's exact test

Under the null, each disagreement is a fair coin:

```python
# one pass gave b=2, c=8 -> n = 10
tail = comb(10, 0) + comb(10, 1) + comb(10, 2)
p_value = 2 * tail / 2**10  # 112/1024 = 0.109
```

- Twenty points, and it is **twice** the 0.05 threshold
- Eight-to-two is what a coin gives you one time in nine
- Over five repeats: b=3, c=4, **p = 1.000**

## The trap that produces confident wrong answers

`n` is the number of **disagreements**, never the number of cases.

```python
n = b + c  # 10 disagreements -- correct
n = len(cases)  # 30 cases -- publishes anything
```

The grader adds forty cases both prompts always get right —
specifically to catch this.

## The interval says what the p-value cannot

Mean per-case delta **+9.3 points**, bootstrap 95% CI **[−5.3, +25.3]**.

- The candidate might be 25 points better
- It might be 5 points **worse**
- Thirty cases cannot tell those apart

"Not significant" is not "no difference" — report the interval, especially
when the p-value *is* small.

## Bootstrap the case, not the observation

```python
# right: one draw carries BOTH rates together
case = rng.choice(pairs)
delta = case.candidate_rate - case.baseline_rate

# wrong: the two arms drawn independently
delta = rng.choice(cand_rates) - rng.choice(base_rates)
```

Both prompts saw the same messages, so the **case** is what would have differed
had you built a different eval set. Break the pairing and nothing errors — the
interval is just the wrong width.

# How big does an eval need to be?

## Power: how often a real gain gets noticed

| True effect | n=30 | n=50 | n=100 | n=200 | n=400 |
|---|---|---|---|---|---|
| +10 points | 10% | 25% | 57% | 88% | 99% |
| +6 points | 2% | 9% | 35% | 74% | 96% |
| No effect | 1% | 2% | 2% | 3% | 3% |

::: notes
Three candidates: fixes 15% and breaks 5% (net +10), fixes 8% and breaks 2%
(net +6), and fixes and breaks 10% each (no real effect).
A change that genuinely improves ten percent of traffic, on thirty cases, is
detected one time in ten. The bottom row is the false-positive rate — under
0.05 rather than on it, because the exact test is conservative.
Thirty cases is a smoke test, not an eval.
:::

## Four more ways to fool yourself

- **Eight variants, report the winner** — you selected on noise. Re-measure the
  winner on holdout, or divide α by eight
- **Contamination** — your public eval set may be in pretraining. Keep a private
  half and compare
- **Reporting the tuning number** — that describes your tuning, not your traffic
- **Comparing runs that are not paired** — two dropped rows take the candidate
  from 86.7% to 90.0% for free

## What an eval costs

| Path / model | 300 calls | 8,000 calls |
|---|---|---|
| local (Ollama) | $0.00 | $0.00 |
| `claude-haiku-4-5` | $0.18 | $4.80 |
| `claude-sonnet-5` | $0.54 | $14.40 |
| `claude-opus-5` | $0.90 | $24.00 |

::: notes
200 in / 80 out per call. Right column is 200 cases x 10 repeats x 4 variants —
what this part actually recommends. Three qualifications: thinking is billed as
output and Opus 5 thinks by default; prompt caching has a per-model minimum
prefix (512 on Opus 5, 4096 on Haiku 4.5) and a 200-token system prompt is under
all of them, so it never caches; the Batch API halves it.
:::

## The protocol

1. Eval set **before** the prompt — 200 cases if you can
2. Two annotators, kappa, rubric if below 0.6
3. Hold a third back
4. Five repeats minimum, record every outcome
5. Pair it — and refuse the comparison if it does not pair
6. McNemar on disagreements, bootstrap on cases, **report both**
7. Say "not established" when it is not
8. Run the power calculation before commissioning the next one

## What survives

**sp-002 may well be better, and thirty cases cannot show it.**

- v0.3: the system prompt becomes a **versioned artifact carrying its evidence**
- Promotion to default requires a recorded verdict
- The verdict is allowed to say *not established* — usually it should

Saying that out loud, in a room that wants the twenty-point number, is most of
what makes prompting a discipline rather than an argument.
