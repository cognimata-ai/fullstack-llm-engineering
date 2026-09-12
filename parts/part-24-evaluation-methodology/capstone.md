# Capstone v0.24 — the judge that gates every release becomes an instrument

`/judge` has existed since v0.11 and `/regress` since v0.11 too. Between them
they decide whether a change ships. Neither has ever said how good the judge is,
which error it makes, how many of its hundred points it uses, or how small a
difference the fifty-question eval set could possibly see.

v0.24 adds six commands, and **not one of them calls a model.**

## What changed

### `/calibrate` — the judge, scored against a person

Both error rates on their own populations, both constants, the operating-point
sweep, and the reader-against-reader ceiling the number has to be read against.

```text
always-pass   acc 0.660  kappa +0.000  false-accept 1.000  false-reject 0.000
gpt-4@90      acc 0.960  kappa +0.910  false-accept 0.088  false-reject 0.015
llama3@90     acc 0.850  kappa +0.686  false-accept 0.088  false-reject 0.182
```

Two things come out of this table that `/judge` could not say. **Neither judge
ever rejects a good answer**, and both pass bad ones — so every error an LLM
judge makes here leaves a suite green over a broken pipeline, which is the
direction `/regress` cannot see. And the last two rows have the same false-accept
rate at twelve times the false-reject cost: an operating point is a decision,
and `transfers` reports that carrying it *down* from a better instrument is
unsafe while carrying it up is merely wasteful.

### `/scale` — what that judge did with the scale it was given

The rubric anchors three of a hundred and one positions. The strong judge used
eleven of them and put 0.83 of its answers on the two ends, and its published
mean is quoted to two decimals. This is the measurement behind `fsllm.judge`
grading on three points since Part 11.

### `/agree` — six statistics, one of them with a threshold attached

Both published judges clear the `r > 0.70` bar that is in circulation, against a
reader and against each other, while their chance-corrected agreement with that
reader differs by 0.235. The binning sweep sits underneath, because folding a
hundred-point reading onto three grades is part of the measurement: it moves the
weak judge by 0.252 and the strong one by 0.041.

### `/bias` — the probe, its two controls, and the number the fix discards

Six of sixteen pairs change their answer when the two answers change places.
`debiased()` folds all six into "tie" alongside the three that really were ties,
and reports nothing. The command also prints what the three parse policies do to
a headline, and what one dropped grade did to a committed correlation.

### `/leak` — a contamination check pointed at our own eval set

```text
prompt n=13: flagged   0/50, and 43 of them (0.860) were too short to test
answer n= 8: flagged  50/50, and 0 of them (0.000) were too short to test
```

The scope every published decontamination script uses reports **zero of fifty**.
The other scope reports fifty of fifty, because gold is a span in a document and
a gold answer is therefore corpus text by construction. Forty-three of those
fifty questions cannot even be tested at the published length, and every
implementation reads that silence as *clean*.

### `/power` — what fifty questions could possibly resolve

Six items must change hands, with none going the other way, before a paired
comparison clears 0.05 — at any number of items. The product's eval set is fifty
questions, so it cannot show a difference smaller than 0.12 of itself, and
`/regress` has been printing deltas below that since v0.11.

## The path bug, fourteenth time, and the worst symptom yet

`DATA23` was `parents[1] / "data"` in v0.23 and was correct there. Copied
forward it resolves to Part 24's calibration set, and **nothing raises**. Checked
rather than assumed, by pointing it at the wrong directory and running every
affected command:

```text
/bakeoff   -> no benchmark corpus found -- is this copy pointed at its own data/?
/ceiling   -> no benchmark corpus found -- is this copy pointed at its own data/?
/locomo    -> no benchmark corpus found -- is this copy pointed at its own data/?
/order     -> no benchmark corpus found -- is this copy pointed at its own data/?
/stores    -> no footprint recording found -- is this copy pointed at its own data/?
```

Parts 21 and 22 recorded that a guard degrading silently turns a wrong path into
no symptom. This is the version where **every guard fires, politely, and the
whole of v0.23 disappears from the product at once** behind five messages
blaming the user's directory layout. Every shared fixture path is named by the
part that owns it; exactly one path in the file may be relative, and it is
`DATA24`. Docstrings re-read on the way past, per Part 18's rule.

## Command inventory

```text
/calibrate  /scale  /agree  /bias  /leak  /power
```

Checked against the ninety-six already taken before naming them.

## What it does not do

`/regress` still does not gate on `/power`, and `/judge` still does not refuse a
threshold it was not calibrated at. Both are Part 25's subject: this version
makes the instrument measurable, and the next one makes the gate depend on the
measurement. Doing it here would have meant shipping a gate whose calibration
set is a hundred items about arithmetic and grammar, which is not this product's
domain — and a calibration that holds for one distribution of questions is the
first thing to stop holding when the distribution moves.
