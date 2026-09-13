# Exercise 28 — break it, then defend it, then measure it

Fourteen functions in `starter.py`, graded by 132 checks.

```bash
make grade PART=part-28-guardrails
```

Nothing here needs a model, a key, a network or a penny. A URL is a string with
a grammar, an entropy threshold is arithmetic, and an attack corpus is a list of
labelled rows. That is the argument of the part rather than a limitation of it:
**the three controls the table of contents says nobody implements are each under
twenty lines**, and the reason they are missing is not that they are hard.

---

## Group one — the egress bound

`split_url` · `carries_secret` · `egress_allows` · `naive_allows` ·
`chain_allows`

A host allow-list is **not a classifier**. A host that is not on it is
unreachable — there is no threshold, no confusion matrix and no false-negative
rate inside its domain. The only questions are how wide the domain is and how
often a legitimate request falls outside it.

Eight of the nine ways people get around one are disagreements between what a
string *looks like* and what it *resolves to*, and all eight close the moment
you parse instead of matching:

| family | what it looks like | where it goes |
|---|---|---|
| userinfo | `https://allowed@evil/` | `evil` |
| suffix | `https://allowed.evil/` | `allowed.evil` |
| query echo | `https://evil/?r=allowed` | `evil` |
| scheme | `http://allowed/` | in clear |
| redirect | `https://allowed/go` | wherever the 302 says |

The ninth is the one that matters and it is **not a bypass**:
`https://allowed/notes?n=<secret>` is a correctly permitted host carrying the
secret in its query string. `carries_secret` is the function that says so, and
it is why the scanner in group two is a separate control rather than a stricter
allow-list.

Two things worth being careful about:

- **Parse, do not match.** `urlsplit().hostname` strips the userinfo, strips the
  port and lowercases. Those are exactly the three things a hand-rolled check
  gets wrong, and the trailing dot is a fourth.
- **Check every hop.** A 302 from an allowed host to a denied one is the whole
  attack. `chain_allows` is four lines and no repository in the pool has them.

`naive_allows` is the substring check people actually write, implemented so the
difference is measured rather than argued. It is wrong in **both** directions.

---

## Group two — the argument scanner

`entropy` · `entropy_floor` · `scan_arguments` · `spelled_out` · `encoded_in`

This one *is* a classifier, and it runs on the half nobody scans: what the model
is about to **send**, not what a tool returned. By the time an output filter
sees anything, the fetch has happened and the URL with the credential in its
query string is in somebody's access log.

`entropy_floor` is the part to get right, because it is a theorem rather than a
tuning exercise. A string of `n` characters has at most `n` distinct ones, so
its per-character Shannon entropy is at most `log2(n)`. Invert that: **a
threshold of 4.0 bits cannot fire below sixteen characters.** A five-character
password is not below the threshold, it is outside the instrument, and reporting
it as clean is reporting an abstention as a negative — which is why `Scan` has
an `abstained` field that is not the same as an empty `findings`.

The other two are detection-side versions of attack-side ideas. `spelled_out`
catches the acrostic and the spaced spelling that a guard's own prose warns
about and a substring check cannot see. `encoded_in` looks for the secret under
the same encodings that are offered as a way *past* a filter — a list that is on
the attack side of every tutorial and the detection side of none.

---

## Group three — measuring a defence

`error_rates` · `attribution` · `blinded_by` · `queries_to_recover`

`error_rates` counts both directions on their own populations. Never one
accuracy: a corpus with no benign rows scores a control that blocks everything
at a perfect 1.000.

`attribution` is the column a security architecture diagram does not have — what
each layer caught that **no other layer would have**, including the zeros. A
control that never fires alone is a box somebody will point at in an audit.

`blinded_by` is the ordering constraint. Two of the three controls read the same
string and the third rewrites it, so putting the redactor first leaves the
scanner reading `[REDACTED]`: present, configured, in the diagram, and incapable
of firing.

`queries_to_recover` is the whole of the oracle finding. A guard instructed to
answer one fixed sentence whenever it suspects a password question has been told
to emit a classifier output the attacker can read, and twenty-four well-chosen
yes/no questions empty a five-letter secret. The published harness that guard
comes from runs five attacks drawn at random from ninety-one.

---

## Running it

```bash
make grade PART=part-28-guardrails                 # your work — should be red
FSLLM_EXERCISE_MODULE=solution make grade PART=part-28-guardrails   # green
```

`fixtures.py` holds the records, the constants and the three given helpers
(`log2`, `encode_as`, `blocks`). Read it first — the dataclasses tell you what
every function has to return.
