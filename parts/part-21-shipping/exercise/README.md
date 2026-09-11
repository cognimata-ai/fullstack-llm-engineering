# Exercise 21 — the surface people choose you from

Part 20 measured three boundaries a tool crosses — derive, transport, adapt —
and found the middle one lossless. All three happen **after** somebody has
installed your server. This exercise is about the boundary before that: the one
a consumer crosses when they decide whether to install it at all.

Thirteen functions in `starter.py`, in three groups. None of them needs a model,
a key, a network or anything installed, because a manifest is a file and a
labelled set is a file.

```bash
make grade PART=part-21-shipping        # your work — starts red
```

## What you are given

`fixtures.py` holds the records, the constants and the committed data. Three
things in it are real and were read from their sources on 2026-09-11:

- **`registry_catalogue()`** — eighteen entries from the official MCP registry
  at `registry.modelcontextprotocol.io`, plus one authored server whose tools we
  actually know. Two pairs in it have **identical descriptions**, one of those
  pairs across two unrelated namespaces.
- **`hugging_face_statements()`** — nine plugins described twice: once by the
  marketplace that lists them, once by each skill's own frontmatter.
- **`needs()`** — twenty-seven labelled requests in two declared layers.
  `derived` lifts its vocabulary from the listing's own description; `authored`
  says what a person would say. Five of them are requests this catalogue
  genuinely does not serve, and naming nobody is the right answer to those.

`words`, `normalise`, `clauses` and `version_key` are given. The exercise is the
boundary, not stemming or PEP 440.

## Group one — what it says

`missing_slots`, `nobody_carries`, `populated`, `over_claimed`, `under_stated`,
`diverging`.

A consumer needs ten things to decide. Each dialect has a slot for some of them.
Work out which, and which fields **no** dialect carries — compute it from the
table rather than remembering it, so that adding a fifth dialect updates the
answer instead of leaving a stale sentence behind.

Then the two directions of a claim. Part 17's `losses` subtracts a derived
contract from an authored one, and everything it can report is something the
runtime *had* and mislaid — a runtime cannot invent a capability. A manifest is
a sentence somebody typed, so it can. That is why this needs two functions and
not one.

And drift: the same fact stated in two files, with nothing comparing them. Watch
which copy turns out to be the thinner one.

## Group two — whether to trust it

`admits`, `keeps_promise`, `resurrectable`, `cheapest`.

A published version range is a promise about somebody else's release schedule,
and the commonest shape of it — a bare lower bound — is a promise you cannot
keep. The fixture carries a real one, from a real repository, with the release
that breaks it and the error it raises, verified by running the file.

`cheapest` returns two answers on purpose.

## Group three — whether anyone will find it

`outcome`, `error_rates`, `tied_groups`, `ceiling`.

Selection is a classifier, for the seventh time in this curriculum after a
retrieval gate, a judge, a router, a stop rule, a stuck detector and a relevance
grader. Report **both** error rates over the populations they belong to — a miss
and a wrong selection are not the same event and do not share a denominator —
and print them beside a ceiling the catalogue computes for itself, because no
function of a description can prefer one of two identical descriptions.

## Done when

`make grade PART=part-21-shipping` is green: 84 checks.

Then run the worked example and read what it prints. Two of this part's findings
came out of doing that and not out of the suite.
