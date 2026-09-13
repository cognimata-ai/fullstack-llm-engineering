# Capstone v0.30 — the version is derived, and the gate reads what ships

v0.29 priced the deployment the product does not have yet. v0.30 is about the
three questions every rollout of it will be asked afterwards: *which* version is
running, *what* did the gate that let it through actually evaluate, and *how long*
did the canary need to run before it could have said anything at all.

Six new commands. `/version` is the increment.

```
/version  /registry  /release  /promote  /rollback  /bucket
```

## The product change: a version nobody types

Part 29's published Dockerfile declares `ARG VERSION=0.1.0`, and every image built
from it without an override reports that version whatever it contains. Pointed at
this product's own history, that one label would have named twenty-eight different
releases.

v0.30 derives its version from what it actually runs:

```
  pinned    app             this file
  pinned    baseline        baseline.json
  pinned    code            src/fsllm
  pinned    corpus          Part 07's corpus files
  pinned    evalset         the frozen fifty
  labelled  model-frontier  FSLLM_FRONTIER__MODEL
  labelled  model-local     FSLLM_LOCAL__MODEL
  pinned    prompt          SYSTEM, PLANNER_SYSTEM, AGENT_SYSTEM
  pinned    tools           TOOLS, as the provider receives them
  pinned    vectors         vectors-bge-small-en-v1.5.bin

  2 component(s) held by a label the id cannot see move
  Part 29's published Dockerfile types '0.1.0' into every image it builds
  one trailing space in SYSTEM: <id> -> <a different id>
  the same components rebuilt: <id> -> <the same id>
```

The ids themselves are left out of this page on purpose: the `app` component is a
digest of the file that prints them, so any edit to this capstone moves the release,
which is the point.

Two components are labels and the command says so rather than pretending otherwise.
An Ollama tag can be re-pointed by whoever publishes the model. An undated frontier
model id is a name the provider controls, and for most current models it is the only
identifier there is. Set `FSLLM_LOCAL__MODEL=llama3.2` — no tag, which means latest —
and `/version` refuses to report a release at all, because a manifest cannot hold a
floating reference.

## `/registry` — the census, pointed at this product first

```
9 references: 2 pinned, 3 labelled, 4 floating -- not reproducible

  labelled  model-local     llama3.2:1b
  labelled  model-frontier  claude-opus-5
  floating  embedding       BAAI/bge-small-en-v1.5
  pinned    vectors         0ad67ed74ce6...
  pinned    corpus          40cd7547d635...
  labelled  image version   0.1.0
  floating  serve extra     fastapi>=0.115
  floating  mcp extra       mcp>=2.0
  floating  langgraph extra langgraph>=1.0
```

Part 21's rule: an instrument that has never fired on you is an assertion. The
embedding model's repository id names no revision, so every download resolves the
default branch — and the only reason that does not matter here is that the vectors
were recorded and the recording carries a digest. The three extras' floors are read
out of `pyproject.toml` rather than typed, and every one is an open range. `uv.lock`
pins what this repository installs; a range is what anybody installing the package
resolves against. Both are true at once.

## `/release` — this product's own releases, read out of git

```
28 releases, 27 transitions
  path filter src/** and parts/*/capstone/**: fired on 27
  prompt          moved in  3
  tools           moved in  4
  model-local     moved in  0
  model-frontier  moved in  0
  app             moved in 27
  code            moved in 26
  something an answer reads moved in releases [4, 5, 7, 12, 13, 14, 28]
```

Then the gate, priced on both paths over the frozen fifty — a hundred calls, answered
and judged:

```
  27 runs on every release the filter fired on:
    claude-haiku-4-5  $0.0692 per run x 27 runs = $1.8684
    claude-opus-5     $0.3460 per run x 27 runs = $9.3420
    llama3.2:1b       local                     = $0.0000
  7 runs on every release whose content moved:
    claude-haiku-4-5  $0.0692 per run x  7 runs = $0.4844
    claude-opus-5     $0.3460 per run x  7 runs = $2.4220
  the 'ten times cheaper' judge, from the price table: 5x
```

A gate keyed on a path filter, or on a digest of the package, can never skip: every
release changes both. Only a manifest of the things an answer reads can say that
twenty of twenty-seven releases changed none of them.

## `/promote` — three gates, one history, and what each one evaluated

```
  published  runs 17 (9 on the wrong release)  exposed 5  kappa -0.008
  touched    runs 17 (10 on the wrong release) exposed 4  kappa +0.065
  registry   runs 16 (0 on the wrong release)  exposed 0  kappa +1.000
```

Each design is handed a perfect gate, so the only thing that differs is where it
looks. The audited layout's CI evaluates a symlink and its traffic reads an
environment variable, and that is enough to score below chance. The command prints
the pair that makes it concrete:

```
    c04-cap-served  pr  BLOCK  gate ran on r10-cap-steps
                               serves r10-cap-steps (moved)
    c13-cap-served  pr  allow  gate ran on r01-rename-search
                               serves r10-cap-steps (moved)
  growing the golden set triggered a gate run: False
```

The same edit, caught once and passed once. By the second time somebody had pointed
the symlink back at the release everyone trusted, and the two pointers no longer
agreed.

## `/rollback` — a registry whose gate is real

`/promote`'s gates are perfect, and a perfect gate never produces the case a registry
exists for. This one is gated by Part 25's answer suite, which passes exactly one bad
release:

```
  promote   r06-repeat             c14-repeat-served
  promote   r11-pasted-catalogue   c16-promote-v1.4
  rollback  r06-repeat             c17-env-rollback
  ...
  revoked on production: ['r11-pasted-catalogue']
```

Then the two readings of "roll back to the previous version", and the numerically
previous label resurrecting a release that was already rolled back. Then the count a
runbook leaves out — 81 deployable releases from three versions of four components,
9 ever evaluated — and a rollback plan that separates what a pointer move restores
from what it never can:

```
      [ok     ] code         pointer   move the reference
      [ok     ] tools        pointer   move the reference
      [BLOCKED] memory       state     212 write(s) remain
      [BLOCKED] sessions     in-flight 40 conversation(s) continue
```

The 212 and the 40 are supposed, and the command says so.

## `/bucket` — who sees the canary, and how long a stage has to run

```
  hash():      6 processes: 742/1000 agree on an arm,
               of the 258 that ever saw the canary 0 always did
  its workers: 4 processes: 810/1000 agree on an arm,
               of the 190 that ever saw the canary 0 always did
  sha256+salt: every unit in the same arm in every process
```

The recording is committed rather than taken at run time, because the only way to
put a per-process function in a file is to record what it did. Then the arithmetic,
at a thousand requests an hour with one outcome in twenty observed:

```
     1.0% canary:  870.0 h,  8700 canary requests,  348.0 extra failures
     5.0% canary:  174.0 h,  8700 canary requests,  348.0 extra failures
    50.0% canary:   17.4 h,  8700 canary requests,  348.0 extra failures
    80.0% canary:   43.5 h, 34800 canary requests, 1392.0 extra failures
```

At or below half the traffic, the harm a regression does before it is detected does
not depend on the share. And the published stage — five per cent for twenty-four
hours — has a power of 0.087, 0.234 or 0.899 depending on a traffic rate it never
states.

## The banner

```
release: <id>, labelled model-frontier, model-local; the published gate
layout exposed 5 of 6 bad releases -- /version, /promote
```

## Found on the way past

Re-reading the banner of the copied file, per Part 18's rule, found two defects that
had shipped:

- **v0.29 never printed its own six commands or its own note.** The interactive banner
  listed every command from `/attack` back to `/kb` and skipped `/serve`, `/probe`,
  `/deploy`, `/stream`, `/image` and `/cold`, so they were reachable only through
  `--demo`. v0.30 prints both lines and both notes.
- **The demo's first sentence had said v0.15 since Part 15.** Fifteen versions copied
  it forward and nobody read it.

And running the new commands with `DATA29` pointed at the wrong directory found a
third, in this version's own code: `/version` quietly dropped the typed version it is
compared against, and `/registry` reported it as `unknown`. Both now name the path
they could not read.

## Twentieth time

`DATA29` was `parents[1] / "data"` in v0.29 and was correct there. Copied into Part 30
it resolves to this part's release fixtures. Verified by running each command against
the wrong path rather than asserting it: `/image` and `/cold` each print one line
naming the file they could not find, `/stream` prints what it computes and then names
the missing `scenarios.json`, and `/serve`, `/probe` and `/deploy` keep working
because they read no file. Re-pointed, docstring re-read, module header re-read, and
`DATA30` is now the single relative path.

## What is still open

- **Nothing is deployed and nothing is promoted anywhere real.** The registry is a file
  and a log; `/promote` and `/rollback` replay recorded histories.
- **The local model is held by a tag, not a digest.** Ollama can report the digest a
  tag resolves to; this machine has no Ollama to ask, and the manifest reports the tag
  as a label rather than inventing a pin.
- **The front end is Part 31.** It is the first consumer of `/version` that is not a
  person reading a terminal, and the first place a request id will need to be assigned
  to an arm by something other than a function in a test.
