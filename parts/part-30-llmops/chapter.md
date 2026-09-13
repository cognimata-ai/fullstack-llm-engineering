# Part 30 — LLMOps: registries, pipelines and safe rollout

## The registry nobody built

The table of contents calls this the thinnest cluster in the audited pool and
backs the claim with a grep: `mlflow` appears only as a word in two READMEs,
`wandb` nowhere, `promptfoo` nowhere. The handoff for this part said to verify
that rather than inherit it, so the forty-one repositories were cloned again and
searched again.

The grep does not reproduce. Read on 2026-09-13, text files only, translations
excluded, `mlflow` appears in 14 of the 41 repositories, `wandb` in 15 and
`promptfoo` in 7 — as prose, as a dependency, as a logging callback. The claim
that matters survives the correction intact, though, and it is stronger than the
one that was made. Across all forty-one trees there are exactly **three** calls
that read or write a registry. One is a ZenML export in Packt's handbook that
fetches an artifact by name. The other two are community notebooks that fetch a
fine-tuned model from Weights & Biases by a version alias. None of them versions
a prompt, and none of them decides what is served.

So the registry here is authored, and it is small, because the object is small.
For an application that calls a model rather than training one, a *version* is
not a weight file. It is a tuple: the system prompt, the tool contracts, the model
identifier, the corpus and index the answers come from, the eval set and judge
that said it was good, and the code that wires them together. The tools the table
of contents names were installed into throwaway environments and priced before
being declined:

- **mlflow** 3.16.0 is 88 distributions and 596.3 MB; **mlflow-skinny** is 41
  and 59.6 MB.
- **wandb** 0.30.0 is 24 distributions and 98.2 MB.
- **zenml** 0.96.4 is 37 distributions and 58.0 MB.
- **promptfoo** 0.123.0 from npm is 864 packages and 2516.1 MB.

None of them is needed to answer the questions this chapter asks, and every one of
those questions is decidable before anything is deployed.

## Pinned, labelled, floating

A release depends on references, and a reference is one of three things.

**Pinned.** The reference *is* the content, or its issuer refuses to let it move:
a digest, a commit id, a dated model snapshot, an exact release of a package.

**Labelled.** A name nothing forces to stay attached to one content. A file called
`v2.0.txt` can be edited in place. A Docker tag can be pushed again. The failure
is that the label stays still while the content moves.

**Floating.** A name designed to move: `latest`, `production`, a symlink, an
environment variable read with a default, an open version range, a repository id
with no revision. The failure is the mirror image — the content moves while the
name stays still.

`fsllm.registry.classify` decides which, and the rule people get wrong comes first:
**resolution beats spelling**. A symlink whose name looks like a digest is still a
pointer, and an environment variable holding a commit id is still read from a place
a deploy can change without a review. Pointed at three real layouts, the census
reads:

```
the audited MLOps chapter: 5 references:
  1 pinned, 2 labelled, 2 floating
Packt's pipelines: 6 references:
  0 pinned, 1 labelled, 5 floating
this product, v0.29: 7 references:
  2 pinned, 3 labelled, 2 floating
```

The audited MLOps chapter's two floating references are the whole of its prompt
story: CI reads `production.txt`, a symlink, and traffic reads `PROMPT_VERSION` from
the environment. Packt's five are a base image tagged `latest`, a training dataset,
a model and an embedding model named by repository id with no revision, and a
pipeline artifact fetched by name — which resolves to the newest version.

The model identifier deserves its own sentence, because the published advice is
*"pin provider and model id"*. Anthropic's own model table, as reproduced in the
API reference this curriculum uses, lists a separate dated identifier only for
Haiku 4.5 — `claude-haiku-4-5` beside `claude-haiku-4-5-20251001`. For every other
current model the alias is the only identifier there is. On most of the frontier,
pinning a model version is not an option you declined. The honest record is the
identifier that answered, labelled as a label, and the same table's retirement
dates are the reason a rollback target can expire.

## A version is a digest of what runs

`fsllm.registry.Manifest` holds one reference per component and derives a release
id from them. It refuses a floating reference outright — a pointer is never a
version — and it reports the labelled ones rather than pretending they are pinned.

The id is a sha256 over the components in canonical JSON, with sorted keys, so two
manifests built in a different order are the same release. That is the opposite of
Part 13's prefix fingerprint, which hashes tools in the order given, and both are
right: there, the order is part of what the model receives. Hash what determines
behaviour and nothing else.

Part 29 left one artifact deliberately unfixed. Its published Dockerfile declares a
version argument with a default of `0.1.0`, so an image built from it without an
override reports that version whatever it contains. Pointed at this product's own
history the consequence is arithmetic:

```
built from Dockerfile.published with no --build-arg,
  label '0.1.0' named 28 different releases
a version derived from each manifest names 28 releases 28 ways
```

Capstone v0.30 replaces the constant. It computes a release id at start-up from its
system prompts, its tool contracts as the provider receives them, both model ids,
the corpus, the frozen eval set, the recorded vectors, the baseline, its own source
and the library. Add one trailing space to the system prompt and the id moves; change
nothing and it does not. Two of its ten components are labels, and it says so.

There is a quieter rule underneath: **hash what the model receives, not what you
stored.** The audited chapter's prompt loader reads a file with `read_text` and passes
a `strip` argument, which would make the file's digest and the prompt's digest two
different numbers. It does not get that far. `Path.read_text` has no such parameter,
and on Python 3.12.3 every call raises a `TypeError` — the one function in that design
that loads a prompt cannot load one.

## This product's own releases

This repository has been a registry since its first merge and nobody read it. Every
component of every release is already content-addressed: a git tree id for a
directory, a blob id for a file, a sha256 over the source that defines a prompt or a
tool. `data/make_fixtures.py` reads twenty-eight releases of the capstone out of
`main` and asks which components moved in each of the twenty-seven transitions.

- A path filter over `src/**` and the capstone directory fired on **27** of them.
- The package tree moved in **26**, and the capstone itself in all 27.
- Something an answer actually reads moved in **7**: the prompts in 3, the tool
  contracts in 4, the corpus, the eval set and the bridge documents once each.
- The default model ids moved in **0**, and both are labels.

That is the granularity problem in four lines. A gate keyed on a path filter or on a
digest of the package can never skip, because every release changes both; only a
manifest of the things an answer reads can say that twenty of twenty-seven releases
changed none of them.

The first version of that fixture got this wrong in the other direction. It had no
component for the capstone's own source, and because `src/fsllm` did not change
between v0.2 and v0.3 it reported the two as one release. The path filter had seen a
change the manifest could not. A manifest that is too coarse fails silently, exactly
like a label.

The same fixture prices the gate on both paths. Answering and judging the frozen
fifty is a hundred calls at about 567 tokens in and 25 out, estimated from Part 11's
contexts and verdicts:

```
27 runs  claude-haiku-4-5  $1.8684   claude-opus-5  $9.3420
 7 runs  claude-haiku-4-5  $0.4844   claude-opus-5  $2.4220
local path, either count: $0.0000
```

The audited chapter's own gotcha is that *"running 200 LLM eval calls on every PR
costs about $1-5 per PR"* and that a Haiku judge is *"10x cheaper than Opus"*. At this
repository's prompt sizes, two hundred calls cost $0.1384 on Haiku 4.5 and $0.6920 on
Opus 5, and the price table's ratio is 5x on input and on output. The gate costs money;
it costs less than the rule of thumb, and far less than running it on every release a
path filter fires on.

## Which artifact the gate evaluated

The audited layout has two pointers, and that single fact decides what its gate can
see. CI runs the eval against the symlink. Traffic reads the environment variable. A
pull request that adds a new version file is evaluated against whatever the symlink
held, and the promotion that actually puts the new version in front of users —
*"update CURRENT_PROMPT_VERSION"* — changes no file, matches no path filter and runs no
gate.

`data/history.json` is twenty-nine changes laid out that way. The operations are
authored, to exercise every path the layout documents. The labels are derived: every
release a version file holds is one of Part 25's fourteen, whose good or bad label is a
reach check nobody typed. Three designs are replayed over it, and each is handed a
**perfect** gate, so the only thing that differs is where the gate looks.

- **published** — 17 runs, 9 of them on the wrong release; 5 of 6 bad releases
  exposed; kappa -0.008.
- **touched** — 17 runs, 10 on the wrong release; 4 of 6 exposed; kappa +0.065.
- **registry** — 16 runs, none on the wrong release; 0 of 6 exposed; kappa +1.000.

A run is *on the wrong release* when it evaluated something other than the release
that served afterwards. The published design agrees with the truth slightly worse than chance,
with a perfect gate, because nine of its seventeen runs looked at the wrong artifact.
Fixing the pull request so it evaluates what it touches still leaves four of six
exposed, because every one of them was a deploy-time promotion. The registry design
evaluates whatever will serve, whenever that moves, and nothing else.

The sharpest pair in the history is the same edit made twice. Both times a pull
request cuts the agent's step cap on the release that is serving:

```
c04  pr  BLOCK  gate ran on r10-cap-steps
                serves r10-cap-steps
c13  pr  allow  gate ran on r01-rename-search
                serves r10-cap-steps
```

CI was green the second time. The only difference is that by then somebody had pointed
the symlink back at *"the release everyone trusts"*, so the two pointers disagreed. Three
more things fall out of the same replay. Growing the golden set triggers no gate at all,
because `evals/` is not in the path filter. Rolling back to the label `v1.0` serves a
release `v1.0` never originally named, because an old version file was edited in place.
And the published gate blocks a good change to the serving release because the symlink
points at a bad one.

Packt's pipelines fail the same question from the other end. The evaluating pipeline's
only parameter is a flag saying whether to run on dummy data; which model it evaluates
is decided inside the job from whichever account's token is in the environment. The
export pipeline fetches an artifact by name — the newest version — and records the name
in its metadata, not the version. Its serialiser guards against a missing artifact by
testing whether the *function* is `None`, which it never is. And its warehouse query
catches every exception and substitutes an empty list, so a failed query is an artifact
with fewer documents in it rather than an error.

## A rollback is a pointer move with a memory

*"Rollback: revert to the last known-good prompt version, in under five minutes"* has
two readings, and a directory of numbered files can only compute one of them. Promote
v2.0, then v2.1, roll back to v2.0, promote v2.2. The pointer's previous value is v2.0.
The numerically previous file is v2.1 — the release you already rolled back as bad.

`fsllm.registry.Registry` keeps an append-only log, so its rollback lands on the
pointer's previous value and refuses anything it has revoked, and *known-good* is a
verdict the log recorded rather than an adjective. `data/registry.json` replays the
history through a registry whose gate is not perfect but real: Part 25's answer suite,
which passes exactly one bad release — the one where prices were pasted into the system
prompt and the catalogue tool stopped being called.

```
promote   r06-repeat            c14-repeat-served
promote   r11-pasted-catalogue  c16-promote-v1.4
rollback  r06-repeat            c17-env-rollback
```

Five other bad releases were refused at registration, and the one that got through was
rolled back and revoked. That is the case a registry exists for, and a perfect gate
never produces it.

Two costs a rollback runbook leaves out are computable. **Independent component
versions produce releases nobody evaluated**: keep three versions each of four
components and 81 releases are deployable, while this registry's gate passed 9 — so 72
combinations can be rolled back into and were never tested. Rolling back one component
alone manufactures one of them. And **a pointer move cannot undo state**. A prompt or a
tool list comes back by moving a reference. An index comes back only if its old
artifact was kept, and a model only until the provider retires it. Memory written under
the bad release, a message a tool already sent and a conversation still in progress do
not come back at all, and `rollback_plan` says so component by component.

## Who sees the canary

The same chapter assigns canary traffic by taking the built-in hash of the request id
modulo a hundred, under a comment calling it deterministic. It is deterministic inside
one process. Python salts string hashing per interpreter, and uvicorn starts its workers
with `multiprocessing` in spawn mode, so each worker draws its own salt. Recorded on
Python 3.12.3 with uvicorn 0.52.4:

```
6 processes: 742/1000 agree on an arm;
  of 258 that ever saw the canary, 0 always did
4 workers:   810/1000 agree on an arm;
  of 190 that ever saw the canary, 0 always did
```

The first number is the one a dashboard would show, and it looks excellent because
ninety-five per cent of requests are control in every process by chance. The second is
the question a canary depends on. A salted sha256 of the unit id gives the same bucket in
every process forever; the one pool source that assigns this way is `rohitg00`'s
production app, by user and per experiment.

Assigning by request rather than by user has a second cost. Each request draws
independently, so a conversation stays in one arm only if every draw agrees. At a five
per cent canary, two ten-turn conversations in five see both prompts: 0.401 from the
closed form and 0.370 measured over the recorded table. Every switch is a different
system prompt at the front of the prefix, which is a prompt-cache write as well as a
change of behaviour.

## How long a stage takes, and who pays

*"Deploy with the canary at five per cent for 24 hours"* is a claim about a traffic volume
the document never states. Telling a four per cent failure rate from eight needs 435
observed outcomes per arm, and **observed** is the word that decides everything: a wrong
answer raises nothing, so the only signal is feedback, and most people leave none. At a
thousand requests an hour with one outcome in twenty observed:

```
 1% canary: 870.0 h,  8700 canary requests, 348 extra failures
 5% canary: 174.0 h,  8700 canary requests, 348 extra failures
50% canary:  17.4 h,  8700 canary requests, 348 extra failures
80% canary:  43.5 h, 34800 canary requests, 1392 extra failures
```

Read the last column. At or below half the traffic, the harm a regression does before it
is detected does not depend on the canary share. The test needs a fixed number of
observations from the canary arm, and every one of them is a user who got the worse
release. A small canary does not hurt fewer people; it hurts them more slowly and takes
longer to say anything. Above one half the control arm becomes the bottleneck and the
harm grows.

The fixed twenty-four-hour stage is the same arithmetic with the traffic put back in. Its
power to see that regression is 0.087 at a hundred requests an hour, 0.234 at a thousand
and 0.899 at ten thousand — a formality, a coin toss or a real check, from one written
procedure. Watching the dashboard every hour makes it worse in the other direction: a
healthy release checked twenty-four times at the usual significance level is rolled back
0.224 of the time, four and a half times the rate the runbook assumes.

Assigning by user fixes the mixed conversations and costs samples, because one person's
requests are correlated. With eight requests per user and an intra-class correlation of
0.2 the design effect is 2.4, and the same stage takes 417.6 hours instead of 174.
`RolloutLedger` refuses to average those two rows, the seventh unit a ledger in this
curriculum refuses to average across: a detection time computed over independent
requests will always look faster than one computed over people, because its samples are
cheaper.

## What this part does not do

- **No registry service.** The registry is a file and a log. Nothing here is served, and
  nothing is promoted anywhere but in a replay. The declined tools are priced in `data/`.
- **The history is authored.** Its labels are derived from Part 25; its sequence of
  operations is not, and was written to exercise every path the audited layout
  documents. The six bad releases in it are six, not a rate.
- **The gates in the design comparison are perfect** on purpose, so that only where they
  look can differ. The registry replay uses a real one.
- **The tool component of this product's own releases is a source-level proxy** — a
  digest of the source that defines the tools, not the contract a provider receives.
  Capstone v0.30 computes the real contract for itself.
- **The canary parameters are chosen**, and every command that uses them prints them.
  The hash tables are measured and do not regenerate byte-identically; everything derived
  from them does.
- **Nothing pins the local model by digest.** Capstone v0.30 reports its Ollama tag as a
  label, because this machine has no Ollama to ask.
