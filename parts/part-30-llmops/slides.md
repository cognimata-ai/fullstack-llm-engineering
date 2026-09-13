% Part 30 — LLMOps: registries, pipelines and safe rollout
% Fullstack LLM Engineering

# The registry nobody built

## The grep did not reproduce

- The ToC: mlflow twice, wandb and promptfoo never
- Re-read: mlflow in 14 repos, wandb 15, promptfoo 7
- As prose, dependencies and logging calls
- **Registry calls in all 41 repos: three**

::: notes
Read on 2026-09-13, text files only, translations excluded. One call is a ZenML
export in Packt's handbook that fetches an artifact by name; two are community
notebooks fetching a fine-tuned model from Weights and Biases by a version alias.
None of them versions a prompt, and none decides what is served. The correction
makes the claim stronger, not weaker.
:::

## What a version is, for an app that calls a model

- Not a weight file
- The prompts, the tool contracts, the model id
- The corpus, the eval set, the judge, the code
- A tuple, and each part is held by a reference

::: notes
The tools the table of contents names were installed and priced before being
declined: mlflow 88 distributions and 596 MB, mlflow-skinny 41 and 60 MB, wandb 24
and 98 MB, zenml 37 and 58 MB, promptfoo 864 npm packages and 2.5 GB. None of them
is needed for any question this part asks.
:::

# Pinned, labelled, floating

## Three kinds of reference

- **Pinned** — the reference is the content
- **Labelled** — a name nothing holds still
- **Floating** — a name designed to move
- Resolution beats spelling

::: notes
A label fails by standing still while the content moves: v2.0.txt edited in
place, a Docker tag pushed again. A pointer fails the other way: production.txt,
an environment variable with a default, an open version range, a repository id
with no revision. A symlink named like a digest is still a pointer.
:::

## The census, on three layouts

```
MLOps chapter:  1 pinned, 2 labelled, 2 floating
Packt pipeline: 0 pinned, 1 labelled, 5 floating
this product:   2 pinned, 3 labelled, 2 floating

```

- The chapter's two floating refs are its prompt
- Packt's five include `latest` and no revisions

::: notes
The audited chapter's CI reads a symlink and its traffic reads an environment
variable. Packt's base image is tagged latest; its dataset, model and embedding
model are repository ids with no revision; its export fetches an artifact by
name, which means the newest version.
:::

## "Pin the model id"

- One current Claude model has a dated id
- For the rest, the alias is the only id
- Record which id answered, as a label
- Retirement dates make a rollback target expire

::: notes
Anthropic's model table, as reproduced in the API reference this curriculum
uses, lists claude-haiku-4-5-20251001 beside the claude-haiku-4-5 alias and no
dated identifier for any other current model. So on most of the frontier the
advice to pin a model version is not an option you declined.
:::

# A version is a digest of what runs

## The constant Part 29 left behind

```
Dockerfile.published: ARG VERSION=0.1.0
built with no --build-arg:
  label '0.1.0' named 28 different releases
derived from each manifest: 28 releases, 28 ways

```

- A label stays still while the content moves
- v0.30 derives its version from ten components

::: notes
The release id is a sha256 over the components in canonical JSON, so insertion
order never reaches it. One trailing space in the system prompt moves it; changing
nothing does not. Two of the ten components are labels, and the command says so.
:::

## Hash what the model receives

- Canonical JSON: order never reaches the id
- Part 13's prefix hash keeps order on purpose
- A loader that strips gives two digests
- The audited loader cannot load at all

::: notes
The audited prompt loader calls read_text with a strip argument. Path.read_text
has no such parameter, so on Python 3.12.3 every call raises TypeError. The one
function in that design that loads a prompt cannot load one.
:::

# This product's own releases

## A registry that already existed

```
28 releases, 27 transitions
path filter src/** and capstone: fired on 27
package tree moved in 26, capstone in 27
something an answer reads moved in 7

```

- Model ids moved in none, and both are labels
- A package digest can never skip a gate

::: notes
Every component is a git tree id, a blob id, or a sha256 over the source that
defines a prompt or a tool. The prompts moved in 3 releases and the tool contracts
in 4; the corpus, eval set and bridge documents once each.
:::

## The manifest that was too coarse

- The first fixture had no component for the app
- src/fsllm did not move from v0.2 to v0.3
- So it called two releases one release
- The path filter saw a change the manifest missed

::: notes
A manifest that is too coarse fails silently, exactly like a label. The property
check refused to write the file; the fix was an app component.
:::

## What the gate costs, on both paths

```
frozen fifty, answered and judged: 100 calls
27 runs  haiku $1.8684   opus $9.3420
 7 runs  haiku $0.4844   opus $2.4220
local path: $0.0000

```

- "200 calls cost $1-5": $0.14 and $0.69 here
- "Haiku is 10x cheaper": the price table says 5x

::: notes
About 567 tokens in and 25 out per call, estimated from Part 11's contexts and
verdicts. The gate costs money; less than the rule of thumb, and far less than
running it on every release a path filter fires on.
:::

# Which artifact the gate evaluated

## Two pointers

- CI evaluates the symlink
- Traffic reads the environment variable
- Promotion changes no file
- So promotion runs no gate

::: notes
The audited layout's promotion step is "update CURRENT_PROMPT_VERSION". It
matches no path filter because it is not a file. A pull request that adds a new
version file is evaluated against whatever the symlink held.
:::

## Three designs, a perfect gate in each

| design    | runs | wrong | exposed | kappa  |
|-----------|------|-------|---------|--------|
| published | 17   | 9     | 5 of 6  | -0.008 |
| touched   | 17   | 10    | 4 of 6  | +0.065 |
| registry  | 16   | 0     | 0 of 6  | +1.000 |

::: notes
Twenty-nine authored changes over Part 25's fourteen labelled releases. Wrong
counts runs that evaluated a release other than the one that served afterwards.
With a perfect gate the published layout scores slightly below chance, because
nine of its seventeen runs looked at the wrong artifact. Fixing the pull request
leaves the four deploy-time promotions exposed.
:::

## The same edit, twice

```
c04 BLOCK  ran on r10-cap-steps
           serves r10-cap-steps
c13 allow  ran on r01-rename-search
           serves r10-cap-steps

```

- CI was green the second time
- The pointers had stopped agreeing

::: notes
Between the two, somebody pointed the symlink back at the release everyone
trusts. Also in the replay: growing the golden set triggers no gate, and rolling
back to the label v1.0 serves a release v1.0 never originally named.
:::

# A rollback is a pointer move with a memory

## Two readings of "previous"

- Promote v2.0, then v2.1
- Roll back to v2.0, then promote v2.2
- The pointer's previous value: v2.0
- The previous number: v2.1, already rolled back

::: notes
A directory of numbered files can only compute the second reading. Registry
keeps an append-only log, so rollback lands on the pointer's previous value and
refuses anything revoked, and known-good is a verdict the log recorded.
:::

## A registry whose gate is real

```
promote   r06-repeat
promote   r11-pasted-catalogue
rollback  r06-repeat

```

- Part 25's answer suite passes one bad release
- The log shows it served, rolled back, revoked

::: notes
Five other bad releases were refused at registration. A perfect gate never
produces the case a registry exists for, which is why this replay uses a real one.
:::

## What rollback leaves out

- 81 deployable releases, 9 ever evaluated
- One component rolled back is a new release
- A model comes back until it is retired
- Memory, sent messages, open sessions: never

::: notes
Three versions each of four components is 81 combinations. rollback_plan
separates pointer moves, rebuilds that need the old artifact, retirable targets
and state no pointer move can undo.
:::

# Who sees the canary

## hash() is salted per process

```
6 processes: 742/1000 agree on an arm
  of 258 ever in the canary, 0 always
4 workers:   810/1000 agree on an arm
  of 190 ever in the canary, 0 always

```

- The first number is the reassuring one
- A salted sha256 agrees everywhere

::: notes
Recorded on Python 3.12.3 with uvicorn 0.52.4, which starts workers with
multiprocessing spawn. Ninety-five per cent of requests are control in every
process by chance, so agreement on an arm looks excellent while nobody who drew
the canary drew it every time.
:::

## By request, a conversation gets both

- At 5% and ten turns: 0.401 closed form
- 0.370 measured over the recorded table
- Each switch is a new prefix, and a cache write
- Assigning by user fixes it, and costs samples

::: notes
One minus s to the k minus one minus s to the k. With eight requests per user and
an intra-class correlation of 0.2 the design effect is 2.4, and the stage takes
417.6 hours instead of 174. The ledger refuses to average the two rows.
:::

# How long a stage takes

## The harm does not depend on the share

```
 1%: 870.0 h,  8700 canary reqs, 348 extra
 5%: 174.0 h,  8700 canary reqs, 348 extra
50%:  17.4 h,  8700 canary reqs, 348 extra
80%:  43.5 h, 34800 canary reqs, 1392 extra

```

- A small canary hurts people more slowly
- Not fewer of them

::: notes
A four to eight per cent regression at a thousand requests an hour with one
outcome in twenty observed: 435 observed outcomes per arm. The test needs a fixed
number of canary observations and every one is a user who got the worse release.
Above one half the control arm becomes the bottleneck.
:::

## "Five per cent for 24 hours"

```
   100 requests/h -> power 0.087
  1000 requests/h -> power 0.234
 10000 requests/h -> power 0.899

```

- One procedure: a formality, a coin toss, a check
- Checked 24 times, 0.224 of good releases roll back

::: notes
The written procedure leaves out the traffic rate. Watching the dashboard hourly
inflates the false rollback rate four and a half times over the single-look rate.
:::

# What this part does not do

## Stated, not papered over

- No registry service: a file and a log
- The history is authored; its labels are derived
- The design comparison uses perfect gates
- Canary parameters are chosen, and printed

::: notes
The tool component of this product's historical releases is a source-level
proxy; capstone v0.30 computes the real contract for itself. Nothing pins the
local model by digest, because this machine has no Ollama to ask.
:::
