# Exercise 30 — regress it and get caught

Twenty-one functions in `starter.py`, graded by the checks in `test_exercise.py`.

```bash
make grade PART=part-30-llmops
```

Nothing here needs a model, a key, a network or a clock. A release is a mapping
of component names to references, a registry is a list of events, a deployment
is two pointers and a path filter, and a canary is five numbers. That is the
argument of the part rather than a limitation of it: **every question an
incident review asks about a bad rollout is answerable before the rollout
happens**, and none of them is answered by the code that serves the request.

---

## Group one — what a version is

`pin_state` · `release_id` · `changed_components`

For an application that calls a model, a version is not a weight file. It is the
system prompt, the tool contracts, the model identifier, the corpus, the eval set
and the code, and each of those is held by a reference that is one of three
things:

- **pinned** — the reference *is* the content, or its issuer refuses to let it
  move: a digest, a commit id, a dated model snapshot, `fastapi==0.141.1`.
- **labelled** — a name nothing forces to stay attached to one content:
  `v2.0.txt`, a Docker tag, `ARG VERSION=0.1.0`.
- **floating** — a name designed to move: `latest`, `production`, a symlink, an
  environment variable read with a default, `mcp>=2.0`.

`pin_state` has ten rules and their order matters. The one people get wrong is
the first: **resolution beats spelling.** A symlink whose name looks like a digest
is still a pointer, and an environment variable holding a commit id is still read
from a place a deploy can change without a review.

`release_id` hashes the components through the given `canonical`, so two
mappings built in a different order are one release. That is the opposite of
Part 13's `prefix_sha`, which hashes tools in the order given — because there the
order is part of what the model receives.

## Group two — the log

`resolve` · `revoked` · `rollback_target` · `numeric_previous` · `known_good`

*"Roll back to the last known-good version"* has two readings, and the grader
checks both so you can see them disagree.

Promote A, promote B, roll back to A, promote C. The pointer's previous value is
A. The numerically previous label is B — which you have already rolled back as
bad. A registry that keeps an append-only log can tell the difference; a
directory of numbered files cannot, because it has no record of what was served
or what was revoked.

- **`revoked` is per alias and can be undone.** A rollback adds what it moved
  away from; a deliberate promotion of the same release removes it again.
- **`rollback_target` walks the pointer's own history**, newest first, and
  considers both the release each event landed on and the release it replaced.
  It returns `None` rather than inventing somewhere to land.
- **`known_good` needs a recorded verdict.** "Good" is something the log wrote
  down, not an adjective.

## Group three — combinations, state and comparable scores

`deployable_count` · `rollback_blockers` · `comparable_reason`

Keep three versions each of four components and eighty-one releases are
deployable, while the gate evaluated as many as you shipped.

`rollback_blockers` is the runbook's *"rollback takes under five minutes"* taken
apart component by component. A prompt comes back by moving a pointer. An index
comes back only if its old artifact was kept. A model comes back only until the
provider retires it. And **memory written under the bad release, a message a tool
already sent and a conversation in flight do not come back at all**, however many
pointers you move.

`comparable_reason` refuses to subtract a baseline that records nothing about
what it was measured on — which is exactly what `--baseline-score 0.847` in a CI
workflow is.

## Group four — which artifact the gate evaluated

`path_triggers` · `gate_evaluates` · `exposed_changes`

The audited layout's CI job evaluates `prompts/.../production.txt` — a symlink —
while traffic reads `PROMPT_VERSION` from the environment. Two pointers.

- **`path_triggers`** implements CI path-filter globbing. `fnmatch` gets it wrong
  in the direction that matters: its `*` crosses `/`.
- **`gate_evaluates`** decides what each of three designs runs on. `published`
  resolves the symlink after the change. `touched` evaluates whatever the change
  writes or points at. `registry` evaluates what will serve, whenever that moves.
- **`exposed_changes`** replays a history in which every change lands and names
  the ones that put a bad release in front of users with the gate's blessing.

One check is the whole part in eight lines: a pull request that edits the serving
release while the symlink points somewhere else. CI is green. The release it
evaluated was not the one that shipped.

## Group five — who sees the canary

`salted_bucket` · `canary_agreement` · `mixed_share`

`hash(request_id) % 100` is not deterministic: Python salts string hashing per
process, and a server that spawns its workers gives each one its own salt.
`salted_bucket` is the four lines that make assignment the same everywhere.

`canary_agreement` is the number to read when checking assignment across
processes, and it is not the reassuring one. At a five per cent canary, ninety-five
per cent of units are control in every process by chance, so "agreement on an arm"
looks excellent even when **nobody who ever saw the canary saw it every time**.

`mixed_share` is what assigning by request rather than by user costs: at five per
cent and ten turns, two conversations in five get both prompts.

## Group six — how long a stage takes, and what the gate costs

`samples_needed` · `canary_hours` · `stage_power` · `gate_cost`

*"Deploy with CANARY_TRAFFIC_PCT=5 for 24 hours"* is a claim about a traffic
volume nobody wrote down.

- **`samples_needed`** is the one-sided two-proportion sample size.
- **`canary_hours`** — the smaller arm sets the clock, and only *observed*
  outcomes count. A wrong answer is visible through feedback somebody leaves,
  which is a fraction of requests.
- **The harm is not where you expect it.** One check multiplies your hours back
  into canary requests and extra failures, at one per cent, five per cent and a
  half of traffic, and gets the same number three times. A smaller canary does
  not hurt fewer people. It hurts them more slowly, and takes longer to tell you.
- **`stage_power`** is the twenty-four-hour stage with the traffic put back in:
  a real check at ten thousand requests an hour, a coin toss at a thousand, a
  formality at a hundred.
- **`gate_cost`** — the same suite is free on the local path and priced per run
  on the frontier one. The part's chapter uses it to check a published claim that
  a cheaper judge is ten times cheaper.
