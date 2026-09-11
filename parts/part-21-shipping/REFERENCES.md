# References — Part 21

## Sources, and what was verified

All three licences were read from each repository's own `LICENSE` file at
source on **2026-09-11**, not from GitHub metadata.

| Source | Licence | Verified |
|---|---|---|
| `Shubhamsaboo/awesome-llm-apps` | Apache-2.0 | 2026-09-11 |
| `microsoft/mcp-for-beginners` | MIT | 2026-09-11 |
| `patchy631/ai-engineering-hub` | MIT | 2026-09-11 |

All three are on `CLAUDE.md`'s adapt-freely list and all three were confirmed
rather than assumed, per the rule that an unverified licence is not a permissive
one. Rows are in `THIRD_PARTY_NOTICES.md`.

### `Shubhamsaboo/awesome-llm-apps` (Apache-2.0)

Read: `agent_skills/README.md`, `agent_skills/commit-archaeologist/SKILL.md`,
`.../scripts/archaeologist.py`, `.../references/reading-git-history.md`, and
`agent_skills/evals/README.md` plus its three tier tools.

**Adapted.** `fsllm.discover.tokens` and `fsllm.discover.lexical` follow
`evals/tools/run_trigger_evals.py`: the same stop list, the same
three-character floor, the same `shared / sqrt(len(prompt))` normalisation, and
`DEFAULT_MARGIN = 1.15` kept at its published value rather than retuned — a
threshold picked against the labels it is scored on is the defect Part 11 named.
`LexicalSelector` is that harness's logic turned into a selector with an
abstention, and `collisions` is its catalogue-level near-collision check
reported as data instead of as a build failure.

**Changed, and why.** The source's stemmer tries `("ing", "ed", "es", "s")` in
that order and strips the first that fits, so `files` becomes `fil` while `file`
stays `file` — **a plural does not reach its own singular**, which is the whole
job — and `pinned` becomes `pinn` and never meets `pin`. `fsllm.manifest.stem`
fixes both (strip `es` only after a sibilant; collapse a doubled consonant left
by `-ing`/`-ed`) and keeps the source's version verbatim under `naive=True`, so
the difference is measured rather than argued — the pattern
`RepeatDetector`'s two window modes and `mcp.Client(correlate=False)` set.

Measured: the correction moves **one** case in 43. On `"tail the container logs
on the box"` it makes `logging` reach `logs`, which creates a genuine tie
between two listings that both mention logs, and the margin rule then abstains.
The corrected stemmer did not get the case wrong — it found an ambiguity the
broken one hid. One event, so the aggregate is no evidence either way; the
mechanism is the evidence, and it is a two-line demonstration.

**Read but not copied.** The eight skills' own descriptions are fixture data,
recorded with their source URL and date. `commit-archaeologist`'s
`archaeologist.py` and its references guide were read for the *quality bar* the
repo sets — real scripts, checkable claims, evals that run in CI — which is the
argument the chapter makes about what a `SKILL.md` is for. No code from it is in
this part.

**Found by reading.** `agent_skills/README.md` lists eight skills. One of them,
`self-improving-agent-skills`, has **no `SKILL.md`** — it is a README plus a
`backend/` and a `frontend/`. The catalogue lists something that is not a skill,
and the repo's own tier-2 checker never notices, because
`run_trigger_evals.py` enumerates *directories that contain a `SKILL.md`* rather
than entries in the catalogue. That is this part's headline finding in miniature,
in the repository that wrote the assessment harness, and it is reported as
structure rather than as sloppiness: a catalogue authored separately from the
thing it lists can list something that is not there.

### `microsoft/mcp-for-beginners` (MIT)

Read: `10-StreamliningAIWorkflows.../lab3/code/weather_mcp/src/server.py` and
its `pyproject.toml`.

**Run before adapting, per the previous handoff.** It does not run. Its first
import is `from mcp.server.fastmcp import FastMCP`, which raises
`ModuleNotFoundError` on `mcp` 2.x — `FastMCP` was renamed `MCPServer`. That is
the *second* Python server in this repository to fail that way; Part 20 found
the same thing in `03-GettingStarted/01-first-server/solution/python/server.py`.

**Adapted as a measurement rather than as code.** Its `pyproject.toml` declares
`dependencies = ["mcp>=1.26.0"]`, an unbounded lower bound that admits 2.2.0 —
the release in which the module its own code imports stopped existing. That
pair, the declared range and the verified breakage, is the fixture behind
`fsllm.manifest.Floor`, `unbounded`, `admits` and `keeps_promise`. No line of
the server is copied; the manifest and the error it produces are recorded in
`data/recorded.json` with the date and the command that produced them.

### `patchy631/ai-engineering-hub` (MIT)

Read: `hugging-face-skills/.claude-plugin/marketplace.json` and `plugin.json`,
plus the nine `SKILL.md` files the marketplace's `source` paths point at.

**Adapted as fixture data.** The nine marketplace descriptions and the nine
frontmatter descriptions are recorded verbatim, with their URLs and the date, as
`data/recorded.json`. They are the drift measurement: two descriptions of one
thing, written by different people in different repositories, with nothing
comparing them. Eight of nine disagree; in eight of eight the marketplace copy
is the shorter one.

No code was taken. The plugin manifests are data by nature.

## Authored here

### The registry census

`registry.modelcontextprotocol.io` was paged once on **2026-09-11** with
`version=latest`: 30,910 listings, **30,576 active**. `data/census.json` holds
the counts over the whole population plus a deterministic stride sample of 1,200
listings, committed so that every rate reported from the totals can be
recomputed rather than trusted. `make_fixtures.py` checks on every run that the
sample's rates contain the population's inside a Wilson interval; five fields
are checked and all five pass.

This is a **recording of a live service** and cannot regenerate byte-identically.
That is stated in the data rather than papered over: `recorded` is a field, the
way `fsllm.contract.Surface` carries the version it was introspected at.
Everything *derived* from it — `listings.json`, `needs.json`, `installs.json` —
does regenerate byte-identically, verified by running the generator twice and
comparing md5s. `--refresh` re-reads both live services and rewrites the two
recordings.

The `server.json` schema itself was read from
`static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json`, which is
the revision 27,721 of the 30,576 listings declare. `description` carries
`maxLength: 100` there, and `ServerDetail` has no property for tools.

### `fsllm.manifest` and `fsllm.discover`

Both new. **No existing module changed.** `discover` imports from `manifest` and
never the reverse, the same direction as `bridge` → `mcp`.

`fsllm.manifest` — `DIALECTS`, `DECISION_FIELDS`, `SLOTS`, `DESCRIPTION_CAP`,
`slots`/`structural`/`universal_gap`, `Listing`/`Package`/`EnvVar`/
`load_listings`, `stem`/`claims`/`Coverage`/`coverage`,
`Statement`/`Divergence`/`drift`, `Floor`/`parse_floor`/`unbounded`/`admits`/
`Breakage`/`keeps_promise`, `Provenance`/`provenance`/`resurrectable`,
`Install`/`load_installs`/`ChannelRow`/`compare_channels`/`cheapest`,
`Rate`/`rate`/`Census`/`load_census`/`tool_filled`.

`fsllm.discover` — `tokens`/`lexical`, `Catalogue`/`Budget`/`budget`,
`Need`/`load_needs`, the `Selector` protocol with `LexicalSelector`,
`KeywordSelector`, `AlwaysAbstain`, `AlwaysPopular`, `Oracle` and
`ModelSelector`, `Outcome`/`SelectorScore`/`score_selector`,
`Collision`/`collisions`/`indistinguishable`, `Ceiling`/`ceiling`.

Tests: `tests/test_manifest.py` (53), `tests/test_discover.py` (39).

## Did Part 17's instruments transfer? Checked, not assumed

Part 20's handoff was explicit that this must be tested rather than presumed,
and that Part 20 itself found one of eight that did not carry. Here the headline
one does not.

| instrument | transfers? |
|---|---|
| `structural` (Part 18) | yes, unchanged |
| `losses` (Part 17) | **no** |
| `Loss` / `Fidelity` | no |
| `invented` | replaced |

`fsllm.contract.losses` subtracts a *derived* contract from an *authored* one,
parameter by parameter. A `server.json` has no parameters, so there is nothing
to subtract — and more importantly, every kind of loss it models is something a
runtime **had** and did not pass on. A runtime cannot invent a capability. A
manifest can: it is a sentence somebody typed.

So one instrument had to be added. `coverage` counts both directions on the
claim as denominator — `overclaimed` is what the prose promises and no tool
delivers, `understated` is what the tools do and the prose never mentions — and
they are two numbers because they cost different things.

What did transfer literally is Part 18's `structural`, and it transferred
because the question is identical: how many of the fields a consumer needs does
this format have a slot for. Part 18 measured a prose delegation at 2 of 9. This
measures four manifest dialects at 6, 5, 4 and 4 of 10, with two fields that no
dialect carries at all.

## The TypeScript decision

Declined, and this is where the previous two handoffs said it should be taken.

`CLAUDE.md` allows TypeScript in two places: MCP servers and the web front end.
Part 20 declined on the grounds that the *wire* is language-neutral and passed
the question here, where a server other people **install** is the subject and
npm distribution is materially different from PyPI's.

Priced, measured, on this machine on 2026-09-11:

- `typescript` 7.0.2 + `@types/node` + a linter: **7 packages, 96 MB**. That is
  larger than the `langgraph` extra (36 wheels, 53 MB) and the `mcp` extra
  (28 wheels, 32 MB) **combined**, and unlike both it is a second toolchain
  rather than a Python extra, so the repo's three exclusion reasons do not even
  apply to it — the cost is a different and larger one.
- `@modelcontextprotocol/sdk` 1.30.0: 97 packages, 29 MB. Note the version:
  **the two official SDKs for one protocol are on different major versions**,
  TypeScript at 1.30 and Python at 2.2.

The decisive argument is not the price. It is that a `.ts` server here would
**measure nothing new**. Everything that differs between the channels is in the
manifest and the install — `bin` versus `[project.scripts]`, `registryType`, the
unit-and-byte tables — and all of it is measured in this part with `npm` and
`uv` at fixture-generation time, with zero `.ts` in the tree. A second
implementation of the same server would add an implementation variable to
comparisons whose point is to hold implementation fixed.

And `make check` is `lint + types + test + grade-solution`, four Python legs
with a pytest grader. TypeScript would either be the only unchecked code in a
repository whose whole discipline is that nothing ships ungraded, or it would
need four new legs to check a translation.

It goes to Stage 6 and the web front end, where it is load-bearing because there
is no Python to translate. `npm` is used here the way Part 17 used five agent
frameworks: **measured in a throwaway directory, and not a dependency**.

## Fixtures

| file | what | source |
|---|---|---|
| `census.json` | registry census | recorded |
| `recorded.json` | upstream manifests | recorded |
| `listings.json` | four catalogues | derived |
| `needs.json` | 55 labelled needs | authored |
| `installs.json` | install costs | measured |

`make_fixtures.py` verifies **24 properties** before writing anything, including
that no dialect has a slot for the interface, that the committed sample
reproduces five population rates, that the artifact digest belongs to exactly one
channel, that every label names a listing in its own catalogue, that the lexical
selector is neither perfect nor worse than the constant that abstains, that the
catalogue contains a tie so the ceiling is below one, and that the two cost
columns name different channels. It regenerates the three derived files
byte-identically.

## Known gaps

- **Nothing here measures whether a listing is truthful.** Nothing in a manifest
  can be checked against a server nobody started. `repository.id` (3.4%) and
  `fileSha256` (3.8%) are the only two fields in any of the four dialects that
  gesture at it. Signing, attestation and the sandbox a consumer ought to
  install into are the shape of an answer, and no source in the pool teaches any
  of them.
- **`ModelSelector` exists and is not in any reported table.** The frontier path
  is wired behind the same seam so the comparison is available, but every number
  in this part is offline and deterministic on purpose, and a model row would
  move with a vendor's checkpoint. Part 09's rule about holding the reader fixed
  and stupid, applied to a selector.
- **`coverage` is lexical**, with a lexical check's domain of validity: it
  cannot tell a capability from a mention of one, and on prose whose nouns
  differ from its tool names it under-counts. `git` and `repository` in our own
  description are context rather than capability and score as over-claims. Part
  11 recorded the general form; here the prose is at most a hundred characters
  long, which makes it sharper both ways.
- **`mcpb` bundles are not built here.** They are counted (1,147, all digested)
  and not produced, because building one needs the `mcpb` toolchain and the
  finding is about the digest field rather than the format.
- **No `mcp publish` run.** The registry's publishing flow needs a GitHub OAuth
  or DNS-verified namespace, which is a live credential and outside what a
  graded, offline exercise can require. The `server.json` this part authors is
  schema-valid against the published 2025-12-11 schema and was never submitted.
- **The census is one day.** Every rate in this part is a claim about
  2026-09-11, stated as such in the data.
