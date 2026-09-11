---
title: "Shipping your own MCP server, skills and plugins"
subtitle: "Part 21 — the surface people choose you from"
---

# The boundary before the boundary

Part 20 took an MCP tool apart at three boundaries. A Python function becomes an
`inputSchema` (**derive**); that schema becomes JSON-RPC frames and comes back
(**transport**); a client turns what it received into a provider tool block
(**adapt**). The middle one is lossless — measured, on six tools, every field
intact — and the two on its ends are not.

Every one of those boundaries happens *after* somebody has installed your
server.

This part is about the one before it. Somebody has to find your server, read
something about it, and decide to run it with their own shell, files and
credentials. That decision is made against a **manifest**: a small file a
catalogue reads. And the manifest is the only surface in this whole stack that
nobody audits, which is odd, because it is the only one a stranger sees.

Three artifacts share that shape. A published MCP server is a package plus a
`server.json`. A Claude Code plugin is a folder plus a `plugin.json`, listed in
somebody's `marketplace.json`. An agent skill is a folder plus a `SKILL.md` with
YAML frontmatter. Different ecosystems, different specs, one job: tell a
stranger enough to decide.

Everything measured here is offline. A manifest is a file and a labelled set is
a file, so none of it needs a model, a key or a token of spend. What it did need
was the official registry, read once on 2026-09-11: **30,576 active published
servers**, which is a population rather than a sample.

# Ten things, and the two nobody carries

Start by writing down what a consumer actually needs. Ten things:

`identity`, `capability`, `interface`, `version`, `provenance`, `launch`,
`credentials`, `reach`, `cost`, `licence` — what it is called, what it is for,
what tools it exposes, which build, whose code, how it starts, which secrets it
wants, what it can touch, what installing it drags in, and what you may do with
it.

Then ask each dialect which of the ten it has a slot for. That is Part 18's
`structural` at a third boundary, and it transfers unchanged, because the
question is the same one: a format's missing slot is not a style complaint, and
no amount of careful writing recovers a field the format has nowhere to put.

| dialect | slots | it omits |
|---|---|---|
| `server.json` | 6/10 | interface, reach |
| `plugin.json` | 5/10 | interface, launch |
| `marketplace.json` | 4/10 | interface, licence |
| `SKILL.md` | 4/10 | interface, version |

Four independent designs. Compute the intersection of what they *do* carry and
subtract, and two fields come back:

```
>>> universal_gap()
('interface', 'cost')
```

**Nobody publishes the interface.** The tool schemas Part 20 spent an entire
part measuring — dropped `items` types, invented `additionalProperties`,
fabricated argument descriptions — are not on this surface at all. They arrive
after `tools/list`, which requires a running server, which requires an install,
which requires the decision this manifest exists to support.

And nobody publishes the cost either. What you are about to put on disk is not a
field in any of the four.

Note what is *not* counted as a slot. `server.json` has `_meta` and `SKILL.md`
has `metadata:`, both open extension points, and a publisher can put anything in
either. That is exactly why they do not count: an extension point means a field
is *unstandardised*, which is the opposite of a slot a consumer can rely on.
Part 20 made the same call about `_meta` and it cut the same way there — a
2026 client can talk to a lax 2025 server precisely because an unknown key is
legal, and never learns its version was ignored.

# A hundred characters

So what *is* on the surface? One free-text field. And its size is a published
decision that differs by an order of magnitude for the same job:

| dialect | description cap |
|---|---|
| `server.json` | 100 |
| `SKILL.md` | 1024 |
| `plugin.json` | none |
| `marketplace.json` | none |

A hundred characters is not a style guide. It is a **prompt budget**, and the
arithmetic is one line. The registry holds 30,576 active servers whose
descriptions average 81 characters. That is 2.5 MB of prose, or about 620,000
tokens, before a single tool schema. Nobody was ever going to hand a model the
whole catalogue.

Which means discovery at registry scale is **retrieval**. Over a corpus whose
documents have a median of **ten content words**. Parts 07 through 11 measured
what retrieval does at various chunk lengths, and Part 10 recorded that a
cross-encoder took the same questions from 0.333 to 1.000 when chunks dropped
from seventy words to twenty-five. Ten words is well past that edge. The entire
retrieval apparatus applies, and the corpus is close to the worst case for it.

# Declared against served

A manifest claims a capability; a server serves tools. Do they agree?

Part 17 already has an instrument for comparing an authored contract with a
delivered one, and Part 20 reused five of its eight unchanged. So the honest
first move — the one Part 20's handoff insisted on — is to *check* whether it
transfers rather than assume it.

It does not, and the reason is structural. `fsllm.contract.losses` subtracts a
derived contract from an authored one, parameter by parameter: a dropped
argument, a widened type, a schema that stopped being closed. Every kind of loss
it knows about is something the deriving runtime *had* and did not pass on. A
runtime cannot invent a capability, only mislay one, so subtraction is the whole
story there.

A `server.json` has no parameters. There is nothing to subtract.

And a manifest can do something a derivation never could: **assert**. It is a
sentence somebody typed, so it can say anything, including things the code does
not do. That needs two directions rather than one, counted on the claim:

```
description: "Search and write notes pinned to
 files and line ranges in a git repository."

6/9 claims served, 3 over, 11 unmentioned
served : file, line, note, pin, range, search
over   : git, repository, write
```

`write` is the row worth reading twice. The description says *write*; the tool
is called `notes_add`. Nothing is missing and nothing is broken — two surfaces
chose different verbs for one thing, and the description is the only bridge a
consumer gets. `git` and `repository` are context rather than capability, which
is this lexical check's domain of validity, stated rather than hidden.

Over-claiming and under-stating are not one number. Over-claiming wastes an
install; under-stating means nobody installs it at all. `fsllm.manifest.coverage`
returns both.

The instrument fires on its author, too. This curriculum's own product would
describe itself as *"Cited answers from your own documents, with a graph arm for
joins"*, and against its four tools that is **1 of 6 claim words served**. Five
of the six words a consumer decides on are backed by nothing. An instrument that
has never fired on you is an assertion.

# The same fact, in two files

The hugging-face skills marketplace lists nine plugins. Each entry carries a
`description`. Each plugin is a folder with a `SKILL.md` that carries a
`description` of its own. Two files, two authors, two repositories — and nothing
that compares them.

Measured: **9 descriptions stated twice, 8 disagree.** And in **8 of 8** of
those, the copy the catalogue shows is the *shorter* one. The thinnest case:

```
marketplace.json ( 74) "Use Brightdata Web MCP to
                        interact with the web and
                        perform various tasks."
SKILL.md         (272) "Search the web, scrape
                        websites, extract structured
                        data from URLs, ..."
```

Does that cost anything? It is measurable, because the same requests can be
scored against both surfaces. Fifteen labelled requests, nine plugins, one
lexical selector, two description sets:

| surface | chars | accuracy | wrong | missed |
|---|---|---|---|---|
| marketplace | 1473 | 0.818 | 1 | 1 |
| SKILL.md | 3063 | 0.818 | 0 | 2 |

**Identical accuracy, different errors.** The catalogue's thin copy sends *"scrape
the product pages off a website"* to the paper-publishing plugin, because its
description of the scraping plugin does not contain the word *scrape*. The
skill's own longer copy routes that one correctly and abstains on two others,
because more prose everywhere raises the runner-up and compresses the margin.

A single rate calls them equivalent. Part 13's two text dialects scored an
identical 0.800 and lost disjoint cases; Part 20's adapters scored 22 present
against 16 and the better-looking one was worse. This is the third time, and the
lesson has not changed: report the errors, not the rate.

# Being found is a classifier

Which brings us to the number everyone actually wants. Given a catalogue and a
request, does the right thing get chosen?

That is a classifier, and it is the **seventh** occurrence of the rule in this
curriculum — after a retrieval gate (09), a judge (11), a router (12), a stop
rule (14), a stuck detector (15) and a relevance grader (19). The discipline is
the same every time: both error rates on the populations they belong to,
constants that bracket the real thing, a kappa rather than an accuracy, and a
ceiling that is not 1.000.

Five outcomes rather than right-and-wrong, because the failures cost different
things. A **miss** — nothing named when something fitted — costs a capability
the user never learns exists. A **wrong** or **spurious** selection costs an
install, and an install is a grant of somebody's shell, files and credentials to
code they have not read. Unlike Parts 09 and 11, neither direction here is the
cheap one.

On eighteen real registry entries plus ours, and twenty-one labelled requests:

| selector | acc | miss | wrong | kappa |
|---|---|---|---|---|
| lexical | 0.667 | 0.312 | 0.000 | +0.615 |
| keyword | 0.333 | 0.875 | 0.000 | +0.143 |
| abstain | 0.238 | 1.000 | 0.000 | +0.000 |
| popular | 0.095 | 0.000 | 0.875 | −0.000 |

`abstain` never names anybody and `popular` always names the top result, which
is not a straw man — it is how most package choices get made. The lexical
selector sits between them, which is the only claim a table without constants
cannot make.

Split by layer and the number moves a long way. The labelled requests come in
two declared layers: `derived` lifts its vocabulary from the listing's own
description, `authored` says what a person would say.

| layer | n | accuracy |
|---|---|---|
| derived | 8 | 1.000 |
| authored | 13 | 0.462 |

Handing a description its own words back scores perfectly. Saying it the way a
user would halves it. Publish the blend — 0.667 — and you have published a
number about neither, which is the rule Part 13 recorded when its two dialects
scored 1.000 derived and 0.800 authored.

# The ceiling the catalogue computes for itself

Part 11 measured a judge against two human readings of one rubric agreeing at
kappa +0.907, rather than against 1.000, because a judge reported at 0.98 has
been tuned on its labels. Here the ceiling needs no annotator at all — it falls
out of the catalogue's own contents.

Two listings whose descriptions are the *same string* cannot be told apart by
any function of a description. So a request whose answer sits in a tied group of
`n` is winnable at best `1/n`, and the ceiling is the mean of that over the
requests. On our nineteen it is **0.952**, from two tied pairs.

That is not a contrivance. Over the whole registry:

- **1,128 of 30,576** active servers share a description verbatim with another.
- **158** of them say the same forty-four characters: *"Small public utility for
  autonomous clients."*
- **22** ship the template's own placeholder, *"Description of my MCP server"*,
  unedited.

One of our two tied pairs spans two *unrelated* namespaces —
`com.aiengineerprofessional/guide-registry` and `guide.mealprep/guide-registry`,
character-for-character identical. Nobody copied anybody; two people described
the same thing the same way. No threshold, no embedding and no reranker can
separate them, and a discovery system reported at 0.98 on a catalogue like this
one has been measured against something other than this catalogue.

# A field is filled when a tool fills it

The registry census answers a second question for free: which fields do
publishers actually populate?

| field | rate over 30,576 |
|---|---|
| repository | 0.771 |
| title | 0.610 |
| credentials | 0.238 |
| `fileSha256` | 0.038 |
| `repository.id` | 0.034 |

Two of those repay a closer look.

`fileSha256` pins the artifact. Its rate is not 3.8% spread thinly — it is
carried by **1,147 of 1,147** bundle packages and by **none** of the other
13,173. One channel, all of it, nothing else. The reason is that the bundler
writes the digest and every other channel would need a human to.

`repository.id` is the forge's immutable identifier, and the schema says in its
own field description why it exists: the id changes when a repository is deleted
and recreated, so a consumer holding the old one can tell that the namespace it
trusted has changed hands. It is on **3.4%**. A listing that links a repository
and omits its id has published the trust anchor's *address* and not the anchor.
Twelve of our nineteen are in exactly that state.

Part 17 put the general shape as *the default is the lossy branch* —
`@tool(parse_docstring=False)` deriving no argument descriptions, one keyword
away, with nothing warning you. This is the same observation from the other end:
a field with no default at all is a field that stays empty. And the one dialect
with a slot for `reach` — `SKILL.md`'s `allowed-tools`, the only place in any of
the four where a manifest can say what it may touch — is filled by **0 of 7**
real skills.

# A promise about somebody else's release schedule

`microsoft/mcp-for-beginners` ships a weather server. Its `pyproject.toml` reads
`dependencies = ["mcp>=1.26.0"]` and its first line of code is
`from mcp.server.fastmcp import FastMCP`.

Install it today and it raises `ModuleNotFoundError`. `mcp` 2.0 renamed
`FastMCP` to `MCPServer`, and `>=1.26.0` admits 2.2.0. Verified by running the
file, not by reading it — and the repository's *other* Python server fails the
same way for the same reason.

That is not an under-specified manifest. A bare lower bound *looks* like care —
it names a minimum, it is not empty — and it is a promise about somebody else's
roadmap that the author is in no position to keep. Worse, the author will never
see it: their environment resolved to something older months ago and still runs.
The failure lands entirely on whoever installs it next.

| specifier | admits 2.2.0 | keeps promise |
|---|---|---|
| `mcp>=1.26.0` | yes | no |
| `mcp>=1.26.0,<2` | no | yes |
| `mcp~=1.26` | no | yes |
| `mcp` | yes | no |

A lock file does not save you here. A lock file pins what *you* resolved; a
library publishes a *range*, and the range is what the next consumer resolves
against.

# The bill, in two columns that disagree

What does installing actually cost? Measured on 2026-09-11 by putting each
package into an empty environment and counting what landed:

| channel | median units | median MB |
|---|---|---|
| npm | 123.0 | 30.0 |
| pypi | 32.5 | 34.0 |

npm ships roughly **3.8x the distributions for fewer bytes**. So "which channel
is lighter" has two answers, and the one you quote is whichever your cost model
happened to count. Part 08 recorded the shape when an index's cost left out its
centroid pass: a decision rule that sorts on one column is a decision about that
column.

And what do publishers actually use? Over 14,320 packages in the registry: npm
8,457, PyPI 3,665, MCP bundles 1,147, OCI 893, NuGet 110, Cargo 48. **npm is
2.3x PyPI.** That is a fact about the distribution channel, not about what the
server is written in — the two get conflated constantly, and the conflation is
worth resisting, because a Python server published to npm is a perfectly
ordinary thing and so is the reverse.

Two more numbers from the same census, because they change what "a published
MCP server" means. **18,523 servers are remote** and only 13,145 are
installable, so most published servers are a URL rather than a package. And
**403 are neither** — listings with no way to reach them at all.

# TypeScript, decided

`CLAUDE.md` allows TypeScript in exactly two places: MCP servers and the web
front end. Part 20 declined it on the grounds that the wire is language-neutral,
and explicitly deferred the decision to this part, where a server other people
*install* is the subject and the npm story is materially different from PyPI's.

Declined again, and this time with the npm channel measured rather than waved
at. Three reasons, in order of weight.

**It would measure nothing new.** Everything that differs between the two
channels is in the manifest and the install: `bin` versus `[project.scripts]`,
`registryType`, the unit-and-byte tables above. All of it is data, and all of it
is measured in this part without a line of TypeScript. A `.ts` server saying the
same frames would add an implementation variable to a comparison whose point is
to hold implementation fixed.

**`make check` is `lint + types + test + grade-solution`, and all four are
Python.** The grader is pytest. TypeScript in the tree would either be the only
unchecked code in a repository whose entire discipline is that nothing ships
ungraded, or it would need four new legs.

**The leg is 96 MB.** Measured: `typescript` 7.0.2 plus `@types/node` plus a
linter is 7 packages and 96 MB — larger than the `langgraph` extra (53 MB) and
the `mcp` extra (32 MB) *combined*, and unlike both it is a second toolchain
rather than a Python extra. Those two were admitted because admitting them makes
a conformance check real. A Node toolchain would make nothing real that is not
already measured here.

So it goes where it is load-bearing rather than decorative: the web front end, in
Stage 6, where TypeScript is not a translation of Python because there is no
Python to translate.

# What to take away

The published surface is where the schema stops.

- **Nothing you learned in Part 20 is on it.** Four manifest dialects, and not
  one has a slot for the interface or the cost.
- **Your whole discovery story is one free-text field**, capped at a hundred
  characters in the registry, and at registry scale it is a retrieval corpus of
  ten-word documents.
- **Being found is a classifier.** Both error rates, constants, a kappa, and a
  ceiling — and the ceiling is not 1.000 because thousands of published servers
  share a description verbatim.
- **Report layers, never the blend.** Handing a description its own words back
  scores 1.000; a person asking scores 0.462.
- **A manifest can assert, so a presence check is not enough.** Over-claiming
  and under-stating are two numbers, and Part 17's `losses` produces neither.
- **Two files stating one fact will diverge, and the copy people see is the
  thin one.** Eight of nine here, and it changes which plugin gets chosen.
- **A bare lower bound is a promise you cannot keep**, and the author is the one
  person who will never see it break.

What is still missing, and honestly so: none of this measures whether a listing
is *truthful*, because nothing in a manifest can be checked against a server
that has not been started. `repository.id` and `fileSha256` are the only two
fields in any of the four dialects that even gesture at it, and they are on 3.4%
and 3.8% of published servers. Signing, attestation and the sandbox a consumer
ought to install into are the shape of an answer, and nothing in the pool
teaches them.
