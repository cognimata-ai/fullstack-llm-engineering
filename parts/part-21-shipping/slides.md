% Part 21 — Shipping your own MCP server, skills and plugins
% Fullstack LLM Engineering

# The boundary before the boundary

## Part 20 measured three boundaries

```
derive     a function -> an inputSchema
transport  JSON-RPC frames, both ways
adapt      a client -> a tool block

```

- the middle one is lossless; the ends are not
- every one of them happens **after** the install
- somebody had to decide to install it first

::: notes
Part 20's control was establishing that the wire keeps everything. Without it,
"MCP loses your schema" and "your client loses your schema" are one sentence.
:::

## Three artifacts, one shape

```
server.json      a package + a manifest
plugin.json      a folder  + a manifest
SKILL.md         a folder  + frontmatter

```

- a stranger reads the manifest and grants you their shell
- different ecosystems, different specs, one job
- nobody audits this surface

## Ten things a consumer needs

```
identity     capability   interface
version      provenance   launch
credentials  reach        cost
licence

```

- Part 18's `structural`, at a third boundary
- a missing slot is not a style complaint
- no careful writing recovers a field with no slot

# What four dialects omit

## The gap

| dialect | slots |
|---|---|
| `server.json` | 6/10 |
| `plugin.json` | 5/10 |
| `marketplace.json` | 4/10 |
| `SKILL.md` | 4/10 |

::: notes
Four independent designs. The interesting column is the intersection, not any
single row.
:::

## Nobody carries two of them

```
>>> universal_gap()
('interface', 'cost')

```

- the tool list is not on the discovery surface
- neither is what installing it will drag in
- `_meta` is an extension point, not a slot

## A hundred characters

| dialect | description cap |
|---|---|
| `server.json` | 100 |
| `SKILL.md` | 1024 |
| `plugin.json` | none |

::: notes
Tenfold spread for the same decision. The cap is a capacity decision, not a
style rule.
:::

## The cap is a prompt budget

```
30,576 servers x 81 chars
  = 2.5 MB = ~620,000 tokens

```

- nobody hands a model the whole catalogue
- so discovery at scale is **retrieval**
- over documents of ~10 content words
- shorter than any chunk Parts 07-11 measured

# Declared against served

## Part 17's `losses` does not transfer

```
losses(authored, derived)
  -> what a runtime HAD and dropped

```

- a runtime cannot invent a capability
- a `server.json` has no parameters to subtract
- Part 20 checked 8 instruments; 1 failed
- here it is the headline one

## A manifest can assert

```
"Search and write notes pinned to
 files and line ranges in a git repo"

6/9 served, 3 over, 11 unmentioned
over: git, repository, write

```

- `write` in the prose; `notes_add` in the tool
- over-claiming wastes an install
- under-stating means nobody installs it

## It fires on its author first

```
"Cited answers from your own
 documents, with a graph arm"

1 of 6 claim words served

```

- five of six words backed by nothing
- an instrument that never fired is an assertion

# Drift

## Nine plugins, described twice

```
marketplace.json  ( 74 chars)
SKILL.md          (272 chars)

```

- 9 facts stated twice, **8 disagree**
- the catalogue's copy is shorter in **8 of 8**
- two files, two authors, two repositories
- nothing compares them, and nothing can

## What the thin copy costs

| surface | acc | wrong | missed |
|---|---|---|---|
| marketplace | 0.818 | 1 | 1 |
| `SKILL.md` | 0.818 | 0 | 2 |

::: notes
"Scrape the product pages" goes to the paper-publishing plugin, because the
catalogue's description of the scraping plugin never says "scrape".
:::

## Identical rate, different errors

- third time: Part 13's dialects, Part 20's adapters
- one sends a request to the wrong plugin
- the other sends two nowhere
- a single rate calls them equivalent

# Being found is a classifier

## Seventh occurrence

```
09 gate  11 judge  12 router
14 stop  15 stuck  19 grader
21 selection

```

- both error rates, on their own populations
- constants that bracket the real thing
- kappa, not accuracy
- a ceiling that is not 1.000

## Neither direction is cheap

```
missed    a capability never found
wrong     an install you regret
spurious  an install you regret

```

- an install grants shell, files, credentials
- unlike 09 and 11, there is no cheap direction

## The table

| selector | acc | miss | wrong |
|---|---|---|---|
| lexical | 0.667 | 0.312 | 0.000 |
| keyword | 0.333 | 0.875 | 0.000 |
| abstain | 0.238 | 1.000 | 0.000 |
| popular | 0.095 | 0.000 | 0.875 |

## Report layers, never the blend

| layer | n | accuracy |
|---|---|---|
| derived | 8 | 1.000 |
| authored | 13 | 0.462 |

::: notes
Derived hands the description its own words back. Publish 0.667 and you have
published a number about neither layer.
:::

## The catalogue sets its own ceiling

```
1,128 / 30,576 share a description
  158 say the same 44 characters
   22 ship "Description of my MCP server"

```

- no function of a string prefers one of two identical strings
- our nineteen listings: ceiling **0.952**
- one tied pair spans two unrelated namespaces

# What publishers actually do

## A field is filled when a tool fills it

| field | rate |
|---|---|
| repository | 0.771 |
| title | 0.610 |
| `fileSha256` | 0.038 |
| `repository.id` | 0.034 |

::: notes
30,576 active servers, read once. Wilson intervals, because several of these
are near zero.
:::

## The digest belongs to one channel

```
fileSha256: 1147 / 1147 bundles
            0 / 13,173 everything else

```

- the bundler writes it; a human would have to
- `repository.id` exists to detect a repo changing hands
- it is on 3.4%
- `allowed-tools` is filled by 0 of 7 real skills

## A promise you cannot keep

| specifier | keeps it |
|---|---|
| `mcp>=1.26.0` | no |
| `mcp>=1.26.0,<2` | yes |
| `mcp~=1.26` | yes |
| `mcp` | no |

::: notes
Microsoft's own weather server. `>=1.26.0` admits 2.2.0, where
`mcp.server.fastmcp` no longer exists. Verified by running it.
:::

## The author never sees it

- a bare lower bound looks like care
- their environment resolved months ago
- a lock file pins what *you* resolved
- a library publishes a **range**

## The bill has two columns

| channel | units | MB |
|---|---|---|
| npm | 123.0 | 30.0 |
| pypi | 32.5 | 34.0 |

::: notes
npm ships 3.8x the distributions for fewer bytes. Which channel is lighter
depends on which column your cost model counts.
:::

## What publishers actually pick

```
npm   8,457   59.1%
pypi  3,665   25.6%
mcpb  1,147    8.0%

```

- npm is 2.3x PyPI as a **channel**
- that is not a claim about the language
- 18,523 are remote; 403 are neither

# Decisions and takeaways

## TypeScript, decided

```
tsc + @types/node + linter
  = 7 packages, 96 MB

```

- larger than `langgraph` + `mcp` combined
- `make check` is four Python legs
- the npm/PyPI difference is **manifest data**
- cash it in Stage 6, where it is load-bearing

## Take away

- the published surface is where the schema stops
- your discovery story is one capped free-text field
- being found is a classifier with a measurable ceiling
- a manifest can assert, so presence is not enough
- two files stating one fact will diverge
- a bare lower bound is somebody else's roadmap

::: notes
What is still missing: nothing in a manifest can be checked against a server
nobody started. Signing and attestation are the shape of an answer, and no
source in the pool teaches them.
:::
