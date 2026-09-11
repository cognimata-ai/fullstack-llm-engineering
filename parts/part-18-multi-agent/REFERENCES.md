# References — Part 18

What this part adapted, what it re-implemented, and what it deliberately did not
build. Licences were read from each repository's own `LICENSE` file at source on
**2026-09-11**, not from GitHub metadata.

## Sources

| Source | Files read | Licence | Verified |
|---|---|---|---|
| `ed-donner/agents` | `2_openai/deep_research/{research_manager,planner_agent,search_agent}.py` | MIT | 2026-09-11, at source |
| `bryanyzhu/agentic-ai-system-course` | `course/10-multi-agent-delegation.md` | MIT | 2026-09-11, at source |
| `NirDiamant/Agent_Memory_Techniques` | `all_techniques/22_multi_agent_shared_memory/multi_agent_shared_memory.ipynb` | Apache-2.0 | 2026-09-11, at source |

All three are on `CLAUDE.md`'s adapt-freely list. The `NirDiamant` entry is the
one to be careful with: `Agent_Memory_Techniques` is the **only** repository of
that author's set that is permissive. `RAG_Techniques`, `GenAI_Agents`,
`agents-towards-production` and `Prompt_Engineering` carry a custom
non-commercial licence and are reference-only. The path was checked before
anything was read.

### `ed-donner/agents` — what was taken

**The prose dialect, faithfully.** `fsllm.handoff.render(..., dialect="prose")`
reproduces `research_manager.search`:

```python
input_message = f"Search term: {item.query}\nReason for searching: {item.reason}"
result = await Runner.run(search_agent, input_message)
```

It is reproduced rather than paraphrased because the measurement is *of that
shape*. The planner returns a typed `WebSearchItem(reason, query)`; the manager
flattens it; `search_agent`'s instructions open *"Given a search term"*, so the
`reason` field has no consumer at all. We report that as a **structural** loss —
the dialect has two slots and the intent has nine fields — rather than as a
defect in a good repository, and `fsllm.handoff.structural` is the function that
makes the distinction checkable.

**The pipeline topology.** `fsllm.team.Pipeline` is `ResearchManager`'s shape:
plan, fan out, write, with the sequence in Python rather than in a model. Three
changes:

* **Every stage is a bounded loop rather than a bare `Runner.run`.** The source's
  stages are single model calls; ours are `fsllm.agent.BaseLoop` runs with a
  `Limits`, so a stage that needs two tool calls can make them and a stage that
  runs away is stopped.
* **The packet is a value, not an f-string.** `Packet` carries the nine fields;
  the dialect decides what survives. That is what makes the loss measurable.
* **`asyncio.gather` is not reproduced.** The source fans out concurrently and
  this runs its members in order. Nothing measured here is affected — the token
  and call arithmetic is identical — and bounding a fan-out *in flight* is still
  the gap Part 15 left open. Recorded below.

`board.py` was **not** re-adapted: it already exists at
`parts/part-17-framework-landscape/board.py`, adapted from
`5_agent_frameworks/2_strands_pydantic/board.py` and recorded in
`THIRD_PARTY_NOTICES.md` under Part 17. Part 18's `Blackboard` uses the same
coordination idea and does not import the file, because its members exchange
postings in memory rather than through SQLite.

### `bryanyzhu/agentic-ai-system-course` — what was taken

**The `DelegationPacket` field list**, as `fsllm.handoff.PACKET_FIELDS` and the
nine fields of `Packet`. The source writes it as a TypeScript type; ours is a
frozen dataclass in the source's field order. **The result contract** is the same
idea one field along: `Packet.returns` is `tuple[fsllm.contract.Param, ...]` and
`Packet.result_contract()` hands it to Part 17's `Contract` with no adapter.

**The three subagent failure classes** — recoverable, permanent, silent — became
`fsllm.handoff.classify_return`, with one deliberate change. The source's third
class is `silent`: the output validates and the answer is wrong. Ours returns
`"unknown"` instead, because naming it `silent` would claim the function detects
it. It does not and it cannot: a well-shaped wrong answer and a well-shaped right
one are the same object to every check in the module. Catching it needs a
verifier with independent access to the evidence, which is an argument
`classify_return` deliberately does not take.

**What we measured that the source states.** Two of its claims are quantitative
and unpriced anywhere in the pool, and both are now arithmetic here:

* *"Unstructured outputs force the parent to call the model again to interpret
  them — a second hidden cost on every delegation."* → `needs_interpreting`, and
  the `interpretation` column of `context_tax`.
* *"The cheapest improvement most teams skip: ask whether each delegation is
  replacing a tool call that would have been cheaper."* → the whole of
  `fsllm.team.earns_its_keep`, against a `Solo` baseline the pool does not build.

`tighter()` is its *"tighten the tool list"* rule as a check, in the place Part
04's capstone already lints tools.

### `NirDiamant/Agent_Memory_Techniques` — what was taken

`SharedMemoryPool` was read for the **coordination mechanism** and not for memory
design; memory is Stage 4's subject (Parts 20–23) and this part does not
anticipate it. Two ideas carried across:

* **Read scoping.** The source's `AccessControl` grants per-agent, per-namespace
  permissions. `fsllm.team.Blackboard.reads` is the same idea reduced to what
  this part needs: which members' postings each member may read. It is what
  bounds the quadratic — a member scoped to two namespaces reads two, not *p*.
* **A member never reads its own postings.** The source's
  `read_all_accessible` returns a namespace; ours filters the author out, because
  a member re-reading its own last answer is a repeat that means nothing.

Not carried across: versioning, the CAS `expected_version` path, the audit log
and `threading.Lock`. `Blackboard` runs its members in order in one thread, so
there is no race to resolve. The source is right that a blackboard without
locking is a race condition pretending to be a coordination pattern; the honest
statement here is that **we avoided the race by not running in parallel**, which
is a smaller claim than solving it. Recorded as a gap below.

## Written here

Everything in `src/fsllm/handoff.py` and `src/fsllm/team.py` is authored for this
repository. Nothing in either file is a translation of source code from any
repository in the pool.

The ideas that came from elsewhere in *this* curriculum, so the lineage is
visible rather than rediscovered:

| Here | Came from |
|---|---|
| `round_trip` / `survives` on a packet | Part 13's `fsllm.react.round_trip` on a tool grammar |
| `Loss` / `Fidelity` records | Part 17's `fsllm.contract`, reused rather than paralleled |
| `script_for` taking the received packet | Part 14's rule that a fixture may not contradict its mechanism |
| `TeamLedger` refusing to average across `tools` | Part 14's `Row.tools` |
| `visibility` computing rather than asserting | Part 16's `pregel.accounting`, Part 17's `contract.accounting` |
| `stuck_member` returning the earliest member | Part 09's blame-the-earliest-stage |
| token-boundary name matching in `_route` | Part 09's `fact_in` |
| a routing failure returning nobody | Part 12's partial graph reporting nothing |
| `classify_return` | Part 15's `classify_fault` |
| `earns_its_keep` | Part 06's `ingest.earns_its_keep` |
| `compare_topologies` returning an interval | Part 07's *a difference without an interval is not a result* |

One column is new to this part and has no ancestor: **`bound`**, and the finding
that *"the same bound"* is ambiguous for a team because `max_steps` is a per-loop
setting and a team is several loops.

## Changes to existing modules

`src/fsllm/agent.py` gained one method, `ToolRegistry.subset(names)`, which
returns a registry holding only the named tools and raises on a name it does not
hold. It is what a specialist's allowlist is, and putting it on the registry
rather than in `fsllm.team` means the refusal happens at construction. Nothing
else in `src/fsllm/` changed; `import fsllm` still pulls in neither new module.

## Fixtures

`data/make_fixtures.py` writes four files and verifies **eight properties** before
writing any of them. Regeneration is byte-identical, checked twice.

| File | Layer | What it is |
|---|---|---|
| `supply.json` | derived | Supplier lead times and certifications, read out of Part 12's bridge documents |
| `tasks.json` | derived + authored | Five support-triage tasks generated from the corpus, three written |
| `behaviours.json` | authored | One model behaviour per task, rendered per topology |
| `packets.json` | derived + authored | Four packets the topologies build, six written to be awkward |

The properties, in the order the generator checks them: every supplier a task
names has terms in the corpus after the one normalisation the documents need;
every gold is produced by running the real tool rather than typed; every join
task genuinely needs two tools; every behaviour's calls name registered tools;
every behaviour reaches its gold through the solo loop; every behaviour's plan
names the members it delegates to; every member a behaviour names is a member of
the team; and `prose` loses at least one field on every packet carrying more than
a role and an objective.

That last one is the chapter's structural claim, checked rather than asserted.
The `collision` column is what makes it precise: a packet carrying only the two
fields prose *has* must survive prose **unless the row declares a collision**, and
`p-multiline-objective` is the row that separates the two cases.

## Known gaps

Stated rather than smoothed over.

* **No model produced any of this.** The accuracy column is a fact about
  `behaviours.json` and the chapter says so three times. What this part cannot
  tell you is whether a real supervisor *routes* well — `Delegated._route` matches
  names in the supervisor's reply, and on the offline path the coordinator names
  nobody, which the capstone reports as a routing failure rather than hiding.
* **Nothing here runs members in parallel.** `Pipeline` and `Blackboard` run in
  order in one thread. The token and call arithmetic is unaffected, and wall
  clock is not measured for that reason. Bounding a fan-out *in flight* is still
  the gap Part 15 left open and Part 18 has narrowed rather than closed.
* **`depth` is carried and never exercised.** `Packet.depth` crosses the boundary
  and `losses` reports when it does not, but no topology here spawns a subagent
  from a subagent, so `assertCanSpawnChild` has nothing to guard. Depth-1 is the
  source's own default and it is what these four shapes are.
* **Eight tasks.** `compare_topologies` returns an interval and the interval
  shrugs at everything, which is the correct behaviour and is why the weight of
  the part is on the arithmetic. It is not enough to separate two topologies on
  accuracy and nothing here claims otherwise.
* **Wall clock is not in the ledger.** The ToC's brief names latency. A scripted
  model returns instantly, so a latency column here would measure the fixture.
  What *is* measurable offline is the call count and the prompt order, and a
  sequential team's latency is the sum of its members' — which the call column
  already gives you.
* **The `reads` scope is not exercised by the shipped team.** `Blackboard`
  accepts it and the tests cover it, but the four specialists in the worked
  example all read everything, which is the quadratic. Scoping them would make
  the demonstration cheaper and less honest.
* **One normalisation is hard-coded as data.** `Meridian Components Ltd` in the
  catalogue and `Meridian Components` in the supplier terms are the same company
  written twice by two hands. `supply.json` carries the mapping so the tool and
  the generator cannot disagree. Part 12 measured what a false merge costs and
  this is a merge we performed deliberately, with the evidence in the file.
