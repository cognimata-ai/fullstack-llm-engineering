# Part 17 — references, and what we changed

## Sources

Three, all on `CLAUDE.md`'s adapt-freely list. Every licence was re-read from the
repository's own `LICENSE` file at source on **2026-09-11**, not from GitHub
metadata:

| Repo | Licence at source | Used for |
|---|---|---|
| `ed-donner/agents` | MIT | the board, the three tools, the free-path table |
| `Shubhamsaboo/awesome-llm-apps` | Apache-2.0 | the OpenAI Agents SDK shape |
| `rohitg00/ai-engineering-from-scratch` | MIT | the matrix this part answers |

The seven runtimes measured are not adapted from — nothing is copied out of any
of them — but they are imported by the ports under `runtimes/` and by
`fsllm.ports`, so their licences are recorded too, read at source on the same
day:

| Runtime | Version measured | Licence |
|---|---|---|
| `smolagents` | 1.26.0 | Apache-2.0 |
| `openai-agents` | 0.22.2 | MIT |
| `pydantic-ai` | 2.42.0 | MIT |
| `strands-agents[openai]` | 1.55.1 | Apache-2.0 |
| `crewai` | 1.15.21 | MIT |
| `langchain-core` | 1.6.2 | MIT |

### `ed-donner/agents`, `5_agent_frameworks/2_strands_pydantic/`

Read: `board.py`, `strands_worker.py`, `pydantic_worker.py`, `SWAP_AI.md`.

**What we took, and it is the whole starting point.** The same author writes the
same three board tools **twice** — once for Strands with a full Google-style
`Args:` block on every argument, and once for Pydantic AI with the argument
descriptions folded into one summary line. Both files are correct. They differ
because the two runtimes read docstrings differently, and somebody found that
out by trying it.

That observation is this part's experiment: fix the docstring, vary the runtime,
and read back what each one derives.

`board.py` is adapted into `board.py` here. Three changes:

1. **No `rich`.** `show_board` returns plain text, because no artifact in this
   repository may require a dependency to display a result.
2. **The board path is a parameter with a default**, not module state read from
   `BOARD_PATH` at import. The original's design is why both of its workers set
   the environment variable *above* their import block with a comment explaining
   why — a real constraint worth knowing about, and one that does not arise when
   each worker is handed its own board.
3. **`reset_board` creates the parent directory**, so a temporary path works.

`SWAP_AI.md` is the source of `runtimes/README.md`'s free-path table. The ToC
calls those files "the single most valuable" thing in this source and it is
right: the model swap really is one object in one place per runtime, and nobody
else writes it down. Ours covers six runtimes rather than two, and every row was
checked against that runtime's installed API at the pinned version.

**What we did not take.** No worker code was copied. The MCP filesystem server
both workers use needs `npx` and a network, which no artifact here may require,
so the ports use the board tools alone.

### `Shubhamsaboo/awesome-llm-apps`, `ai_agent_framework_crash_course/openai_sdk_crash_course/`

Read: the crash course directory, and `8_handoffs_delegation/basic_handoffs.py`
in full.

**What we took.** The shape of an OpenAI Agents SDK program —
`Agent(name=, instructions=, tools=)` then `await Runner.run(...)` — which
`runtimes/worker_openai_agents.py` follows.

**What we changed, and why.** The source's agents have **no tools at all**. Its
handoffs lesson builds three `Agent`s whose only capability is to speak: the
triage agent's `handoffs=` list creates transfer tools automatically, and no
`@function_tool` appears anywhere in the file. That is the right lesson for
handoffs and it exercises none of the tool path this part measures, so the port
is authored around the shared board tools instead.

### `rohitg00/ai-engineering-from-scratch`, `phases/11-llm-engineering/17-agent-framework-tradeoffs/`

Read: `docs/en.md` and `assets/framework-matrix.svg`.

**What we took.** The question, and two of its framings — that a framework's
core abstraction is "the thing you draw on the whiteboard", and that the last
line of a pre-build checklist should be *if the task is two LLM calls and a
tool, write thirty lines of plain Python*. Both are right and both are quoted
rather than copied.

**What we changed, and it is the reason this part exists.** The lesson is a
feature matrix, and the figure it rests on is four `<circle>` elements at
hand-chosen coordinates on two unlabelled axes. Verified by reading the SVG:
LangGraph sits at `cx="200" cy="120"`, CrewAI at `cx="540" cy="240"`; there are
no gridlines carrying numbers, because there are no numbers.

Its own exercise 1 asks the reader to "report token cost per run and lines of
code" for two implementations. The lesson reports neither. Its cost section
gives an ordering — *"Agno ≈ LangGraph < CrewAI ≈ AutoGen"* — prefixed with
"rough" and unattached to a measurement. Its checklist says *"every framework is
another dependency"* and does not say what one costs.

So Part 17 answers the questions that lesson raises and does not measure:

- **What a framework is another dependency of**: `data/footprint.json`, from
  `uv`'s own resolution and the bytes on disk afterwards. 352 wheels and 907 MB
  for five, one of them bringing an ONNX inference runtime and a vector
  database.
- **What the overhead actually is, per call**: `prefix_chars`. The identical
  three functions cost 887 to 1,281 characters of tool block depending on the
  runtime, paid on every step of a conversation a loop re-sends in full.
- **And the column the matrix has no cell for**: what each runtime does to your
  tool contract on the way out.

**Not taken.** No code, and no figure. The SVG is discussed and not reproduced.

## What we author, and why

The ToC says: *"(1) smolagents. There is no current, runnable smolagents code
anywhere in the pool: `huggingface/smol-course` `v1/8_agents/notebooks/agents.ipynb`
is legacy and still on the deprecated `HfApiModel`, `huggingface/agents-course`
has prose with Colab links, and WenyuChiou's CodeAct example is…"* (truncated at
source).

Confirmed, and `runtimes/worker_smolagents.py` is authored here against
smolagents 1.26.0. `datawhalechina/hello-agents` is CC BY-NC-SA and is on
`CLAUDE.md`'s avoid-entirely list, so nothing was read from it.

Beyond that we authored both library modules, and the reason is the one the last
four parts each found in a different costume: **the checkable thing here is
arithmetic, and no framework exposes it.**

- `src/fsllm/contract.py` — the runtime-independent half. `Contract`/`Param`,
  `losses`/`fidelity`/`dropped`/`leaks`/`invented`/`portable`, `on_incomplete`,
  `handling`/`on_failure`/`actionable`, `accounting`/`absent`, `Bound`/
  `bounds_a_resource`, `prefix_chars`.
- `src/fsllm/ports.py` — the bridge. `PROBE_TOOLS` (the stimulus), `available`/
  `version`/`derive`/`probe_argument`/`surface_of`/`verify_bound`, `Observation`
  with `save`/`load`, and `compare`/`Report`.

## The dependency decision

**None of the five is a dependency, and none is an extra.**

Part 16 admitted `langgraph` after measuring it, because only one of
`CLAUDE.md`'s three exclusion reasons applied — 36 wheels, 53 MB, pure Python,
no inference runtime — and admitting it was the *point*, since
`tests/test_lg.py` then re-runs the conformance check against the installed
library on every push.

Measured the same way, this part's five give the opposite answer:

| Runtime | Wheels | MB | Inference runtime |
|---|---|---|---|
| `openai-agents` | 38 | 44 | — |
| `smolagents` | 27 | 48 | — |
| `strands-agents[openai]` | 54 | 66 | — |
| `pydantic-ai` | 99 | 95 | — |
| `crewai` | 134 | 654 | chromadb, onnxruntime, tokenizers |

Two of the three reasons apply: `crewai` brings an inference runtime and a
vector database, and CI runs `uv sync --all-extras`, which makes an extra
non-optional where it matters. Nine hundred megabytes on every CI run to measure
something that does not change between runs is not a trade worth making.

So the arrangement is `fsllm.lg`'s shape one level up: adapters behind
`available()`, and a generator that installs each runtime into a **throwaway**
environment at a pinned version, runs `fsllm.ports.probe` inside it, and commits
what came back. `uv run --with <pin>` is the same mechanism for the ports under
`runtimes/`.

**One row is not a recording.** `langchain_core` arrives with the Part 16 extra,
so `tests/test_ports.py` re-derives it live on every push and a LangChain
release that changes what `@tool` makes of a docstring fails this build. Seven
rows recorded, one checked; the asymmetry is reported rather than smoothed over.

**The graded exercise touches none of them.** It is scored against
`data/contracts.json`, the same rule as everywhere else: *a recording makes a
measurement reproducible; it does not make a product.*

## Fixtures

`data/make_fixtures.py` verifies **twenty-one properties** before writing and
regenerates byte-identically (md5 checked).

| File | Source | Holds |
|---|---|---|
| `contracts.json` | recorded | eight runtimes' derivations |
| `facts.json` | recorded | version-level facts |
| `footprint.json` | recorded | `uv`'s resolution, and the bytes |

`load_observations` refuses a file that does not declare `source: recorded`, the
rule Part 10 set for rewrites and Part 11 for judgments. Here it does a second
job: a file recorded from eight frameworks and a file somebody wrote to make a
table tidy are the same bytes, and only one of them is evidence.

The properties, grouped:

1. Every runtime derived all three tools.
2. The authored contract matches the docstrings it claims to read.
3. The instrument scores the authored contract as lossless.
4. At least one runtime executes the body with a forbidden argument, and (5) it
   published the type it does not enforce.
6. Executed, raised and returned all occur.
7. Raises, drops and invents all occur, and (8) the inventing one wrote
   descriptions nobody asked for.
9. At least one runtime leaks a docstring section; the ones leaking the `Args:`
   block dropped both descriptions, the one leaking only `Returns:` dropped
   none, and both cases exist.
10. LangChain's default loses strictly more than `parse_docstring=True`.
11. The same three tools cost measurably different prefixes.
12. A failing tool reaches the model on some runtimes and not others, and (13)
    the baseline returns it as data.
14. Some runtimes bound a resource and some bound occasions.
15. The gate-before-the-call invariant is rare rather than standard.
16. Some record fields are absent from *every* runtime.
17. Ours records all nine and at least one runtime does not.
18. The heaviest install is the one shipping an inference runtime.

Plus `verify_bound` for every row, which checks that the authored bound
classification names a knob the installed runtime actually has. The
classification is authored and declared; the knob's existence is measured.

## Measurements this part is standing on

Every one taken by running the pinned versions. No model produced any of it.

- **The same three functions become eight different contracts.** Three keep the
  summary, two rewrap it, two paste the whole docstring in.
- **Two runtimes score the same and lose different things.** smolagents and
  strands both 20/23; one ships an open schema, the other an open schema and a
  leak.
- **Five of eight leave `additionalProperties` open.** The commonest loss in the
  table, and the quietest.
- **`@tool`'s `parse_docstring` defaults to `False`**, which pastes the raw
  docstring into the description and derives no argument descriptions at all:
  16/23 against 20/23 one keyword away.
- **Delete the `Args:` block and three things happen.** Two runtimes raise, five
  drop, and Strands writes `"Parameter goal_id"` — present, useless, and passing
  any check for presence.
- **smolagents executes the body with `goal_id="one"`** against its own derived
  schema saying `integer`.
- **Three runtimes return a rejected argument as data, and one of the three does
  not name the argument.** The OpenAI SDK's default error function says
  `"Invalid JSON input for tool plan_steps"`.
- **`tool_errors`, `parse_errors` and `repeats` are absent from all seven**
  third-party runtimes. `langchain` reaches 0 of 9; the best, pydantic-ai,
  reaches 5.
- **Two third-party runtimes bound a resource.** Pydantic AI's `UsageLimits`
  carries `cost_limit` and `count_tokens_before_request`; Strands' docstring
  says caps are checked at the top of each iteration, so the breaching request
  is already paid for.
- **The prefix spread is 1.44x** for the identical three functions, and
  relocating the descriptions costs more than dropping them saves: crewai 1,108
  against the baseline's 974.

## Two bugs the generator caught, kept as regressions

Both were in the *measuring* code rather than in the thing measured, which is
what the refuse-to-write rule is for. Part 16 had the same experience twice.

**`functools.wraps`, and why it is load-bearing.** `probe_argument` wraps the
tool function in a counter so `body_ran` can be recorded. The first version
copied `__name__`, `__doc__` and `__annotations__` by hand. Every runtime here
builds its argument model from `inspect.signature`, which follows `__wrapped__`
and does not read `__annotations__` — so the hand-copied wrapper presented
`(*args, **kwargs)`, every runtime derived an **empty** schema from it, and
every one of them accepted the forbidden argument. The measurement reported that
three runtimes do no validation. They all do.
`tests/test_ports.py::test_the_probe_wrapper_does_not_hide_the_signature` is the
regression.

**A field list is not a surface.** `surface_of` read `__dataclass_fields__`,
which excludes computed properties and methods. Part 13's `AgentRun` carries
`tool_errors`, `parse_errors` and `repeats` as properties, and Pydantic AI hands
you usage through `result.usage()`; a field list said all five were missing.
*How* a value is reached is not the question `accounting` asks. `_public` now
takes the union of `dir()` and the field sets.

A third came from the exercise's own unit test rather than the generator: a test
asserting that a leaked docstring costs more prefix than a sentence failed,
because the contract it built also dropped the parameter descriptions and
dropping two saves more than pasting one costs. One variable at a time; whether
the trade nets out on the real recordings is a separate question, and
`test_relocating_the_descriptions_costs_more_than_dropping_them_saves` answers
it.

## Known gaps

Stated rather than papered over.

- **No model produced any of this.** Deliberate — it is the part a checkpoint
  cannot move — but nothing here says which runtime a model behaves better *in*.
  That needs the same task, the same model and enough runs for an interval, and
  it would have to be re-run on every vendor release.
- **The five ports under `runtimes/` are not run in CI.** Each was written
  against its runtime's installed API at the pinned version and each import,
  class name and keyword was checked there, but "this file produces a good
  board against a live model" is a claim this repository does not make.
- **Three runtimes have whole abstractions this ignores.** CrewAI's crews and
  processes, the OpenAI SDK's handoffs and sessions, Strands' hooks and session
  managers. Those are the topology columns; the argument is that they are the
  ones you could write, not that they are worthless.
- **Two named runtimes are not ported.** AutoGen (11 wheels, 30 MB) and Agno (31
  wheels, 48 MB) appear in `rohitg00`'s four and were measured for footprint
  only. Five ports at twelve hours was the budget.
- **smolagents does not emit JSON Schema.** It emits its own `inputs` dict,
  which its prompt template renders into text. Normalised here and flagged
  `schema_native: false`; what reaches the model there is one layer past what
  this part reads.
- **`BOUNDS` is authored.** `verify_bound` checks the knob exists; the
  classification of what it counts is a person's reading of each runtime's own
  documentation. Two declared layers, as everywhere else.
- **The `ALIASES` table is authored too**, and a runtime that named a field
  something not in it would be reported absent when it is present. The remedy is
  the same as Part 16's: `accounting` computes rather than asserts, so adding
  the name fixes the table.
- **The footprint numbers include transitive pins at one moment.** A resolver
  run next month may choose different versions; the pins in `PINS` fix the top
  level only.
