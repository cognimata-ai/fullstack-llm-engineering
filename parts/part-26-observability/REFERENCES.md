# References — Part 26

## What we adapted, and what we changed

All five sources are on this repository's adapt-freely list and **all five were
re-verified at source on 2026-09-12** by reading each repository's own `LICENSE`
file on `main`:

| repository | licence | holder |
|---|---|---|
| `ed-donner/agents` | MIT | Ed Donner |
| `huggingface/agents-course` | Apache-2.0 | — |
| `bryanyzhu/agentic-ai-system-course` | MIT | Yi Zhu |
| `oxbshw/LLM-Agents-Ecosystem-Handbook` | MIT | oxbshw |
| `jamwithai/production-agentic-rag-course` | MIT | Jam With AI |

### `oxbshw/LLM-Agents-Ecosystem-Handbook` — MIT

Read: `observability/tracing.md`, `observability/spans.md`.

**This is the source the ToC calls out, and the specification is good.** Two
tables — what to capture per run and per span — a seven-category naming grammar,
a sampling policy, a redaction rule and a cardinality rule. `fsllm.trace` is the
implementation.

What we changed, and why:

- **`CATEGORIES` is the published seven and `well_named` takes it as an
  argument.** The same repository's own illustrated span tree breaks its own
  grammar on two of nine spans: `run` and `plan` sit at the top with no category
  at all. And `bryanyzhu`, one repository away, names its root `agent.run` and
  its delegations `subagent.run`, using two categories this table does not have.
  A naming convention nobody can run is a convention that holds until the second
  person writes a span.
- **`shape` is the alarm the other source asks for.** `bryanyzhu` names the
  failure (*"flat pile of disconnected spans"*) and says to alarm on orphan-span
  rate and one root per run; oxbshw supplies `parent_id` as the field that makes
  it possible. Neither implements it. The one thing we had to decide is that a
  **root** and an **orphan** are different failures with different fixes.
- **`cardinality` reports every key and calls nothing a violation.** The
  published rule is about *where* a value goes: an unbounded `run_id` attribute
  is correct and an unbounded span *name* is the explosion. The obvious test —
  distinct values over traces — is wrong, and getting it wrong was our first
  implementation: two names over two traces is a ratio of one, so it reported a
  perfectly bounded corpus as unbounded. The test is whether **any** value was
  seen in more than one trace.
- **`CANARY` and `leaks` implement the remedy `bryanyzhu` prescribes and nobody
  runs.** Four places a string can hide in a span, because a redactor that walks
  `attributes` is the one everybody writes.
- **Sampling is scored rather than recommended.** The policy is good advice and
  `retained` prices it against a labelled set; see the findings below.

Nothing was copied. The category list, the attribute list and the sampling
percentages are theirs and are attributed in place.

### `bryanyzhu/agentic-ai-system-course` — MIT

Read: `course/16-observability.md`.

Adapted: the four-pillar framing, the correlation-id chain, the metrics catalog's
shape, the sampling policy, the redaction-at-the-boundary rule, the
critical/high-value/optional split, and the `gen_ai.*` attribute table.

Changed, and this is a finding rather than a preference: **the attribute table is
read from the package rather than quoted.** Measured against
`opentelemetry-semantic-conventions` 0.65b0, two of the names in it do not exist
— see the findings. The chapter is TypeScript and this repository is Python, so
nothing could have been copied in any case; what was adapted is the argument.

Not adapted: the eval half of that chapter. Parts 11, 24 and 25 own it, and its
`traces become a regression dataset` loop is Part 25's `Release`/`score_gate`
already built.

### `ed-donner/agents` — MIT

Read: `2_openai/community_contributions/deep_research_with_opentelemetry/`
(`README.md`, `deep_research.py`, `otel-collector-config.yaml`,
`docker-compose.yaml`).

**The only working OpenTelemetry wiring in the pool**, and it is worth reading
for what it teaches about the shape of the problem: the application contributes
**one** hand-made span (`with tracer.start_as_current_span("deep-research")`) and
everything else comes from automatic instrumentation. That is the correct
minimum, and it is also why the tree in that example has no `agent.step` level:
the span tree a framework gives you is the tree *the framework's own call graph
has*, not the one your loop has.

Adapted: the collector-plus-Jaeger topology and the decision to treat OTLP as the
boundary rather than a vendor SDK. Its `docker-compose.yaml` is four services
and forty lines; this part ships no compose file, because nothing here needs a
collector — see *Not used* below.

Three things we measured about it and changed:

- **The install line costs 3.25x what it needs to.** The README says
  `uv add opentelemetry-distro opentelemetry-exporter-otlp` and
  `OTEL_EXPORTER_OTLP_PROTOCOL=grpc`. Measured in throwaway virtual
  environments: `opentelemetry-sdk` plus the gRPC-capable meta-package is **17
  wheels and 26 MB**, of which `grpcio` alone is 17 MB;
  `opentelemetry-exporter-otlp-proto-http` is **14 wheels and 8 MB**. The
  connection is to localhost. This repository's extra pins the HTTP one.
- **The README and the code disagree about one call.** The README shows
  `openlit.init()`; `deep_research.py` calls
  `openlit.init(tracer=tracer, meter=meter, event_logger=logger_provider)`. Part
  21's `drift` is the instrument for that shape and it is not re-run here.
- **The collector's `logs` and `metrics` pipelines export to `debug` only.**
  Traces go to Jaeger; the other two go to the collector's own stdout. The README
  then shows prompt and completion text in the Jaeger UI, which arrives there as
  span *events* rather than through either of those pipelines. Worth knowing
  before copying the config.

Also unpinned: `otel/opentelemetry-collector-contrib` and
`jaegertracing/all-in-one:latest` carry no tag and no digest. Part 21's rule
about a bare lower bound, one notch worse.

### `huggingface/agents-course` — Apache-2.0

Read: `units/en/bonus-unit2/what-is-agent-observability-and-evaluation.mdx` and
`units/en/bonus-unit2/monitoring-and-evaluating-agents-notebook.mdx`.

Adapted: **the six-metric list**, which is `fsllm.rootcause.PANELS` verbatim as a
list of names. It is a good list and putting it in the code as data is what lets
a wrong answer be run past it — which is this part's second finding.

Changed: nothing about the list; everything about the conclusion. The unit is a
tour of what a hosted dashboard shows, and the measurement it never makes is how
many of those six a wrong answer moves.

Two defects noted and not copied:

- `run_smolagent` wraps an entire agent run in
  `start_as_current_generation(name="qna-llm-call")`. A *generation* is one model
  call; an agent run is a tree of them. The comment on the line says *"Simulate
  LLM call"*.
- The dataset-run loop says *"We can also attach a quick evaluation score if
  desired"* and never attaches one, so the offline-evaluation section produces
  traces linked to dataset items with no score on them.

### `jamwithai/production-agentic-rag-course` — MIT

Read: `compose.yml`, `src/services/langfuse/client.py`.

Read, characterised, and **not adapted**. The wrapper is a Langfuse v3 client and
this part deliberately has no vendor SDK in it; what it contributed is the shape
of the seam — a tracer object with `start_span`/`start_generation` context
managers and a no-op branch when tracing is disabled — which `fsllm.trace` does
not need because nothing here talks to a backend.

Three behaviours characterised in prose, each of which argues for keeping the
span type a plain value:

- **A context manager that yields twice after an exception replaces the
  exception.** Both `start_span` and `start_generation` are
  `@contextmanager` generators shaped `try: ... yield span ... except Exception:
  ... yield None`. When the body raises, `__exit__` throws into the generator,
  the `except` catches it and yields again, and `contextlib` raises
  `RuntimeError("generator didn't stop after throw()")` — so the original error
  is lost and the log line blames span creation. **Reproduced**: a minimal
  reconstruction of that control flow, raising `ValueError("the retriever
  exploded")` inside the `with`, gives the caller a `RuntimeError` and logs
  *"Error creating span: the retriever exploded"*. Their code was read; this was
  run.
- **The span is ended by `update_span`, not by the context manager.** A body that
  raises therefore never ends its span, and a span that is never ended never
  arrives — the trace disappears precisely when something went wrong.
- **The documented usage of `trace_langgraph_agent` cannot work.** Its docstring
  shows `with ... as (trace_ctx, handler): trace_ctx.update(output=result)` and
  the function always yields `(None, handler)`.

None of that is copied and none of it is measured here; it is characterised
because the same three shapes are why `fsllm.trace.Span` is a frozen dataclass
with no lifecycle.

## The findings, with their evidence

Everything here is offline and needs no model.

1. **The trace that contains the lie is indistinguishable from a healthy one by
   every signal a sampler reads.** Of sixteen bundles, nine answer wrongly; the
   published recipe — always-on for errors, tail-based on any error span,
   head-based ten per cent — keeps **2 of the 11** runs worth keeping, and the
   error-triggered half contributes exactly one. One bundle in the corpus carries
   a failing span.
2. **One of nine wrong answers moves a dashboard panel on its own.** Latency 0,
   cost 0, errors 1, and the two columns that see the other eight both need a
   person or a judge — a judge Part 24 measured at kappa +0.115 against a human
   reading.
3. **A root cause is testable by repair, and on this corpus the test disagrees
   twice.** Ten of eleven blames are confirmed by repairing the blamed stage
   alone; one is confirmed *and* over-determined (either widening the retriever
   or sharpening the query fixes it); one is confirmed by neither single repair,
   because the run was cut at a character limit **and** narrowed to one passage.
   That last row is the honest limit of Part 09's blame-the-earliest rule.
4. **Seven of eleven injured runs break more than one stage at once**, so the
   short-circuit is a decision rather than a formality, and `explain` returning
   the whole list is what makes the rule checkable.
5. **Two runs answer correctly and are still blamed.** One carries an invented
   stock level beside a true price; one is right because the catalogue was pasted
   into the prompt and its trace has no tool span at all.
6. **All sixty `gen_ai.*` attributes at semconv 0.65b0 are deprecated**, moved to
   a separate repository, and there has never been a stable module for them —
   they live under `opentelemetry.semconv._incubating`. There is **no attribute
   for cost** anywhere in the namespace.
7. **Two attribute names an audited chapter quotes do not exist.** It writes
   `gen_ai.usage.cache_read_input_tokens` and
   `gen_ai.usage.cache_creation_input_tokens`; the convention publishes
   `gen_ai.usage.cache_read.input_tokens` and
   `gen_ai.usage.cache_creation.input_tokens`. A dot, not an underscore, and
   nothing validates an attribute key.
8. **Three of Part 13's nine run fields have a published attribute, four are
   recoverable from the tree, one needs a custom namespace and one has no source
   at all.** The sixth costume of this question, after a graph checkpoint (16),
   five agent runtimes (17), a process boundary (20) and a memory framework (23).
9. **Redaction removes two of those four.** `repeats` compares tool arguments
   across calls and Part 25's `args_match` reads them; the redaction rule in both
   published span tables says not to put a tool payload on a span.
10. **One canary in one tool argument reaches six places across three spans**,
    and an `attributes`-only redactor leaves three of them.
11. **Our OTLP/JSON writer agrees with the reference SDK's encoder on every span,
    and the obvious route to JSON from that SDK agrees on none.** The Python SDK
    ships no JSON exporter; `MessageToDict` over its protobuf produces base64
    identifiers where OTLP/JSON requires hex, which the specification states
    explicitly. 4/4 against 0/4.
12. **`opentelemetry-sdk` plus the HTTP exporter is 14 wheels and 8 MB** — the
    smallest third-party runtime in this tree, a quarter of the gRPC variant and
    a quarter of the `mcp` extra.

## The fixture

`data/make_fixtures.py` writes three files and **verifies seventy-three
properties before writing any of them**. All three regenerate byte-identically.

- `bundles.json` — 16 labelled bundles in two declared layers. The 12 **derived**
  rows execute Part 13's `lookup` and `search` over the shared 58-document
  corpus with one pipeline stage injured, and read the answer back with Part 09's
  `ExtractiveReader`. The 4 **authored** rows are shapes a verbatim reader cannot
  produce. Every bundle records, per stage, the answer that came out when exactly
  that stage was repaired.
- `traces.json` — six pathological trace shapes: clean, an orphan, two roots,
  concurrency, an unattributed gap, and a canary secret in four places.
- `otlp.json` — twelve observations: our encoder, the reference SDK's, and the
  SDK's without the hex repair.

Four fixture decisions worth recording:

- **Timings are synthetic and declared so.** No clock was involved; a model
  call's wall time is recorded nowhere in `AgentRun`. They exist so `timing` has
  something to attribute and **no latency claim in this part rests on them**.
- **Three of the four candidate injuries behaved differently from the guess, and
  the bundle set is what the corpus actually does.** Searching for a price found
  one, so the routing bundle became a lead-time question. `cert-halloway` answers
  correctly at `k=1`, so the depth bundle became `claim-fleetline`. And
  `pod-bramford` at `k=3` puts the answer in the context and the reader returns
  the wrong sentence, which is Part 12's finding derived rather than described —
  so that question became the synthesis bundle and can never be a healthy one.
- **The over-determined bundle needed a different truncation limit, measured.**
  `claim-fleetline` at `k=1` returns 388 characters, so a 400-character cut takes
  nothing and the bundle would have had one injury wearing two names. 300 cuts
  it.
- **The answer is produced by the same reader on every row.** A fixture whose
  answer does not move when the pipeline does is a fixture that asserts the
  pipeline is fine, which is Part 18's rule.

## Known gaps

- **No live collector, no backend, and no screenshot.** Everything here is the
  data model and the wire. A reader who wants a trace in Jaeger has ed-donner's
  compose file and a README; nothing in this part depends on it, and adding a
  four-service stack would have made the exercise need Docker.
- **Timings are synthetic.** So this part makes no latency finding at all.
  `Timing` is demonstrated, not applied, and the gap it reports on a bundle is
  a number the generator put there.
- **The ladder's 1.000 on its own labels is circular and is labelled as such.**
  The labels are the injuries. The measurement that is not circular is the repair
  test, and it is over eleven runs.
- **Sixteen bundles is not a lot.** Part 24's floor says six items must change
  hands before a paired comparison of two ladders could clear 0.05; no
  significance claim is made about the difference between the ladder and its
  baselines, only the confusion matrices.
- **`fabrication` inherits Part 10's stated limits.** It reads digits and proper
  nouns, so a corpus that spells its numbers out hides a fabricated figure and an
  internal-capital acronym matches neither pattern. It also inherits a limit in
  the other direction, found while writing the grader: `9.99` **does** contain the
  token `9`, because a full stop is not a word character. The rule catches a digit
  buried in a run of word characters and not one in front of a decimal point.
- **The repairs are recorded, not re-derived at read time.** A repair is an
  authored or executed alternative, so `confirm` is testing a claim against a
  fixture rather than against a live pipeline. Wiring it to a live one is what a
  production trace-replay button is.
- **`fsllm.trace` and `fsllm.gate` have no glue.** A gate that refused to decide
  because the traces it read were fragmented would be the natural join, and
  nothing here does it. Part 25 recorded the same gap between `fsllm.gate` and
  `fsllm.judge`.
- **No sampling policy here is tail-based in the real sense.** `OnError` decides
  from the whole tree, which is what a tail sampler does — but it does it over a
  trace that has already been assembled. A real tail sampler needs every span of
  one trace to reach the same collector instance, which is Part 20's statelessness
  finding wearing different clothes and is not measured here.

## Not used

- **TypeScript.** Declined for a third time. The two span tables this part
  implements are `.md`; `bryanyzhu`'s code samples are TypeScript and were read
  as specification rather than adapted, which is what a cross-language
  specification is for. The measured price stands from Part 21 — 7 packages and
  96 MB, larger than the `langgraph` and `mcp` extras combined — and nothing
  about a span tree is language-specific.
- **`openlit`, `Langfuse`, `Phoenix`, `Arize`, `Honeycomb`, `Datadog`,
  `Tempo`.** Named across the sources. Every one of them is a *backend* or an
  auto-instrumentation layer, and this part's subject is what reaches them. Part
  30 takes up the registry.
- **`opentelemetry-distro` and `opentelemetry-bootstrap`.** The zero-code
  instrumentation path. It instruments libraries, and the thing being traced here
  is a loop this repository wrote.
- **A compose file.** ed-donner's works and is four services; nothing in this
  part, its exercise, its notebook or its capstone needs one, and shipping a
  second copy of somebody else's working config as a teaching artifact would add
  a Docker dependency to an offline part.
