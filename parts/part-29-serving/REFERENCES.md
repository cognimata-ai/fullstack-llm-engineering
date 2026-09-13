# References — Part 29, Serving and deployment

## Sources, and what each one contributed

Every licence below was read from the repository's own `LICENSE` file at source
on **2026-09-13**, before any of this part was designed. GitHub metadata was not
consulted; it was missing for fifteen of the forty-one repositories in the
original audit and wrong for one.

### Adapt, with attribution

| Repository | Licence | Files read | What we took |
|---|---|---|---|
| `jamwithai/production-agentic-rag-course` | MIT | `src/main.py`, `src/routers/ask.py`, `src/routers/ping.py`, `src/dependencies.py`, `Dockerfile` | The two-stage Dockerfile shape, the health-check shape, the SSE frame protocol, the streaming cache path |
| `ed-donner/llm_engineering` | MIT | `week8/pricer_service2.py`, `week8/pricer_ephemeral.py` | The three deployment lifecycles, and `MIN_CONTAINERS = 0` |
| `PacktPublishing/LLM-Engineers-Handbook` | MIT | `llm_engineering/infrastructure/aws/deploy/autoscaling_sagemaker_endpoint.py` | The target-tracking policy shape, its metric, and its cooldowns |

### Reference only — read, characterised, re-implemented

| Repository | Licence | Files read |
|---|---|---|
| `NirDiamant/agents-towards-production` | Custom License Agreement (non-commercial, all commercial rights reserved) | `tutorials/fastapi-agent/scripts/fastapi_agent.py`, `tutorials/fastapi-agent/tests/test_fastapi_agent.py` |

Not a byte of that repository is vendored here. Its `/health` returns a literal
and its stream has no terminator; both behaviours are **characterised in prose**
in this part's chapter and re-implemented independently under our own names
(`fsllm.serve.code_for` with `policy="published"`, and
`fsllm.serve.terminated`). Its test asserting `response.json()["status"] == "ok"`
against a handler that returns that literal is cited as an instance of Part 25's
vacuous assertion, not copied.

## What we changed, and why

### The Dockerfile

`data/dockerfiles/Dockerfile.published` is the two-stage shape adapted from
`jamwithai`'s, applied to a service of our own. What we kept is what it gets
right: the dependency install sits **above** the source copy, so a one-line edit
does not re-resolve the lockfile. `fsllm.deploy.invalidates` confirms it, and
this part reports that as a finding rather than passing over it.

What we did not change, deliberately: `COPY --from=base /app /app`, the root
user, the absent `HEALTHCHECK`, and `ARG VERSION=0.1.0`. Those four are the
measurement. `Dockerfile.hardened` is our version of the same build and the
difference between them is what `/image` prices.

### The health check

`fsllm.serve.POLICIES` names three mappings from status to HTTP code. The
`"published"` one is jamwithai's, re-implemented from its structure —
`overall_status` initialised to `"ok"`, assigned `"degraded"` in three places
and `"unhealthy"` nowhere, with no `HTTPException` on the path. We kept it as a
*switch* rather than describing it, so the difference it makes is measured the
way `RepeatDetector`'s two modes and `Client(correlate=False)` are.

The three-probe split (`startup` / `liveness` / `readiness`) is not in any
audited source. It is Kubernetes' own vocabulary, and `cascades` and `crashloop`
are ours.

### The streaming protocol

The frame shape — a metadata frame, chunk frames and a terminating `done` frame
— is jamwithai's and is the better half of that endpoint. `media_type` and the
cached replay path are the worse half; `browser_reads` and `cache_divergence`
price both, and `replay` re-implements the published reassembly so the text it
destroys is measured rather than asserted.

### The autoscaling policy

Authored, as the table of contents says it must be. `fsllm.deploy.Policy`,
`reacts_in`, `serves`, `signal`, `simulate` and `thrash` are ours. What came
from the Packt script is the *shape* of the thing being modelled: a
target-tracking policy over a predefined invocations-per-copy metric, with a
min/max capacity and two cooldowns. Three properties of that script are reported
as findings and none of its code is here:

- `target_value=self.target_value + 1` with a comment calling it an example
- `scale_in_cooldown=200, scale_out_cooldown=200` hardcoded in a class whose
  own constructor exposes neither
- `describe_scaling_policies` and `describe_scalable_targets` declared on its
  interface and called by nothing

### `rohitg00` and the rest

Not used. This part's sources are the four above.

## The `serve` extra, and why it is the fourth

`fastapi>=0.115` joins `langgraph`, `mcp` and `opentelemetry-sdk` as an extra CI
installs, on exactly the three-reason test that excludes docling, fastembed and
five agent frameworks: an inference runtime, `uv sync --all-extras` in CI, and a
clean `import fsllm`.

Measured against this environment on 2026-09-13: **`starlette` and `uvicorn` are
already installed**, pulled in as transitive dependencies of the Part 20 `mcp`
extra for an HTTP transport this curriculum never uses. So the marginal cost of
an ASGI framework here is **2 distributions and 1.0 MB** (`fastapi` 952 KB,
`annotated-doc` 48 KB) — an order of magnitude cheaper than the previous
cheapest, and no inference runtime. `fsllm.serve.available()` keeps
`import fsllm` clean the way `fsllm.lg` and `fsllm.bridge` do.

The main line does not use it. HTTP serving is a published specification and a
framework is one reading of it, so `fsllm.serve` models probes, deadlines and
stream framing in the standard library, and this part's exercise, notebook and
capstone import nothing from the package. The extra exists so
`tests/test_serve.py` checks our reading against a real stack on every push.

**It earned its place immediately.** The conformance suite started at **10 of
12**, and both failures were a bug in the file that was supposed to be the
reference: `src/fsllm/_serve_app.py` carried `from __future__ import
annotations` and imported `Response` inside the factory function, so
`get_type_hints` could not resolve the annotation against the module globals,
FastAPI decided `response: Response` was a required query parameter, and every
request to that endpoint was a **422** the handler never saw. Nothing raised and
nothing warned. It is recorded as a thirteenth observation in
`data/scenarios.json` under `readiness-strict-unresolvable`, outside
`SCENARIOS`, because it is a fact about a framework rather than about serving.

## The recordings, and what they are not

Three files in `data/` are measurements of this machine and carry the machine's
name, the date and the tool version. They do **not** regenerate byte-identically
and do not pretend to — Part 21's registry census and Part 27's latency samples
set that precedent.

| File | What it is | Regenerates identically? |
|---|---|---|
| `builds.json` | Three images, their layers, a version probe, an interpreter probe, cache invalidation, 200 container starts | no |
| `serving.json` | Three latency samples plus two alternative arrangements of two of them | no |
| `scenarios.json` | What FastAPI 0.141.1 did with thirteen requests, read off a raw socket | no |
| `arrivals.json` | Three traffic shapes, three burst sequences, a derived work vector | **yes** |
| `chains.json` | Seven deadline chains with hand-computed labels | **yes** |

`data/measure.py` produces the first three and needs a Docker daemon and the
`serve` extra. `data/make_fixtures.py` produces the last two, verifies **41
properties** before writing, and refuses to write if one fails. Nothing in
`make check` runs `measure.py`.

The `chains.json` labels — which hop binds, which can never fire, the
amplification factor — are worked out inside `make_fixtures.py` with arithmetic
rather than by calling `fsllm.serve`, so the library is checked against them
rather than agreeing with itself.

## Known gaps

Stated rather than papered over.

- **Nothing here opens a port in production.** The three deployment targets are
  a local container, the same container behind a local reverse proxy, and the
  handler called in process. A managed endpoint on somebody else's fleet is
  **modelled**, and the table's class line says so.
- **The model-load column is a parameter.** No part of this repository loads a
  multi-gigabyte checkpoint, so the 45-second figure is a plausible number
  somebody chose. It is labelled `modelled` in every row that carries it.
- **The cold starts are a floor, not an estimate.** They were taken on a local
  daemon with every layer already present, so a registry pull is not in them —
  which is exactly why the 952 MB the multi-stage build saves is invisible in
  that column and decisive in a real one.
- **The autoscaling simulation is crude and says so.** Fixed service time, FIFO
  queue, instances that appear after a fixed boot. It is not a queueing model.
  What it demonstrates is that capacity arrives after the burst, which is a
  statement about the delays in `reacts_in` and survives any refinement of the
  rest.
- **`Dockerfile.single` is not a straw man but it is not a real single-stage
  build either.** A real one would often start from `python:3.12-slim` and
  install `uv` into it, which would land somewhere between the two rows here.
  The published two-stage shape is what this part compares against, and the
  1094.7 MB row exists to locate where the 952 MB actually goes.
- **`invalidates` counts instructions, not filesystem layers.** `ENV`, `EXPOSE`
  and `CMD` produce no layer and are counted, so "6 steps rebuilt" is larger
  than the number of layers that change. The chapter says this where it quotes
  the number.
- **The first serving measurement was wrong and the fix is recorded.** Taken arm
  by arm immediately after container readiness, it reported that adding a proxy
  hop made the service *faster*. Interleaving the arms removed it. The committed
  file keeps both arrangements; the interleaved one is the row to read, and the
  chapter states the rule that came out of it.
- **No TypeScript, for the fourth time.** Part 29's subject is HTTP semantics,
  which are language-neutral, and every source for the part is Python. Parts 20,
  21 and 26 declined it and priced it; Part 31 is where it is cashed, because
  that is where there is no Python to translate.

## Prior art this part leans on

- Part 25's `vacuous` — a check that cannot fail — is `unfailable` at the load
  balancer, and the enumeration is the same exhaustive one.
- Part 27's `smallest_n` is why a p99 that can see a cold start needs a hundred
  observations, and its `pool` rule is what the interleaving finding restates one
  level down.
- Part 13's `round_trip` is `survives` at a fifth boundary: render with a
  compliant sender, parse with a tolerant receiver, and report the labels.
- Part 17's *the default is the lossy branch* is `ARG VERSION=0.1.0`.
- Part 20's rule that a conformance check earns its place by failing is why the
  13-scenario recording exists and why 10-of-12 is in the chapter rather than
  quietly fixed.
- `fsllm.retry`'s *one retry ladder* invariant is `amplification` and `budgets`.
