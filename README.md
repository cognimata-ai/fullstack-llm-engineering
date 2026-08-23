# Fullstack LLM Engineering

A self-contained curriculum for building LLM systems end to end: **31 main-line
parts across 6 stages**, plus **6 optional Track M parts** on model internals.
One product, rebuilt six times, each pass adding a capability *and* the
discipline that capability needs.

Assembled from the verified-good parts of 41 audited public repositories, plus
roughly one third that no repository in that pool teaches correctly and is
therefore written here from scratch. Source attribution and licence class for
every adapted file live in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## The two paths

Every exercise runs two ways, and a part that only works with a paid key is not
finished:

| Path | Serves calls with | Cost | Needs |
|---|---|---|---|
| `local` *(default)* | Ollama, or any OpenAI-compatible server | free | ~1.3 GB model download |
| `frontier` | Anthropic Messages API | metered | an API key |
| `fake` | deterministic offline provider | free | nothing — no network, no key |

One environment variable moves between them:

```bash
FSLLM_PATH=local      # free path, the default
FSLLM_PATH=frontier   # paid path, identical code
FSLLM_PATH=fake       # offline path — how CI runs
```

## Quick start

```bash
make setup       # uv sync, pre-commit install, .env from .env.example
make up          # start Ollama in docker and pull the small model
make health      # prove the configured path answers
make test        # the suite, keyless, on the fake path
```

Then, from Python:

```python
from fsllm import llm_call, budget

with budget(0.50) as meter:  # hard stop, not a report
    answer = llm_call("Name one failure mode of naive RAG.")

print(answer.text)
print(answer.summary())  # [local:ollama/llama3.2:1b] 24 in -> 41 out $0.000000 0.83s
print(meter.summary())  # 1 calls | 24 in / 41 out | $0.0000 of $0.50
```

`llm_call()` returns the same [`Completion`](src/fsllm/types.py) record on every
path — normalised token usage including cache reads and writes, real cost,
latency, and how many attempts the retry ladder actually needed.

## What the harness gives every part

- **[`llm_call()`](src/fsllm/harness.py)** — one facade, one env var, one record shape.
- **[Retry ladder](src/fsllm/retry.py)** — bounded exponential backoff with full
  jitter, retryable-vs-never-retryable classification, and `Retry-After`
  honoured and capped. `tenacity` appears in **zero** of the 41 audited repos and
  none of them retries an LLM call, so this is authored, not adapted.
- **[Cost meter](src/fsllm/meter.py)** — reserves the worst case *before* the
  request and raises `BudgetExceeded` rather than reporting the overspend after.
- **[Capability gating](src/fsllm/pricing.py)** — refuses to send `temperature`
  to a model that returns 400 for it, instead of failing at request time.
- **[Offline fake provider](src/fsllm/providers/fake.py)** — deterministic and
  programmably hostile, so CI is keyless and the retry ladder is tested against
  something that behaves like a rate limiter.

## Repository layout

```
src/fsllm/          the dual-path harness every part imports
  harness.py        llm_call() — the facade
  retry.py          the retry ladder
  meter.py          session cost meter with a pre-call hard stop
  pricing.py        per-model rates and request-parameter capabilities
  config.py         pydantic-settings layering, FSLLM_* / __ nesting
  providers/        ollama (free) · frontier (Anthropic) · fake (offline)
tests/              keyless; runs entirely on the fake path
parts/part-NN-*/    seven artifacts per part — see parts/README.md
docs/brand/         brand.toml — the single source for palette, logo and type
docs/templates/     branded pandoc reference documents, built from brand.toml
assets/brand/       Cognimata logo, wordmark and the DM Sans weights
tools/build_docs.py the branded chapter and slide build
```

## Documents carry the brand

Chapters and decks ship as Cognimata-branded PDF and PPTX: the wordmark in the
chapter header over an accent rule, the mark on every slide, DM Sans throughout,
and a palette sampled from the logo's own gradient rather than guessed.

```bash
make fonts                      # install the vendored DM Sans weights (once)
make templates                  # rebuild the reference documents from brand.toml
make artifacts PART=part-01     # chapter PDF + slide PPTX, branded
```

Everything is driven by [`docs/brand/brand.toml`](docs/brand/brand.toml) — change
a colour there and `make templates` propagates it. CI fails the build if a
rendered PDF does not embed DM Sans, because LibreOffice substitutes a missing
font silently and a substituted document is one that quietly stopped being
branded.

## Every part ships seven artifacts

A part is incomplete until all seven exist: **chapter** (Markdown → PDF, 3–5k
words), **slides** (PPTX, ~15 slides), **concept notebook** (runs in under two
minutes, outputs committed), **worked example**, **exercise + solution** (graded
by a test that passes or fails, never self-assessment), **capstone increment**
(the diff from `vN` to `vN+1`), and **references**.

Run `make part-01` to build the chapter PDF and slide deck for a part; see
[`parts/README.md`](parts/README.md) for the layout every part follows.

## Licence

MIT — Cognimata / Artavision UG. Third-party sources retain their own licences;
see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
