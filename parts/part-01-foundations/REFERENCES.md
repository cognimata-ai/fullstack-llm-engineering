# Part 01 — references

Source attribution, and what we changed. Licence classes and the full obligation
list live in the root [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

## Adapted here

### `ed-donner/llm_engineering` — MIT

`setup/diagnostics.py`, `setup/SETUP-new.md`, `week2/day1.ipynb`, `pyproject.toml`

The 419-line diagnostics script is the best environment-check tool in the audited
pool, and the exercise is a direct descendant of it.

**Changed:** collapsed to five injectable checks, so the grader runs offline and
deterministically — the original reaches for the real environment throughout,
which makes it unusable as a graded exercise. Added the **required vs advisory**
distinction (a missing `.env` must not block the `fake` path), and added
`check_env_ignored`, which the original does not have. That check is the reason
the exercise exists: it is the only one whose failure cannot be undone.

**Not taken:** the notebooks ship with zero saved outputs, and several week3 and
week7 notebooks are a single markdown cell holding a Colab link, so the code is
not in the repository. Our notebook commits its outputs and CI re-executes it.

### `jamwithai/production-agentic-rag-course` — MIT

`src/services/ollama/client.py`, `src/config.py`, `.env.example`

**Changed:** the source raises the OpenAI SDK's exceptions straight through, so
nothing downstream can distinguish a 429 from a 400 — which makes a retry ladder
impossible to build on top of it. Ours classifies into `TransientError` /
`PermanentError`, reads `Retry-After`, normalises the usage record, sets
`max_retries=0` so the SDK's own ladder does not compound with ours, and passes
`num_ctx` through for Part 05.

The `pydantic-settings` layering with `env_nested_delimiter="__"` is theirs and
is a good idea; the `FSLLM_PATH` selector and the retry/budget blocks are ours.

### `ed-donner/production` — MIT

`guides/09_ai_apis_and_ollama.ipynb`

**Changed:** restructured around `llm_call()` so one cell runs on all three
paths, rather than presenting the local and hosted clients as parallel
alternatives the reader switches between by hand.

## Written here

Nothing in the pool of 41 audited repositories provided these.

| Component | Evidence |
|---|---|
| The `llm_call()` facade | Every repository performs the local↔frontier substitution as a manual edit. None wraps it, so none can report cost across both paths or retry either one. |
| The retry ladder | `tenacity` appears in **zero of 41** repositories, and nothing anywhere retries an LLM call. Bounded backoff, full jitter, retryable-vs-never classification, and a capped `Retry-After` are all ours. |
| Pre-call budget enforcement | No repository meters spend at all, let alone refuses a call before sending it. |
| Cache-aware usage records | No repository reads `cache_read_input_tokens` off a response. |
| Request-parameter capability gating | Sampling parameters are removed on current Claude models; nothing in the pool accounts for it. |
| `check_env_ignored` | No repository checks that `.env` is gitignored, and the naive substring test is defeated by a `.gitignore` containing only `.env.example`. |

## Read but not copied

`dipakkr/ai-engineering-guide` (**no licence** — the most restrictive state, not
the least) has prose on environment configuration that informed how we frame the
layering section. No code or figure is derived from it.

## Facts verified against primary sources, not memory

- Sampling parameters (`temperature`, `top_p`, `top_k`) are **removed** on Claude
  Opus 5, Sonnet 5, Fable 5 and the Opus 4.7/4.8 family — a 400, not a warning.
- `thinking={"type": "adaptive"}` replaces `budget_tokens`, which is rejected on
  every model this harness targets. Depth is `output_config.effort`.
- A policy refusal returns **HTTP 200** with `stop_reason: "refusal"`, so status-
  code-only error handling reads it as a successful empty answer.
- `anthropic` 1.x is built on **httpx2**, not httpx.
- Prices in `fsllm/pricing.py` are Anthropic first-party list rates, verified
  2026-08-23. Bedrock, Vertex and Foundry bill separately and are not modelled.
