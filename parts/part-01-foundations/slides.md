% Foundations and the dual-path harness
% Part 01 · Stage 1 — Talking to models
% Cognimata · Fullstack LLM Engineering

## Every later part calls one function

- Retrieval calls it. Agents call it. The eval harness calls it.
- If it hides a cost, swallows a failure, or behaves differently
  depending on who is paying — every downstream measurement is wrong
- You find out at the invoice, or at the incident

**14 hours. One function, and the three disciplines that make it trustworthy.**

::: notes
Set the stakes early: this is not scaffolding to get past, it is the
instrument every later measurement depends on.
:::

## The substitution tax

"Just change the client" is unfinished advice. It changes:

- **the usage record** — `prompt_tokens` vs `input_tokens` + two cache fields
- **which parameters are legal** — `temperature` is *removed* on current Claude
- **what a failure looks like** — connection refused vs HTTP 529 + `Retry-After`

Pay it once, in one tested place — or thirty times, untested.

## Preflight, and the one check that matters

| Check | Cost of failure |
|---|---|
| Python ≥ 3.12, `uv`, `git` | an afternoon |
| `.env` exists | a support ticket |
| **`.env` is in `.gitignore`** | **the key — rotation is the only fix** |
| Configured path answers | two hours of guessing |

::: notes
Deleting a committed key in a later commit does not remove it from history.
Scrapers find keys in public repos within minutes. This is the only check
whose failure is unrecoverable, so preflight refuses to pass.
:::

## One variable moves the whole curriculum

```bash
FSLLM_PATH=local      # Ollama. Free. Default.
FSLLM_PATH=frontier   # Anthropic. Metered.
FSLLM_PATH=fake       # Offline. How CI runs.
```

- Ollama speaks the OpenAI wire format on `/v1` — so does llama.cpp, vLLM,
  LM Studio. That is why the setting is `base_url`, not `ollama_url`
- A part that only works with a paid key is not finished

## The offline path is what makes the others testable

- Deterministic: the reply is a hash of the request, so committed
  notebook outputs stay true
- Keyless: a curriculum whose test suite needs a budget stops running
  the moment nobody is paying
- **Programmably hostile**: fail the first two attempts with a 429,
  advertise a `Retry-After`, fail permanently with a 400

A ladder verified by a mock that counts calls is a ladder nobody checked.

## One record, whichever path served it

```python
Completion(text, model, provider, path, usage, cost_usd, latency_s, attempts, finish_reason)
```

- `usage` splits **cached** tokens out — zero of 41 repos read
  `cache_read_input_tokens`; cached input reads at ~0.1× the input rate
- `model` is who *served* it — a refusal rescued by a fallback bills
  at that model's rates
- `attempts` — 11 seconds is a mystery; 11 seconds over 3 attempts is a
  rate limit
- `cost_usd` is `0.0` locally. That is the honest number

# The retry ladder

## Four rules, each one somebody's incident

1. **Classify first.** Only 429 / 5xx / connection errors are retried.
   An *unclassified* exception is never retried — on purpose
2. **Bound it.** `max_attempts` counts total attempts, not retries
3. **Jitter.** Backoff alone synchronises the herd it was meant to disperse
4. **Honour `Retry-After`** — capped, because it is attacker-controlled

`tenacity` appears in **0 of 41** audited repos. Nothing anywhere retries.

## Why full jitter

| Variant | Sleep |
|---|---|
| Full | `uniform(0, d)` — decorrelates |
| Equal | `d/2 + uniform(0, d/2)` — spreads over half the interval |

::: notes
100 workers hit the same rate limit in the same second. All sleep exactly
one second, all retry in the same second, all are rate limited again —
backoff has synchronised the herd it was meant to disperse, and the
pattern repeats at two seconds, then four.
:::

## And the off-by-one

```python
if attempt == policy.max_attempts:
    break  # do not sleep after the final attempt
```

- 3 attempts means **2** sleeps
- Sleeping after the last one delays the exception and buys nothing
- There is a test named after this bug

Both SDKs get `max_retries=0`. Two ladders make `attempts` a lie.

# Money

## Reserve, do not report

```python
meter.reserve(worst_case_usd)  # raises — nothing sent yet
result = retry_call(...)
meter.record(completion)
```

- Worst case = prompt + **full `max_tokens`** at the output rate
- A gate that assumes short answers fails exactly when a model runs long
- Refusing a call you could afford costs one retry.
  Allowing one you could not costs money

## Two consequences worth stating

- **Token estimation is crude and quarantined** — chars ÷ 4, wrong for
  code and non-Latin script. Fine for a worst-case gate that errs toward
  refusing. Part 05 replaces it
- **An unknown frontier model raises rather than quoting `$0.00`** —
  a free call can never breach a limit, so a silent zero turns the gate
  into a no-op

## A facade that hides a real difference is lying

| | Local | Frontier |
|---|---|---|
| `temperature` | works | **400 — removed** |
| `seed` | works | no such parameter |
| cache tokens | always 0 | real |

::: notes
We raise ConfigError naming `effort` rather than dropping the parameter
silently. Note that `temperature=0.0` is falsy, so `if temperature:` lets
it straight through to a 400 — the value most likely to be set on purpose.
:::

## A function that tells the truth

```python
with budget(0.50) as meter:
    answer = llm_call("A failure mode of naive RAG?")

answer.summary()
# [local:ollama/llama3.2:1b] 24 in -> 41 out
#   $0.000000  0.83s
meter.summary()
# 1 calls | 24 in / 41 out | $0.0000 of $0.50
```

Plus a preflight script, a keyless test suite, and the seed of v0.

**Next: sampling, and why "temperature 0" is not determinism.**
