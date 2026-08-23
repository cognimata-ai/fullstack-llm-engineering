---
title: "Foundations and the dual-path harness"
subtitle: "Part 01 · Stage 1 — Talking to models"
author: "Cognimata · Fullstack LLM Engineering"
---

# Why this part comes first

Every other part of this curriculum calls one function. Retrieval calls it,
agents call it, the eval harness calls it, the trace exporter wraps it. If that
function is wrong — if it hides a cost, swallows a failure, or behaves
differently depending on who is paying — then every measurement taken downstream
of it is wrong too, and you will not find out until the invoice or the incident.

So this part builds the function, and it builds the three disciplines that make
its answers trustworthy: a preflight check that proves your machine before you
debug your code, a retry ladder that knows what it must *not* retry, and a cost
meter that refuses a call rather than reporting the overspend afterwards.

Fourteen hours. At the end you will have a chat product that runs identically on
a laptop with no API key and on Claude Opus 5 with a budget, and you will be
able to prove it.

## The substitution tax

Open almost any public LLM course and find the moment where it says *and if you
want to run this locally, just change the client*. What follows is a manual
edit: swap `OpenAI(...)` for `OpenAI(base_url=...)`, change the model string,
change the environment variable, and hope the response object exposes the same
fields.

That advice is not wrong, exactly. It is just unfinished, and the unfinished
part is where all the interesting failures live.

Change the client and you change the shape of the usage record. OpenAI-compatible
servers report `prompt_tokens` and `completion_tokens`. The Anthropic Messages
API reports `input_tokens`, `output_tokens`, `cache_read_input_tokens` and
`cache_creation_input_tokens`. Code that reads `response.usage.prompt_tokens`
does not crash against the second one — it raises an `AttributeError` three
functions away, at the point where you finally try to add up what the session
cost.

Change the client and you change which parameters are legal. This is the sharp
one, and it is recent. `temperature`, `top_p` and `top_k` were **removed** on
Claude Opus 5, Sonnet 5, Fable 5 and the Opus 4.7/4.8 family. Not deprecated:
removed. Sending `temperature=0.0` to Opus 5 returns HTTP 400. A harness that
faithfully forwards its `temperature` knob to whichever provider is configured
therefore works perfectly on the local path and fails on every single frontier
call — which is exactly the wrong way round for a bug to be distributed, because
the free path is the one you develop against.

Change the client and you change what a failure looks like. A local server that
is not running gives you a connection refused. A hosted API that is overloaded
gives you HTTP 529 and a `Retry-After` header. One of those is worth trying
again in two seconds; the other is worth trying again after you start Ollama.

The tax is that every one of these differences has to be paid somewhere. The
choice is whether you pay it once, in one place you can test, or thirty times,
scattered through exercises, where each payment is a slightly different shape
and none of them is tested at all.

We pay once. The function is called `llm_call()`.

## Prove the box before you debug the code

Before any of that, though: prove your machine.

An enormous share of the time lost on courses like this one is lost to
environment problems misdiagnosed as code problems. The model returns nonsense —
is the prompt bad, or did you pull `llama3.2:1b` when the notebook expects
`llama3.2:3b`? The call hangs — is the model slow, or is `OLLAMA_HOST` pointing
at a container that stopped? The key does not work — is it revoked, or is there
a stale `ANTHROPIC_API_KEY` exported in your shell shadowing the one in `.env`?

Each of those is five minutes to check and two hours to guess at. So we check,
with a script, before we begin. That is your exercise for this part, and the
checks it runs are not arbitrary:

**The interpreter and the tools.** Python 3.12 or later, `uv` on the path, `git`
on the path. Version mismatches produce error messages that point at your code.

**`.env` exists.** Half the "invalid API key" reports in any cohort are a
missing file.

**`.env` is listed in `.gitignore`.** This one is different from the others,
because it is the only check whose failure is unrecoverable. A wrong Python
version costs you an afternoon. A key committed to a public repository costs you
the key, and rotating it is the *only* fix — deleting the file in a later commit
does not remove it from history, and scrapers find keys in public repositories
within minutes. So preflight refuses to pass if `.env` exists and is not
ignored, and it says why.

**The configured path answers.** Not every path — the one you have configured. A
green line about a service you are not using is noise, and noise in a health
check is how people learn to ignore health checks.

## Two paths, one interface

The curriculum runs three ways, selected by exactly one environment variable.

```bash
FSLLM_PATH=local      # Ollama on your machine. Free. The default.
FSLLM_PATH=frontier   # Anthropic Messages API. Costs money.
FSLLM_PATH=fake       # Offline, deterministic. No network, no key.
```

### The free path

Ollama serves the OpenAI wire format at `http://localhost:11434/v1`. That single
fact is what makes the free path viable, because it means the local adapter is
an ordinary OpenAI client with a different base URL — and it means the same
adapter reaches llama.cpp's server, vLLM and LM Studio without modification.
That is why the setting is called `base_url` and not `ollama_url`.

The default model is `llama3.2:1b`: about 1.3 GB, runs on CPU, and is
deliberately small. A small model is not a compromise here; it is a teaching
instrument. Part 05 makes a context budget bind for real by giving you a model
whose window you can actually fill, and you cannot learn what overflow feels
like on a million-token context.

The free path is free in the honest sense — no trial credits, no rate-limited
tier that expires. Every exercise in all thirty-one parts must work on it. A
part that only works with a paid key is not finished.

### The paid path

The frontier path is the Anthropic Messages API through the official SDK. It
exists so you can see the difference capability makes, and so the cost machinery
has something to meter. Two notes that will save you a support ticket:

`anthropic` 1.x is built on **httpx2**, not httpx. If you import the HTTP
library yourself to configure a proxy or a timeout, `import httpx2 as httpx` —
an object from the `httpx` package is rejected at request time.

Thinking is configured, not budgeted. The `budget_tokens` form you may remember
returns a 400 on every model this harness targets. The current form is
`thinking={"type": "adaptive"}`, with depth controlled by
`output_config.effort`. Our default is `medium`, because the curriculum makes
many small calls and the API default of `high` is wasteful for them — raise it
for work that is genuinely hard.

### The offline path

The third path is the one that makes the other two testable.

`FakeProvider` implements the same interface, returns a reply derived
deterministically from a hash of the request, and reports plausible token
counts. It needs no network, no key and no model download. Every test in this
repository runs against it, which is why CI is keyless — and keyless CI is not a
nicety. A curriculum whose test suite needs a budget is a curriculum that stops
running the moment nobody is paying for it.

It is also *programmably hostile*. You can tell it to fail the first two
attempts with a 429, or to advertise a `Retry-After`, or to fail permanently
with a 400. That is how the retry ladder in this repository is tested: against
something that behaves like a rate limiter, rather than against a mock that
counts calls and asserts the count is three. A ladder verified only by call
count is a ladder whose arithmetic nobody has checked.

## Configuration, and why the order matters

One variable selects the path. Everything else layers, and the layering has a
precedence you should be able to state from memory, because when a setting is
not what you expected it is almost always because a layer you forgot about won.

Highest first: an explicit keyword argument to `llm_call()`, then an environment
variable, then `.env`, then the defaults in code.

Nested settings use a double underscore:

```bash
FSLLM_PATH=frontier
FSLLM_FRONTIER__MODEL=claude-opus-5
FSLLM_FRONTIER__EFFORT=xhigh
FSLLM_LOCAL__NUM_CTX=8192
FSLLM_BUDGET__LIMIT_USD=5.00
FSLLM_RETRY__MAX_ATTEMPTS=4
```

`FSLLM_FRONTIER__EFFORT` sets `effort` on the `frontier` block. The delimiter is
configured once, in `SettingsConfigDict(env_nested_delimiter="__")`, and it means
a deeply structured configuration stays expressible in a flat environment — which
matters the moment this runs in a container, where flat environment variables are
all you get.

Two habits are worth forming now.

**The API key is a `SecretStr`.** Printing the settings object, logging it, or
letting it land in an exception traceback will not reveal the key. This costs
one import and removes an entire class of accident, including the one where a
notebook cell output containing a settings dump gets committed with the notebook.

**Environment beats `.env`, and that is a trap as well as a feature.** An
`ANTHROPIC_API_KEY` exported in your shell six weeks ago will shadow the correct
one in `.env` and produce an authentication error that looks like a bad key.
This is precisely the sort of thing a preflight check finds in one second and a
person finds in one hour.

There is a subtler version of the same trap in the test suite, and it is worth
seeing because it generalises. `.env` resolves against the working directory, so
a developer with `FSLLM_PATH=frontier` in their own `.env` would fail tests that
assert the default is `local` — tests that are not theirs, that pass in CI, and
that pass for everyone else. The fixture therefore clears every `FSLLM_*`
variable *and* changes to a temporary directory before each test. Isolate both,
or you have isolated neither.

## What a call must tell you

Here is the record every path returns:

```python
@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    model: str  # who actually served it
    provider: str
    path: str
    usage: Usage
    cost_usd: float
    latency_s: float
    attempts: int
    finish_reason: FinishReason
```

Four of those fields deserve an argument.

**`usage` splits cached tokens out.** Not one repository in the audited pool
reads `cache_read_input_tokens` off a response. Prompt caching is the single
highest-leverage cost technique in production — cached input reads at roughly a
tenth of the input rate — and a usage record that collapses cached and uncached
input into one number is structurally incapable of showing the saving. You would
have to already know caching worked to see that it worked. So `Usage` carries
`input_tokens`, `output_tokens`, `cache_read_tokens` and `cache_write_tokens`
separately, and `cache_hit_rate` falls out of them. Part 05 uses this; it has to
exist here.

**`model` is what served the request, not what you asked for.** On the frontier
path with server-side fallbacks enabled, a policy refusal can be rescued by a
different model inside the same call, and that model bills at its own rates.
Recording the requested model would make the ledger quietly wrong.

**`attempts` is recorded.** A call that took eleven seconds is a mystery. A call
that took eleven seconds across three attempts is a rate limit. Without this
field the retry ladder is invisible, and an invisible ladder is one you cannot
tune.

**`cost_usd` is real money, and locally it is `0.0`.** Not a token count
standing in for money, and not a fictional price for local inference. Zero is
the honest number, and it is the point of the free path.

## The retry ladder

Now the part that is most often wrong, and that nothing in the pool of
forty-one audited repositories does at all — `tenacity` appears in exactly zero
of them, and nothing anywhere retries an LLM call.

Four rules. Each one is somebody's production incident.

### Classify before you retry

Retrying a 400 gets you a 400, four times, more slowly. Retrying a 401 gets you
a 401 with your rate limit consumed. There are only three status codes worth
trying again — 429 (rate limited), 500 (server error) and 529 (overloaded) —
plus connection-level failures that never reached a server at all.

So the provider adapter classifies before raising:

```python
if status == 429 or (status is not None and status >= 500):
    return TransientError(...)
return PermanentError(...)
```

and the ladder retries `TransientError` and nothing else. Note what that implies:
an exception the adapter *forgot* to classify — a `ValueError` from deep inside
an SDK, say — is not retried. That is deliberate. The alternative is a bare
`except Exception: retry`, which turns a deterministic bug into an
intermittent one and quadruples the time it takes to find.

### Bound it

`max_attempts` counts total attempts, not retries. `max_attempts=1` means "try
once, never retry" and cannot be misread as "try once, then retry once". The
number of off-by-one bugs living in the gap between those two readings is not
small.

### Jitter the backoff

Exponential backoff alone does not solve the problem people think it solves.

Picture a hundred workers that hit the same rate limit in the same second. All
hundred sleep exactly one second. All hundred retry in the same second. All
hundred are rate limited again. Backoff has synchronised the herd rather than
dispersing it, and the pattern repeats at two seconds, then four.

The fix is randomness, and the variant matters. **Full jitter** sleeps a uniform
sample from `[0, computed_delay]`. **Equal jitter** sleeps
`delay/2 + uniform(0, delay/2)` — it never sleeps nothing, but it also spreads
the herd over only half the interval. Full jitter is the default here because it
is the variant that actually decorrelates.

```python
if policy.jitter == "full":
    return rand(0.0, capped), False
```

The cap matters too: `min(base * multiplier ** (attempt - 1), max_delay_s)`, so
the fourth retry of a long outage does not sleep for eight minutes.

### Honour `Retry-After`

When a server states a delay, it knows something the client does not — often the
exact moment the quota window rolls over. It overrides the computed backoff.

But it is also attacker-controlled and, more often, simply broken. So it is
capped by `max_retry_after_s`, and a header we cannot parse as a number (the
spec permits an HTTP-date as well as delta-seconds) falls back to the computed
backoff rather than being guessed at.

### And the off-by-one

```python
if attempt == policy.max_attempts:
    break  # do not sleep after the final attempt
```

Three attempts means two sleeps. Sleeping after the last one delays the
exception and buys nothing. This is the most common bug in hand-rolled ladders,
which is why there is a test named after it.

One more rule, enforced in the adapters rather than the ladder: both provider
SDKs are constructed with `max_retries=0`. The SDKs ship their own retry loops.
Leaving both running means the effective policy is the product of two policies
and the `attempts` you record is a lie. One ladder, ours.

## Money: reserve, do not report

A meter that only accumulates tells you about the money after it is gone. That
is a ledger, and a ledger is useful, but it is not a budget.

The gate has to come first:

```python
meter.reserve(worst_case_usd)  # raises BudgetExceeded — nothing sent yet
result, attempts = retry_call(...)
meter.record(completion)
```

"Worst case" means the prompt as measured plus the **full `max_tokens`** priced
at the output rate. Output length is unknown until the response arrives, and a
gate that assumes short answers is not a gate — it is an optimistic guess that
fails exactly when a model runs long, which is exactly when you needed it.

The reservation is discarded once real usage lands, so the ledger reports actual
spend and only the gate is pessimistic. That asymmetry is the point: refusing a
call you could have afforded costs you one retry with a higher limit. Allowing a
call you could not afford costs you money you did not have.

Two supporting decisions follow from taking this seriously.

**Token estimation is deliberately crude, and quarantined.** The pre-call
estimate is characters divided by four. That is wrong for code, wrong for
non-Latin scripts, and wrong by up to 35% between Claude tokenizer generations.
It is fine *here*, because its only consumer is a worst-case reservation that
errs toward refusing. Nothing else in the harness may use it, and Part 05
replaces it with a real `count_tokens` call.

**An unknown frontier model raises rather than quoting zero.** If you configure
a model that is not in the pricing table, the harness refuses. A silent `$0.00`
on a paid call does not merely mis-report — it turns the budget gate into a
no-op, because a call that costs nothing can never breach a limit. Unknown
*local* models fall back to free, because local inference genuinely costs
nothing per token and pulling a new Ollama tag should not require a code change.

## Where the paths genuinely differ

A facade that hides a real difference is lying, and a lying facade is worse than
none because you trust it.

Three differences are real, and the harness surfaces all three rather than
papering over them.

**Sampling.** `temperature` and `seed` work on the local path and are rejected
by current Claude models. The harness could silently drop them on the frontier
path. It does not: passing `temperature` to Opus 5 raises `ConfigError` with a
message naming `effort` as the replacement. A knob that is quietly ignored is
worse than one that is refused, because the ignored knob leaves you tuning a
parameter that has no effect and drawing conclusions from the noise.

Note that this makes `temperature=0.0` a live trap for anyone writing the check
themselves: `0.0` is falsy, so `if temperature:` lets it through to a 400. The
harness tests that case by name.

**Cache accounting.** `cache_read_tokens` is always zero locally. Ollama has no
prompt cache to report. The field exists on both paths so the record shape is
uniform, and it reads zero on the free path because that is true.

**Determinism.** The local path honours `seed`. The frontier path has no seed
parameter at all — and even where a seed exists, "temperature 0 is deterministic"
was never quite true for a hosted model, because batch composition affects
floating-point reduction order. If you need reproducibility, that is what the
fake path is for.

## Reading a failure

Four failures you will actually hit, and what each one means.

**`ConfigError: unknown frontier model 'claude-opus-6'`** — you configured a
model that is not in the pricing table. Add it to `fsllm/pricing.py` with its
real rates. The harness refuses rather than guessing, because a guessed price is
a broken budget.

**`ConfigError: claude-opus-5 does not accept temperature`** — the sampling
removal described above. Use `effort`, or move to the local path where
temperature is real.

**`RetryExhausted: all 4 attempts failed; last error: anthropic returned 529`** —
genuine upstream overload. The ladder did its job; the service is down. Check
`e.last_error` for the underlying `ProviderError`, which carries the status code
and any `Retry-After` the server sent.

**`BudgetExceeded: spent $0.4831 + estimate $0.0410 > limit $0.5000`** — working
as designed, and note that *nothing was sent*. The estimate is worst-case, so
the call might well have cost a fraction of that. Raise the limit deliberately
or lower `max_tokens`, which lowers the worst case directly.

The one failure that will *not* announce itself is a silent path switch. If a
notebook suddenly runs faster and costs nothing, check `completion.path` before
concluding your prompt got better. This is why `path` is on the record and why
`summary()` prints it first.

## What you have at the end

A function that costs nothing to call, tells the truth about what it spent, and
survives a rate limit:

```python
from fsllm import llm_call, budget

with budget(0.50) as meter:
    answer = llm_call("Name one failure mode of naive RAG.")

print(answer.text)
print(answer.summary())
# [local:ollama/llama3.2:1b] 24 in -> 41 out $0.000000 0.83s
print(meter.summary())
# 1 calls | 24 in / 41 out | $0.0000 of $0.50
```

Plus a preflight script that proves your machine, a test suite that runs with no
key, and the beginning of the product — a metered chat loop that Parts 02
through 05 will grow into v0.

The next part opens the model up: sampling, temperature, top-p, and why
"temperature 0" is not the same thing as determinism.
