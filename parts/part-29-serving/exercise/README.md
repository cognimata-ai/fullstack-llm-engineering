# Exercise 29 — make the probe able to fail, and say which column is measured

Nineteen functions in `starter.py`, graded by 138 checks.

```bash
make grade PART=part-29-serving
```

Nothing here needs a model, a key, a network or a Docker daemon. A probe is a
list of dependency names, a deadline chain is four numbers, a Dockerfile is a
list of instructions, and a traffic shape is a list of gaps. That is the
argument of the part rather than a limitation of it: **the decisions that break
a deployment are decidable before it is deployed**, and almost none of them are
in the code that serves the request.

---

## Group one — the probe

`probe_status` · `code_for` · `reachable_codes` · `cascading` · `restarts`

The production service in the audited pool has a `/health` whose docstring says
it is *"for monitoring and load balancer probes"*. It initialises
`overall_status = "ok"`, assigns `"degraded"` in three places, assigns
`"unhealthy"` in none, and has no `HTTPException` anywhere on the path.

So the interesting question is not whether it is careful. It is whether any
arrangement of dependency outages produces a code a load balancer reacts to —
and that question is answered by **enumeration**, not by sampling. Three
dependencies is eight worlds. `reachable_codes` walks all of them.

Two things worth being careful about:

- **`down` beats `degraded`, whatever the order.** A required dependency being
  unavailable is not softened by an optional one being fine. Stop at the first
  required failure rather than letting a later check overwrite the verdict.
- **A liveness probe is a different object.** Failing readiness takes the
  instance out of the pool. Failing liveness **kills the container**, and if
  what made it fail was another process, restarting cannot help. `restarts`
  returns `curable` for exactly that reason: a restart count on its own reads as
  a crashing application when it is a working one being executed repeatedly for
  somebody else's outage.

## Group two — the deadline chain

`binding_hop` · `amplification_factor` · `attempt_budgets`

A browser at 30 seconds, an edge at 60, an application at 300, and a serverless
handler that declares 1800 for a call that generates five tokens. Only one of
those four ever fires.

- **`unreachable` is about the budget above a hop, not about the global
  minimum.** The outermost hop is never in it — nothing constrains it. An
  inward-decreasing chain has none at all, and that is the arrangement in which
  every hop has room to handle its own error.
- **Retries multiply.** Three hops retrying once each is eight requests at the
  innermost hop for one at the browser, and none of the three layers can see the
  others.
- **`started`, `completed` and `wasted` are three different numbers.** An
  attempt that *begins* after the caller has gone is pure waste: issued, routed,
  billed, read by nobody. An attempt that begins in time but cannot run to its
  own timeout may still succeed — it just means that hop's timeout is
  decoration. A hop with no retries never wastes an attempt, however generous
  its timeout, and a function that conflates the two says otherwise.

## Group three — the stream

`status_after` · `end_is_decidable` · `replay_divergence` · `worker_repeats`

Measured against a real ASGI stack over a raw socket: a generator that raises on
its **first** iteration, before producing a single byte, still yields `200 OK`
with a chunked body that is never terminated. Raise four lines earlier, before
the response object is constructed, and it is a `500`.

The status code is therefore fixed when the handler *returns the response
object*. Everything failable has to happen before that, or the endpoint cannot
report a failure at all.

- **A failed stream and a finished one are the same bytes** to any client that
  reads until EOF. HTTP's chunked framing does carry the difference and almost
  no client library surfaces it, so `decidable` is true only when the
  application put a terminator there itself.
- **`replay_divergence` is a correctness check wearing a performance hat.** The
  published cached-streaming path reassembles an answer from whitespace-split
  tokens, so a markdown list comes back as one paragraph — and which one you get
  depends on whether somebody asked the same question earlier.
- **An ASGI lifespan runs once per worker.** A step that claims a shared
  resource under `--workers 4` claims it four times, and nothing in the code
  says so.

## Group four — the deployment

`rebuilt_by` · `cold_start_share` · `modelled_cold_share` ·
`first_visible_quantile` · `mixture_percentile` · `reaction_time` ·
`metric_signal`

- **A layer is dirty from the first step whose input moved**, and everything
  after it in the same stage is dirty too. That one rule is why the dependency
  install goes above the source copy.
- **A cold-start share is a property of the gaps, not of the rate.** Two traffic
  shapes with the same request count, the same mean gap and the same total
  elapsed time can differ by a factor of two, because clustering the requests
  lengthens the quiet periods between clusters. `modelled_cold_share` is the
  memoryless estimate and it cannot see that.
- **One subtraction decides which percentile can see it.** The cold requests are
  the slowest `share` of the distribution, so nothing below one minus that share
  can. A 5% share is visible to a p95 and a 2% share is not, and the modelled
  and measured shares of one workload can land on opposite sides of that line.
- **`reaction_time` is three delays nobody adds up**: the alarm has to breach
  for several periods, the cooldown has to expire, and then a container has to
  start and load a model.
- **`metric_signal` reports two coefficients of variation and the pair is the
  point.** A metric that counts invocations observes zero variation however much
  the workload varies, because to it every request is a 1.

---

## Running it

```bash
make grade PART=part-29-serving          # your work
FSLLM_EXERCISE_MODULE=solution \
  uv run pytest parts/part-29-serving/exercise -q   # the reference answer
```

`fixtures.py` holds every record these functions take and return, plus three
given helpers: `mean`, `stdev` and `subsets`. Read it first — `subsets` is the
whole of group one's first half.
