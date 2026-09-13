% Part 29 — Serving and deployment
% Fullstack LLM Engineering

# One service, three targets, one table

## The brief, word by word

- **One** service, so the deployment is what varies
- **Three** targets, so there is something to compare
- **One** table, so it lands where a person reads
- Every column says whether it was measured

::: notes
The audited pool ships a production FastAPI service, two Modal deployments four
lines apart, an agent-serving tutorial and a SageMaker autoscaling script. All
four run. None of them measures itself.
:::

## Start at the smallest endpoint

- It is the one the load balancer reads
- The audited `/health` starts at `"ok"`
- It is assigned `"degraded"` in three places
- It is assigned `"unhealthy"` in none
- There is no `HTTPException` anywhere in it

::: notes
Its own docstring says "for monitoring and load balancer probes". So the
question is not whether it is careful; it is whether any arrangement of outages
produces a code a load balancer reacts to.
:::

# The probe that cannot fail

## Eight worlds, one status code

```
published: 8 scenarios, codes [200]
           0 remove the instance
strict:    8 scenarios, codes [200, 503]
           7 remove the instance

```

- Enumerated, not sampled
- Part 25's `vacuous`, at the load balancer

::: notes
unfailable() walks every subset of the probe's dependencies. Eight worlds for
three dependencies, and the published shape returns 200 in all eight -- with the
database, the search cluster and the model server all dead.
:::

## The answer is computed and thrown away

- The status field says `"down"`
- The code mapping returns 200 anyway
- The fix is one branch, four lines
- `code_for(status, "strict")`

::: notes
This is the shape that keeps recurring: the instrument computes the right
number and the reporting layer discards it. Part 14's get_last_execution,
Part 15's clipped cap, Part 12's partial graph.
:::

## Three questions, not one

- Startup: has it finished booting? Delays the rest
- Liveness: is it running? **Kills the container**
- Readiness: can it serve? Removes it from the pool
- Only readiness may read a dependency

::: notes
The audited endpoint reads three dependencies and is the only health path the
service exposes, so it is what a liveness probe points at.
:::

## A dependency in a liveness probe

```
300s model outage -> 6 restarts
curable=False
extra downtime 120s

```

- Restarting cannot mend another process
- `curable` is the column a count lacks

::: notes
Six restarts that cannot help, plus two minutes of unavailability the outage
itself did not cause. On a dashboard this looks like a crashing application.
:::

# One deadline in a chain of deadlines

## Four timeouts, one fires

| hop | timeout | fires? |
|---|---|---|
| client | 30s | yes |
| edge | 60s | no |
| app | 300s | no |
| model | 1800s | no |

::: notes
The audited serverless handler declares timeout=1800 for a call that generates
five tokens. Raise the client to 120 to "stop the timeouts" and the edge at 60
silently becomes the answer.
:::

## Retries multiply

```
client x2 -> edge x2 -> app x2
= 8 requests at the model

```

- One retry ladder per layer is a ladder per layer
- None of them can see the others
- `fsllm.retry`'s invariant, one level out

::: notes
Eight full prompts for one browser request. And a retry that begins after its
caller has gone is issued, routed, scheduled and billed, with nobody left to
read the answer.
:::

# The stream

## The status is fixed before the first byte

```
raise in the generator, first pass
  -> 200, chunked, 0 bytes
raise before the response object
  -> 500

```

- Measured over a raw socket
- Not inferred: a test client disagrees

::: notes
FastAPI 0.141.1, Starlette 1.6.0, uvicorn 0.52.4. The code is decided when the
handler returns the response object, not when a byte is written.
:::

## The same outage, two status codes

- `/ask` does the work in the handler: **500**
- `/stream` does it in the generator: **200**
- Same service, same failure, two answers
- Everything failable runs before the response

::: notes
The audited streaming endpoint puts its cache lookup, embedding, search, prompt
build and generation inside the generator. Its non-streaming twin does not.
:::

## A dead stream looks finished

```
died mid-stream   decidable=False
no terminator     decidable=False
with a done frame decidable=True

```

- Chunked framing carries it; clients ignore it
- Only the application can signal the end

::: notes
The audited service sends a done frame. The tutorial does not, so every one of
its streams is indistinguishable from one that died.
:::

## Two more, in the same endpoint

- SSE frames declared as `text/plain`
- The declared type reaches the client unchanged
- A browser `EventSource` refuses to connect
- The cached path re-joins on whitespace
- Newlines and double spaces do not survive

::: notes
The last one is a correctness bug wearing a performance hat: which answer you
get depends on whether somebody asked earlier. No latency table has a column
for "the answer changed".
:::

# The image

## Three Dockerfiles, one service

| shape | size | user | health |
|---|---|---|---|
| single | 1094.7 MB | root | no |
| published | 142.5 MB | root | no |
| hardened | 142.5 MB | 10001 | yes |

::: notes
Built for real on one machine. The single-stage image ships the 52.5 MB uv
binary and a full Debian base to production.
:::

## Optimise the FROM, not the COPY

```
second stage:        952 MB
copying only .venv:   27 KB

```

- The multi-stage build is worth 7.68x
- The part everybody argues about is 0.019%
- Non-root and a health check cost nothing

::: notes
The published shape does COPY --from=base /app /app when /app/.venv and
/app/src are what runs. Measured, that is 27 KB of a 143 MB image.
:::

## Two things that are not about size

- The image reports version `0.1.0` forever
- `ARG VERSION` has a default; nobody overrides it
- The venv records interpreter 3.12.12
- The image runs 3.12.14, and nothing checks
- Pure Python survives it. A C extension would not

::: notes
Part 17's rule that the default is the lossy branch, on a Dockerfile. And a
venv carrying a claim about an interpreter that is not in the image.
:::

## Layer order is the whole rebuild cost

```
edit src/app.py -> 6 steps rebuilt
edit uv.lock    -> 9 steps rebuilt

```

- Dirty from the first step whose input moved
- Which is why the install goes above the copy
- The audited Dockerfile gets this right

::: notes
invalidates() is a static reading and needs no daemon. Reporting what a source
gets right matters as much as reporting what it gets wrong.
:::

# The cold start

## It is a property of the gaps

| shape | mean gap | cold share |
|---|---|---|
| smooth | 41.0s | 0.0600 |
| bursty | 41.0s | 0.1250 |
| session | 13.4s | 0.0000 |
| modelled | n/a | 0.0498 |

::: notes
Same count, same mean gap, same elapsed time. Clustering the requests lengthens
the quiet periods, and a quiet period is the only thing a cold start is a
function of. The real 135-call session never goes cold at all.
:::

## Which percentile can see it

```
0.0498 enters at p95.02 -> p99 only
0.0600 enters at p94.00 -> p95 and p99

```

- The same mean rate, one point apart
- Model and measurement straddle p95
- A p99 needs 100 observations to mean it

::: notes
One subtraction: the cold requests are the slowest `share` of the distribution,
so nothing below 1-share can see them. Sampling noise decides whether your
objective sees the cold start at all.
:::

# Autoscaling

## The number you set is not the number applied

```
configured 4.0 -> applied 5.0

```

- `target_value + 1`, with a comment calling it an example
- The interface declares `describe_scaling_policies`
- Nothing ever calls it
- Reading it back is two lines

::: notes
The object says four, the cloud holds five, and no code path puts the two in
the same place. That is how a silent +1 survives.
:::

## Eight minutes to add one instance

```
180s alarm + 200s cooldown + 90s boot
= 470s

```

- A 60s burst: not served by the policy
- A 600s burst: served
- Simulated, capacity arrives 140s too late

::: notes
Three datapoints at sixty seconds, the script's hardcoded cooldown, and a
container that starts and loads a model. Nobody adds them up.
:::

## The metric cannot see the work

```
invocations: spread 18.8x, observed cv 0.00
tokens:      spread 18.8x, observed cv 1.18

```

- Four tokens and seventy-five are one invocation
- The workload varies; the signal does not
- The metric that tracks work is not published

::: notes
Measured on the 135 real calls this curriculum already has committed. Only the
application knows its own token counts, which is why no managed service offers
that metric.
:::

## Two more knobs, one exposed

- Cooldowns hardcoded equal, and not in the constructor
- Scaling out late drops requests
- Scaling in late costs money
- `min_capacity` taken from the *initial* count
- So the endpoint can never scale to zero

::: notes
Equal cooldowns are a bet that the two errors cost the same. Where you start
and what your floor is are two decisions wearing one name.
:::

# The table

## Five rows and a class line

```
in-process   0.0004ms  control
container    1.7809ms  +1.78ms
+ ingress    2.7023ms  +0.92ms
scale-to-0   E[87ms]   6% cold
per-request  E[46s]    100% cold

```

- The control row is the cost of serving at all

::: notes
Four orders of magnitude from in-process to loopback -- enormous for a trivial
handler, 0.2% of a real one. No source in the pool publishes the control row.
:::

## The line underneath is the table

```
serve_ms=measured
boot_ms=measured
load_ms=modelled
cold_share=measured|modelled

```

- Unioned across rows, not copied from row zero
- The ledger refuses to average across it

::: notes
A table whose cold-start column is measured in four rows and modelled in the
fifth has to say so. Sixth unit a ledger here refuses to average across, after
tools, bound, budget, basis and kind.
:::

## What was measured and what was not

- Measured: image sizes, cold starts, three latencies
- Named machine, daemon version, date
- Modelled: the model-load column
- A local daemon is a **floor** on a registry pull
- So the 952 MB is invisible here and decisive there

::: notes
The three recordings do not regenerate byte-identically and do not pretend to.
Everything derived from them does.
:::

## Measure the difference, not the level

```
two-hop minus loopback: +0.9ms, stable
either arm's level:     +/-9% per run

```

- The first run said a proxy made it faster
- Interleaving the arms removed it
- Part 27's pooling rule, one level down

::: notes
Arm by arm, immediately after readiness. Take both arms in the same run and
never compare an arm from one session with one from another.
:::

## The extra earned its place by failing

- `fastapi` is the fourth extra CI installs
- `starlette` and `uvicorn` were already here
- Pulled in by the Part 20 MCP extra
- Marginal cost: two distributions, one megabyte
- Conformance started at **10 of 12**

::: notes
Both failures were a bug in the reference file: `from __future__ import
annotations` plus a locally imported Response type makes FastAPI treat the
parameter as a required query string and answer 422. Nothing raises.
:::
