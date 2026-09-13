# Capstone v0.29 — the probe can fail, and every column says which it is

v0.28 bounded what leaves the product. v0.29 is about the other direction: what
happens when somebody puts this thing behind a load balancer, a deadline and an
autoscaler, and every one of those three reads a signal the product has never
been asked to emit.

Six new commands. `/probe` is the increment.

```
/serve  /probe  /deploy  /stream  /image  /cold
```

## The product change: two probes, and one of them may say no

The surface gains two endpoints and loses an assumption:

```
GET  /livez   liveness    reads nothing downstream
GET  /readyz  readiness   reads the store, the model and the cache
POST /ask     work
POST /stream  work
```

The audited production service answers both questions from one `/health`. That
endpoint does a database round trip, a search-cluster stats call and an `await`
on the model server, and it is the path an orchestrator's liveness probe points
at — so a model server that is merely *slow* becomes a container that gets
killed, and killing it does not make the model server faster.

The second change is the code mapping. This version ships `degraded-503`:

- **`ok`** → 200
- **`degraded`** → 200, because a working instance with a cold cache is still a
  working instance
- **`down`** → 503

And the cache is declared **not required**. That one flag is what keeps a
billing problem from emptying the load-balancer pool.

## `/probe` — every world the readiness probe could be asked about

Three dependencies is eight worlds, and they are enumerated rather than sampled,
because the question is whether a code a load balancer reacts to is *reachable*
at all:

```
readiness under published:    8 scenarios, codes [200],      0 remove -- UNFAILABLE
readiness under degraded-503: 8 scenarios, codes [200, 503], 6 remove
readiness under strict:       8 scenarios, codes [200, 503], 7 remove
```

The published shape computes the right status — `"down"` is in its reachable
statuses — and the mapping throws it away. That is the whole defect, and the fix
is one branch.

The difference between the two shipping policies shows up on exactly one world:
the cache down and nothing else. `degraded-503` keeps the instance; `strict`
removes it, and removes every other instance at the same moment, for a failure
that changes no answer.

The command finishes with the counterfactual. Put the model server in the
liveness probe and a five-minute outage restarts the container **six times**,
`curable=False`, for two extra minutes of downtime the outage did not cause —
and a ninety-second model load behind the same schedule never boots at all.

## `/serve` — the surface, and what `--workers 4` does to it

`fsllm.serve.endpoints` reports whether one path is serving as more than one
kind of probe. This version's is not; the audited one's is.

Then the startup sequence. An ASGI lifespan runs inside **each** worker process,
so a step that claims a shared resource runs `workers` times. This product's
index build is a singleton, and under the worker count the audited `CMD` ships
it runs four times — three wasted executions and 3.6 extra seconds of startup.
The audited service starts a Telegram bot in its lifespan under the same flag,
which is four pollers on one token.

## `/deploy` — four deadlines, and the one retry that is too late

```
binding hop: client at 30s (3 of 4 deadlines can never fire)
amplification: 2x at the model, retrying hops ['app']
```

The application's retry is `fsllm.retry`'s ladder and is correct in isolation.
Behind a thirty-second client it needs 602 seconds, so its second attempt begins
after the caller has already gone: issued, routed, billed, and read by nobody.
`wasted` counts exactly that, and it is deliberately not the same number as
"this hop's timeout is too long" — a hop with no retries never wastes an attempt
however generous its timeout.

Raising the client to 120 seconds does not fix it. It promotes the edge at 60,
which nobody was thinking about.

## `/stream` — where a streamed failure is decided

Measured over a raw socket against FastAPI 0.141.1, Starlette 1.6.0 and uvicorn
0.52.4:

```
handler    HTTP 500  0 body bytes  codes still reachable [200, 500]
response   HTTP 200  0 body bytes  codes still reachable [200]
generator  HTTP 200  0 body bytes  codes still reachable [200]
```

The code is fixed when the handler **returns the response object**, so a
generator that raises on its first iteration — zero bytes written — is still a
200. Everything failable therefore runs before the response object exists, or
the endpoint cannot report a failure at all.

The rest of the command is what a client can tell. A dead stream leaves the
chunked body unterminated and almost no client library surfaces that, so an
application-level `done` frame is the only reliable signal. And this version's
conformance against the recording is 12/12 — it started at 10.

## `/image` — three Dockerfiles, built for real

```
single     1094.7 MB  root    no healthcheck  ships the build tool
published   142.5 MB  root    no healthcheck  copies the whole tree
hardened    142.5 MB  10001   healthcheck     copies what runs
```

The second stage is worth 7.68x. Copying only what runs rather than the
builder's whole working tree is worth **27 KB** — 0.019%. Optimise the base
image, not the copy.

Two things the recording caught that are not about size: the published image
reports version `0.1.0` on every build ever made from it, and its virtual
environment records interpreter 3.12.12 while the image runs 3.12.14.

## `/cold` — who pays, which percentile sees it, and the table

```
smooth   (generated) cold  24/400 = 0.0600  enters at p94.00
bursty   (generated) cold  50/400 = 0.1250  enters at p87.50
session  (derived)   cold   0/134 = 0.0000  enters at p100.00
modelled (exp(-rate*T))     0.0498          enters at p95.02
```

Same count, same mean gap, same elapsed time — and 2.1x the cold starts, because
clustering the requests lengthens the quiet periods between clusters. The model
and the measurement of the same mean rate land on opposite sides of p95.

Then the policy: 470 seconds to add one instance, a 60-second burst not served
by it, and a `+1` drift between what was configured and what was applied. Then
the table, whose last line is the part that matters:

```
columns: serve_ms=measured, boot_ms=measured,
load_ms=modelled, cold_share=measured|modelled
```

That union is computed across the rows, not copied from the first one.

## The banner

```
serve: readiness under the published mapping reaches [200] over 8 worlds;
this version reaches [200, 503]. 3 deadline(s) can never fire and 1
attempt(s) are issued too late -- /probe, /deploy
```

## Nineteenth time

`DATA28` was `parents[1] / "data"` in v0.28 and was correct there. Copied into
Part 29 it resolves to this part's serving fixtures, where `attempts.json`,
`replies.json` and `calls.json` do not exist — so `/attack`, `/guard`, `/egress`
and `/scrub` would each have printed one line about a file they could not find
and taken the banner's guard row with them, while `/oracle` and `/canary`, which
read no file, kept working. Re-pointed, docstring re-read, module header
re-read, and `DATA29` is now the single relative path.

Verified in both directions this time: with Part 29's three recordings moved
aside, `/stream`, `/image` and `/cold` each name the exact path they could not
read, and `/serve`, `/probe` and `/deploy` keep working because they read no
file.

## What is still open

- **The version endpoint is a constant.** `/image` reports it and nothing fixes
  it. That is Part 30's problem, because a registry is what makes a version
  worth emitting.
- **Nothing here opens a port.** The product is still a terminal session; what
  v0.29 adds is the ability to *price* the deployment it does not yet have.
  Part 31 is the front end, and the framing work in `/stream` is what it has to
  consume.
- **The model-load column is modelled.** Nothing in this repository loads a
  multi-gigabyte checkpoint, and the table says so rather than quietly folding
  it into a measured number.
