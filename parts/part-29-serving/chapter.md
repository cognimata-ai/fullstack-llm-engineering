# Part 29 — Serving and deployment

## One service, three deployment targets, one latency table

The brief is a sentence long and every word in it is load-bearing. *One* service,
so the thing being compared is the deployment and not the code. *Three* targets,
so there is something to compare. *One* latency table, so the comparison lands
somewhere a person can read.

What the audited pool gives us is a production FastAPI service in front of
Ollama, two Modal deployments of the same model that differ by four lines, a
tutorial on serving an agent over HTTP, and a SageMaker autoscaling script. All
four run. None of them measures itself.

That gap is this part. Everything below is either arithmetic you can do before
a token is sent, or a measurement taken on one named machine and committed with
the machine's name attached. The chapter says which, per column, because a
deployment table that mixes a measured local number with a modelled cloud one
and does not say which is the failure mode the part exists to avoid.

## A health check that cannot fail is not a health check

Start with the smallest endpoint in the service, because it is the one the load
balancer reads.

The audited production service has a `/health` whose docstring says it is *"for
monitoring and load balancer probes"*. It initialises `overall_status = "ok"`,
assigns `"degraded"` in three places, and assigns `"unhealthy"` in none. It
returns a response model. There is no `HTTPException` anywhere in it.

So there is no arrangement of dependency outages that makes it return a
non-2xx. Not a claim from reading the code — measured, by standing a real ASGI
stack up and asking it, over all eight subsets of its three dependencies:

```
readiness under published: 8 scenarios, codes [200],
0 remove the instance -- UNFAILABLE
readiness under strict:    8 scenarios, codes [200, 503],
7 remove the instance
```

Eight worlds, one status code. A load balancer reading the status line sees a
healthy instance with its database, its search cluster and its model server all
dead. This is Part 25's `vacuous` standing at the load balancer, and it needs
the same instrument: `unfailable` enumerates rather than samples, because the
question is whether a code is *reachable* and not how often it happens.

The sharpest part is that the endpoint computes the right answer. Its status
field says `"down"`. The mapping from status to HTTP code throws it away, and
that mapping is one branch. `code_for(status, "strict")` is four lines.

## Two questions, two probes, and the expensive mistake

There is a second thing wrong with that endpoint and it is worse than the first,
because it fails in the direction of an outage rather than the direction of
silence.

An orchestrator asks three questions, not one. *Has this process finished
booting?* Failing that delays the others. *Is this process still running?*
Failing that **kills the container**. *Can this process serve a request right
now?* Failing that takes the instance out of the pool and changes nothing else.

Only the third is allowed to read a dependency. The audited endpoint reads three
— a database round trip, a search-cluster stats call, and an `await` on the
model server — and it is the only health path the service exposes, so it is what
a liveness probe points at.

Put a model server in a liveness probe and a model server that is merely slow
becomes a container that gets killed. Restarting does not make the model server
faster:

```
a 300s model outage restarts the container 6 times
curable=False; extra downtime 120s
```

Six restarts, none of which can help, and two extra minutes of unavailability
that the outage itself did not cause. `curable` is the column a restart count on
its own does not have — and that is why it is a field rather than a footnote. A
dashboard showing six restarts looks like a crashing application. It is a
working application being executed repeatedly for somebody else's failure.

The same arithmetic bites at the other end. A model that takes ninety seconds to
load, behind a liveness probe with a ten-second period and three failures, is
killed at thirty seconds. Every time. `boots_before` reports `survives=False,
margin -60s`, and a **startup** probe is the whole reason that answer can be
made yes without making the liveness probe lax.

## A deadline chain has exactly one deadline in it

Now the other direction: what happens when the request is slow rather than the
instance being sick.

The audited serverless handler declares `timeout=1800` for a call that generates
five tokens. In front of it, in any real deployment, sit an application, an
edge, and a browser. Four timeouts:

| hop | timeout | can it fire? |
|---|---|---|
| client | 30s | yes |
| edge | 60s | no |
| app | 300s | no |
| model | 1800s | no |

Only the 30 ever fires. The other three are configuration nobody can observe —
and raising the client to 120 to "stop the timeouts" silently promotes the edge
to 60, which is the number nobody was thinking about. `binding` computes the
running minimum and names the hops above it; `unreachable` is empty exactly when
the deadlines decrease inwards, which is the only arrangement in which each hop
has room to handle its own error.

Retries make it multiplicative rather than additive. Three hops retrying once
each is up to eight requests at the model for one at the browser, and each of
the eight is a full prompt. That is this repository's own `fsllm.retry`
invariant — *one retry ladder, because two make the attempt count a lie* —
restated at deployment scale, where none of the layers can see the others.

And a retry whose attempt *begins* after its caller has already gone is not a
retry at all. It is a request that is issued, routed, scheduled and billed, and
whose answer nobody is left to read. `budgets` separates that from the milder
complaint: a hop can begin an attempt in time and still have a timeout too large
to ever fire, which is the per-attempt form of `unreachable`.

## A streamed response's status is decided before the first byte

The streaming endpoint is where serving stops being plumbing.

Measured over a raw socket against FastAPI 0.141.1, Starlette 1.6.0 and uvicorn
0.52.4 — not inferred, because a test client and the wire disagree about this:

```
stream-late-error       HTTP 200  chunked  terminated=False  58B
stream-early-error      HTTP 200  chunked  terminated=False   0B
stream-before-response  HTTP 500  not chunked               21B
```

A generator that raises on its **first** iteration, before producing a single
byte, still yields `200 OK`. Raise four lines earlier, before the
`StreamingResponse` object is constructed, and it is a `500`. So the status code
is fixed when the handler *returns the response object*, not when the first byte
is written, and no amount of care inside the generator changes it.

The consequence lands on the audited service directly. Its `/stream` endpoint
does its cache lookup, its embedding call, its search, its prompt build and its
generation **inside** the generator. Its `/ask` endpoint does the same work in
the handler. So a search-cluster outage is a `500` from one endpoint and, from
the other, a `200` whose body carries an error frame — the same failure, the
same service, two status codes, decided by which path the caller took.

Everything failable has to run before the response object exists. That is not a
style preference; it is the only arrangement in which a streaming endpoint can
report a failure at all.

## A dead stream and a finished stream are the same bytes

The second framing question is what the client can tell.

A failed stream leaves HTTP's chunked body unterminated — the zero-length chunk
never arrives. That difference is on the wire and almost no client library
surfaces it. A reader looping until EOF sees a complete body and no error.

So the only reliable signal is one the application puts there:

```
died mid-stream    decidable=False  (the body just stops)
no terminator      decidable=False  (only the chunk marker)
with a done frame  decidable=True   (the app said so)
```

The audited service sends a `done` frame and the tutorial does not, so every one
of the tutorial's streams is indistinguishable from one that died. The audited
service then loses the point again at the content type: its frames are
`data: {...}` separated by blank lines, which is Server-Sent Events exactly, and
it declares `media_type="text/plain"`. Measured, the declared type reaches the
client unchanged — the server does not correct it — so a browser `EventSource`
refuses to connect to an endpoint that is speaking its protocol perfectly.

One more, and it is a correctness bug wearing a performance hat. That endpoint
serves a cached answer by splitting it on whitespace and re-joining with single
spaces. Newlines and runs of spaces do not survive, so a markdown list arrives
as one paragraph — and which one you get depends on whether somebody asked the
same question earlier. No latency table has a column for *the answer changed*.

## The second stage is worth 952 MB and the discipline inside it is worth 27 KB

Three Dockerfiles for one service, built for real:

| shape | size | user | health |
|---|---|---|---|
| single | 1094.7 MB | root | no |
| published | 142.5 MB | root | no |
| hardened | 142.5 MB | 10001 | yes |

The multi-stage build is worth 7.68x — 952 MB, almost all of it the Debian
builder image plus the 52.5 MB `uv` binary that a single-stage build ships to
production.

The part everybody argues about is worth nothing. The published shape copies the
builder's entire working tree across the stage boundary when `/app/.venv` and
`/app/src` are what runs. Measured, that costs **27 KB** — 0.019% of the image.
Optimise the base image, not the copy.

What the hardened shape buys instead is free and is not bytes: a non-root user,
a declared health check, and two more layers than the shape it beats. Layer count
is not size.

The recording caught two more things, neither of them about the image at all.

The published image reports version `0.1.0` on every build ever made from it,
because `ARG VERSION=0.1.0` has a default and nobody passes `--build-arg`.
Building with one gives `1.2.3`, so the mechanism works; the default is the
problem, and the symptom is a version endpoint that is a constant. Part 17's
rule that *the default is the lossy branch*, on a Dockerfile.

And the virtual environment records the interpreter that built it. Here
`pyvenv.cfg` says 3.12.12 and the image runs 3.12.14, built by different
compilers. It works — pure-Python wheels, same minor version — and nothing
checks it. Add a C extension, or move a minor version, and it becomes an
`ImportError` on the first request rather than a failure at build time.

## The layer order is the only thing that makes a rebuild cheap

`invalidates` is a static reading of a Dockerfile and it takes no daemon:

```
editing src/app.py rebuilds  6 steps, keeps 11
editing uv.lock    rebuilds  9 steps, keeps  8
```

A layer is rebuilt when its own input changed or when anything before it in the
same stage was, and a stage is dirty from the first cross-stage copy it makes
out of a dirty stage. Those counts are instructions rather than filesystem
layers, which is why both include the metadata lines at the end. That is the
entire rule, and it is why the dependency install goes **above** the source
copy: put the source copy first and every one-line edit re-resolves the
lockfile.

The audited Dockerfile gets this right, and saying so matters as much as
reporting what it gets wrong.

## A cold-start share is a property of the gaps, not of the rate

The two audited Modal deployments are the same program twice. One loads the
model in a container-enter hook; the other loads it **inside the request**, so
every call pays a multi-gigabyte download, a four-bit quantisation and an
adapter merge in order to generate five tokens. Between them sits
`MIN_CONTAINERS = 0` and a comment saying the container goes cold after two
minutes.

Nobody prices it. The price is a closed form. A request is cold exactly when the
gap before it exceeded the idle timeout, so the share is a statement about how
the traffic is *arranged*:

| shape | mean gap | cold share |
|---|---|---|
| smooth | 41.0s | 0.0600 |
| bursty | 41.0s | 0.1250 |
| session | 13.4s | 0.0000 |
| modelled | — | 0.0498 |

The first two have the same request count, the same mean gap and the same total
elapsed time. They differ only in arrangement, and the bursty one pays **2.1x**
the cold starts — because clustering the requests lengthens the quiet periods
between clusters, and a quiet period is the only thing a cold start is a
function of. The Poisson model `exp(-rate * timeout)` gives one answer for both
and understates the bursty one by two and a half times.

The third row is a real session of 135 calls from Part 27, and it goes cold
**never**. That is worth saying plainly: on dense traffic, scale-to-zero costs
nothing and the whole question is moot. The cold start is a tail event about
your quiet hours.

## Which percentile can see it, and the answer is a knife-edge

A cold population occupies the slowest `share` of the distribution, so nothing
below one minus that share can see it. One subtraction:

```
share 0.0498 enters at p95.02 -- visible to p99
share 0.0600 enters at p94.00 -- visible to p95, p99
```

Those are the modelled and measured shares of the **same mean rate**, one
percentage point apart, and they land on opposite sides of the percentile most
objectives are written in. Sampling noise on four hundred arrivals decides
whether your p95 can see the cold start at all.

And a p99 that can see it needs a hundred observations before it stops being the
single worst run — Part 27's `smallest_n`, arriving here as the reason a
deployment comparison needs more trials than anybody runs. A p99 over twelve
deploys is the slowest of twelve deploys.

## The policy reacts in eight minutes and the metric cannot see the work

The authored half of this part is autoscaling, because no repository in the pool
treats it as a topic. The one script that exists sets up a SageMaker
target-tracking policy, and reading it against its own interface gives three
findings.

The first is a number that is not the number you asked for:

```
configured target 4.0, applied target 5.0
  [DRIFT] target_value: configured 4.0, applied 5.0
```

The script does `target_value=self.target_value + 1` with a comment calling it
an example adjustment. So the object says four and the cloud holds five. Its own
interface declares `describe_scaling_policies` and `describe_scalable_targets`,
and nothing calls either — which is exactly how a silent `+ 1` survives. Reading
the policy back and comparing is two lines.

The second is the reaction time nobody adds up:

```
470s to add one instance (180s alarm + 200s cooldown + 90s boot)
  a 60s burst is served by that policy: False
  a 600s burst is served by that policy: True
```

Three alarm datapoints at sixty seconds, plus the script's hardcoded
two-hundred-second cooldown, plus a container that starts and loads a model.
Nearly eight minutes. A burst shorter than that is served entirely by the
capacity that already existed, and the instances the policy adds arrive in time
to be scaled back in. Simulated against a sixty-second burst, capacity arrives
at 260 seconds — 140 seconds after the load ended — and 190 requests were shed
in the meantime.

The cooldowns are also equal, and hardcoded in a class whose constructor exposes
neither. Equal cooldowns are a bet that scaling out late and scaling in late
cost the same. Scaling out late drops requests; scaling in late costs money. And
the minimum capacity is taken from the *initial* capacity, which are two
different decisions wearing one name: where you start is a deployment choice,
the floor is a cost choice, and using the first as the second means the endpoint
can never scale to zero at all.

The third finding is about the metric:

```
invocations-per-instance is blind to the work: 135 calls,
spread 18.8x, cv 1.18, observed cv 0.00
```

`InvocationsPerCopy` counts requests. A call that generates four tokens and one
that generates seventy-five are one invocation each, so a policy holding four
invocations per instance is holding a number whose work content varies by nearly
twenty times. The workload varies and the signal does not — which is why `Signal`
carries both numbers rather than one. The metric that would track the work is
tokens per instance, and no managed service publishes it, because only the
application knows it.

## The table, and the line underneath it

Five rows, four of them measured on this machine:

```
target                     mode          serve    cold  share
in-process (control)       always-on    0.0004     0.0  0.000
container                  always-on    1.7809  1426.6  0.000
container + ingress        always-on    2.7023  1426.6  0.000
scale-to-zero              scale-to-zero 1.7809 1426.6  0.060
per-request (+model load)  per-request  1.7809 46426.6  1.000
```

Read the control row first. Serving the same handler over loopback rather than
calling it in process costs four orders of magnitude. For a handler that does
nothing that is enormous; for a handler that calls a model for a second it is
0.2% of the request. A latency table without the control row cannot tell you
which of those situations you are in, and no source in the pool publishes one.

Then the ingress row: one extra hop is 0.92 ms, measured. That number is small,
stable and almost never quoted, and it is the only honest way to price "put a
load balancer in front of it".

Then the cold column. Scale-to-zero is 1.78 ms warm and its *expected* cost is
fifty times that, entirely because of the 6% of requests that wait for a
container. And the per-request row — the same service four lines apart in the
audited source — is twenty-six thousand times the expected cost of the always-on
one.

The last line of the table is the part that matters:

```
columns: serve_ms=measured, boot_ms=measured,
load_ms=modelled, cold_share=measured|modelled
```

That union is computed across the rows rather than copied from the first one,
because a table whose cold-start column is measured in four rows and modelled in
the fifth has to say so. Reading the class off row zero is precisely how a mixed
table gets published as a uniform one.

And `DeployLedger.comparable()` refuses to average across the provenance of the
cold-start share — the **sixth** unit a ledger in this curriculum refuses to
average across, after Part 14's `tools`, Part 18's `bound`, Part 19's `budget`,
Parts 22 and 23's cost `basis`, and Part 28's control `kind`. As in every one of
those, the refusal comes back as a string rather than an exception, because the
right answer is usually to publish both rows with the sentence in the caption.

## What was measured, and what was not

Three things here are measurements on one machine and carry the machine's name,
the daemon version and the date: the image sizes, the container cold starts, and
the three serving latencies. They do not regenerate byte-identically and do not
pretend to. Everything derived from them does.

Two things are not measured and say so. The model-load column is a parameter
somebody chose; nothing in this repository loads a multi-gigabyte checkpoint.
And the cold starts here are a local daemon with every layer already present, so
they are a **floor** on what a registry pull costs rather than an estimate of
it — which also means the 952 MB the multi-stage build saves is invisible in
this column and decisive in a real one.

One methodological note, because it changed a number. The first serving
measurement was taken arm by arm, each arm immediately after the previous one,
and it reported that adding a proxy hop made the service *faster*. Interleaving
the arms — one request to each, in turn, four hundred times — removed it. The
difference between two arms is stable at about 0.9 ms across every run; the
level of either arm moves by 9% between runs. Measure the difference, take both
arms in the same run, and never compare an arm from one session against an arm
from another. That is Part 27's rule about pooling percentiles across shards,
arriving one level down.

## What this part leaves for the next one

Part 30 is the registry and the eval gate: the artifact this part ships has to
be versioned, rolled forward and rolled back, and the version endpoint here is a
constant until somebody fixes it. Part 31 is the user-facing layer, and the
framing work here — the `done` frame, the media type, the status that is fixed
before the first byte — is what that front end has to consume.

And one thing is now decided that was open three times. `fastapi` joins
`langgraph`, `mcp` and `opentelemetry-sdk` as an extra CI installs, on exactly
the same three-reason test, and it is the cheapest admission in the tree by an
order of magnitude: `starlette` and `uvicorn` were **already installed**, pulled
in as transitive dependencies of the Part 20 MCP extra for a transport this
curriculum never uses. The marginal cost of an ASGI framework here is two
distributions and a megabyte.

The extra earned its place the way the others did. The conformance suite between
this module's reading of HTTP serving and a real stack started at **10 of 12**,
and both failures were a bug in the file that was supposed to be the reference.
A `__future__` annotations import plus a locally-imported `Response` type means
FastAPI cannot resolve the annotation, decides the parameter is a required query
string, and answers **422** on every request — to a health endpoint, with
nothing raised and nothing logged. A strict readiness probe implemented that way
removes every instance from the pool permanently, which is worse than the
unfailable probe it was meant to fix.

That observation is in the recording as a thirteenth row. It is not one of the
twelve scenarios, because it is a fact about a framework rather than about
serving. It is committed because it happened.
