% Part 26 — Observability: spans, traces and root-cause
% Fullstack LLM Engineering

## The run that sends no signal

An agent answered a question about a supplier's certification. It said *I don't
know*. Nothing raised. The run took the usual time, spent the usual fraction of
a cent, made the usual number of calls, and every span in its trace carries the
status OpenTelemetry gives a span nobody thought about. The error panel did not
move. The latency panel did not move. The cost panel did not move.

Somewhere in that trace is the reason, and the reason is one span.

This part is about getting from the first paragraph to the second. Two of the
repositories this curriculum audits write down what an agent span should carry,
in tables good enough to implement from; a third wires OpenTelemetry into a real
agent and produces a trace with exactly one hand-made span in it; a fourth tours
a hosted dashboard. Not one of them walks a wrong answer back to a cause. The
gap is not laziness, and finding out why is most of the work.

Everything measured below is offline. No model is called anywhere in this part.

## What a tree can and cannot tell you

A trace is a run as a tree of spans, and the tree is real: it groups, it nests,
it renders, and opening one is genuinely better than reading a log. Here is a
two-call run from this part's corpus.

```
agent.run  218.7ms
  agent.step  57.1ms
    model.call  47.7ms
    tool.lookup  3.4ms
  agent.step  78.8ms
    model.call  51.1ms
    tool.search  21.7ms
  agent.step  82.8ms
    model.call  76.8ms
```

Two levels under the root, and that is not a simplification we chose. Part 13's
`AgentRun` is a tuple of steps, each holding a tuple of results. There is no
record anywhere in it of which tool result changed which later claim, so no
instrumentation can emit that edge. Parent and child here mean *happened
during*. They never mean *caused*.

Which is fine, as long as nobody says otherwise. Every audited source calls the
tree *the debugging surface*, and it is a surface that answers **where** and
**when**. The *why* needs something else, and that something else is the second
half of this part.

Before that, three things the tree does answer, and which nothing in the pool
computes.

### A root is not an orphan

A span with no parent is a **root**. More than one means trace context did not
cross a boundary and the run started a second trace. A span whose parent is
named and absent is an **orphan**: its parent was dropped, sampled away, or
exported somewhere else. Different failure, different fix, and a list view shows
neither.

One audited chapter names the symptom — *"flat pile of disconnected spans"* —
and says to alarm on tree shape, orphan-span rate and one root per run, rather
than on span volume. That is exactly right, and it is six numbers nobody writes.
`fsllm.trace.shape` is those six.

There is a trap in the data on the way in. The reference SDK exports **children
before parents**, because a child ends first. Anything that walks the arriving
list in order and expects to have seen a parent already reports every child as
an orphan.

### The clock does not add up, twice

The root's duration is not the sum of its children's, and the two ways it fails
to add up are different findings.

Subtract the **union** of the children's intervals from the parent and what is
left is time no child covers at all: prompt assembly, post-processing, a queue
wait. It is the part of a latency budget nobody can optimise because nobody has
measured it. Subtract the union from the **sum** and what is left is
concurrency — a trace with two tools running at once has a child total larger
than its root, which reads as an arithmetic error to anyone adding up a span
list.

On the six trace shapes this part ships, the clean one reports zero and zero,
the concurrent one reports a 260ms overlap with no gap, and the one built around
a gap reports 200ms nobody instrumented with no overlap.

Both are zero on a clean sequential run, which is exactly why neither is worth
asserting and both are worth computing. Attribution is also per span: a bundle's
root here is covered end to end by its steps while every step has six
milliseconds inside it that no child touches. You have to walk down to find the
missing time.

### Cardinality is a rule about where, not about what

Both published span tables say to keep span names low-cardinality and put
high-cardinality information in attributes. An unbounded `run_id` attribute is
correct and is the point of the field; an unbounded span *name* is the explosion
the rule is about. So the measurement reports every key and refuses to call
either one a violation.

The obvious test is wrong, and it is worth saying how. A ratio of distinct
values to traces calls a two-name corpus over two traces unbounded, because two
over two is one. The test you want is whether **any** value was seen in more
than one trace. If none was, the key is new every run, wherever it was put.

## The ladder

A wrong answer has stages behind it, and they are ordered. Part 09 settled the
rule for a RAG pipeline — blame the earliest stage that failed, and let the
first rung short-circuit — and this is its third boundary, after a pipeline and
a release.

Eight stages, earliest first: **routing** (the tool holding the answer was never
called), **arguments** (it was called, with a query that cannot match),
**tool_error** (it ran and failed), **empty** (it succeeded and returned
nothing), **truncation** (it returned something and the span says it was cut),
**evidence** (it returned something whole and the fact is not in it),
**synthesis** (the fact arrived and the answer does not carry it), and
**fabrication** (the answer carries something no span ever returned).

The order is load-bearing at one place in particular. `truncation` sits
**before** `evidence`, because a result cut at a character limit is a result
that lacks the fact — and a ladder checking the evidence first reports the
symptom and sends an engineer to look at a retriever that is working perfectly.

Two functions rather than one. `explain` runs every stage and reports all of
them; `blame` takes the earliest. That split is not tidiness. On this part's
corpus **seven of the eleven injured runs break more than one stage at once**,
so the short-circuit is a real decision, and the only way to check the rule is
to have the whole list in front of you.

Three stages abstain rather than fire when there is nothing to judge: `routing`
with no tool named, `arguments` with no required terms, and the three
fact-reading stages with no gold fact. Without that, a correct refusal of a
question the corpus cannot answer reads as a retrieval failure — and behaving
correctly is not a failure with a different name. Part 09 recorded exactly that
defect; here it is in the type.

### Two runs that are right and still blamed

The ladder's output is a stage **and a span id**, which is the product. But the
interesting rows are the two whose answers are correct.

One carries the right number and a stock level nobody returned — *"there are 40
units in stock in Leeds"*, appended to a true sentence. That is the commonest
real hallucination there is, and no answer-level check can see it, because the
answer is right about the thing it was asked.

The other is right because the catalogue was pasted into the system prompt, so
no span produced the figure it quotes. Its trace has no tool span at all. Every
answer assertion passes; next release, when the paste is stale, it will be wrong
the same way and nothing in the answer will have changed.

## A root cause is a claim with a consequence

Here is the part nobody builds, and it is four lines of code.

A cause is a claim, and the claim has a consequence you can test: if the cause
really is stage X, then repairing X **alone** should make the answer right. Each
bundle in this part's fixture carries, per stage, the answer that came out when
exactly that one stage was repaired. `confirm` compares them.

Three outcomes, and they are the whole difference between triage and root cause.

**Confirmed and sole.** Repairing the blamed stage fixed the run and nothing
else did. Nine of eleven.

**Confirmed with alternatives.** More than one single repair worked, so the run
was over-determined and the ladder picked one of several true answers. One run
here is fixed by either widening the retriever or sharpening the query: the
retriever is too narrow *and* the query is too vague, and correcting one is
enough. Still actionable, and the report should say so.

**Not confirmed.** The blamed stage was broken and fixing it was not enough,
because something later was broken too. One run here was cut at a character
limit *and* narrowed to one passage; the ladder correctly names the earliest
defect, repairing it changes nothing, and only repairing both together fixes the
answer.

That last row is the honest limit of Part 09's rule, stated with evidence for
the first time. *Blame the earliest* is right about **where to look**. It was
never a claim that fixing it is enough, and the repair test is what tells the
two apart.

## What you would have seen instead

Now the other half of the argument, and it is arithmetic.

One audited source lists six metrics a dashboard monitors: latency, cost,
request errors, explicit user feedback, implicit user feedback, and accuracy. It
is a good list. Run this part's sixteen bundles past it.

| panel | moves on |
|---|---|
| latency | 0 of 16 |
| cost | 0 of 16 |
| errors | 1 of 16 |
| feedback | 9 of 16 |
| accuracy | 9 of 16 |

Nine of the sixteen runs answer wrongly. **One** moves a panel without a person
or a judge supplying the verdict, and that one is the run where a tool raised.
The two columns that can see the other eight both need somebody to say so: a
user who bothers to click, or a judge that Part 24 measured at kappa +0.115
against a human reading of the same rubric.

The sampling story is the same shape and worse. Every source publishes the same
recipe — always-on for errors, tail-based one hundred per cent on any error
span, head-based ten per cent for the rest — and it is good advice about
crashes.

| policy | kept | of the 11 |
|---|---|---|
| always-on | 16/16 | 11 |
| on-error | 1/16 | 1 |
| head-10% | 2/16 | 1 |
| head-25% | 6/16 | 4 |
| the recipe | 3/16 | 2 |

Two of eleven. The error-triggered half of the recipe contributes exactly one
trace, and it is the one where a tool returned a failure. Everything else files
itself in the ten per cent bucket with the healthy traffic, because **a
confidently wrong answer raises no exception, sets no span status, costs the
usual money and takes the usual time.** The trace that contains the lie is
indistinguishable from a healthy one by every signal the sampler reads.

That is the argument for this part existing. It is not that tracing is
under-used; it is that the alarms everybody builds are alarms about crashes, and
the failure mode an LLM product actually has is not a crash.

### The ladder is a classifier — the twelfth

After a retrieval gate, a judge, a router, a stop rule, a detector, a grader, a
catalogue selector, a memory grader, a leak detector and a release gate. What is
new here is a third outcome: a ladder can **decline** to name anything, and
declining is not the same as being wrong.

| ladder | right | wrong | silent | kappa |
|---|---|---|---|---|
| stages | 11 | 0 | 0 | +1.000 |
| error-only | 1 | 0 | 10 | +0.111 |
| constant | 1 | 10 | 0 | +0.000 |

The first row is not a measurement of the ladder's accuracy on failures nobody
has met — these labels *are* the injuries the fixture applied, so what the row
shows is that the corpus exercises each stage and the earliest-first rule
recovers it. The measurement that is not circular is the repair test above.

The row that matters is the second. `error-only` is the honest baseline, because
it is what every tool in the pool can do without a labelled fact: an exception
reached the collector, the tail sampler kept the trace, the error panel moved.
It declines on ten of eleven. An instrument that only speaks when something
raised looks like perfect precision if you count only what it said, which is why
`silent` is its own column.

## The conventions, checked rather than quoted

The OpenTelemetry GenAI semantic conventions are the closest thing to a standard
for this, and they are worth checking rather than citing. Read from the
semantic-conventions package at release 0.65b0:

- **All sixty** `gen_ai.*` attributes carry a deprecation notice saying they
  have moved to a separate repository.
- There has never been a stable module for them. They live under
  `opentelemetry.semconv._incubating`, a private path.
- There is **no attribute for cost** anywhere in the namespace. Four kinds of
  token and no money.

And two of the ones an audited chapter quotes do not exist. It writes
`gen_ai.usage.cache_read_input_tokens`; the convention publishes
`gen_ai.usage.cache_read.input_tokens`. A dot where the chapter writes an
underscore, in both cache attributes.

Nothing validates an OpenTelemetry attribute key. It is a free-form string, so
the span exports cleanly, the backend renders a field it has never heard of
beside the ones it has, and the metric reads zero forever. This is Part 25's
rule one layer down: there, an assertion key nobody parsed was an assertion that
passed. The chapter in question calls cache hit ratio *"critical — every agent
from day one"* and *"too cheap to skip"*.

### Which of the nine numbers survive

Part 16 asked which of Part 13's nine run fields survive a move into a graph
checkpoint and found seven had no source at all. Part 17 asked it of five agent
runtimes; Part 20 asked it of a process boundary. Here is the sixth costume, and
the answer has a shape the others did not.

| field | source |
|---|---|
| answer | attribute |
| steps | tree |
| stop | attribute |
| usage | attribute |
| cost | custom |
| tool_calls | tree |
| tool_errors | tree |
| parse_errors | none |
| repeats | tree |

Three carried by a published attribute. **Four recoverable from the tree** rather
than stored — counting the tool spans, comparing their arguments — which is a
better answer than any previous boundary gave. One needs your own namespace,
because there is no cost attribute. And one has no source at all: a model reply
the loop could not read produces no span, so `parse_errors` is absent rather
than hidden.

`tool_errors` deserves a footnote. It is derivable from the tree **only if** the
tool span's status was set to error, and nothing sets a status on its own. Of
OpenTelemetry's three statuses, two mean *not an error* and the SDK leaves every
successful span in the second of those. So a span that worked perfectly and a
span whose author never thought about status are the same object. Part 20 found
MCP's `isError` collapsing four distinguishable values into one bit; this is the
same loss from the other side — three values, and the useful one is missing.

### Redaction and the assertion runner want opposite things

Both published span tables give the same redaction rule, and it is right: record
token counts, never the full text; hash or truncate a tool payload; keep secrets
out of the sink rather than scrubbing them after.

Apply it and two of those four tree-derived fields stop being derivable.
`repeats` compares a tool call's arguments across calls, and Part 25's
`args_match` reads them directly. Remove the arguments and `repeats` has nothing
to compare and `args_match` has nothing to match.

**The trace you are allowed to keep is not the trace the assertion runner
needs.** Neither side of that is wrong, and nobody in the pool states it, so
both rules get quoted in the same document.

### One canary, six places

The published remedy for a trace leak is to prove it with a continuously-run
canary secret. Nobody in the pool runs one. Plant one in a single tool argument
and follow it:

| place | where |
|---|---|
| attributes | the root's question |
| name | the tool span |
| attributes | the tool's arguments |
| events | a retry event |
| message | the error status |
| attributes | the next prompt |

Six hits across three spans. A redactor that walks `attributes` — the one
everybody writes — leaves three of them, because an error message, a span event
and a span *name* are all outside that loop. And notice the shape of the leak:
one argument is copied into the tool's own span, into whatever the tool said
back, and into the next model call's input. Redacting where you put it is not
redacting it.

## The wire

OTLP is a published specification, so this part implements it in the standard
library, the way Part 20 implemented MCP. The reference SDK is admitted as an
extra that CI installs, and the only reason it is here is to make one check
real.

Measured: `opentelemetry-sdk` plus the HTTP exporter is **14 wheels and 8 MB**,
with no inference runtime — the smallest third-party runtime in this tree by a
factor of four. The gRPC exporter the audited README tells you to install is 17
wheels and 26 MB, because `grpcio` alone is 17 MB. Three and a quarter times the
disk, for a connection to localhost.

The check earns its place immediately. Encode the same span set with our writer
and with the reference SDK's own encoder and the two agree on everything a
receiver reads. They write different *keys* for the same content — proto3's JSON
mapping omits a field holding its default — and that belongs in its own column,
because a table of four such rows reads as four bugs and is none.

Then encode it the way you would actually reach for. The Python SDK ships no
JSON exporter, so the obvious route is `MessageToDict` over its protobuf.
Conformance drops to **0 of 4**, at one field. The OTLP specification says the
`traceId` and `spanId` byte arrays are *"case-insensitive hex-encoded strings;
they are not base64-encoded as is defined in the standard Protobuf JSON
Mapping"* — and `MessageToDict` produces base64. It is accepted by nothing, and
nothing tells you.

Part 20's conformance check started at 7 of 9 and both disagreements were real.
This one starts at 0 of 4 against the encoder you would most plausibly have
written. That is the whole argument for admitting a library to CI: not to use
it, but so that a claim about a specification fails the build when it stops
being true.

One consequence of the wire is worth carrying. An OTLP span id is eight bytes
and a trace id is sixteen; anything else is hashed on the way out. So a run
identifier that means something to you — a ticket number, a tenant, a session —
belongs in an **attribute**, which is why both published tables carry `run_id`
as one and neither relies on the trace id meaning anything.

## What to take away

**A trace tree answers where and when.** Parent and child mean *happened
during*, never *caused*. Build the tree, alarm on its shape, attribute its
clock — and then accept that the *why* needs a ladder and the ladder needs a
fact.

**Blame the earliest stage, and then prove it by repair.** Seven of eleven runs
break more than one stage at once, so the short-circuit is a decision. Ten of
eleven blames are confirmed by their own repair; one is over-determined and one
is not confirmed at all, and no amount of reading the trace would have told you
which.

**A wrong answer sends no signal.** Nine wrong answers, one visible to a
dashboard, two kept by the sampling recipe everybody publishes. Design the
retention policy around the failure you actually have, which is not a crash.

**Check a convention rather than quoting it.** Sixty deprecated attributes, no
slot for money, and two misspellings in a chapter that calls the metric
critical. The check is one function and the cost of skipping it is a dashboard
panel that reads zero forever.

Part 27 takes the numbers these spans now carry and turns them into a budget.
