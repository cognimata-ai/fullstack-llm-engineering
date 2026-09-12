# Capstone v0.26 — every wrong answer is traceable to the span that caused it

```bash
uv run python parts/part-26-observability/capstone/app.py --demo
uv run python parts/part-26-observability/capstone/app.py
```

v0.25 could tell you a release had broken. v0.26 can tell you **which span**.

`/blame` has assigned a wrong answer to a pipeline stage since v0.9 and
`/suite` has told you a release regressed since v0.25. Neither names a span, and
neither can be checked. `/root` does both: it walks a recorded run back to one
span id through eight stages, earliest first, and then **proves the claim by
repair** — if the cause really is that stage, repairing it alone makes the answer
right.

## Six new commands

| command | what it answers |
|---|---|
| `/trace` | a run as a tree, and where the clock went |
| `/span` | which of the nine numbers a span carries |
| `/root` | which span caused this wrong answer |
| `/sample` | what a retention policy keeps of them |
| `/redact` | where one planted secret came out |
| `/otlp` | does our wire agree with the SDK's |

`/root` with no argument prints every injured bundle, its blamed stage, the span
it names, and whether repairing that stage fixed it. `/root <bundle>` opens one
and shows all eight stages, fired and cleared and abstained.

## The increment, in one table

The sixteen bundles this part ships are twelve runs executed against Part 13's
real tools over the shared corpus — one pipeline stage injured per run — plus
four shapes a verbatim reader cannot produce.

```
b09-evidence   evidence    CONFIRMED (+['arguments'])
b12-both       truncation  NOT CONFIRMED
```

Ten of eleven blames are confirmed by their own repair and nine of those by a
single repair. `b09` is fixed by **either** widening the retriever or sharpening
the query. `b12` is fixed by **neither**: it was cut at a character limit *and*
narrowed to one passage, so the earliest broken stage is a real defect and
repairing it changes nothing.

That row is the honest limit of the blame-the-earliest rule this product has
used since v0.9, and only the repair test finds it.

## What the banner now says

```
trace: 16 bundles, 10/11 causes confirmed by repair;
1/9 wrong answers a dashboard sees, and the
published sampler keeps 2/11 -- /root
```

Nine of the sixteen runs answer wrongly. **One** moves a dashboard panel without
a person or a judge supplying the verdict, and that one is the run where a tool
raised. The sampling recipe every source publishes — always-on for errors,
tail-based on any error span, head-based ten per cent for the rest — keeps two of
the eleven runs worth keeping.

A confidently wrong answer raises nothing, costs the usual money and takes the
usual time. Every alarm in the audited pool is an alarm about crashes.

## What `/span` reports about this product's own telemetry

Of Part 13's nine run fields, three have a published `gen_ai.*` attribute, four
are recoverable from the tree, one needs our own namespace because the
convention has no attribute for **cost**, and one has no source at all.

Then `/redact` shows the tension. Removing the tool arguments is the right thing
to do and it costs `repeats` and v0.25's `args_match` — the trace you are
allowed to keep is not the trace the assertion runner needs. Both published span
tables give both rules and neither notices.

## The path bug, sixteenth occurrence

`DATA25` was `parents[1] / "data"` in v0.25 and correct there. Copied into this
part it resolves to the trace bundles, so `/suite`, `/assert`, `/vacuous`,
`/flake`, `/pin` and `/block` would each have printed one line about a file they
could not find, and the banner's gate row with them. Six commands, one polite
message each.

It is re-pointed at `parents[2] / "part-25-agent-eval-gates" / "data"`, its
docstring re-read on the way past, and `DATA26` is now the one relative path this
file is allowed. The new commands name the file they cannot read rather than
apologising — fifteen occurrences of a polite "no data found" are enough.

## What has not changed

Every v0.25 command still works and reports the same numbers. `fsllm.trace` and
`fsllm.rootcause` are new modules and nothing existing was touched, so the
release gate, the judge, the memory policies and the retrieval arms are byte for
byte what they were.
