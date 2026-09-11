# Capstone v0.17 — the tool lint knows where the tools are going

`v0.16` made the research step a graph and audited the graph. `v0.17` does not
change what the product does. It changes what the product can tell you about
where it could go — and it does that with six commands and one extra line on the
banner.

```bash
FSLLM_PATH=fake uv run python parts/part-17-framework-landscape/capstone/app.py --demo
FSLLM_PATH=local uv run python parts/part-17-framework-landscape/capstone/app.py
```

## The increment

Part 04's capstone lints tools at startup: is the schema an object, is the
description a sentence, is the argument model closed. That lint asks whether the
tool is well formed. It cannot ask the question that actually bites, which is
whether what you wrote **survives the runtime you are about to ship it on**.

v0.17 asks it, before the first question:

```
ports: our 2 tools carry 3 parameter description(s); 2 of 8
       runtimes would send none of them (crewai, langchain-default)
       lossless on: none, openai-agents, pydantic-ai
```

That is not a guess and it is not a feature table. Eight runtimes were handed
the identical three Python functions, with the identical Google-style
docstrings, and each one's derived contract was read back out of it and
committed to `data/contracts.json`. Two of them drop every parameter
description — on all three tools, which is what makes it a property of the
runtime's docstring parser rather than of any particular docstring, and what
makes generalising it to our tools legitimate rather than convenient.

## The six commands

### `/port` — eight runtimes, the same three functions

```
runtime            version      kept   rate  losses
none               0.1.0      23/23   1.000  --
langchain          1.6.2      20/23   0.870  closed
langchain-default  1.6.2      16/23   0.696  closed, docstring_leak, param_description
smolagents         1.26.0     20/23   0.870  closed
openai-agents      0.22.2     23/23   1.000  --
pydantic-ai        2.42.0     23/23   1.000  --
strands            1.55.1     20/23   0.870  closed, docstring_leak
crewai             1.15.21    16/23   0.696  closed, docstring_leak, param_description
```

`smolagents` and `strands` score **identically** and lose different things. That
is why the losses are printed and the rate is never printed on its own — the
same move Part 16 made when `/conform` published disagreements instead of a
conformance percentage, and Part 10 made when `rescued` counted what fusion
recovered rather than reporting a mean.

Eight rows for seven runtimes: LangChain appears twice, because `@tool` takes a
`parse_docstring` argument that changes the derived contract completely and
**defaults to the lossy branch**.

### `/contract <tool>` — one tool, eight ways

Three treatments of the tool description, and the third is the expensive one:

- **keep** the summary — `none`, `langchain`, `smolagents`, `openai-agents`
- **rewrap** it — `pydantic-ai` in `<summary>`/`<returns>` XML, `strands` by
  appending the raw `Returns:` block
- **paste** the whole docstring — `crewai`, `langchain-default`, indentation and
  all

Pasting takes the parameter descriptions with it. The information is not lost;
it is *relocated* out of the field the provider renders beside each argument and
into one blob of prose.

Leaking and dropping are independent, and the recording has an example of each
combination: `strands` leaks a section and keeps every description, which is
untidiness rather than a defect.

### `/survive` — the lint, with the deployment target in it

```
convert_temperature: 2 described argument(s) ['value', 'from_unit']
lookup_order: 1 described argument(s) ['order_id']

none               sends what you wrote
langchain          leaves the schema open
langchain-default  drops every parameter description; pastes docstring
                   sections into the description; leaves the schema open
smolagents         leaves the schema open
openai-agents      sends what you wrote
pydantic-ai        sends what you wrote
strands            pastes docstring sections into the description;
                   leaves the schema open
crewai             drops every parameter description; pastes docstring
                   sections into the description; leaves the schema open
```

Five of eight leave the schema open — no `additionalProperties: false`, no
strict mode. That is the commonest loss in the whole table, and Part 04 wrote
`harden()` for exactly it.

### `/record` — how many of v0.13's nine numbers survive

```
none               9/9
pydantic-ai        5/9
smolagents         4/9   openai-agents  4/9
strands            3/9   crewai         3/9
langchain          0/9

absent from every third-party runtime: parse_errors, repeats, tool_errors
```

Those three are what v0.15's detectors and v0.13's fault classifier read. Not
hidden — **absent**. `/runaway`, `/stuck` and `/fault` have nothing to work from
on any of the seven.

That is a bigger fact about a port than anything in any framework matrix, and it
is the one this capstone acts on: every doom-loop detector in v0.15 needs the
repeat buffer, and `classify_fault` needs `ToolResult.ok`. Port the loop and you
port the bounds *away*.

`langchain` at 0/9 is Part 16's finding restated by the same instrument: a
checkpoint holds channels, and a compiled graph returns the state dict you
declared.

### `/price` — what it costs installed, and what it costs per step

```
openai-agents      38 wheels   44 MB
smolagents         27 wheels   48 MB
strands            54 wheels   66 MB
pydantic-ai        99 wheels   95 MB
crewai            134 wheels  654 MB  chromadb, onnxruntime, tokenizers
together          352 wheels  907 MB
langgraph                36 wheels   53 MB  (an extra CI installs)
```

And then the number nobody quotes, which is what the *encoding* costs on every
single step:

```
langchain             887 chars of tool block
smolagents            887
none                  974
openai-agents         974
strands              1035
langchain-default    1090
crewai               1108
pydantic-ai          1281
```

x1.44 between the cheapest and the dearest for the identical three functions. A
loop re-sends its whole conversation every step, so v0.13 measured that total as
quadratic in the step count. Relocating the descriptions into the tool
description costs more than dropping them saves.

### `/ship` — the decision, with its bars in the open

Three bars, all measured:

1. it sends the contract you wrote,
2. it checks an argument against the schema it published,
3. a tool failure reaches the model as data it can read.

```
none               SHIP
openai-agents      SHIP
langchain             .  loses part of the contract; throws tool failures away
langchain-default     .  loses part of the contract; throws tool failures away
smolagents            .  loses part of the contract; does not check arguments;
                         throws tool failures away
pydantic-ai           .  throws tool failures away from the model
strands               .  loses part of the contract
crewai                .  loses part of the contract; throws tool failures away
```

Two of eight, and one of the two is not a framework.

This is not a ranking and it is not an argument for writing everything yourself.
It is a decision with its criteria written down, so that somebody who needs a
durable checkpointer more than a closed schema can point at the line they would
change and get a different list. What they cannot do is get a different list by
disagreeing about which one *feels* more production-ready.

## What did not change

The product still runs on `fsllm.agent.ToolLoop`. No framework was installed to
produce any of this, and none is a dependency or an extra: measured, the five
are 352 wheels and 907 MB, and one of them brings an ONNX inference runtime and
a vector database to express roles and tasks. `fsllm.ports` gates each behind
`available()`, exactly as `fsllm.embed` gates `fastembed` and `fsllm.ingest`
gates `docling`, and the committed recording is what the product reads.

`/regress` still passes against the Part 12 baseline, because nothing in
retrieval moved.

## The path bug, seventh time

`DATA16` was `parents[1] / "data"` in v0.16 and was correct there. Copied into
Part 17 it resolves to a directory of **tool-contract recordings**, so
`/conform` would have tried to score graph semantics against framework
observations. `load_observations` would have raised on the missing `spec` key —
the loud direction — but `/flow` and `/lost` read `specs.json` and would simply
have found nothing.

Every shared fixture path is named by the part that owns it. Exactly one path in
`capstone/app.py` may be relative, and it is `DATA17`.

## Try it

```
/port                     the eight contracts
/contract complete_task   one tool, eight ways
/survive                  our tools against each runtime
/record                   which of the nine numbers survive
/price                    installed cost, and cost per step
/ship                     the decision, and what ruled each row out
```

The banner already told you the answer for these two tools. The commands are
how you check it, and how you change the question.
