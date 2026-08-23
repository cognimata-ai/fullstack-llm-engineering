# Capstone increment — v0.3 → v0.4

**Milestone:** v0 (a metered, multi-turn chat product) arrives after Part 05.

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=local uv run python parts/part-04-structured-output/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-04-structured-output/capstone/app.py --lint
```

## What changed

| | v0.3 (Part 03) | v0.4 |
|---|---|---|
| Turn shape | one call, one answer | up to `MAX_TOOL_HOPS` tool calls, then an answer |
| Tools | none | `lookup_order`, `convert_temperature` |
| Bad arguments | n/a | validated, returned to the model **as data** |
| Tool review | n/a | **linted at startup**; a bad spec does not load |
| Commands | `/prompt`, `/evidence` | `/tools`, `/lint`, `/schema <tool>` |

```diff
 def ask(self, prompt: str) -> Completion:
     self.history.append(Message("user", prompt))
-    completion = llm_call(self.history, system=self.prompt.text, ...)
-    self.history.append(Message("assistant", completion.text))
-    return completion
+    for hop in range(MAX_TOOL_HOPS + 1):
+        completion = llm_call(self.history, tools=self.tools, ...)
+        if not completion.tool_calls:
+            self.history.append(Message("assistant", completion.text))
+            return completion
+        self.history.append(
+            Message("assistant", completion.text, tool_calls=completion.tool_calls)
+        )
+        for call in completion.tool_calls:
+            self.history.append(tool_result(call, run_tool(call)))
```

## The decision worth defending

`review_tools()` runs before the first turn and refuses to start on a spec that
would not pass review:

```
these tools would not pass review:
  - process_data: description is 2 word(s)
  - process_data: description never says when not to use it
  - process_data: named after a generic verb
  - process_data.data: no description
  - process_data: no required list
  fix the spec, or drop the tool. A schema the model reads is
  as load-bearing as the prompt, and less visible.
```

The argument is the one Part 03 made about prompts, one level down. A prompt at
least shows up in a diff as prose somebody might read. A tool schema is a dict
three files away that nobody has looked at since the day it was written — and
the model's behaviour depends on it every bit as much.

Everything else in this repository is reviewed, typed and tested. This is the
last artefact the model reads that was not, so it gets a lint and the lint runs
where it cannot be skipped.

Two objections worth answering.

**"Lint rules are heuristics."** They are. `MIN_DESCRIPTION_WORDS = 8` is a
number somebody picked. That is an argument for tuning the threshold, not for
having no threshold — a tool with a three-word description is not a borderline
case, and the rule catches it.

**"It will block a legitimate tool eventually."** It will, and then you widen
the rule or mark the exception, in a diff, with a reason. That is the same
bargain every linter makes and the reason linters are worth having.

## Errors as data, bounded

A tool that raises ends the turn. `run_tool` returns the failure instead:

```json
{"error": "arguments failed validation",
 "detail": "- from_unit: Input should be 'celsius' or 'fahrenheit' (received \"Celsius\")",
 "retry_hint": "call the tool again with arguments matching its schema"}
```

The model reads that, sees what it did, and calls again. Whether it *recovers*
depends on the model — a small one will sometimes ignore the hint entirely, which
is worth watching rather than assuming away.

And the loop is bounded at three hops. One question may legitimately need two
tools; none needs thirty. Running out of hops returns a plain note rather than
looping, because an unbounded tool conversation is the doom loop Part 13 spends
its whole length bounding, and meeting it here without a limit would be a
choice, not an oversight.

## Replaying the assistant turn

The three lines that look like bookkeeping and are not:

```python
self.history.append(Message("assistant", completion.text, tool_calls=completion.tool_calls))
```

The tool result that follows refers to a call by id. If the turn carrying that
call is not in the history, the result answers a call the provider has no record
of — a hard error on the Anthropic path, and a conversation that quietly stops
making sense on an OpenAI-compatible one. The harness catches the orphan case
and says so, which is cheaper than reading a message about content-block
ordering.

## What it still does badly

`history` grows without bound, and tools make it worse in a new way: the tool
definitions are re-sent on **every** turn, and every tool result stays in the
transcript forever. A ten-turn session with two tools is paying for the schemas
ten times.

That is Part 05, and it is where the tool list becomes a cache prefix rather
than a recurring bill.

## Try this

```bash
FSLLM_PATH=fake uv run python parts/part-04-structured-output/capstone/app.py --lint
```

Then interactively, on the local path where the model actually chooses:

```
you> /tools
you> /schema convert_temperature
you> what is 32 celsius in fahrenheit?
you> where is order ORD-4417?
you> who wrote Middlemarch?
```

The last one should use no tool at all. A spec that reaches for one anyway has a
description problem, and `/lint` is where to start looking.

## Done when

`--lint` accepts the shipped spec and refuses a God Tool with a reason per
defect; a tool question shows the tool name in the ledger line; and a question
that needs no tool does not use one.
