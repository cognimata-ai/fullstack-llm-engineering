# Capstone increment — v0.2 → v0.3

**Milestone:** v0 (a metered, multi-turn chat product) arrives after Part 05.

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=local uv run python parts/part-03-empirical-prompting/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-03-empirical-prompting/capstone/app.py --gates
```

## What changed

| | v0.2 (Part 02) | v0.3 |
|---|---|---|
| System prompt | a string literal on the session | a `PromptVersion` in a registry |
| Why it says what it says | somebody's memory | a recorded `Verdict` with a source path |
| Changing it | edit the string | `/prompt sp-002`, mid-session |
| Making it the default | assignment | `promote()`, which can refuse |
| Ledger tag | `capstone/v0.2` | `capstone/v0.3/sp-001` |

```diff
+@dataclass(frozen=True, slots=True)
+class Verdict:
+    task: str
+    source: str
+    n_cases: int
+    repeats: int
+    delta: float
+    ci_low: float
+    ci_high: float
+    p_value: float
+    established: bool

 @dataclass
 class ChatSession:
-    system: str = "You are a terse assistant for software engineers. ..."
+    registry: PromptRegistry = field(default_factory=build_registry)
+    prompt_id: str = ""

     def ask(self, prompt: str) -> Completion:
         completion = llm_call(
             self.history,
-            system=self.system,
+            system=self.prompt.text,
-            tag="capstone/v0.2",
+            tag=f"capstone/v0.3/{self.prompt_id}",
         )
```

## The decision worth defending

`promote()` has three gates, and each one refuses a thing that happens weekly:

```
promote(sp-001)
  REFUSED: sp-001 has no eval on record.

promote(sp-003)
  REFUSED: sp-003 carries a verdict for 'support routing', but this
  registry measures 'assistant answer quality'.
  evidence about one task is not evidence about another.

promote(sp-002)
  REFUSED: sp-002: 71.5% -> 78.0% (+6.5%, 95% CI [-2.1%, +15.2%],
  p=0.180) on 40 cases x 5 -- NOT established
  the interval spans zero, so the change may be a regression.
```

The third gate is the one to argue about, because it does **not** block. Pass an
`override_reason` and the promotion goes through:

```
promote(sp-002, override_reason=...)
  OK: default is now sp-002
  recorded: ships with the docs rewrite; revisit at 200 cases
```

That is deliberate. A gate that cannot be passed gets removed by whoever is
holding the release, usually at 6pm on a Thursday, and then nothing is gated at
all. A gate that can be passed *in writing* survives, and the writing is printed
in the startup banner on every single run afterwards:

```
prompt=sp-002  71.5% -> 78.0% (+6.5%, 95% CI [-2.1%, +15.2%], p=0.180) ...
  promoted despite the eval: ships with the docs rewrite; revisit at 200 cases
```

Shipping on judgement is legitimate. Shipping on judgement and then describing
it as measured is not, and the difference between those two is one recorded
string.

## Why the prompt gets version control at all

Everything else in this repository is versioned, reviewed and tested. The prompt
— which changes more often than any of it, and moves the output more than any of
it — is a string literal that never enters code review. The registry closes
that gap with the minimum machinery: an id, a parent, a one-line `changed`, and
the evidence.

The `parent` field is doing quiet work. Once versions form a chain you can ask
which ancestor a regression came from, and a verdict is always *against a named
baseline* rather than against "before".

## The tag on every call

`tag=f"capstone/v0.3/{self.prompt_id}"` puts the prompt version into the cost
ledger. That makes "what did this prompt change cost us" a query rather than an
argument — a longer prompt is more input tokens on every turn forever, and the
number is now attributable. Part 26 promotes the same tag to a trace attribute.

## What it still does badly

`history` grows without bound, exactly as in v0.1 and v0.2. Prompt tokens climb
every turn, and a longer system prompt now makes that worse. Still deliberate,
still Part 05 — and Part 05 is also where the system prompt becomes a cache
prefix, which is the other reason it is worth having it in one addressable
place.

The registry is also in-process: promote a version, restart, and you are back to
`sp-001`. Persisting it is not interesting enough to be a lesson.

## Try this

```bash
FSLLM_PATH=fake uv run python parts/part-03-empirical-prompting/capstone/app.py --gates
```

Then, interactively:

```
you> /prompt
you> /evidence
you> /prompt sp-002
you> /evidence
```

## Done when

`--gates` prints three refusals and one recorded override, `/evidence` shows the
verdict behind whichever version is active, and the ledger line at the end of a
session names the prompt version the turns were spent on.
