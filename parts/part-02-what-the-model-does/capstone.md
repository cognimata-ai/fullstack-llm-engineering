# Capstone increment — v0.1 → v0.2

**Milestone:** v0 (a metered, multi-turn chat product) arrives after Part 05.

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=local uv run python parts/part-02-what-the-model-does/capstone/app.py
```

## What changed

| | v0.1 (Part 01) | v0.2 |
|---|---|---|
| Sampling | provider defaults, no control | `Sampling` block: temperature, top_p, seed |
| Mid-session | fixed | `/temp 0.7`, `/topp 0.9`, `/seed 42` |
| Unsupported dial | discovered as a 400 on turn one | **refused at startup**, with the replacement named |

```diff
+@dataclass(frozen=True, slots=True)
+class Sampling:
+    temperature: float | None = None
+    top_p: float | None = None
+    seed: int | None = None

 @dataclass
 class ChatSession:
+    sampling: Sampling = field(default_factory=Sampling)

     def ask(self, prompt: str) -> Completion:
         completion = llm_call(
             self.history,
+            temperature=self.sampling.temperature,
+            seed=self.sampling.seed,
         )
```

## The decision worth defending

`check_dials()` runs **before the first turn** and refuses when the configured
model does not accept the dials you have set:

```
claude-opus-5 does not accept sampling parameters -- they were removed on
Opus 4.7 and later, and the API returns 400.
  set FSLLM_FRONTIER__EFFORT instead (low|medium|high|xhigh|max),
  or run the same session on FSLLM_PATH=local where the dials are real.
```

The tempting alternative is to forward the dial where it works and drop it where
it does not, so the same code "runs everywhere". That is the option this
curriculum keeps refusing, for the reason Part 01 gave: a knob quietly ignored
is worse than one that errors, because it leaves you tuning a parameter with no
effect and drawing conclusions from noise.

Doing the check at *startup* rather than on the first request matters too.
Discovering the incompatibility four turns into a metered conversation costs you
the conversation; discovering it before the first costs you nothing.

## `temperature=None` is not `temperature=0`

`Sampling` defaults every dial to `None`, meaning *provider default* — not zero.
A session that defaulted to `0.0` would send a sampling parameter on **every**
call and 400 against any model that removed it, even for a user who never
touched a dial. The distinction is one line and it is the difference between
"works out of the box on both paths" and "works locally".

## What it still does badly

`history` grows without bound, exactly as in v0.1. Prompt tokens climb every
turn and cost climbs faster than turn count. Still deliberate, still Part 05.

## Try this

```
you> what is nucleus sampling?
you> /temp 0.2
you> what is nucleus sampling?
you> /temp 1.8
you> what is nucleus sampling?
```

On the local path the three answers diverge visibly. On `fake` they do not — the
offline provider is deterministic by construction, which is the property that
makes it useful for tests and useless for this demonstration.

## Done when

The dials move the output on `FSLLM_PATH=local`, and
`FSLLM_PATH=frontier` with `/temp` set refuses at startup with exit code 1
rather than failing on the first request.
