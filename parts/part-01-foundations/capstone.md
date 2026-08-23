# Capstone increment — nothing → v0.1

**Milestone:** v0 (a metered, multi-turn chat product) arrives after Part 05.
This part lays its first stone.

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=fake  uv run python parts/part-01-foundations/capstone/app.py
FSLLM_PATH=local uv run python parts/part-01-foundations/capstone/app.py
```

## What changed

There was no product. Now there is a `ChatSession` that holds a conversation, a
budget and a ledger, and a `run()` loop that drives it.

| | v0.1 |
|---|---|
| Conversation | full history resent every turn |
| Spend | hard-gated per session by `CostMeter(limit_usd=0.25)` |
| Failure | caught by category, non-zero exit |
| Paths | all three, no code change |

## Three decisions worth defending

**History has an owner.** It could have been a module-level list; the loop would
be shorter. But Part 05 replaces "keep everything" with a real context budget,
and a policy is far easier to install on something that already has a home. The
seam is cheap now and expensive later.

**The budget lives on the session, not on the call.** A per-call limit stops one
expensive request. A per-session limit stops a conversation that is expensive
because it is *long* — which is the failure mode this product actually has, since
every turn resends the whole history.

**It exits non-zero when the budget or the provider ends it.** A chat that dies
on an overspend and reports success to the shell will do that silently inside a
CI job or a cron wrapper later.

## What it does badly, on purpose

`history` grows without bound. Prompt tokens climb every turn, and cost climbs
faster than turn count. That is not an oversight to fix here — watching the
number climb is the motivation for Part 05, and fixing it before you have felt it
teaches nothing.

Run four or five turns and watch `session:` in the output.

## The seams the next four parts open

Marked `# v0.N:` in `app.py`:

- **v0.2 (Part 02)** — sampling controls, and the local/frontier asymmetry they expose
- **v0.3 (Part 03)** — the system prompt becomes a versioned, evaluated artifact
- **v0.4 (Part 04)** — tools and a structured-output schema join `ask()`
- **v0.5 (Part 05)** — `history` stops growing without bound

## Done when

`app.py` runs on `fake` and on `local`, four turns show prompt tokens climbing,
and setting `FSLLM_BUDGET__LIMIT_USD` low enough ends the session cleanly with
exit code 1.
