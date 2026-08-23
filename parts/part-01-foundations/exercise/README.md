# Exercise 01 — Prove your box, then prove both paths

Build `preflight.py`: the script you run *before* you debug anything else.

You are adapting `setup/diagnostics.py` from `ed-donner/llm_engineering` (MIT).
What you add is the part that repository does not have — a required/advisory
distinction, and the one check whose failure cannot be undone.

## Why this, first

Most of the time lost on a course like this goes to environment problems
diagnosed as code problems. The model returns nonsense — bad prompt, or did you
pull a different tag than the notebook expects? The key is rejected — revoked,
or is a stale `ANTHROPIC_API_KEY` in your shell shadowing the one in `.env`?

Each is a second to check and an afternoon to guess at.

## What to build

Edit `starter.py`. Five functions, all pure and all injectable — nothing here
may touch the network, read the real environment, or shell out, because the
grader runs offline and must be deterministic.

| Function | Returns |
|---|---|
| `check_python(minimum, actual)` | `Check` — is the interpreter new enough |
| `check_tool(name, which)` | `Check` — is `uv` / `git` on the path |
| `check_env_present(repo_root)` | `Check` — does `.env` exist (**advisory**) |
| `check_env_ignored(repo_root)` | `Check` — is `.env` safe from git (**required**) |
| `check_path_reachable(path, probe)` | `Check` — does the configured path answer |

Then assemble them:

- `run_preflight(...)` → `list[Check]` in a stable order
- `exit_code(checks)` → `1` if any **required** check failed, else `0`

An advisory failure prints a warning and still exits `0`. A missing `.env` should
not stop someone working on the `fake` path.

## `check_env_ignored` is the one that matters

Every other check costs you time. This one costs you the key: a secret committed
to a public repository is found by scrapers within minutes, deleting it in a
later commit does not remove it from history, and **rotating is the only fix**.

Four cases to get right:

| `.env` | `.gitignore` | Result |
|---|---|---|
| absent | anything | **pass** — nothing to leak |
| present | contains `.env` | pass |
| present | missing, or does not list `.env` | **fail (required)** |
| present | contains only `.env.example` | **fail (required)** |

That last row is the whole exercise. `".env" in gitignore_text` is `True` when
the file contains nothing but `.env.example`, because `.env` is a substring of
it. Parse lines, not the blob — and remember a `.gitignore` line may carry a
leading `/`, a trailing comment, or surrounding whitespace.

## Run it

```bash
make grade PART=part-01-foundations      # grades starter.py — red until you finish
```

When it is green, compare with `solution.py`. Then run the real thing:

```bash
uv run python parts/part-01-foundations/exercise/solution.py
```

## Done when

`make grade PART=part-01-foundations` passes, and running `solution.py` against
your actual repository reports the truth about it.
