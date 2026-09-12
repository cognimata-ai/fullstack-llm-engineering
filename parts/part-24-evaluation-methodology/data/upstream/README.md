# Upstream data, committed verbatim

Five files from **`rasbt/LLMs-from-scratch`**, path `ch07/03_model-evaluation`,
fetched 2026-09-12 from `raw.githubusercontent.com/.../main/`.

**Licence: Apache-2.0**, read from `LICENSE.txt` at source on 2026-09-12 —
despite GitHub's metadata showing NOASSERTION. Attribution is in the root
[`THIRD_PARTY_NOTICES.md`](../../../../THIRD_PARTY_NOTICES.md) and in this
part's `REFERENCES.md`.

| File | What it is |
|---|---|
| `eval-example-data.json` | 100 instruction items, each with a gold output and two models' responses |
| `gpt4-model-1-response.json` | GPT-4's grade for each model-1 response, 0–100 |
| `gpt4-model-2-response.json` | the same for model 2 |
| `llama3-8b-model-1-response.json` | Llama 3 8B's grade for each model-1 response |
| `llama3-8b-model-2-response.json` | the same for model 2 — **99 entries for 100 items** |

The last row is not a transcription error and it is not to be fixed. The
notebook that produced these files appends to a list and `continue`s past a
reply it cannot parse, so a parse failure leaves a *positional* list that is
shorter than the item set with no record of which item is missing. It fired
once, and it shipped. `fsllm.instrument.alignment_damage` and
`fsllm.instrument.spread` price what that cost, and
`make_fixtures.py` asserts the file still has ninety-nine entries — a re-fetch
that quietly fixed it must fail loudly rather than leave the chapter describing
something that is no longer true.

Every file's sha256 is recorded in `../make_fixtures.py` and checked on every
run. Nothing here is edited; `../calibration.json` is the reshaped, layered copy
that the library reads.
