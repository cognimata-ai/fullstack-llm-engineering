# Part layout

Every part ships **seven artifacts**. That uniformity is the product — a part is
incomplete until all seven exist.

```
parts/part-NN-slug/
  chapter.md            1. Chapter      3–5k words. `make chapter PART=part-NN` → branded PDF
  slides.md             2. Slides       ~15 slides. `make slides PART=part-NN` → branded PPTX
  concept.ipynb         3. Notebook     runs in <2 min, outputs committed
  worked_example.py     4. Worked       a correct, minimal implementation
  exercise/
    README.md           5. Exercise     the brief
    starter.py                          what the learner edits
    test_exercise.py                    the grader — passes or fails, never self-assessment
    solution.py                         our answer, kept out of the learner's import path
  capstone.md           6. Capstone     the diff moving the product vN → vN+1
  REFERENCES.md         7. References   what we adapted, and what we changed
```

## Rules that hold for every part

**Both paths, always.** Every runnable artifact must work under `FSLLM_PATH=local`
*and* `FSLLM_PATH=frontier`. A part that only works with a paid key is not
finished. Tests and CI run under `FSLLM_PATH=fake`, so nothing in an exercise's
grader may require a network.

**Notebook outputs are committed.** An unexecuted notebook teaches nothing
offline. `make notebooks` executes every notebook in place; CI executes them
again and fails on any raised exception, which is the only thing that keeps a
committed output true.

**Graded, not self-assessed.** `test_exercise.py` is the grader. It asserts
behaviour, not the presence of a function name, and it must fail against
`starter.py` and pass against `solution.py`.

**Attribution travels with the code.** Anything adapted from a third-party
source gets a row in the root [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)
*and* a line in that part's `REFERENCES.md` saying what changed and why. Sources
in the reference-only table may be read and cited but never copied from.

**Branding is not optional.** Both documents are built through
`tools/build_docs.py`, which applies the Cognimata logo, palette and DM Sans from
`docs/brand/brand.toml`. Never hand-build a chapter or deck with a bare `pandoc`
call — the output will look right and ship unbranded.

Two pandoc behaviours the build works around, worth knowing before you change it:
it drops the reference document's `sectPr` (so the DOCX header and footer are
injected into the *output*), and it drops reference media that no slide
references (so the deck's logo image is put back after the fact).

## Slide source conventions

`slides.md` is pandoc Markdown built with `--slide-level=2`:

```markdown
% Part 01 — Foundations and the dual-path harness
% Fullstack LLM Engineering

# Section divider

## Slide title

- one idea per bullet
- code fences render as code

::: notes
Speaker notes land in the PPTX notes pane.
:::
```

## Stages and milestones

| Stage | Parts | Ends with |
|---|---|---|
| 1 — Talking to models | 01–05 | **v0** a metered, multi-turn chat product |
| 2 — Giving it your data | 06–11 (+12 ext.) | **v1** retrieval you can prove is better |
| 3 — Making it act | 13–19 | **v2** an agent that chooses its own tools |
| 4 — Remembering | 20–23 | **v3** durable, measured memory |
| 5 — Proving it works | 24–27 | **v4** traced, gated, inside a budget |
| 6 — Shipping it | 28–31 | **v5** a public, streaming, cited product |

Track M (six optional parts on model internals) unlocks after Part 04 and is
self-contained. **Nothing in the main line may depend on it.**
