# Capstone v0.21 — now it can be found, installed and trusted, or not

v0.20 gave the product tools from another process and measured what crossing
that process costs. Every measurement in it happens *after* somebody installed
the thing. v0.21 adds the surface a stranger uses to decide whether to install
it at all, and scores that decision the way this product scores every other
classifier it owns.

Six commands, one banner line, no new dependency, and nothing that needs a
model.

## What changed

**`/publish`** prints this product's own `server.json` as it would be published:
the six decision fields the dialect has a slot for, the four it does not, the
description inside its hundred-character budget, and the line that matters —

```
tools this product would publish: 4
tools the manifest can name:      0
```

v0.20's `/cross` measures what a tool schema loses on its way to a model and
found the wire keeps all of it. None of that is on this surface.

**`/manifest`** puts the four dialects side by side — `server.json`,
`plugin.json`, `marketplace.json`, `SKILL.md` — and computes what *none* of them
carries rather than asserting it, so adding a fifth updates the answer. It then
reports which fields real publishers fill, over a dated census of 30,576 active
servers in the official registry, each rate with a Wilson interval.

**`/drift`** takes the nine hugging-face plugins, each described once by the
marketplace that lists them and once by its own `SKILL.md`, and reports that
**8 of 9 disagree** and that in **8 of 8** the copy the catalogue shows is the
shorter one. Two files, two repositories, nothing comparing them.

**`/select`** is the increment's centre. Selection from a catalogue is a
classifier, and this is the seventh time this product has said that — after the
retrieval gate (v0.9), the judge (v0.11), the router (v0.12), the stop rule
(v0.14), the stuck detector (v0.15) and the relevance grader (v0.19). So it
prints what those all print: both error rates over the populations they belong
to, two constants bracketing the real selector, a kappa rather than an accuracy,
and a ceiling.

It runs three catalogues, splits by declared layer, and finishes with the same
fifteen requests scored against the two surfaces that describe the same nine
plugins:

```
marketplace        1473 chars  acc 0.818  wrong 1  missed 1
marketplace-skill  3063 chars  acc 0.818  wrong 0  missed 2
```

**`/install`** prices both distribution channels from measured installs — npm at
a median 123 distributions and 30 MB, PyPI at 32.5 and 34 MB — and reports that
the two columns name different winners. It then shows what publishers actually
choose: npm 59.1%, PyPI 25.6%, bundles 8.0%.

**`/claim`** compares this product's own one-sentence description against its own
four tools, and the instrument fires on its author: **1 of 6 claim words
served**. Five of the six words a consumer would decide on are backed by nothing
the product can do.

**The banner** gains one line, for the same reason v0.19's headroom line and
v0.20's mcp line are there — it costs nothing to compute, it is a property of
the surface rather than of a run, and a team that has not seen it will publish a
server and wonder why nobody installs it:

```
ship: a published server is chosen on 100
characters; 2 of 10 decision fields have no
slot anywhere (interface, cost); 30,576
servers listed, 2 tied pairs in our own sample.
```

## What did not change

No retrieval path, no reader, no router, no agent loop. `/regress` compares
against the same committed `baseline.json` and still passes, because v0.21 adds
a way to measure a surface and alters nothing the product answers.

`fsllm.manifest` and `fsllm.discover` are new modules; **no existing module
changed**. `import fsllm` is untouched, and neither new module is imported by
it. `fsllm.discover` depends on `fsllm.manifest` and never the reverse, the way
`fsllm.bridge` depends on `fsllm.mcp`.

## The path rule, eleventh occurrence

`DATA20` was `parents[1] / "data"` in v0.20 and was correct there. Copied into
Part 21 it resolves to *this* part's manifests and registry census, and the
failure would have been quiet in the worst way: the banner's `mcp` line already
catches `OSError`/`KeyError` and prints "no recorded contracts", so `/cross` and
`/adapt` would have gone silent while every other command kept working. It is
now `parents[2] / "part-20-mcp-protocol" / "data"`, and its docstring was
re-read on the way past per Part 18's rule.

`DATA21` is the one relative path in the file.

## Seven commands' worth of collision check

`grep -o '"/[a-z]*"' capstone/app.py | sort -u` before naming anything: `/ship`
was taken by v0.17 and `/price` by v0.17 as well, which is why these are
`/publish` and `/install`. Eighty-three commands are now spoken for.

## Try it

```bash
FSLLM_PATH=fake uv run python capstone/app.py --demo
```

Sections 64 to 69 are the increment. Read `/claim` last: it is the only command
in this product that reports a defect in the product itself.
