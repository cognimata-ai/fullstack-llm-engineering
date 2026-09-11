# Exercise 19 — make the loop earn its cost

Fifteen functions in `starter.py`. Not one of them needs a model, a key or a
network, and that is the point rather than a limitation of the exercise: what a
retrieval loop can possibly win is settled by the corpus before the loop exists,
and what it costs is settled by its constructor before the first token. Both are
arithmetic, and arithmetic can be graded.

```bash
make grade PART=part-19-agentic-rag      # red until you fill them in
```

The grader reads `../data/questions.json` — thirty labelled turns in four
measured classes — and `../data/grades.json`, fifty-four (question, context)
pairs in two declared layers, six of them written to be awkward in ways a real
retrieval is awkward.

## What you are building

Agentic RAG is the pipeline Parts 09–12 built with the retrieval turned into a
**decision**. A decision is a classifier, so it has two error rates and a price
per error; and deciding costs a call, so there is a point at which it stops
being cheaper than simply retrieving more in the first place. Nobody in the
audited pool computes either.

**Group one — what there is to win.** `classify` and `ceiling` are Part 10's
rule restated: a second retrieval is worth exactly the headroom the first one
left it. Both are computed from the corpus, so you can run them before writing
a line of the loop, and if the ceiling is zero the loop's whole budget is free
money. `also_wider` is the column that stops the headroom being read as the
loop's — most of it is reachable by a larger `k` for one call instead of three.

**Group two — the grader is a classifier.** Two of the four error cells cost
completely different things, and the confusion matrix has no units until you
supply them. `priced` is where the asymmetry lives. `retry_rate` is the one that
escapes the module: a loop's bill is decided by a classifier several files away
from anything called a budget.

**Group three — what the shape costs, before it runs.** `calls_for` and
`passage_sends` are closed forms from a constructor, and the second is the one
published comparisons leave out. A retrieval happens once; the passages it
returned are re-sent on every call after it that carries any. `crossing` is the
number this exercise exists to produce.

**Group four — what broke, and what may be compared.** `broken_links` catches
the failure a replacing loop produces on a two-hop question: the right figure
with nothing tying it to what was asked. `comparable` is three refusals, and one
of them is the reason most published agentic-RAG comparisons say nothing.

## Four traps, all of them recorded rather than invented

**A question a second query would also answer is still `single`.** The order in
`classify` is load-bearing. A loop has nothing to win on a question the first
retrieval settled, and counting it as headroom inflates the ceiling with exactly
the questions where the loop can only lose.

**`crossing` returns `None` when there is no crossing.** One arm being cheaper
at every retry rate is a real and common outcome — it is what an equal-budget
comparison produces, because the loop pays two calls before it pays for a single
extra passage. Returning `0.0` there claims a crossing that is not there, which
is Part 15's `horizon` mistake: the edge of a model read as a result.

**The average of a quadratic is not the quadratic of an average.** Under
`accumulate`, `passage_sends` grows quadratically in the attempt count, so
`loop_cost` must sum over the attempt-count distribution rather than price the
expected attempt count. Part 12 paid for this once already, subtracting two
modularities scored at two resolutions.

**`comparable` refuses on the bound's *unit*, not its value.** One retrieval
against two is the treatment — it is what the comparison is about. Two
retrievals against three steps is an ambiguity, and the reading that flatters
the candidate is the one everybody picks. This is Part 18's rule, and getting it
wrong here makes the refusal fire on the only question the exercise answers.

## What the reference answer finds

Run the worked example (`uv run python parts/part-19-agentic-rag/worked_example.py`)
for all of it. The short version, on the committed set:

- The ceiling is **0.250** of the questions, and one wider retrieval reaches
  **4 of the 6** for a single call.
- The audited implementation's fallback grader has a false-accept rate of
  **0.971** and a retry rate of **0.019** — it is `always_relevant` wearing a
  threshold, and a broken grader therefore degrades the loop to single-shot RAG
  with nothing reporting that it happened.
- The crossing sits at a retry rate of **0.513** against the wide call that
  actually matches the loop, and this corpus's own retry rate is **0.630**.

Read `../REFERENCES.md` for what was adapted and from where.
