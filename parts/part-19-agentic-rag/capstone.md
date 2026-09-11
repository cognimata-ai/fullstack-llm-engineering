# Capstone v0.19 — retrieval is a decision, and the decision is priced

This product has had agentic RAG since v0.13. `agent_registry` registers
`search_docs` and `walk_graph` as tools the model may choose, which is literally
"retrieval as a decision", and nothing since has asked what that decision is
worth. v0.19 does not build agentic RAG. It **measures and bounds** the one
v0.13 already wired, and adds the one configuration the ToC names that this
product did not have: a grade-and-rewrite loop.

Five of the six new commands never touch a model.

```bash
FSLLM_PATH=fake uv run python parts/part-19-agentic-rag/capstone/app.py
FSLLM_PATH=fake uv run python parts/part-19-agentic-rag/capstone/app.py --demo
```

## What changed

| command | what it does | model? |
|---|---|---|
| `/headroom` | what a second retrieval could win | no |
| `/grade` | the `enough` decision, both error rates | no |
| `/decide <q>` | one question, three arms, three refusals | yes |
| `/policy` | what the last run kept and threw away | no |
| `/chain` | is the answer grounded, or only right? | no |
| `/breakeven` | when deciding stops being cheaper | no |

**One banner line**, in the place v0.18 put `delegate_note`:

```
decide: 30 labelled turns (13 single, 6 join, 5 absent,
        6 no-retrieval) -- headroom for a second retrieval is 0.250
```

It is on the banner for the same reason v0.17's `survive` line is. The headroom
is a property of the corpus, it costs nothing to compute, and a team that has
not seen it can spend a sprint building a loop with a quarter of the questions
available to improve.

## `/headroom` — the increment

```
class             n    share
already          13    0.542
reachable         6    0.250
unreachable       5    0.208
```

Part 10's rule, unchanged for a loop: **a second retrieval is worth exactly the
headroom the first one left it.** Half the set is already answered, where the
loop can only lose; a fifth is answered by nothing, where every retry is pure
cost; and a quarter is the contested ground.

Then the column that stops the quarter being read as the loop's: **one
retrieval at twice the depth reaches four of those six on its own**, for one
call instead of four.

## `/grade` — the decision, scored as a classifier

Fifth or sixth occurrence in this curriculum, after a retrieval gate (v0.9), a
judge (v0.11), a router (v0.12) and a stop rule (v0.14). Two of the five graders
on the table are constants and both are shipped somewhere:

- **`always-relevant` is single-shot RAG.** Every non-agentic pipeline contains
  it implicitly. Making it an object is what lets the baseline and the loop be
  one program with one argument different.
- **`length` is the audited production loop's `except` branch**, reproduced from
  its own code: `is_relevant = len(context.strip()) > 50`. Fifty characters is
  nine words, so a broken grader silently degrades the loop to single-shot RAG
  and every number downstream still looks like an agentic number.

The two errors are priced separately because they are not the same thing. A
false reject buys one trip round the loop; a false accept buys a wrong answer,
and `GradeCost.wrong` defaults to **zero** on purpose — this program cannot know
what a wrong answer costs you, and a default that quietly made one error
direction free would be the flattering reading again.

## `/decide` — the third refusal column

```
  single-shot k=5    1 call(s), 5 fetched, 5 sent, budget 5
  single-shot k=10   1 call(s), 10 fetched, 10 sent, budget 10
  loop accumulate    4 call(s), 10 fetched, 23 sent, budget 10
```

v0.14's ledger refuses to average across `tools`; v0.18's refuses to average
across `bound`. This one adds **`budget`** — the passages an arm was allowed to
see. *"The same k"* is ambiguous for a loop exactly as *"the same bound"* was
ambiguous for a team, and the ambiguous reading is the flattering one again.

The middle row is the honest baseline. It exists because a loop that retrieves
twice at `k=5` has read ten passages, and comparing it against one call at five
measures a context budget and calls the result agency.

The refusal on `bound` fires on the **unit** only. One retrieval against two is
the treatment; two retrievals against three steps is an ambiguity.

## `/policy` — the line nobody names

```
  attempts   2
  fetched    10 passage(s), 10 distinct
  held       10 in the final context
  discarded  0 (a replacing policy's bill; zero here)
  sent       23 passage-send(s) -- what the bill is for
```

`sent` is above `fetched` in every arm including single-shot, and that is the
point. **A retrieval happens once; its passages are re-sent on every call after
it that carries any.** A cost model that counts retrievals is counting the cheap
half.

The audited production loop **replaces**: `get_latest_context` walks the message
list backwards and returns the most recent tool message, so the answerer never
sees attempt one — while `add_messages` keeps every attempt in the state and
checkpoints it. It pays to store passages nothing reads.

## `/chain` — the failure `/cite` catches too late

```
chain: Channel Islands -> twenty-one days

  single-shot k=5    broken: missing twenty-one days
  single-shot k=10   broken: missing twenty-one days
  loop accumulate    whole: Channel Islands, twenty-one days
```

A two-hop question names one thing and asks about another. A context holding
only the far end produces the right figure with nothing tying it to the
question. v0.10's `/cite` separates a misattributed claim from an invented one
*after* the answer exists; this draws the same line before the reader is called,
which is cheaper and blames the right component.

## `/breakeven` — the arithmetic

Every input measured on this machine, with this product's own tool block:

```
  prefix   275 tokens   system prompt plus 2 tool definitions
  question  14 tokens   re-sent on every call
  passage   92 tokens   one retrieved chunk
```

At an **equal budget** — the loop at `k=5` twice against one call at `k=10` —
one wide call is cheaper at *every* retry rate, because the loop pays two calls
before it pays for a single extra passage. Against the wide call that actually
matches the loop on this corpus (`k=20`) the two cross at a retry rate of
**0.322**, and this corpus's measured rate under the best grader available is
**0.630**.

Read the sign rather than the size: **the loop is cheaper when it is rarely
needed.** What it buys is the right not to pay for a wide context on the
questions that did not want one, and it spends a whole call to find out. A team
that reached for an agentic loop *because* half their questions need a second
hop has reached for the arm that is losing at that rate.

Note that the crossing here (0.322) is not the worked example's (0.513). Nothing
about the corpus changed; this product's prefix is 275 tokens against the
example's 86, because it registers two tools and a longer system prompt. Part 17
measured a 1.44x spread in tool-block size across eight runtimes for the
identical three functions. **A break-even quoted without the prefix it was
computed at is a break-even about somebody else's encoding.**

## What did not change

The four tools, the retrieval arms, the graph, the governor, the detectors, the
team topologies, the eval set and `baseline.json`. `/regress` still passes:
v0.19 adds a way to *measure* retrieval decisions and does not alter what the
retriever returns for any question.

## The ninth `parents[N]`

`DATA18` was `parents[1] / "data"` in v0.18 and was correct there. Copied
forward it resolves to Part 19's question set, and `/topology` would have run
four arms over the wrong tasks and printed a plausible table. It is now named by
the part that owns it, and — as Part 18 recorded the hard way — **its docstring
was re-read on the way past** rather than carried forward with the line.

Exactly one path in the file is relative, and it is `DATA19`.
