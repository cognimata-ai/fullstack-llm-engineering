# Part 19 — references, licences and what changed

## Sources, with licences read at source

Every licence below was read from the repository's own `LICENSE` file on
2026-09-11 via `raw.githubusercontent.com`, not from GitHub's metadata, which
was missing for fifteen of the forty-one audited repositories and wrong for one.

| repository | licence | class | verified |
|---|---|---|---|
| `jamwithai/production-agentic-rag-course` | **MIT** | adapt, with attribution | read at source |
| `NirDiamant/RAG_Techniques` | custom, non-commercial | **reference only** | read at source |
| `dipanjanS/…-langgraph-workshop-dhs2025` | **GPL-3.0** | **avoid entirely** | read at source |

### `jamwithai/production-agentic-rag-course` — MIT, adapted

The primary source, and the best-shaped agentic-RAG implementation in the pool.
Files read: `src/services/agents/agentic_rag.py`, `state.py`, `tools.py`,
`prompts.py`, `config.py`, and `nodes/{retrieve,grade_documents,rewrite_query,generate_answer,guardrail,utils}.py`.

**What was adapted, and what changed:**

| from the source | here | what changed |
|---|---|---|
| the graph's node order | `GradeAndRewrite` | a policy argument, and the rejected retrieval is recorded |
| `GRADE_DOCUMENTS_PROMPT` | `ModelGrader.prompt` | rewritten; an unparseable grade is `False`, not `True` |
| the grader's `except` branch | `LengthGrader` | reproduced verbatim as a named object, so it can be scored |
| `REWRITE_PROMPT` | `TEMPLATES[0]` | quoted, abridged to the two sentences carrying the slot |
| `max_retrieval_attempts` | `GradeAndRewrite.cap` | unchanged in behaviour; the cap is still read before the request |

**What the source gets right and is credited for in the chapter.** Its attempt
cap is checked in the `retrieve` node *before* the request is built. Part 15
surveyed seven third-party agent runtimes and found exactly one (Pydantic AI)
checking a bound before spending; this is the second, and it is the same
invariant this repository's cost meter was built around.

**Four defects, all verified by reading the code rather than inferred.**

1. **The grade is computed and not acted on.** `GradingResult` carries a
   `reasoning` field, `ainvoke_grade_documents_step` fills it in on every
   attempt, and `ainvoke_rewrite_query_step` calls
   `REWRITE_PROMPT.format(question=original_question)`. The rewrite is a
   function of the original question alone — not the failed query, not the
   grader's reason, not the attempt number. `fsllm.decide.blind` counts that as
   five of six, and `repeats` turns it into a mechanical claim: a deterministic
   rewriter re-issues one query until the cap stops it.

2. **The fallback grader is `always relevant`.** `except Exception as e: …
   is_relevant = len(context.strip()) > 50`. Fifty characters is nine words, so
   any retrieval that returned anything is graded relevant, and a broken grader
   silently degrades the loop to single-shot RAG with no signal. The bare
   `except Exception` also classifies no fault: a rate limit, a malformed schema
   and a missing credential all land there. Reproduced as `LengthGrader` so it
   can be scored rather than described; it reaches a false-accept rate of 0.971
   on the committed set.

3. **The grade is all-or-nothing over a concatenated context.**
   `GradingResult.document_id` is modelled per document and always filled with
   the literal `"retrieved_docs"`. Four good passages and one bad one are
   rejected together and re-retrieved from scratch.

4. **The state accumulates what nothing reads.** `messages` is the one key of
   eleven with a reducer (`add_messages`) — Part 16's finding about the same
   file — so every attempt's tool message is kept and checkpointed. But both
   `ainvoke_grade_documents_step` and `ainvoke_generate_answer_step` call
   `get_latest_context`, which walks the list backwards and returns the *newest*
   tool message. So the loop pays to store passages nothing reads, and answers
   a two-hop question from a context missing the half of the chain it already
   had. `fsllm.agentic.POLICIES` names the choice; `chain` measures what it
   costs.

### `NirDiamant/RAG_Techniques` — reference only

`all_rag_techniques/self_rag.{ipynb,py}` was read for the shape of Self-RAG's
reflection tokens and **not copied from**. The licence is a custom
non-commercial agreement reserving all commercial rights, with terms the
licensor may change unilaterally; taking code or figures from it would be a
licensing defect, not a shortcut.

What was taken is the *idea*, which is not copyrightable and is in the published
paper anyway: a retrieval loop can emit a relevance judgement as a typed token
rather than as prose. `fsllm.decide.Grade` is that idea re-implemented here —
two fields, a bool and a reason — with the rest of the module's design driven by
this repository's own rule that a decision is a classifier and ships both error
rates.

### `dipanjanS/mastering-intelligent-agents-langgraph-workshop-dhs2025` — avoided

GPL-3.0. The ToC lists two of its notebooks for this part. Neither was opened:
not for code, not for structure, not for the order of its sections. GPL-3.0 is
viral and adapting from it would relicense this entire repository.

The gap it would have filled is a customer-support router built as agentic RAG.
Part 12 already ships a router scored as a classifier with both error rates, and
Part 19 measures the decision the router makes rather than re-implementing the
routing, so the gap is narrow. It is recorded here rather than papered over.

## What this part authored, and why

The ToC's "we author" line for Part 19 is *"the evidence that any of this is
worth it. Not one source in the pool measures the agentic loop against
single-shot RAG."* Everything below exists because no source supplied it.

- **`fsllm.decide`** — the four decision points, seven graders including two
  deliberate constants, the grader scored as a classifier with both errors
  priced, the headroom, the break-even, and the structural measurement of what
  a rewrite template can carry.
- **`fsllm.agentic`** — three arms written as one program, the context policy
  named, `shape` as a closed form, `chain`, `wasted_after`, and a ledger with
  three refusal columns.
- **The question set** — Part 12's twenty-four labelled questions minus five
  (see below), plus eleven authored turns, with **every class measured** rather
  than copied.
- **The grading set** — real contexts at two depths with computed gold, plus six
  authored pairs, two of which defeat the oracle.

## Fixture decisions worth recording

**Five of Part 12's questions were dropped.** `a01`–`a04` and `a06` are numeric
aggregates whose gold facts are `5`, `6`, `10`, `2` and `5`. A bare digit is a
token, so `fsllm.rag.fact_in` matches it wherever it appears and the check that
makes every other row meaningful is meaningless on those five. They were written
for Part 12's `plan_aggregate`, which this part does not use. Dropping them is
cheaper and more honest than weakening the check for everybody.

**The class of every question is measured, not copied.** Part 12 labelled its
twenty-four by which *arm* could answer them. Part 19 asks a different question,
and the generator computes the answer: `single` when one retrieval at `k` holds
the fact, `join` when it does not and the authored second query does, `absent`
when nothing does at any depth. Six of Part 12's twelve joins measure as
`single` here, and `questions.json` records which. Asserting Part 12's labels
would have manufactured headroom that does not exist.

**The second-hop queries are authored, and that is a ceiling.** Part 10's rule:
record what is deterministic, author what is not, and say which. A rewriter is a
generative call, so a hand-written second query is near the best case, and what
it measures is an upper bound on the arm — which is more useful than a number
that moves with a vendor's checkpoint. Part 13's rule is why it *has* to be
authored offline: a recording covers the strings somebody recorded, and the
moment a model picks the query there is no vector for it.

**The agentic arm runs an oracle trajectory,** and the worked example says so in
the output rather than in a footnote. Its script searches a second time on
exactly the questions labelled `join`. Its row is what a perfect decider would
score, and it should be read beside the grader table, where the best available
grader reaches κ +0.196 against that oracle's +0.960.

**Nine properties are verified before any fixture is written.**
`data/make_fixtures.py` exits rather than writing a file that fails one, and
regeneration is byte-identical (checked twice by md5).

## Known gaps

- **No model produced any of this.** Every grader here is deterministic, the
  reader is an authored behaviour file, and the second-hop queries are hand
  written. `ModelGrader` exists and is exercised by the type checker and by the
  frontier path; nothing in the committed numbers depends on it.
- **Twenty-four questions cannot separate two arms on accuracy.** The intervals
  say so, which is why the weight of the part sits on the arithmetic.
- **A wide context has a cost this part cannot price.** One call at `k=20` puts
  twenty passages in front of a reader; whether that degrades the answer is a
  property of the model reading it, and the reader here is deterministic. That
  is the one column where the loop might yet earn its keep, and measuring it
  needs the thing this part deliberately does without.
- **The `scope` decision is named and not re-measured.** Part 09 built
  `query_bearing` and scored it as a classifier with both error rates; Part 19
  uses the six no-retrieval turns to price what skipping that gate costs and
  leaves the classifier where it is.
- **Nothing here re-opens the topology question.** Part 18 placed it. An agentic
  RAG loop inside a team is arithmetic that composes — `team_shape` times
  `shape` — and nobody measured the product, which is a gap and not a finding.

## Repository rules this part exercised

- *A decision is a classifier and ships both error rates* — sixth occurrence,
  after a retrieval gate (09), a judge (11), a router (12), a stop rule (14) and
  a doom-loop detector (15).
- *A metric has a domain of validity* — a question's class is a property of the
  corpus **and** of `k`, which is why `questions.json` records the `k` it was
  labelled at.
- *Report the layers, never the blend* — `GraderReport.layers`, and
  `load_grades` refuses a case in a layer the file did not declare.
- *A control that cannot fire is an assertion* — `NeverRelevant` prices the
  ceiling of what a loop can cost, and it does fire: 26 wasted calls over 13
  single-hop questions.
- *Name a shared fixture by the part that owns it* — the ninth occurrence of the
  `parents[N]` bug, caught by the rule. `DATA18` would have resolved to Part
  19's question set. Its docstring was re-read on the way past, as Part 18
  recorded it must be.
- *Verify a fixture's property, do not assume it* — the generator's first run
  refused to write, because six of Part 12's twelve joins are not joins at
  `k=5`. The refusal is the reason the headroom number is honest.
