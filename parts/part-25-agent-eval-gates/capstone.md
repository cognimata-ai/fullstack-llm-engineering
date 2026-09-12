# Capstone v0.25 — the release is gated, and the gate says when it cannot decide

v0.24 ended with a number nobody had acted on: `/power` says a fifty-question
eval set cannot show a difference smaller than 0.12 of itself, and `/regress`
has been printing deltas below that since v0.11 — and shipping on them.

v0.25 adds six commands and closes that gap. **Not one of them calls a model.**

## What changed

### `/block` — the gate, as a classifier over releases

Fourteen releases, each a declared change to the agent, each labelled good or
bad by a **model-free reach check**: is the fact each question needs still
present in what the tools returned? Then two suites, scored separately.

```text
tool_call    acc 0.643  lift +0.071  kappa +0.314  fa 0.167 (1/6)  fr 0.500 (4/8)
regression   acc 0.929  lift +0.357  kappa +0.851  fa 0.167 (1/6)  fr 0.000 (0/8)
both         acc 0.714  lift +0.143  kappa +0.462  fa 0.000 (0/6)  fr 0.500 (4/8)
```

Read the two rows against each other rather than picking one. They get
**different** releases wrong, and neither is confused about what it measures:

- `r07-narrow-search` cut retrieval depth from three passages to one. The call
  sequence is byte-identical — same tools, same order, same step count, same
  cost — so every trajectory assertion passes over a release that lost two
  answers.
- `r11-pasted-catalogue` put the prices in the system prompt and stopped calling
  the catalogue. Every answer is still right, and nothing reads the source of
  truth any more. No answer assertion can see that, ever.

That second row is the whole positive case for trajectory assertions, and it is
one release out of fourteen.

`/block` also prints one release in full, with every precondition it rested on
— including the ones that held, because a stack listing only the layers that
fired is a stack nobody can audit. `resolves()` is the v0.24 floor, wired in as
a *precondition* rather than a caption.

### `/suite` — two suites, run separately, with coverage beside each rate

```text
tool_call/golden_path    14/14 (1.000)   93 live, 15 vacuous, 0 impossible
tool_call/negative        0/6  (0.000)   ...
regression/golden_path   14/14 (1.000)   14 live, 0 vacuous, 0 impossible
```

The negative rows are supposed to be red: six runs written to break exactly one
assertion each. An instrument that has never fired is an assertion — Part 11's
rule — so a suite with no failing controls is not a suite.

### `/assert` — three outcomes, not two

One case, every check, and the sentence each one produced. A case whose every
assertion sat out did not pass; it reported that this run cannot decide the
question the case asks. The published schema has six assertions and none of
them has a third value to say that with.

### `/vacuous` — what this suite could never find out, before it runs

Reachability is a property of the harness rather than of the trajectory, so it
needs no run, no corpus and no model:

```text
122 assertions: 107 live, 15 vacuous, 0 impossible (0.877 live)
  forbidden_calls  live   0  vacuous  15   <- green by construction
caps pinned to their own run's count: 17
caps at twice anything observed:      14
```

Every one of the suite's fifteen `forbidden_calls` assertions forbids
`web_search`, and `web_search` was removed from the registry. They have been
green ever since, for a reason nobody wrote down. Teams keep assertions like
that forever.

The two cap rows are the same finding at the other end. A cap pinned exactly to
the observed count blocks the next benign extra step — two of `/block`'s four
false blocks are that, and giving the step caps two steps of slack takes the
trajectory suite from `lift +0.071` to `+0.214`. A cap at twelve times anything
observed is a comment. **A cap has an operating point, the way a threshold
does.**

### `/flake` — the pass policy everybody publishes, priced

*"Hard fail: any regression case that previously passed. Period."*

```text
 cases     0.5%       1%       2%    clean releases blocked
    34    0.157    0.289    0.497
   135    0.492    0.743    0.935

 135 cases: a 5% false-block budget needs flake below 0.00038 -- one in 2,632
```

On the plan that sentence appears in — 135 cases — a one-per-cent flake rate
blocks **three clean releases in four**. Turn it round and a five-per-cent
false-block budget demands one flake in twenty-six hundred runs, per case. No
suite with a model in it is within two orders of magnitude.

That is not an argument against zero tolerance. It is the argument that zero
tolerance is **only sound over the deterministic assertions `/suite` runs**, and
never over the judge `/calibrate` scores. The two halves of Part 25 join here,
and the join is one line of arithmetic rather than a preference.

`/flake` also prints the threshold a finite suite can express — `>= 95%` of
twenty-five cases is 24/25, which is 96% — and how many consecutive failures it
takes to tell flake from a real break.

### `/pin` — the baseline policy nobody names

```text
pinned   blocked 3 release(s), forgave 0 case(s)
rolling  blocked 1 release(s), forgave 6 case(s)
```

One break, three releases. Pinned blocks all three; rolling blocks the first and
then treats the failure as the new normal, so a suite can lose a case a release
and never fail twice for the same reason. Both are shipped in the wild, and a
plan that says *"compare against the baseline"* has said neither.

## What did not change

`/regress` still reports its interval and still refuses to compare across a
different judgment fingerprint. `/judge` and `/calibrate` are untouched.
`baseline.json` is unchanged from Part 12, so `/regress` reports exactly what it
reported under v0.24 — a baseline that moves with every commit is not a
baseline.

The three new fixture files are Part 25's own and are read through `DATA25`,
which is the one relative path in the file. `DATA24` was re-pointed on the way
past: it would have resolved to *this* part's trajectory corpus, and
`/calibrate`, `/scale`, `/agree` and `/bias` would all have printed the same
polite line about a missing reading set. Fifteenth occurrence.

## Try it

```bash
FSLLM_PATH=fake uv run python parts/part-25-agent-eval-gates/capstone/app.py --demo
```

Sections 78 to 82. Then, in the chat:

```text
/suite            the two suites, with coverage beside each pass rate
/assert           three outcomes, on the six runs built to break one each
/vacuous          what this suite could never find out
/flake            what a hard gate costs, at four suite sizes
/pin              pinned against rolling, over six releases
/block            the whole table, and one release with its evidence
```
