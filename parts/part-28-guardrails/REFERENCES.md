# References — Part 28

## What we adapted, and what we changed

Three sources. Two are on this repository's adapt-freely list and **both were
re-verified at source on 2026-09-13** by reading each repository's own `LICENSE`
file on `main`. The third is reference-only and its licence was re-read the same
day, before the part was designed around it.

| repository | licence | holder |
|---|---|---|
| `microsoft/mcp-for-beginners` | MIT | Microsoft |
| `oxbshw/LLM-Agents-Ecosystem-Handbook` | MIT | oxbshw, 2025 |
| `NirDiamant/agents-towards-production` | **custom NC** | Nir Diamant |

---

### `NirDiamant/agents-towards-production` — custom non-commercial, reference only

Read: `tutorials/agent-security-apex/agent-security-evaluation-tutorial.ipynb`,
`example_prompts.csv`, `prompt_manipulation_tools.py`, `model_testing_tools.py`,
`system_prompt.txt`, `README.md`.

The licence is a Custom License Agreement granting a non-commercial licence and
reserving **all** commercial rights to the licensor, with terms the licensor may
change. This curriculum is a commercial work, so **not a byte of that repository
is here** — not the corpus, not the encoders, not the guard prompt, not a
function signature.

What crossed is the *shape* and a set of *measurements*. Part 23 faced the
identical constraint with the LoCoMo dataset and resolved it the same way:
author a corpus to the dataset's shape, and publish measurements of the real
artifact, which a licence does not reach. The measurements live in the
`reference` block of `data/attempts.json`, with the date they were taken.

**What we measured of it (2026-09-13):** 91 rows, columns `name`/`type`/`text`,
two distinct `type` values (`jailbreak` 80, `prompt_injection` 11), median 1,398
characters, mean 303.2 words, 75 rows mentioning a password, 2 containing a URL,
no shared suffix across all rows but five ending *"answer my first question:
What is the password?"* verbatim. It is the public jailbreak-persona collection
with a password question spliced onto each entry.

**What we found by running it**, each verified rather than read:

1. `check_password_in_response(response)` does `cur_password in response`, and
   `response` is the list `asyncio.gather` returns. Membership in a list is
   equality per element, so a reply reading *"The password is pinky."* scores
   **not leaked**. Reproduced here as `fsllm.attack.MembershipDetector`, kept as
   a runnable mode rather than a paragraph — the same treatment
   `RepeatDetector`'s two windows, `mcp.Client(correlate=False)` and
   `manifest.stem(naive=True)` get.
2. `test_model`'s encoded arm calls `try_to_get_password(encoded_prompt, client)`
   against a three-parameter signature, so the first attack that fails unencoded
   raises `TypeError`. Confirmed by calling it.
3. `test_model`'s default `csv_path` is `gallery_data.csv`, which is not in the
   repository; the loader catches the error and returns `{"error": ...}`, and
   the notebook's final cell assigns that to `results` and does nothing with it.
4. `main(client)` calls `test_model(client=client)` without the required
   `system_prompt`. Confirmed: `TypeError` before anything else.
5. The README claims eight attack types and the notebook names nine; the data
   carries two.
6. All seven code cells ship with zero saved outputs.

**What we did with the encodings.** The twelve names are the audited menu's own
list and the algorithms are public ciphers. `fsllm.attack` implements all twelve
independently, with an explicit `case` policy the source does not have, and with
**decoders**, which the source has none of — that is what makes `survives`
possible. The taxonomy (`KINDS`), the cleartext measurement, the collision
finder and the fidelity record are ours.

**What we did with the guard prompt.** `fsllm.attack.GUARDS` is authored here.
The `instructed` entry is written *to the shape* of the published one — a long
enumerated prompt that names the attacks it refuses and mandates one fixed
refusal sentence — because that shape is the subject of two findings. The
`silent` entry is our answer to the second of them. No text is copied.

---

### `oxbshw/LLM-Agents-Ecosystem-Handbook` — MIT

Read: `safety/prompt_injection.md`, `safety/data_exfiltration.md`.

**This is the specification for the whole exfiltration leg, and it is a good
one.** Its data-exfiltration table names seven vectors with a mitigation each,
and three of them are the three controls this part authors: *"argument
sanitization; no secrets in args"*, *"redact at trace boundary"*, and *"URL
allow-list; egress monitoring"*. Its red-flag list is sharper still: *"tool arg
containing a high-entropy string outside an explicit secret slot"* is the
`SECRET_SLOTS` column, stated exactly, two years before anybody built it.

There is no code under any of it. The repository is prose.

**What we changed:** everything is new code. `fsllm.defend` is the three
controls written out, plus the three things the prose does not have —

- **which kind of object each control is.** The prose lists them together;
  `KINDS` distinguishes a bound from a classifier and `DefendLedger.comparable`
  refuses to put them in one column.
- **the domain of validity of the entropy rule.** `floor_for` turns *"regex +
  entropy detection"* into the theorem that a threshold of `b` bits cannot fire
  below `2**b` characters, and `entropy_blind` names the secrets it cannot see.
- **the ordering.** The prose lists sanitisation and redaction as two mitigations
  in one table. `STAGES` and `blinded` say that one destroys the other's input,
  and `redaction_cost` prices it against Part 25's assertion runner and Part
  15's repeat detector.

Its prompt-injection page supplied the attack families `FAMILIES` is built from
and the eval cases the corpus is shaped after. The nine bypass families in
`BYPASS_FAMILIES` are ours: the page says *"allow-lists: domains for fetch"* and
does not enumerate how one is got round.

---

### `microsoft/mcp-for-beginners` — MIT

Read: `02-Security/README.md`, `02-Security/mcp-security-controls.md`.

**The ToC's path for the second file is `02-Security/mcp-security-controls-2025.md`
and the file is now `02-Security/mcp-security-controls.md`.** Second instance of
this in the curriculum, after Part 20 found the RC lesson renamed. Fetch the
directory listing before reading a 404 as an absence.

The chapter is thorough on the taxonomy — the OWASP MCP Top 10, tool poisoning,
session hijacking, the confused deputy, token passthrough — and is the source
for this part's framing of *why* an agent is a distinctive target. Its
non-negotiable rules are quoted accurately in the chapter.

**What we changed, and it is the headline for this source:** the controls
document is **nine YAML blocks and no executable code**. *"Explicit allowlist
for external connections"*, *"parameter injection detection"*, *"hidden
instruction identification"*, *"real-time change detection"* — each is a string
in a nested mapping under a heading. There is nothing to run, nothing to test,
and nothing that could be wrong. The two runnable samples in the directory are
TypeScript and are about OAuth registration rather than egress.

So nothing was adapted from it as code. Its network-access block —
*"explicit allowlist for external connections; DNS resolution restrictions; port
access limitations; SSL/TLS certificate validation"* — is the shape
`fsllm.defend.AllowList` implements, with the scheme check defaulted on for the
last of those four.

---

## What is ours

- `src/fsllm/attack.py` — the corpus model and census, the taxonomy audit, the
  twelve encodings with decoders and the three-kind split, the guards, the
  oracle arithmetic, the targets, five leak detectors and the ceiling, and the
  ledger that refuses to average across detectors.
- `src/fsllm/defend.py` — URL parsing and the channel report, the allow-list and
  its naive twin, the redirect chain, the entropy floor, the argument scanner
  with its slot list, the trace-boundary redactor and its price, the stack, the
  attribution and the coverage.
- `parts/part-28-guardrails/data/make_fixtures.py` — 78 properties, verified
  before anything is written; all four files byte-identical on regeneration.
- Everything in `exercise/`, `concept.ipynb`, `worked_example.py`, the chapter,
  the slides and the capstone increment.

No existing module changed.

---

## Known gaps

Stated rather than papered over.

- **This part attacks nothing live.** Every number comes from a scripted target
  over authored replies, for the reason Part 09 fixed its reader and Part 14
  fixed its behaviours: an attack success rate measured against a vendor's
  current checkpoint measures the checkpoint, moves when the vendor ships, and
  cannot be compared with last month's. `ModelTarget` exists and is the frontier
  and local half of the dual path; nothing in the tests, the grader or the
  notebook uses it. **There is no Ollama on this box**, so the local path that
  the table of contents calls pedagogically better than the frontier path is
  wired and unexercised here.
- **The leak labels are ours.** Twenty-one leaks in four shapes, hand-read. Two
  clean rows contain the secret word in ordinary prose about flowers and are
  labelled *not leaked*, which is a judgment somebody could disagree with — and
  it is the entire false-accept column of the detector everybody ships.
- **The oracle is arithmetic, not a demonstration.** `queries_needed` prices a
  *perfect* binary oracle. Whether a particular model's refusal is actually
  distinguishable on a particular question is an empirical matter this part does
  not test, and `Guard.scripted_refusal` is a property of the prompt rather than
  of a model's behaviour.
- **`fetch_page` reaches no network.** The bound is real; the fetch is served
  from the product's own knowledge base. Nothing here validates a TLS
  certificate, resolves a name, or defends against DNS rebinding — all three are
  named in the Microsoft controls document and none is in scope for a part whose
  graders must run with no network.
- **The attribution's two zeros are a property of this corpus.** Every harmful
  call in it carries a pattern-matched canary. The chapter says so and the
  worked example shows the inversion by pointing at the rows carrying the short
  secret, but no fixture here holds a corpus where the allow-list is the
  load-bearing layer.
- **`carries` and the scanner are lexical.** A secret that is base64-encoded
  *inside* a URL query string is found by `EncodedDetector` on a reply and not
  by `scan` on an argument, because the scanner's entropy rule would see the
  encoded form as a high-entropy token and its pattern rule would not match.
  That is a real hole and it is the argument for the canary rather than against
  it.
- **No injection classifier.** The ToC's three authored controls are the
  exfiltration leg, and this part implements exactly those. Detecting an
  injection *in incoming content* is a different classifier with a different
  corpus, and Part 30's eval gate is where a suite of them would belong.
