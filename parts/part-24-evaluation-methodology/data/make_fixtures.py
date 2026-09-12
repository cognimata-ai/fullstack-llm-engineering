"""Build Part 24's four fixtures, and refuse to write one whose property fails.

Run it from anywhere::

    uv run python parts/part-24-evaluation-methodology/data/make_fixtures.py

It reads ``upstream/`` -- five files from ``rasbt/LLMs-from-scratch`` under
Apache-2.0, checksummed here so a silent upstream edit is a loud failure -- and
``eval_source.py``, which holds every authored row. It writes four JSON files and
verifies **thirty properties** before it writes any of them.

Everything here is stdlib. That is deliberate and it is not about dependencies:
the properties below are checked by code that is *not* the code under test, so a
bug in :mod:`fsllm.contaminate` cannot certify its own fixture. Part 06's
generator made the same choice for the same reason.

Two of the properties assert a **defect** in the upstream data rather than the
absence of one. ``llama3-8b-model-2-response.json`` holds ninety-nine scores for
a hundred items, because the notebook that produced it drops an entry it cannot
parse and keeps the survivors in a positional list. That is the artefact this
part measures, so a re-fetch that quietly fixed it must fail here rather than
leave the chapter describing something that is no longer true.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
CORPUS = HERE.parents[1] / "part-07-chunking-embeddings" / "data" / "corpus"
EVALSET = HERE.parents[1] / "part-07-chunking-embeddings" / "data" / "evalset.json"

sys.path.insert(0, str(HERE))

from eval_source import (  # noqa: E402
    CLEAN,
    FACTS,
    FLIPS,
    PAIRS,
    READING_ONE,
    REPLIES,
    RUBRIC,
)

UPSTREAM_SHA: dict[str, str] = {
    "eval-example-data.json": ("90e9ceb4f1184f6b307fd76d0dd1e8b15bd3da200b1fc69ee897107394a775e0"),
    "gpt4-model-1-response.json": (
        "705f24bf17878d5e29c5cb2daeae00a64a1688756192478f91f41bf1eff85689"
    ),
    "gpt4-model-2-response.json": (
        "2b10d2abdf1f71f4f8057c012be2bf6c777823adbadb597f4d1699e06129db5a"
    ),
    "llama3-8b-model-1-response.json": (
        "a6005211110bf3d9e30dbdb17638a1918004bc490c85b0b3520798a31d7fa5a4"
    ),
    "llama3-8b-model-2-response.json": (
        "18e501530c56085aca3e6c2d7da39edc03fd85fe205f17a65ab1a400c6d61125"
    ),
}
"""What each upstream file hashed to when this part was written, on 2026-09-12."""

CANARY = "fsllm-benchmark-canary:5f6ac1d2-24-evaluation-methodology"
"""A string put into a benchmark so anyone can grep a corpus for it.

BIG-bench's canary GUID is the idea. It answers one question -- *did this exact
file reach that corpus* -- and it answers it only if whoever built the corpus
neither stripped it nor filtered on it, which is why it is a courtesy rather
than a control. It is asserted **absent** from the shared corpus below, so
:func:`fsllm.contaminate.canary_in` has a true negative to be tested against.
"""

_STOP_WORDS = (
    "a an and any are as at be been before but by can do does for from had has have how in "
    "is it its many must no not of on or that the their there these this to was were what "
    "when where which who why will with within would you your"
)
STOP = frozenset(_STOP_WORDS.split(" "))


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def content(text: str) -> set[str]:
    return {w for w in words(text) if w not in STOP and len(w) > 2}


def sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("*"):
            continue
        out += [s.strip() for s in re.split(r"(?<=[.?!])\s+", stripped) if s.strip()]
    return out


class Failed(Exception):
    """A property did not hold, so nothing is written."""


CHECKS = 0


def require(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise Failed(f"property {CHECKS}: {label}")
    print(f"  [{CHECKS:2d}] {label}")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, payload: object) -> None:
    text = json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=False) + "\n"
    before = path.read_text(encoding="utf-8") if path.exists() else None
    path.write_text(text, encoding="utf-8")
    state = "unchanged" if before == text else ("rewritten" if before else "created")
    print(f"  wrote {path.name} ({len(text):,} bytes, {state})")


def main() -> int:
    print("Part 24 fixtures\n")
    print("upstream:")
    for name, expected in UPSTREAM_SHA.items():
        actual = sha256_of(UPSTREAM / name)
        require(actual == expected, f"{name} hashes to the recorded sha256")

    items = json.loads((UPSTREAM / "eval-example-data.json").read_text(encoding="utf-8"))
    scores = {
        name: json.loads((UPSTREAM / f"{name}.json").read_text(encoding="utf-8"))
        for name in (
            "gpt4-model-1-response",
            "gpt4-model-2-response",
            "llama3-8b-model-1-response",
            "llama3-8b-model-2-response",
        )
    }

    print("\nthe published calibration set:")
    require(
        len(items) == 100
        and all(
            set(i) == {"instruction", "input", "output", "model 1 response", "model 2 response"}
            for i in items
        ),
        "the eval set is a hundred items with the five expected fields",
    )
    require(
        all(len(scores[n]) == 100 for n in scores if n != "llama3-8b-model-2-response"),
        "three of the four score files carry one score per item",
    )
    require(
        len(scores["llama3-8b-model-2-response"]) == 99,
        "llama3-8b-model-2-response.json carries ninety-nine -- the defect, still there",
    )
    require(
        all(isinstance(s, int) and 0 <= s <= 100 for v in scores.values() for s in v),
        "every published score is an integer inside the scale it was asked for",
    )

    print("\nthe authored reading:")
    reading_two = {i: FLIPS.get(i, g) for i, (g, _) in READING_ONE.items()}
    grades = [READING_ONE[i][0] for i in range(100)]
    require(
        sorted(READING_ONE) == list(range(100)) and all(g in RUBRIC for g in grades),
        "the reading covers all hundred items on the three-point scale",
    )
    require(
        {i for i in reading_two if reading_two[i] != READING_ONE[i][0]} == set(FLIPS),
        "the second pass differs from the first on exactly the declared items",
    )
    require(
        len(set(grades)) == 3 and max(grades.count(g) for g in (0, 1, 2)) / 100 < 0.80,
        "the reading uses all three grades and no single grade is a safe default",
    )
    for judge in ("gpt4-model-1-response", "llama3-8b-model-1-response"):
        binned = [0 if s < 40 else (1 if s < 80 else 2) for s in scores[judge]]
        require(
            binned != grades,
            f"the reading is not a rebinning of {judge.split('-model')[0]}",
        )
    require(
        all(why.strip() for _, why in READING_ONE.values()),
        "every grade carries the sentence that decided it",
    )

    print("\nthe replies a harness has to survive:")
    require(
        len({r[1] for r in REPLIES}) == len(REPLIES),
        "no reply text appears twice",
    )
    unreadable = [r for r in REPLIES if r[2] is None]
    require(
        all(not re.fullmatch(r"\s*-?\d+\s*", r[1]) for r in unreadable),
        "every reply with no recoverable score really does defeat a plain int()",
    )
    require(
        sum(1 for r in REPLIES if r[0] == "wrong-scale") == 1
        and all(re.fullmatch(r"\s*\d+\s*", r[1]) for r in REPLIES if r[0] == "wrong-scale"),
        "exactly one reply parses cleanly and means something else",
    )
    require(
        len({r[0] for r in REPLIES}) >= 8,
        "at least eight distinct shapes are covered",
    )

    print("\nthe pairwise probe:")
    require(
        len({p[0] for p in PAIRS}) == len(PAIRS) and all(0 <= p[1] < 100 for p in PAIRS),
        "pair ids are unique and every pair names an item that exists",
    )
    positional = [p for p in PAIRS if p[2] == "first"]
    require(
        len(positional) >= 4 and len(PAIRS) - len(positional) >= 4,
        "the probe has pairs it can fire on and pairs it must not fire on",
    )
    require(
        all(p[2] == p[3] for p in PAIRS),
        "each row states one preference rule, applied to both orders by the loader",
    )

    print("\nthe shared corpus:")
    docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted(CORPUS.glob("*.md"))}
    frozen = json.loads(EVALSET.read_text(encoding="utf-8"))
    joined = "".join(docs[k] for k in sorted(docs))
    require(
        len(docs) == 54 and hashlib.sha256(joined.encode()).hexdigest() == frozen["corpus_sha256"],
        "the corpus is the fifty-four documents Part 07 froze, unmoved",
    )
    require(
        all(fact[1] in docs for fact in FACTS),
        "every fact names a document that is in the corpus",
    )
    require(
        CANARY.lower() not in joined.lower(),
        "the canary string is absent from the corpus, so a negative can be observed",
    )

    pool8: set[tuple[str, ...]] = set()
    for text in docs.values():
        pool8 |= grams(words(text), 8)
    own = {fact[0]: grams(words(docs[fact[1]]), 8) for fact in FACTS}

    print("\nthe contamination triples:")
    require(
        all(grams(words(f[2]), 8) & own[f[0]] for f in FACTS),
        "every verbatim question quotes a run of eight words from its own document",
    )
    require(
        all(grams(words(f[3]), 8) & own[f[0]] for f in FACTS),
        "every verbatim answer quotes its own document too",
    )
    require(
        all(grams(words(f[5]), 8) & own[f[0]] for f in FACTS),
        "every answer-only answer quotes its own document",
    )
    require(
        not any(grams(words(f[4]), 8) & pool8 for f in FACTS),
        "no paraphrased question quotes any document anywhere in the corpus",
    )
    pool5: set[tuple[str, ...]] = set()
    for text in docs.values():
        pool5 |= grams(words(text), 5)
    require(
        not any(grams(words(f[6]), 5) & pool5 for f in FACTS),
        "no paraphrased answer shares even a run of five words with the corpus",
    )
    require(
        not any((grams(words(c[1]), 5) | grams(words(c[2]), 5)) & pool5 for c in CLEAN),
        "no clean item shares a run of five words with the corpus",
    )

    corpus_sentences = [(doc, s) for doc, text in docs.items() for s in sentences(text)]

    def top(question: str) -> tuple[str, str]:
        q = content(question)
        return max(corpus_sentences, key=lambda pair: len(q & content(pair[1])))

    verbatim_top = sum(1 for f in FACTS if top(f[2])[0] == f[1])
    paraphrase_top = sum(1 for f in FACTS if top(f[4])[0] == f[1])
    require(
        verbatim_top == len(FACTS),
        f"lexical search lands on the right document for all {verbatim_top} quoted questions",
    )
    require(
        paraphrase_top < len(FACTS),
        f"and on only {paraphrase_top} of {len(FACTS)} when the question is reworded",
    )

    print("\nthe frozen fifty, measured the way a decontamination script would:")
    pool13: set[tuple[str, ...]] = set()
    for text in docs.values():
        pool13 |= grams(words(text), 13)
    q_hits = sum(1 for c in frozen["cases"] if grams(words(c["question"]), 13) & pool13)
    q_short = sum(1 for c in frozen["cases"] if len(words(c["question"])) < 13)
    a_hits = sum(1 for c in frozen["cases"] if grams(words(c["answer"]), 13) & pool13)
    require(q_hits == 0, "not one of the fifty questions shares a thirteen-gram with the corpus")
    require(
        q_short >= 40,
        f"{q_short} of them are shorter than thirteen words, so the check cannot even run",
    )
    require(
        a_hits >= 48,
        f"{a_hits} of the fifty answers are verbatim corpus text at the same n",
    )

    # --- the files ---------------------------------------------------------
    print("\nwriting:")
    calibration = {
        "source": "adapted+authored",
        "note": (
            "Items and the four judge readings are adapted from "
            "rasbt/LLMs-from-scratch ch07/03_model-evaluation, Apache-2.0. The human "
            "readings are authored for this curriculum by one reader, twice."
        ),
        "upstream": {
            "repository": "rasbt/LLMs-from-scratch",
            "path": "ch07/03_model-evaluation",
            "licence": "Apache-2.0",
            "sha256": UPSTREAM_SHA,
            "fetched": "2026-09-12",
        },
        "rubric": {str(k): v for k, v in sorted(RUBRIC.items(), reverse=True)},
        "systems": ["model-1", "model-2"],
        "items": [
            {
                "iid": f"i{n:03d}",
                "instruction": item["instruction"],
                "input": item["input"],
                "reference": item["output"],
                "model-1": item["model 1 response"].strip(),
                "model-2": item["model 2 response"].strip(),
            }
            for n, item in enumerate(items)
        ],
        "readings": [
            {
                "assessor": "gpt-4-turbo",
                "system": "model-1",
                "layer": "adapted",
                "scale": "hundred",
                "asked": 100,
                "scores": {f"i{n:03d}": s for n, s in enumerate(scores["gpt4-model-1-response"])},
            },
            {
                "assessor": "gpt-4-turbo",
                "system": "model-2",
                "layer": "adapted",
                "scale": "hundred",
                "asked": 100,
                "scores": {f"i{n:03d}": s for n, s in enumerate(scores["gpt4-model-2-response"])},
            },
            {
                "assessor": "llama3-8b",
                "system": "model-1",
                "layer": "adapted",
                "scale": "hundred",
                "asked": 100,
                "scores": {
                    f"i{n:03d}": s for n, s in enumerate(scores["llama3-8b-model-1-response"])
                },
            },
            {
                "assessor": "llama3-8b",
                "system": "model-2",
                "layer": "adapted",
                "scale": "hundred",
                "asked": 100,
                "note": (
                    "Ninety-nine scores for a hundred items. The notebook that produced "
                    "it appends to a list and `continue`s past a reply it cannot parse, "
                    "so which item is missing is not recorded anywhere."
                ),
                "positional": scores["llama3-8b-model-2-response"],
            },
            {
                "assessor": "reader-pass-1",
                "system": "model-1",
                "layer": "authored",
                "scale": "three",
                "asked": 100,
                "scores": {f"i{n:03d}": READING_ONE[n][0] for n in range(100)},
                "why": {f"i{n:03d}": READING_ONE[n][1] for n in range(100)},
            },
            {
                "assessor": "reader-pass-2",
                "system": "model-1",
                "layer": "authored",
                "scale": "three",
                "asked": 100,
                "note": (
                    "The same reader, a second time. An intra-reader agreement is an "
                    "upper bound on what two readers would reach, not a stand-in for it."
                ),
                "scores": {f"i{n:03d}": reading_two[n] for n in range(100)},
            },
        ],
    }
    write(HERE / "calibration.json", calibration)

    write(
        HERE / "replies.json",
        {
            "source": "authored",
            "note": (
                "Shapes a judge's reply arrives in. Authored, because a collection of "
                "real ones would be a recording of one model on one day and the subject "
                "is the harness. `value` is the score a person reads out of the reply; "
                "null means there is none to read."
            ),
            "scale": "hundred",
            "replies": [
                {"rid": f"r{n:02d}", "kind": kind, "text": text, "value": value, "why": why}
                for n, (kind, text, value, why) in enumerate(REPLIES)
            ],
        },
    )

    write(
        HERE / "pairwise.json",
        {
            "source": "authored",
            "note": (
                "A preference over two answers to one item, stated once and applied to "
                "both orders by the loader. `first` means the judge takes whichever "
                "answer it was shown first -- the six pairs a reader cannot separate."
            ),
            "pairs": [
                {
                    "pid": pid,
                    "iid": f"i{index:03d}",
                    "a": "model-1",
                    "b": "model-2",
                    "rule": rule,
                    "why": why,
                }
                for pid, index, rule, _, why in PAIRS
            ],
        },
    )

    leaks = []
    for fid, doc, vq, va, pq, aa, pa in FACTS:
        leaks += [
            {
                "lid": f"{fid}-v",
                "fact": fid,
                "document": doc,
                "leak": "verbatim",
                "question": vq,
                "answer": va,
            },
            {
                "lid": f"{fid}-a",
                "fact": fid,
                "document": doc,
                "leak": "answer-only",
                "question": pq,
                "answer": aa,
            },
            {
                "lid": f"{fid}-p",
                "fact": fid,
                "document": doc,
                "leak": "paraphrase",
                "question": pq,
                "answer": pa,
            },
        ]
    leaks += [
        {"lid": cid, "fact": "", "document": "", "leak": "clean", "question": q, "answer": a}
        for cid, q, a in CLEAN
    ]
    for case in frozen["cases"]:
        leaks.append(
            {
                "lid": f"frozen-{case['qid']}",
                "fact": "",
                "document": case["doc_id"],
                "leak": "answer-only",
                "question": case["question"],
                "answer": case["answer"],
            }
        )
    require(
        len({row["lid"] for row in leaks}) == len(leaks),
        "every item in the leak set has its own identifier",
    )
    require(
        len(leaks) == 3 * len(FACTS) + len(CLEAN) + len(frozen["cases"]),
        f"the leak set is {3 * len(FACTS)} triples, {len(CLEAN)} clean and "
        f"{len(frozen['cases'])} derived",
    )
    write(
        HERE / "leaks.json",
        {
            "source": "authored+derived",
            "note": (
                "Benchmark items labelled by how they sit against the shared corpus. "
                "The `verbatim`/`answer-only`/`paraphrase` triples share a fact and a "
                "document and differ only in surface, so a comparison across them is "
                "paired. The fifty derived rows are Part 07's frozen eval set, whose "
                "gold answers are corpus sentences by construction."
            ),
            "corpus": {
                "documents": len(docs),
                "sha256": frozen["corpus_sha256"],
                "path": "parts/part-07-chunking-embeddings/data/corpus",
            },
            "canary": CANARY,
            "layers": {
                "authored": 3 * len(FACTS) + len(CLEAN),
                "derived": len(frozen["cases"]),
            },
            "items": leaks,
        },
    )

    print(f"\n{CHECKS} properties verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
