"""Six labs: the metrics, the judge, and what each of them cannot see.

    uv run python parts/part-11-rag-evaluation/worked_example.py

Parts 07 to 10 quoted recall and MRR on fifty questions and left two things
unmeasured. Part 10 named them: a fluent wrong answer, which its citation check
declares itself unable to see; and a corpus that has quietly gone stale, which
nothing measures at all. This part measures both, and along the way replaces
the one metric in the audited pool that is broken rather than merely limited.

**Lab one -- the metric that rewards deleting a result.** ``ed-donner``'s nDCG
derives its ideal ranking from the retrieved list. The consequence is sharper
than "blind to recall": retrieving one more relevant chunk makes the score
*fall*. Reproduced here from its description, on this corpus's own rankings.

**Lab two -- a judgment set that outlives the chunker.** Graded relevance
without chunk ids, in two layers that are labelled because they support
different claims, and the check that keeps every Stage 2 number comparable:
at grade 3 the new metrics reproduce Part 07's published recall exactly.

**Lab three -- what grades buy.** Two arms whose difference binary recall cannot
resolve on fifty questions, and which nDCG resolves with an interval that
excludes zero. Then the two knobs nobody quotes -- the relevance threshold and
the gain convention -- and whether either changes the winner.

**Lab four -- pooling, priced.** Everyone states the "unjudged is irrelevant"
assumption and nobody measures it, because measuring it needs the complete
judgments a pooled evaluation does not have. This corpus is small enough to
judge exhaustively, so here is the number.

**Lab five -- the judge, judged.** A lexical judge against a human-labelled
answer set: both error rates, kappa against accuracy, and the ceiling that says
what a good judge could score. Plus a verbosity probe validated against a judge
built to have the bias.

**Lab six -- the corpus that moved.** ``EvalSet.verify`` is a hard stop that
cannot say what broke. ``audit`` reads the evidence the eval set has been
carrying since Part 07 and turns the stop into a repair list.

Everything runs offline. The encoder is Part 07's recording, the judgment set
and the answer set are committed files that declare how they were made, and the
only judge that needs a model is the one this machine cannot run.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path as FilePath
from types import ModuleType

from fsllm.chunk import Chunk
from fsllm.embed import (
    BGE_SMALL,
    Bm25Retriever,
    DenseRetriever,
    Hit,
    RecordedEncoder,
    Retriever,
    VectorStore,
)
from fsllm.errors import ConfigError
from fsllm.evalset import EvalSet, audit
from fsllm.hybrid import HybridRetriever
from fsllm.judge import (
    AnswerCase,
    Judge,
    LengthBiasedJudge,
    SubstringJudge,
    length_bias,
    load_answers,
    load_verdicts,
    rubric_text,
    score_judge,
)
from fsllm.metrics import (
    GRADES,
    PARTIAL,
    Judgments,
    Metrics,
    graded,
    ideal_grades,
    load_judgments,
    ndcg_at_k,
    pool,
    pool_bias,
    rewards_truncation,
    score_run,
    table,
)
from fsllm.rag import supported
from fsllm.stats import cohen_kappa, compare, discordant

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
PART07 = HERE.parent / "part-07-chunking-embeddings"

K = 5
"""How deep a ranking is scored. Quote it: nDCG@5 and nDCG@10 are two metrics."""

ARM = "structural"
"""The product's chunker since Part 08. Every single-arm table below uses it."""


def _module(name: str, path: FilePath) -> ModuleType:
    """Load a part's worked example under an unambiguous name.

    Five files in this repository are called ``worked_example.py``. A plain
    import resolves to whichever is first on ``sys.path``; Part 08 found that
    out the hard way and the fix is copied rather than re-derived.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - a missing part
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_PART07 = _module("part07_worked_example", PART07 / "worked_example.py")

load_documents = _PART07.load_documents
chunks_for = _PART07.chunks_for
corpus_hash = _PART07.corpus_hash


def evalset() -> EvalSet:
    return _PART07.load_eval()


def chunks(arm: str = ARM) -> list[Chunk]:
    return chunks_for(arm, load_documents())


def encoder() -> RecordedEncoder:
    """Part 07's recording. No new texts, so no fourth layer is needed."""
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    return RecordedEncoder(VectorStore.read(PART07 / "data" / stem))


def qrels() -> Judgments:
    """The graded judgment set, verified against the corpus it was written for."""
    judged = load_judgments(DATA / "qrels.json")
    judged.verify(corpus_hash())
    return judged


def answers() -> tuple[AnswerCase, ...]:
    return load_answers(DATA / "answers.json")


def reading_b() -> Judge:
    """A second reading of the same answers. The ceiling, not an oracle."""
    return load_verdicts(DATA / "verdicts.json", name="reading B")


def build(name: str, indexed: Sequence[Chunk]) -> Retriever:
    """One of the three arms Parts 07 and 08 shipped, indexed and ready."""
    made: Retriever
    if name == "bm25":
        made = Bm25Retriever()
    elif name == "dense":
        made = DenseRetriever(encoder())
    elif name == "hybrid":
        made = HybridRetriever(dense=DenseRetriever(encoder()), sparse=Bm25Retriever())
    else:  # pragma: no cover - a typo in a lab
        raise ConfigError(f"no arm called {name!r}")
    made.index(indexed)
    return made


def rankings(retriever: Retriever, cases: EvalSet, *, depth: int = K) -> dict[str, list[Hit]]:
    """Every question's ranking, once, so a run can be scored many ways."""
    return {case.qid: retriever.search(case.question, depth) for case in cases.cases}


# --- lab one: the metric that rewards deleting a result -----------------------


def broken_ndcg(grades: Sequence[int], k: int) -> float:
    """nDCG as ``ed-donner/llm_engineering`` computes it, reproduced from its code.

    The only difference from :func:`fsllm.metrics.ndcg_at_k` is where the ideal
    comes from::

        ideal_relevances = sorted(relevances, reverse=True)
        idcg = calculate_dcg(ideal_relevances, k)

    ``relevances`` is the retrieved list. Sorting it produces "the best possible
    ranking **of what I happened to return**", which is not a normalisation --
    it is a rescaling by the quantity being measured.
    """
    return ndcg_at_k(grades, sorted(grades, reverse=True), k)


POOLS = "the pool's nDCG@10"


def _lab_one(judged: Judgments, indexed: list[Chunk], cases: EvalSet) -> None:
    print("\n=== 1. the metric that rewards deleting a result ===\n")
    print("A corpus holding two answering chunks for one question. Retrieve one of")
    print("them at rank 1; then retrieve the second at rank 6 as well -- strictly")
    print("more of what the user asked for.\n")
    ideal = [3, 3, 0, 0, 0, 0]
    one, two = [3, 0, 0, 0, 0], [3, 0, 0, 0, 0, 3]
    print(f"  {'ranking':24} {POOLS:>18} {'correct nDCG@10':>17}")
    for label, grades in (("one of two retrieved", one), ("both retrieved", two)):
        print(
            f"  {label:24} {broken_ndcg(grades, 10):>18.3f} {ndcg_at_k(grades, ideal, 10):>17.3f}"
        )
    print(
        f"  {'what the second buys':24} "
        f"{broken_ndcg(two, 10) - broken_ndcg(one, 10):>+18.3f} "
        f"{ndcg_at_k(two, ideal, 10) - ndcg_at_k(one, ideal, 10):>+17.3f}"
    )
    print("\nThe pool's version calls the worse ranking flawless, then charges the")
    print("better one 0.168 for finding a second answer. Its ideal grew faster than")
    print("its ranking did, because the ideal was built FROM the ranking.")

    print("\nOn this corpus's own rankings, with the real judgment set:")
    dense = build("dense", indexed)
    deep = rankings(dense, cases, depth=10)
    fires = truncatable = 0
    for case in cases.cases:
        grades = graded(judged, case.qid, [h.chunk for h in deep[case.qid]])
        ideal = ideal_grades(judged, case.qid, indexed)
        if any(g > 0 for g in grades):
            truncatable += 1
            if rewards_truncation(lambda g: broken_ndcg(g, 10), grades):
                fires += 1
        if rewards_truncation(lambda g, i=ideal: ndcg_at_k(g, i, 10), grades):
            raise AssertionError("the corrected metric must never reward deleting a result")
    print(
        f"  questions where deleting a relevant result RAISES the pool's score: "
        f"{fires}/{truncatable}"
    )
    print("  questions where it raises the corrected score: 0/50, checked above")
    print("\nThe corrected version is one argument: the ideal comes from the")
    print("corpus. `ideal_grades(judgments, qid, corpus)` costs one scan.")


# --- lab two: a judgment set that outlives the chunker ------------------------


def _lab_two(judged: Judgments, cases: EvalSet) -> None:
    print("\n=== 2. graded relevance, without a single chunk id ===\n")
    print(f"{len(judged)} judgments over {len(cases)} questions, source: {judged.source}")
    print(f"fingerprint {judged.fingerprint[:16]}…  corpus {judged.corpus_sha256[:16]}…")
    print("\nA judgment names a REGION of a document, so the same file scores every")
    print("chunker. One rule turns a region into a chunk's grade: cover it and you")
    print("earn it, clip it and you are demoted to partial.\n")
    for grade in (3, 2, 1, 0):
        print(f"  {grade}  {GRADES[grade]}")

    example = next(c for c in cases.cases if c.qid == "q01")
    for arm in ("structural", "fixed", "sliding"):
        indexed = chunks_for(arm, load_documents())
        grades = sorted(
            (judged.grade_of("q01", c), c.ordinal, c.doc_id)
            for c in indexed
            if judged.grade_of("q01", c) > 0
        )
        best = [f"{GRADES[g]}" for g, _, _ in grades[-3:]][::-1]
        print(
            f"  {arm:11} {len(indexed):3} chunks, {len(grades):2} of them graded > 0 "
            f"for {example.qid}; best three: {', '.join(best)}"
        )

    print("\nThe check that keeps five parts' tables in one table: at grade 3 the")
    print("new metrics must reproduce what Part 07 published.\n")
    from fsllm.evalset import evaluate

    print(f"  {'arm':22} {'part07 recall':>13} {'hit_rate':>9} {'part07 mrr':>11} {'mrr':>7}")
    for arm in ("structural", "fixed", "sliding"):
        indexed = chunks_for(arm, load_documents())
        for name in ("dense", "bm25"):
            retriever = build(name, indexed)
            old = evaluate(retriever, cases, k=K, chunks=len(indexed))
            new = score_run(name, rankings(retriever, cases), judged, indexed, k=K)
            if (new.hit_rate, new.mrr) != (old.recall, old.mrr):
                raise AssertionError(f"{arm} x {name} does not reproduce Part 07")
            print(
                f"  {arm + ' x ' + name:22} {old.recall:>13.3f} {new.hit_rate:>9.3f} "
                f"{old.mrr:>11.3f} {new.mrr:>7.3f}"
            )
    print("\nSix arms, no drift. The grades are a strictly finer reading of the same")
    print("spans, not a different experiment.")


# --- lab three: what grades buy ----------------------------------------------


def _lab_three(judged: Judgments, indexed: list[Chunk], cases: EvalSet) -> None:
    print("\n=== 3. what graded relevance buys, and what the knobs do ===\n")
    runs = {name: rankings(build(name, indexed), cases) for name in ("dense", "bm25", "hybrid")}
    scored = {n: score_run(n, r, judged, indexed, k=K) for n, r in runs.items()}
    print(table(list(scored.values())))

    print("\nhit_rate and recall are equal here because each question has exactly")
    print("one answering chunk. Overlapping windows break that:\n")
    sliding = chunks_for("sliding", load_documents())
    across = score_run(
        "sliding x dense", rankings(build("dense", sliding), cases), judged, sliding, k=K
    )
    print(f"  sliding arm: hit {across.hit_rate:.3f}, recall {across.recall:.3f}")
    print("  Two answering chunks, one of them found: a whole hit, half a recall.")

    print("\nHybrid against dense, the same fifty questions, two metrics:\n")
    for metric, binary in (("hit", True), ("ndcg", False)):
        result = compare(
            "dense",
            scored["dense"].column(metric),
            "hybrid",
            scored["hybrid"].column(metric),
            binary=binary,
        )
        print(f"  {metric:5} {result.summarise()}")
    seen = discordant(scored["dense"].column("hit"), scored["hybrid"].column("hit"))
    moved = sum(
        1
        for a, b in zip(
            scored["dense"].column("ndcg"), scored["hybrid"].column("ndcg"), strict=True
        )
        if a != b
    )
    print(f"\n  questions on which the binary metric registers anything: {sum(seen)}")
    print(f"  questions on which the graded metric registers anything:  {moved}")
    print(f"\nThe binary metric has {sum(seen)} events to reason about across fifty")
    print("questions, so its interval touches zero and McNemar shrugs. The graded")
    print(f"one reads a change on {moved}, because it sees every chunk that moved and")
    print("not only the ones that crossed the top-five boundary. The same fifty")
    print("questions carry more information, and the same difference comes out")
    print("significant. That is the argument for grading, priced.")

    print("\nTwo knobs a report has to quote, and they do not touch the same")
    print("metrics. The threshold is what a BINARY metric counts as relevant; the")
    print("gain convention only moves nDCG:\n")
    print(f"  {'setting':38} {'dense':>7} {'bm25':>7} {'hybrid':>7}")
    for label, metric, kwargs in (
        ("hit rate, relevant at answering (3)", "hit_rate", {}),
        ("hit rate, relevant at partial (2)", "hit_rate", {"threshold": PARTIAL}),
        ("recall, relevant at answering (3)", "recall", {}),
        ("recall, relevant at partial (2)", "recall", {"threshold": PARTIAL}),
        ("nDCG, exponential gain", "ndcg", {}),
        ("nDCG, linear gain", "ndcg", {"exponential": False}),
    ):
        row = [
            getattr(score_run(n, runs[n], judged, indexed, k=K, **kwargs), metric)  # type: ignore[arg-type]
            for n in scored
        ]
        print(f"  {label:38} " + " ".join(f"{v:>7.3f}" for v in row))
    print("\nDropping the threshold to `partial` does not move hit rate by a single")
    print("question. The three or four each arm misses are missed completely -- no")
    print("clipped chunk in the top five either -- so there is nothing for a looser")
    print("threshold to rescue. It does move recall, and DOWNWARDS: those clipped")
    print("chunks joined the denominator, and an arm returning one half is now")
    print("missing the other. A looser threshold is not a more generous metric, and")
    print("assuming it is has two teams quoting incomparable recalls off one file.")
    print("\nThe gain convention is worth about six points of nDCG. The ordering")
    print("survives both knobs here. It does not have to, and a report quoting nDCG")
    print("without saying which gain it used has left out something that can swap")
    print("two arms.")


# --- lab four: pooling, priced -----------------------------------------------


def _lab_four(judged: Judgments, indexed: list[Chunk], cases: EvalSet) -> None:
    print("\n=== 4. the assumption everyone states and nobody prices ===\n")
    print("Nobody labels a whole corpus. TREC pools the top d of every")
    print("participating system, judges the pool, and calls everything outside it")
    print("irrelevant. The cost of that is invisible from inside a pooled")
    print("evaluation -- you would need the labels you did not collect.")
    print("\nThis corpus is small enough to judge exhaustively, so:\n")

    deep = {
        name: rankings(build(name, indexed), cases, depth=10)
        for name in ("dense", "bm25", "hybrid")
    }
    complete = {
        n: score_run(n, {q: h[:K] for q, h in r.items()}, judged, indexed, k=K)
        for n, r in deep.items()
    }
    pooled_arms = ("dense", "hybrid")
    print(f"  pool built from: {', '.join(pooled_arms)}   scored but not pooled: bm25")
    print(
        f"\n  {'depth':>5} {'judgments':>11}  "
        + "  ".join(f"{n:>22}" for n in ("dense (in)", "hybrid (in)", "bm25 (out)"))
    )
    for depth in (1, 2, 3, 5, 10):
        contributed = {
            case.qid: [h.chunk for n in pooled_arms for h in deep[n][case.qid][:depth]]
            for case in cases.cases
        }
        thin = pool(judged, contributed)
        cells = []
        for name in ("dense", "hybrid", "bm25"):
            scored = score_run(name, {q: h[:K] for q, h in deep[name].items()}, thin, indexed, k=K)
            bias = pool_bias(complete[name], scored, contributed=name in pooled_arms)
            cells.append(f"{bias.complete:.3f}->{bias.pooled:.3f} {bias.delta:+.3f}")
        print(
            f"  {depth:>5} {len(thin):>6}/{len(judged):<4}  " + "  ".join(f"{c:>22}" for c in cells)
        )

    print("\nPooling INFLATES every arm, which is the opposite of the folklore.")
    print("Dropping labels shrinks the ideal ranking, so the denominator falls")
    print("faster than the numerator does. And it inflates the arms that built")
    print("the pool more than the one that did not, which is the part that makes")
    print("a pooled leaderboard unfair to a system that arrives later.\n")

    depth = 5
    contributed = {
        case.qid: [h.chunk for n in pooled_arms for h in deep[n][case.qid][:depth]]
        for case in cases.cases
    }
    thin = pool(judged, contributed)
    for name in ("hybrid", "bm25"):
        scored = score_run(name, {q: h[:K] for q, h in deep[name].items()}, thin, indexed, k=K)
        result = compare("complete", complete[name].column("ndcg"), "pooled", scored.column("ndcg"))
        print(f"  depth {depth}, {name:7} {result.summarise()}")
    print("\nBoth intervals exclude zero, so this is a bias and not a wobble.")


# --- lab five: the judge, judged ---------------------------------------------


def _lab_five(cases: Sequence[AnswerCase]) -> None:
    print("\n=== 5. the judge is a component, so it gets evaluated ===\n")
    print("The rubric the numbers below were produced under:\n")
    print("  " + rubric_text().replace("\n", "\n  "))

    counts: dict[str, int] = {}
    for case in cases:
        counts[case.category] = counts.get(case.category, 0) + 1
    print(f"\n{len(cases)} authored answers, labelled by hand on both dimensions:")
    print("  " + ", ".join(f"{name} x{n}" for name, n in sorted(counts.items())))

    lexical = SubstringJudge()
    judges: list[Judge] = [reading_b(), lexical, LengthBiasedJudge(base=lexical)]
    for dimension in ("correct", "grounded"):
        print(f"\n--- {dimension} ---")
        for judge in judges:
            print("  " + score_judge(judge, cases, dimension=dimension).summarise())

    print("\nThree things in that table.\n")
    report = score_judge(lexical, cases)
    grounding = score_judge(lexical, cases, dimension="grounded")
    print(f"1. The lexical judge's accuracy is {report.accuracy:.3f} and the majority")
    print(f"   baseline is {report.majority:.3f}. Its lift over answering 'right' every")
    print(f"   single time is {report.lift:+.3f}. Only the kappa says so: {report.kappa:+.3f}.")
    print(f"\n2. On grounding it is worse than that constant -- {grounding.accuracy:.3f} against")
    print(
        f"   {grounding.majority:.3f}, kappa {grounding.kappa:+.3f}. A negative kappa is not a rounding"
    )
    print("   artefact. It is an assessor that disagrees with the truth more often")
    print("   than a coin weighted the same way would.")
    print(
        f"\n3. It is lenient {report.lenient} times and harsh {report.harsh}, and the two are not"
    )
    print("   interchangeable. Each lenient miss is a wrong answer a regression suite")
    print("   would have reported green; each harsh one reverts a real improvement.")
    print("\n   This set is deliberately balanced across failure kinds, so its majority")
    print(f"   baseline is only {report.majority:.3f}. A production eval set is 80% good answers,")
    print("   where the constant scores 0.800 and the gap between accuracy and kappa")
    print("   is wider still.")

    ceiling = score_judge(reading_b(), cases)
    differs = ceiling.lenient + ceiling.harsh
    print("\nThe ceiling. A second reading of the same answers against the same rubric")
    print(
        f"agrees with the first at kappa {ceiling.kappa:+.3f} on `correct` -- not 1.000. It grades"
    )
    print(f"{differs} of {len(cases)} differently, and every one of those is genuinely arguable.")
    print("No judge scored against reading A can do better than that, so a judge")
    print("reporting 0.98 against these labels has been tuned on them.")
    human = cohen_kappa(
        [c.correct for c in cases],
        [reading_b().judge(c).correct for c in cases],
        weighted=True,
    )
    print(f"  {human.summarise()}")

    print("\nThe failure Part 10 said it could not see:\n")
    fluent = [c for c in cases if c.category == "fluent-wrong"]
    checks = [supported(c.answer, c.context) for c in fluent]
    abstained = sum(1 for r in checks if r.abstained)
    ran_clean = sum(1 for r in checks if not r.abstained and not r.unsupported)
    right = sum(1 for c in fluent if lexical.judge(c).correct >= 2)
    detail = [c for c in cases if c.category == "wrong-detail"]
    caught = sum(1 for c in detail if supported(c.answer, c.context).unsupported)
    print(f"  {len(fluent)} fluent, wrong answers, every one labelled wrong by a person")
    print(f"  fsllm.rag.supported abstains on {abstained} of them -- nothing to check")
    print(f"  it runs on {ran_clean} and passes it -- every name is in the context")
    print(f"  the lexical judge grades {right} of {len(fluent)} of them outright RIGHT")
    print(
        f"  the same check catches {caught}/{len(detail)} wrong-detail answers, so it is not blind --"
    )
    print("  it is blind to exactly the failure carrying no figure and no name")
    print("\n  These documents spell their numbers out -- 'thirty days', 'two hundred")
    print("  pounds' -- so a check that looks for digits has nothing to look at. The")
    print("  metric did not change between Part 09 and here; the prose did. A")
    print("  fabricated NAME is still caught, which is what wrong-detail shows.")

    print("\nThe verbosity probe, and why it is trustworthy:\n")
    for judge in judges:
        print("  " + length_bias(judge, cases).summarise())
    print("\n  Four matched pairs: the same fact, the same label, twice the words.")
    print("  Both real judges read 0.000. The third is a judge written to mark a")
    print("  terse answer down, and the probe finds exactly the bias that was put")
    print("  there. An instrument that has never fired is an assertion.")


# --- lab six: the corpus that moved ------------------------------------------


def _lab_six(cases: EvalSet) -> None:
    print("\n=== 6. the corpus that quietly went stale ===\n")
    documents = load_documents()
    clean = audit(cases, documents, corpus_sha256=corpus_hash())
    print("As it stands today:")
    print(f"  {clean.summarise()}")
    print(f"\n  {len(clean.unasked)} of {clean.documents} documents have no question at all.")
    print("  Every retrieval number in Parts 07 to 11 is measured on the")
    print(f"  {clean.coverage:.0%} of this corpus that fifty questions happen to reach.")
    print("  That is not a bug and it is not nothing; it is the scope of the claim.")

    print("\nNow edit one document -- insert a sentence at the top of `returns-window`:\n")
    mutated = []
    for doc_id, blocks in documents:
        if doc_id == "returns-window":
            head, *rest = blocks
            blocks = (replace(head, text="A note added by somebody in a hurry."), head, *rest)
        mutated.append((doc_id, blocks))

    try:
        cases.verify("a-corpus-that-moved")
    except ConfigError as error:
        print(f"  verify() raises, correctly:\n    {str(error).splitlines()[0]}")

    drifted = audit(cases, mutated, corpus_sha256="a-corpus-that-moved")
    print(f"\n  audit() does not raise. It says which:\n    {drifted.summarise()}")
    print(f"\n  rotted: {', '.join(drifted.rotted)}")
    print("\n  Four questions to re-write, forty-six still pinned to their own")
    print("  sentences. The evidence was in the file the whole time: each case")
    print("  carries the answering sentence beside its two offsets, and nothing")
    print("  had ever compared them.")


def main() -> int:
    cases = evalset()
    judged = qrels()
    indexed = chunks()
    print(f"corpus {corpus_hash()[:16]}…  {len(indexed)} chunks under the {ARM} arm")
    print(f"eval set {cases.fingerprint[:16]}…  {len(cases)} questions  k={K}")

    _lab_one(judged, indexed, cases)
    _lab_two(judged, cases)
    _lab_three(judged, indexed, cases)
    _lab_four(judged, indexed, cases)
    _lab_five(answers())
    _lab_six(cases)

    print("\n=== what to take ===\n")
    print("1. A metric can be wrong, not merely limited. Check yours against a")
    print("   property -- `rewards_truncation` is one line and it fails the pool's.")
    print("2. Grades cost one authoring pass and buy statistical power on a fixed")
    print("   question budget. Quote k, the threshold and the gain, or the number")
    print("   is not reproducible.")
    print("3. Pooling is not free. On this corpus it inflates nDCG by about five")
    print("   points and inflates the pooled arms more. Price it or state it.")
    print("4. A judge is a classifier: report kappa, both error rates, and the")
    print("   inter-annotator ceiling it is being compared against.")
    print("5. An eval set can rot. It has been carrying the evidence since Part 07.")
    return 0


def _metrics_for_notebook() -> dict[str, Metrics]:
    """Every arm scored once, for the concept notebook to render."""
    cases, judged, indexed = evalset(), qrels(), chunks()
    return {
        name: score_run(name, rankings(build(name, indexed), cases), judged, indexed, k=K)
        for name in ("dense", "bm25", "hybrid")
    }


if __name__ == "__main__":
    raise SystemExit(main())
