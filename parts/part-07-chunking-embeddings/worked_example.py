"""Nine configurations, one frozen eval set, and the winner that is not one.

Seven demonstrations, in the order the chapter makes them:

**The eval set is frozen, and the freezing is checked.** Gold is a character
span in a document, never a chunk id, which is the only reason one eval set can
score three different chunkers.

**Chunkers differ in what they break.** Same corpus, three arms, and the
interesting number is not how many chunks each makes but how many gold sentences
each one cuts in half.

**The 3x3 bake-off.** Three chunkers by three retrievers, every arm answering the
same fifty questions.

**The winner is inside the noise.** The gap between first and second, with a
confidence interval, on fifty questions.

**Lexical questions and paraphrases are different tasks.** BM25 wins one and
loses the other, which is the entire argument for the hybrid search Part 08
builds.

**Regenerating the eval set per arm inflates every arm.** The mistake every
source in the pool makes, run here so you can see the size of it.

**top_k is a third axis, and it is not free.** Recall rises with k and so does
everything you have to put in the prompt.

Everything is offline and free:

    uv run python parts/part-07-chunking-embeddings/worked_example.py

The two neural encoders are **recordings** -- vectors produced once by the real
models and committed beside the corpus. See REFERENCES.md.
"""

from __future__ import annotations

from pathlib import Path as FilePath

from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy, chunk_corpus
from fsllm.embed import (
    BGE_SMALL,
    MINILM,
    Bm25Retriever,
    DenseRetriever,
    HashingEncoder,
    RecordedEncoder,
    Retriever,
    VectorStore,
)
from fsllm.evalset import (
    Arm,
    EvalCase,
    EvalSet,
    corpus_fingerprint,
    evaluate,
    fingerprint_cases,
    load_evalset,
    run_bakeoff,
)
from fsllm.ingest import ingest
from fsllm.ingest.types import Block
from fsllm.stats import compare

DATA = FilePath(__file__).parent / "data"
CORPUS = DATA / "corpus"

TARGET_WORDS = 70
"""One chunk size across every arm, so the comparison is of chunkers.

Changing two things at once is how a bake-off produces a result nobody can act
on. The size itself is swept in the exercise.
"""

POLICIES: dict[str, ChunkPolicy] = {
    "fixed": ChunkPolicy(target_words=TARGET_WORDS),
    "sliding": ChunkPolicy(target_words=TARGET_WORDS, overlap_words=25),
    "structural": ChunkPolicy(target_words=TARGET_WORDS, prepend_heading=True),
}

MODELS = (BGE_SMALL, MINILM)


def load_documents() -> list[tuple[str, tuple[Block, ...]]]:
    """Every article, through Part 06's ingestion, in a stable order."""
    out: list[tuple[str, tuple[Block, ...]]] = []
    for path in sorted(CORPUS.glob("*.md")):
        document = ingest(path)
        assert document.ok, f"{path.name} did not survive ingestion"
        out.append((path.stem, document.blocks))
    return out


def load_eval() -> EvalSet:
    return load_evalset(DATA / "evalset.json")


def corpus_hash() -> str:
    return corpus_fingerprint(sorted(CORPUS.glob("*.md")))


def chunks_for(name: str, documents: list[tuple[str, tuple[Block, ...]]]) -> list[Chunk]:
    return chunk_corpus(documents, CHUNKERS[name], POLICIES[name])


def all_texts() -> list[str]:
    """Every string the recorded encoders have to cover.

    The union of the three arms' chunk texts plus the fifty questions. The
    recording is generated from exactly this list, which is why adding a fourth
    chunker means regenerating it rather than getting a plausible wrong answer.
    """
    documents = load_documents()
    texts = {c.text for name in POLICIES for c in chunks_for(name, documents)}
    texts.update(case.question for case in load_eval().cases)
    return sorted(texts)


def encoders() -> dict[str, RecordedEncoder]:
    """The recorded neural encoders, by model id."""
    out: dict[str, RecordedEncoder] = {}
    for model in MODELS:
        stem = DATA / f"vectors-{model.split('/')[-1]}"
        out[model] = RecordedEncoder(VectorStore.read(stem))
    return out


def retrievers() -> dict[str, object]:
    """The three retrieval arms, as factories."""
    recorded = encoders()
    return {
        "bm25": Bm25Retriever,
        f"dense:{BGE_SMALL}": lambda: DenseRetriever(recorded[BGE_SMALL]),
        f"dense:{MINILM}": lambda: DenseRetriever(recorded[MINILM]),
    }


def arms() -> list[Arm]:
    """Three chunkers by three retrievers. The nine cells of the bake-off."""
    built: list[Arm] = []
    for chunker_name, policy in POLICIES.items():
        for retriever_name, build in retrievers().items():
            built.append(
                Arm(
                    chunker_name=chunker_name,
                    chunker=CHUNKERS[chunker_name],
                    policy=policy,
                    retriever_name=retriever_name.replace("dense:", "").split("/")[-1],
                    build=build,  # type: ignore[arg-type]
                )
            )
    return built


# --- 1. the frozen set --------------------------------------------------------


def _frozen(evalset: EvalSet) -> None:
    print("1. One eval set, frozen, and the freezing is checked\n")
    lexical = len(evalset.of_kind("lexical"))
    print(f"   {len(evalset)} questions: {lexical} lexical, {len(evalset) - lexical} paraphrase")
    print(f"   fingerprint      {evalset.fingerprint[:24]}…")
    print(f"   corpus at freeze {evalset.corpus_sha256[:24]}…")
    print(f"   corpus now       {corpus_hash()[:24]}…")

    case = evalset.cases[1]
    print(f"\n   {case.qid}: {case.question}")
    print(f"        gold: {case.doc_id} [{case.start}:{case.end}]")
    print(f"              {case.answer[:88]}…")
    print("\n   The gold is a span in a *document*. That sentence is true whatever")
    print("   the chunker does, which is the only reason one eval set can score")
    print("   three of them. Label against chunk ids and the labels die with the")
    print("   first change of chunker, and rebuilding them means regenerating.\n")


# --- 2. what the chunkers break -----------------------------------------------


def _containment(chunks: list[Chunk], evalset: EvalSet) -> tuple[int, int, int]:
    """How many gold sentences a set of chunks holds whole, in part, or not at all."""
    whole = partial = lost = 0
    for case in evalset.cases:
        best = max(
            (
                c.overlaps(case.start, case.end) / case.span
                for c in chunks
                if c.doc_id == case.doc_id
            ),
            default=0.0,
        )
        if best >= 0.999:
            whole += 1
        elif best >= evalset.min_overlap:
            partial += 1
        else:
            lost += 1
    return whole, partial, lost


def _chunkers(documents: list[tuple[str, tuple[Block, ...]]], evalset: EvalSet) -> None:
    print("2. Three chunkers, and what each one breaks\n")
    baseline = len(chunks_for("fixed", documents))
    print(f"   at {TARGET_WORDS} words per chunk:")
    print(f"   {'chunker':12} {'chunks':>7} {'index':>7} {'gold whole':>11} {'gold split':>11}")
    for name in POLICIES:
        chunks = chunks_for(name, documents)
        whole, partial, _ = _containment(chunks, evalset)
        print(
            f"   {name:12} {len(chunks):>7} {len(chunks) / baseline:>6.2f}x "
            f"{whole:>11} {partial:>11}"
        )

    print("\n   Barely a difference -- and that is a finding rather than a")
    print("   disappointment. Run the same corpus at 20 words per chunk:\n")
    print(f"   {'chunker':12} {'chunks':>7} {'gold whole':>11} {'gold split':>11}")
    for name in ("fixed", "structural"):
        policy = ChunkPolicy(target_words=20, min_words=7, prepend_heading=name == "structural")
        chunks = chunk_corpus(documents, CHUNKERS[name], policy)
        whole, partial, _ = _containment(chunks, evalset)
        print(f"   {name:12} {len(chunks):>7} {whole:>11} {partial:>11}")

    print("\n   At twenty words the fixed window holds nine of the fifty answering")
    print("   sentences whole and cuts forty of them; the block-aligned chunker")
    print("   holds forty-seven. **The chunker matters most when the chunks are")
    print("   small**, so 'which chunker' and 'what size' are not independent")
    print("   questions -- which is why the bake-off below holds the size fixed")
    print("   and the exercise sweeps it.\n")


# --- 3. the bake-off ----------------------------------------------------------


def _bakeoff(documents: list[tuple[str, tuple[Block, ...]]], evalset: EvalSet) -> None:
    print("3. Three chunkers x three retrievers, one eval set\n")
    result = run_bakeoff(arms(), documents, evalset, k=5, corpus_sha256=corpus_hash())
    for line in result.table().splitlines():
        print(f"   {line}")
    print(f"\n   {result.cases} questions at k={result.k}, fingerprint {result.fingerprint[:16]}…")
    print("   Every number in that table answered the same questions. That is what")
    print("   the fingerprint is for, and it is the only reason the rows can be")
    print("   compared with each other at all.\n")


# --- 4. the winner is inside the noise -----------------------------------------


def _significance(documents: list[tuple[str, tuple[Block, ...]]], evalset: EvalSet) -> None:
    print("4. The winner, and whether it is one\n")
    result = run_bakeoff(arms(), documents, evalset, k=5, corpus_sha256=corpus_hash())
    ordered = sorted(result.results, key=lambda r: -r.recall)
    best, second = ordered[0], ordered[1]
    worst = ordered[-1]

    for candidate in (second, worst):
        comparison = compare(
            candidate.arm, candidate.per_case, best.arm, best.per_case, binary=True
        )
        print(f"   {comparison.summarise()}")
    print("\n   Fifty questions is a small eval set, and a small eval set has wide")
    print("   intervals. Against the runner-up the honest report is 'no measured")
    print("   difference'; against the worst arm there is a real one. Reporting")
    print("   the first as a win is picking by coin toss and writing it down.\n")


# --- 5. two different tasks ----------------------------------------------------


def _kinds(documents: list[tuple[str, tuple[Block, ...]]], evalset: EvalSet) -> None:
    print("5. Lexical questions and paraphrases are not the same task\n")
    chunks = chunks_for("structural", documents)
    # The hashing encoder is not one of the nine arms. It is here as a control:
    # a dense encoder that is purely lexical, so "dense" can be seen to be a
    # data structure rather than a synonym for "semantic".
    lineup = {**retrievers(), "dense:hashing (control)": lambda: DenseRetriever(HashingEncoder())}
    print(f"   {'retriever':26} {'all':>7} {'lexical':>9} {'paraphrase':>12}")
    for name, build in lineup.items():
        retriever: Retriever = build()  # type: ignore[operator]
        retriever.index(chunks)
        overall = evaluate(retriever, evalset, k=5).recall
        lexical = evaluate(retriever, evalset.of_kind("lexical"), k=5).recall
        paraphrase = evaluate(retriever, evalset.of_kind("paraphrase"), k=5).recall
        label = name.replace("dense:", "").split("/")[-1]
        print(f"   {label:26} {overall:>7.3f} {lexical:>9.3f} {paraphrase:>12.3f}")
    print("\n   BM25 cannot match a question that shares no words with the answer,")
    print("   and it is very hard to beat when the question shares rare ones. An")
    print("   eval set of only the first kind picks the dense model; an eval set")
    print("   of only the second picks BM25. Both would be a measurement of the")
    print("   eval set rather than of the retriever -- and the fix is Part 08's")
    print("   hybrid search rather than a better choice between them.\n")


# --- 6. the mistake the pool makes ---------------------------------------------


def questions_from_chunks(chunks: list[Chunk], *, count: int = 50) -> EvalSet:
    """Generate questions *from an arm's own chunks*. The anti-pattern, measured.

    The standard recipe in the pool -- one question per chunk, with that chunk
    as the gold -- forces this the moment you change the chunker: the old gold
    stops existing, so the set is rebuilt from the new chunks. It is not
    obviously wrong, because the questions are about real content. It is
    completely wrong, because each arm is then scored on questions guaranteed to
    sit inside its own boundaries.

    Kept here rather than in the library on purpose. It exists to be measured,
    not used.
    """
    cases: list[EvalCase] = []
    step = max(1, len(chunks) // count)
    for index, chunk in enumerate(chunks[::step][:count]):
        sentence = chunk.text.split(". ")[0].strip()
        cases.append(
            EvalCase(
                qid=f"gen{index:02d}",
                question=sentence,
                kind="generated",
                doc_id=chunk.doc_id,
                start=chunk.start,
                end=chunk.end,
                answer=sentence,
            )
        )
    return EvalSet(cases=tuple(cases), min_overlap=0.5, fingerprint=fingerprint_cases(cases))


def _leaky(documents: list[tuple[str, tuple[Block, ...]]], evalset: EvalSet) -> None:
    print("6. Regenerating the eval set per arm inflates every arm\n")
    print(f"   {'chunker':12} {'frozen set':>12} {'its own questions':>19}")
    for name in POLICIES:
        chunks = chunks_for(name, documents)
        retriever = DenseRetriever(encoders()[BGE_SMALL])
        retriever.index(chunks)
        honest = evaluate(retriever, evalset, k=5).recall
        leaky_set = questions_from_chunks(chunks)
        leaky = evaluate(retriever, leaky_set, k=5).recall
        print(f"   {name:12} {honest:>12.3f} {leaky:>19.3f}")
    print("\n   Every arm scores near-perfectly on questions written from its own")
    print("   chunks, and the three numbers are no longer comparable with each")
    print("   other -- they were measured on three different sets. This is the")
    print("   single most common way a chunking comparison is invalidated, and")
    print("   it produces a table that looks better than the honest one.\n")


# --- 7. the third axis ---------------------------------------------------------


def _top_k(documents: list[tuple[str, tuple[Block, ...]]], evalset: EvalSet) -> None:
    print("7. top_k is the third axis, and it is not free\n")
    chunks = chunks_for("structural", documents)
    retriever = DenseRetriever(encoders()[BGE_SMALL])
    retriever.index(chunks)
    words = sorted(c.words for c in chunks)
    median = words[len(words) // 2]
    print(f"   {'k':>3} {'recall':>8} {'mrr':>8} {'words in the prompt':>21}")
    for k in (1, 3, 5, 10, 20):
        result = evaluate(retriever, evalset, k=k)
        print(f"   {k:>3} {result.recall:>8.3f} {result.mrr:>8.3f} {k * median:>21}")
    print("\n   Recall only ever rises with k, so 'tune k for recall' has one")
    print("   answer and it is 'higher'. What rises with it is the prompt, and")
    print("   Part 05 already priced that: every one of those words is re-sent")
    print("   every turn. MRR is the honest companion metric -- it says whether")
    print("   the answer is at the top or merely somewhere in the pile.\n")


def main() -> int:
    documents = load_documents()
    evalset = load_eval()
    print("=" * 78)
    print("Chunking and embeddings: nine configurations, one frozen eval set")
    print("=" * 78)
    print()
    _frozen(evalset)
    _chunkers(documents, evalset)
    _bakeoff(documents, evalset)
    _significance(documents, evalset)
    _kinds(documents, evalset)
    _leaky(documents, evalset)
    _top_k(documents, evalset)
    print("What Part 08 gets: a corpus, a frozen eval set with a fingerprint, and")
    print("an exact search whose answers are the ground truth an approximate")
    print("index has to be measured against.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
