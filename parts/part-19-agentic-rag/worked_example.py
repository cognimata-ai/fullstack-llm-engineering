"""Seven labs: what retrieval-as-a-decision buys, and what it charges for it.

    uv run python parts/part-19-agentic-rag/worked_example.py

Parts 09 to 12 built a pipeline that always retrieves. Part 13 registered
retrieval as a tool the model may choose. Nobody in the audited pool has ever
put the two in one table, and the ToC names that gap: *"not one source measures
the agentic loop against single-shot RAG."*

**Lab one -- the headroom, before the loop exists.** Part 10's rule: a reranker
is worth exactly the headroom the retriever left it, and so is a second
retrieval. Computed from the corpus with no model, per question class.

**Lab two -- four decisions, and three of them are made silently.** A pipeline
that always retrieves has answered ``retrieve`` with "yes, always" and never
written the classifier down. Here is what that costs on the questions that need
no retrieval at all.

**Lab three -- the grader is a classifier.** Five graders on one labelled set,
both error rates, kappa against accuracy, and the ceiling. Including the
``except`` branch of the audited implementation, which is ``AlwaysRelevant``
with extra steps and turns a broken grader into single-shot RAG with no signal.

**Lab four -- the policy nobody names.** When a retry arrives, does the loop keep
the first attempt's passages or throw them away? Both are shipped. One of them
answers a two-hop question correctly and cannot show you why.

**Lab five -- the three arms, on one corpus, with three refusal columns.** Same
retriever, same reader, same bound. The third column is new here and it is the
one that decides the headline.

**Lab six -- the break-even.** The retry rate at which deciding stops being
cheaper than retrieving more in the first place, computed from measured token
counts, with this corpus's own retry rate plotted on it.

**Lab seven -- the rewrite that cannot change its mind.** The shipped template
has a slot for one of the six things its own loop computes, which is a
structural fact about a string and not an opinion about quality.

Everything runs offline. The corpus is Part 07's fifty-four articles plus Part
12's four bridge documents, the encoder is a recording, the graders are
deterministic and the one reader that produces prose is an authored file that
says so.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path as FilePath
from types import ModuleType

from pydantic import BaseModel, Field

from fsllm.agent import Limits, ToolLoop, ToolRegistry
from fsllm.agentic import (
    AgenticLoop,
    Arm,
    BehaviourReader,
    GradeAndRewrite,
    RagLedger,
    RagRow,
    Retrieval,
    SingleShot,
    budget_of,
    chain,
    compare_arms,
    earns_its_keep,
    load_behaviours,
    load_questions,
    script_for,
    shape,
    wasted_after,
)
from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy, chunk_corpus, document_text
from fsllm.decide import (
    EVIDENCE,
    TEMPLATES,
    AlwaysRelevant,
    FactGrader,
    GradeCost,
    LengthGrader,
    NeverRelevant,
    OverlapGrader,
    Reach,
    blind,
    break_even,
    expected_attempts,
    headroom,
    load_grades,
    repeats,
    score_grader,
    slots_of,
)
from fsllm.embed import (
    BGE_SMALL,
    Bm25Retriever,
    DenseRetriever,
    Hit,
    RecordedEncoder,
    VectorStore,
)
from fsllm.errors import ConfigError
from fsllm.hybrid import HybridRetriever
from fsllm.ingest import Block, ingest
from fsllm.rag import assemble, fact_in
from fsllm.react import Action
from fsllm.rewrite import RecordedRewriter, load_rewrites
from fsllm.tokens import count_tokens
from fsllm.types import user

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
PART07 = HERE.parent / "part-07-chunking-embeddings"
PART12 = HERE.parent / "part-12-graph-rag"
BRIDGE = PART12 / "data" / "bridge"
"""Part 12's four bridge documents. **Named by the part that owns them.**

The `parents[N]` bug has fired eight times in this curriculum and every one of
them was a relative path that resolved correctly in the part that wrote it and
into the next part's directory once the file was copied forward. A shared
fixture is named by its owner; exactly one path per file may be relative, and
it is this part's own ``DATA``.
"""

ARM = "structural"
POLICY = ChunkPolicy(target_words=70, prepend_heading=True)

K = 5
"""Passages one retrieval returns. Quoted everywhere, because ``k`` is the
difference between an arm that decides and an arm that simply read more."""

CAP = 2
"""Retrievals the grade-and-rewrite arm may make. The audited implementation's
own default (``max_retrieval_attempts: int = 2``), kept so its numbers apply."""


def _module(name: str, path: FilePath) -> ModuleType:
    """Load a part's worked example under an unambiguous name.

    Seven files in this repository are called ``worked_example.py``. A plain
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


# --- the corpus ----------------------------------------------------------------


def corpus() -> list[tuple[str, tuple[Block, ...]]]:
    """The shared fifty-eight: Part 07's articles with Part 12's bridges **in** them.

    Part 09's rule. Three engineered documents indexed on their own are eleven
    chunks, so ``top_k=5`` retrieves nearly half of them and whatever was being
    demonstrated disappears.
    """
    shared = list(_PART07.load_documents())
    bridge = [(path.stem, ingest(path).blocks) for path in sorted(BRIDGE.glob("*.md"))]
    return shared + bridge


def texts() -> dict[str, str]:
    return {doc_id: document_text(blocks) for doc_id, blocks in corpus()}


def chunks() -> list[Chunk]:
    return chunk_corpus(corpus(), CHUNKERS[ARM], POLICY)


def chunk_texts() -> list[str]:
    return [chunk.text for chunk in chunks()]


def encoder() -> RecordedEncoder:
    """Three layers: Part 07's, Part 12's, and this part's own new queries.

    Layered, never merged. Part 19 adds no documents, so every new string is a
    *query* -- the authored second-hop queries and the turns that need no
    retrieval at all. Part 13's rule applies and is the reason this part authors
    its second queries rather than letting a model choose them: the moment a
    model picks the query, there is no recorded vector for it.
    """
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    layers = [VectorStore.read(PART12 / "data" / stem)]
    mine = DATA / f"{stem}.bin"
    if mine.exists():
        layers.append(VectorStore.read(DATA / stem))
    return RecordedEncoder(VectorStore.read(PART07 / "data" / stem), extra=tuple(layers))


def build(name: str, indexed: Sequence[Chunk]) -> HybridRetriever | Bm25Retriever | DenseRetriever:
    """One of Part 07's arms, indexed. ``hybrid`` is the product's since Part 08."""
    made: HybridRetriever | Bm25Retriever | DenseRetriever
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


# --- this part's fixtures ------------------------------------------------------


def questions(kind: str | None = None) -> list[object]:
    """The labelled set: Part 12's twenty-four plus six turns that need no retrieval."""
    loaded = load_questions(DATA / "questions.json")
    return [q for q in loaded if kind is None or q.kind == kind]


def rewriter() -> RecordedRewriter:
    """The authored second-hop queries. A ceiling, not a model's output."""
    return load_rewrites(DATA / "rewrites.json")


def behaviours() -> dict[str, dict[str, object]]:
    return load_behaviours(DATA / "behaviours.json")


def reader() -> BehaviourReader:
    """One authored behaviour per question, answered only if the context earns it."""
    return BehaviourReader({str(v["question"]): v for v in behaviours().values()})


def all_queries() -> list[str]:
    """Every string this part retrieves for that Parts 07 and 12 did not record.

    The recorder is generated from exactly this list, which is why adding a
    second-hop query means regenerating the recording rather than getting a
    plausible wrong answer four stages later.
    """
    wanted: set[str] = set()
    for row in load_questions(DATA / "questions.json"):
        wanted.add(row.question)
        if row.second:
            wanted.add(row.second)
    payload = json.loads((DATA / "rewrites.json").read_text(encoding="utf-8"))
    for entry in payload["rewrites"]:
        wanted.add(str(entry["resolved"]))
        wanted.update(str(v) for v in entry["variants"])
    return sorted(wanted)


# --- the three arms, wired identically -----------------------------------------

LEDGER_KINDS = ("single", "join", "absent")
"""The classes the arm table is scored on. ``none`` is deliberately not among
them: whether a greeting was answered is Part 09's gate, already measured as a
classifier there, and averaging it in here would dilute every other column."""


class SearchArgs(BaseModel):
    query: str = Field(description="What to search the support documents for.")


def arms(indexed: Sequence[Chunk]) -> dict[str, Arm]:
    """Five arms. Everything except the decision is held fixed.

    The same retriever, the same reader, the same corpus. Two single-shot arms
    at two depths, because the honest baseline for a loop that reads ten
    passages is a single call that reads ten -- that is the third refusal column,
    and it is the whole reason there are two rows here rather than one.
    """
    retriever = build("hybrid", indexed)
    read = reader()
    rewrite = rewriter()
    grader = FactGrader({row.question: row.fact for row in load_questions(DATA / "questions.json")})
    return {
        "single-shot k=5": SingleShot(retriever, read, k=K, name="single-shot k=5"),
        "single-shot k=10": SingleShot(retriever, read, k=K * CAP, name="single-shot k=10"),
        "loop replace": GradeAndRewrite(
            retriever, read, grader, rewrite, k=K, cap=CAP, policy="replace", name="loop replace"
        ),
        "loop accumulate": GradeAndRewrite(
            retriever,
            read,
            grader,
            rewrite,
            k=K,
            cap=CAP,
            policy="accumulate",
            name="loop accumulate",
        ),
    }


def agentic(indexed: Sequence[Chunk]) -> AgenticLoop:
    """Part 13's tool loop, with retrieval as a tool and an authored trajectory.

    The script is *derived* from the question set rather than authored again:
    search for the question, and for a join search once more with the authored
    second-hop query. That is the best trajectory available on this corpus, so
    what the arm measures is a ceiling -- the same discipline as the rewrites.
    """
    retriever = build("hybrid", indexed)
    found: dict[str, list[Retrieval]] = {}

    def search(args: SearchArgs) -> str:
        hits = tuple(retriever.search(args.query, K))
        found.setdefault(args.query, []).append(Retrieval(args.query, hits, step=0))
        return assemble(hits).text

    registry = ToolRegistry()
    registry.add(
        "search",
        "Search the support and product documents for a phrase.",
        SearchArgs,
        search,
    )
    loop = ToolLoop(
        system="Answer from the documents. Search again if what came back is not enough.",
        registry=registry,
        limits=Limits(max_steps=CAP + 1),
    )
    script: dict[str, list[Action | str]] = {}
    per_question: dict[str, tuple[Retrieval, ...]] = {}
    behaviour_for = {str(v["question"]): v for v in behaviours().values()}
    for row in load_questions(DATA / "questions.json"):
        if row.kind == "none":
            continue
        # Search twice only where a second hop is what the question needs. The
        # script is the best trajectory available on this corpus, so a scripted
        # arm that searched twice on a question its first search answered would
        # charge the loop for a decision no competent model would make.
        queries = [row.question] + ([row.second] if row.kind == "join" and row.second else [])
        retrievals = tuple(
            Retrieval(query, tuple(retriever.search(query, K)), step=index)
            for index, query in enumerate(queries)
        )
        context = assemble(
            [
                replace(hit, rank=position)
                for position, hit in enumerate(
                    _distinct(h for found_one in retrievals for h in found_one.hits)
                )
            ]
        ).text
        answer = script_for(behaviour_for[row.question], context)
        script[row.question] = [Action.call("search", {"query": q}) for q in queries] + [
            Action.answer_with(answer)
        ]
        per_question[row.question] = retrievals
    return AgenticLoop(
        loop=loop, script=script, retrievals_for=per_question, k=K, name="agentic loop"
    )


def _distinct(hits: Iterable[Hit]) -> list[Hit]:
    seen: set[str] = set()
    out: list[Hit] = []
    for hit in hits:
        if hit.chunk.text in seen:
            continue
        seen.add(hit.chunk.text)
        out.append(hit)
    return out


def ledger(indexed: Sequence[Chunk]) -> RagLedger:
    """Every arm on every retrieval-bearing question, with the refusal columns."""
    rows: list[RagRow] = []
    every: dict[str, Arm] = dict(arms(indexed))
    every["agentic loop"] = agentic(indexed)
    questions_here = [q for q in load_questions(DATA / "questions.json") if q.kind in LEDGER_KINDS]
    for name, arm in every.items():
        for row in questions_here:
            run = arm.run(row.question)
            rows.append(
                RagRow(
                    arm=name,
                    qid=row.qid,
                    kind=row.kind,
                    held=run.holds(row.fact),
                    whole=chain(run, row.links).whole,
                    answered=run.answer == str(behaviours()[row.qid]["answer"]),
                    calls=run.calls,
                    fetched=run.fetched,
                    sent=run.sent,
                    budget=budget_of(arm).passages,
                    bound=arm.bound,
                    tools=name == "agentic loop",
                )
            )
    return RagLedger(tuple(rows))


# --- lab one: the headroom, before the loop exists -----------------------------


def _lab_one(indexed: Sequence[Chunk]) -> None:
    print("\n=== 1. what is there to win, and is it already on the table? ===\n")
    retriever = build("hybrid", indexed)
    rows: list[Reach] = []
    for row in load_questions(DATA / "questions.json"):
        if row.kind == "none":
            continue
        narrow = assemble(retriever.search(row.question, K)).text
        wider = assemble(retriever.search(row.question, K * CAP)).text
        second = assemble(retriever.search(row.second, K)).text if row.second else ""
        rows.append(
            Reach(
                qid=row.qid,
                already=fact_in(narrow, row.fact),
                reachable=bool(second) and fact_in(second, row.fact),
                wider=fact_in(wider, row.fact),
            )
        )
    room = headroom(rows)
    print(room.table())
    print(f"\n{room.summarise()}\n")
    print(
        "Part 10's rule, unchanged for a loop: a second retrieval is worth exactly\n"
        f"the headroom the first one left it. Here that is {room.ceiling:.3f} of the set --\n"
        f"and one retrieval at k={K * CAP} reaches {room.wider_covers} of those "
        f"{room.reachable} for one call."
    )
    print(
        "\nHalf of Part 12's twelve joins are in the `already` column. They needed a\n"
        "graph there and one hybrid retrieval answers them here, which is what\n"
        "`questions.json` records under `reclassified_from_part12`: a question's class\n"
        f"is a property of the corpus AND of k, and this set is labelled at k={K}."
    )


# --- lab two: the decision nobody writes down ----------------------------------


def _lab_two(indexed: Sequence[Chunk]) -> None:
    print("\n=== 2. the `retrieve` decision, which a RAG pipeline answers 'always' ===\n")
    arm = SingleShot(build("hybrid", indexed), reader(), k=K, name="single-shot k=5")
    chatter = [row for row in load_questions(DATA / "questions.json") if row.kind == "none"]
    fetched = 0
    chars = 0
    for row in chatter:
        run = arm.run(row.question)
        fetched += run.fetched
        chars += run.context.chars
        print(
            f"  {row.qid}  {row.question[:44]:<46} {run.fetched} passages, {run.context.chars:>5} chars"
        )
    print(
        f"\n{len(chatter)} turns that need nothing from the corpus cost {fetched} passages and\n"
        f"{chars:,} characters of prompt. None of it was read, because there is nothing\n"
        "in any of it to read."
    )
    print(
        "\nPart 09 built the classifier for this and scored it with both error rates;\n"
        "the point here is that three of the four decisions in `fsllm.decide.POINTS`\n"
        "are made by every RAG pipeline ever shipped and only one of them is usually\n"
        "written down. A decision nobody wrote down is a decision nobody measured."
    )


# --- lab three: the grader, scored as the classifier it is ---------------------


def _lab_three() -> None:
    print("\n=== 3. the grader is a classifier, and two of them are constants ===\n")
    cases = load_grades(DATA / "grades.json")
    facts = {row.question: row.fact for row in load_questions(DATA / "questions.json")}
    graders = (
        AlwaysRelevant(),
        NeverRelevant(),
        LengthGrader(),
        OverlapGrader(),
        FactGrader(facts),
    )
    print(f"{len(cases)} labelled (question, context) pairs, two declared layers\n")
    reports = []
    for grader in graders:
        report = score_grader(grader, cases)
        reports.append(report)
        print(f"  {report.summarise()}")
    cost = GradeCost(retry=620, wrong=25_000)
    print(f"\npriced at {cost.retry} tokens per retry and {cost.wrong:,} per wrong answer:")
    for report in reports:
        print(f"  {report.grader:<16} {report.priced(cost):>9,} tokens of mistakes")
    print(
        "\nRead the kappa, not the accuracy. `always-relevant` IS single-shot RAG and\n"
        "scores the majority baseline with a kappa of exactly zero -- it has noticed\n"
        "nothing. `length` is the audited implementation's `except` branch\n"
        "(`is_relevant = len(context.strip()) > 50`) and is `always-relevant` for any\n"
        "retrieval that returned anything, so a broken grader degrades the loop to\n"
        "single-shot with no signal that it happened."
    )
    oracle = reports[-1]
    print(
        f"\nThe ceiling is {oracle.accuracy:.3f}, not 1.000. `fact-grader` is handed the gold\n"
        "fact and still fails the two authored traps, because it is a lexical check\n"
        "and lexical checks do not read subjects: a passage saying Halloway Precision\n"
        "units are certified to BS-4419 contains the fact and is about the wrong\n"
        "supplier. Quote a ceiling you measured, never 1.000."
    )


# --- lab four: the policy nobody names -----------------------------------------


def _lab_four(indexed: Sequence[Chunk]) -> None:
    print("\n=== 4. replace or accumulate: the line that decides the cost shape ===\n")
    every = arms(indexed)
    joins = [row for row in load_questions(DATA / "questions.json") if row.kind == "join"]
    print(f"{'arm':<18}{'held':>7}{'whole':>7}{'sent':>7}{'calls':>7}")
    for name in ("loop replace", "loop accumulate"):
        arm = every[name]
        held = whole = sent = calls = 0
        for row in joins:
            run = arm.run(row.question)
            held += run.holds(row.fact)
            whole += chain(run, row.links).whole
            sent += run.sent
            calls += run.calls
        n = len(joins)
        print(f"{name:<18}{held / n:>7.3f}{whole / n:>7.3f}{sent / n:>7.1f}{calls / n:>7.1f}")
    print(
        f"\nOn {len(joins)} two-hop questions both policies put the figure in front of the\n"
        "reader. Only one of them also carries the reason it applies to the question."
    )
    example = next(
        (
            row
            for row in joins
            if not chain(every["loop replace"].run(row.question), row.links).whole
        ),
        joins[0],
    )
    print(f"\n  the one that breaks -- {example.qid}: {example.question}")
    for name in ("loop replace", "loop accumulate"):
        run = every[name].run(example.question)
        print(f"\n  {name}: {chain(run, example.links).summarise()}")
        print(f"    answer: {run.answer}")
    print(
        "\n`jamwithai`'s loop replaces. Its `get_latest_context` walks the message list\n"
        "backwards and returns the most recent tool message, so the answerer never sees\n"
        "attempt one -- while `add_messages` keeps every attempt in the state and\n"
        "checkpoints it. It pays to store passages nothing reads, and answers from a\n"
        "context missing the half of the chain it had already retrieved."
    )
    print(
        "\nThis is Part 10's misattributed-versus-invented distinction one stage earlier.\n"
        "`fsllm.cite.verify` catches it after the answer exists; `fsllm.agentic.chain`\n"
        "catches it before the reader is called, which is cheaper and blames the right\n"
        "component."
    )


# --- lab five: the three arms, and the third refusal column --------------------


def _lab_five(book: RagLedger, indexed: Sequence[Chunk]) -> None:
    print("\n=== 5. five arms, one corpus, three refusal columns ===\n")
    print("what each arm costs at its worst case, from its constructor:\n")
    every: dict[str, Arm] = dict(arms(indexed))
    every["agentic loop"] = agentic(indexed)
    for arm in every.values():
        print(f"  {shape(arm).summarise()}")
    print()
    print(book.table())
    print(
        "\n`agentic loop` runs an ORACLE trajectory: its script searches a second time on\n"
        "exactly the questions labelled `join` and nowhere else, so its row is what a\n"
        "perfect decider would score, not what a model scored. Read it as the ceiling,\n"
        "and read lab three beside it -- the best grader available on this corpus reaches\n"
        "a kappa of +0.196 against that oracle's +0.960."
    )
    print(
        "\n`held` and `whole` are MEASURED -- the real retriever, no model anywhere.\n"
        "`answered` is a FIXTURE column: one authored behaviour per question, which\n"
        "`behaviours.json` declares, and it moves only because the retrieval moved.\n"
        "`calls` and `sent` are measured; `budget` is arithmetic.\n"
    )
    for kind in LEDGER_KINDS:
        print(f"-- {kind} --")
        print(book.table(kind=kind))
        print()
    print("what the ledger refuses to average, and why:\n")
    pairs = (
        ("single-shot k=5", "loop accumulate"),
        ("single-shot k=10", "loop accumulate"),
        ("single-shot k=10", "agentic loop"),
    )
    for baseline, candidate in pairs:
        print(f"  {baseline} vs {candidate}: {book.comparable(baseline, candidate)}")
    print()
    for baseline, candidate in pairs:
        print(f"  {earns_its_keep(book, baseline, candidate, column='held')}\n")
    print(
        "The first comparison is the one every published agentic-RAG post makes, and\n"
        "it is a context-budget comparison wearing an agency costume. The second is\n"
        "the honest one: the same ten passages, one arm reading them in one call and\n"
        "the other deciding its way to them."
    )
    print(
        "  interval on the join slice: "
        + compare_arms(book, "single-shot k=10", "loop accumulate", kind="join").summarise()
    )
    joins = book.select("single-shot k=10", kind="join")
    loop_joins = book.select("loop accumulate", kind="join")
    print(
        f"\nOn the {len(joins)} joins at an equal budget of ten passages: "
        f"single-shot k=10 holds {sum(r.held for r in joins)}/{len(joins)}, "
        f"the loop holds {sum(r.held for r in loop_joins)}/{len(loop_joins)}.\n"
        "That difference is the loop's only real product: a *targeted* second query\n"
        "beats a wider first one at the same passage count, because the second query\n"
        "names the bridge and the question does not."
    )


# --- lab six: the break-even ---------------------------------------------------


def _lab_six(indexed: Sequence[Chunk], book: RagLedger) -> None:
    print("\n=== 6. when does deciding stop being cheaper than reading more? ===\n")
    retriever = build("hybrid", indexed)
    every = load_questions(DATA / "questions.json")
    passages = [
        hit.chunk.text
        for row in every
        if row.kind in LEDGER_KINDS
        for hit in retriever.search(row.question, K)
    ]
    passage_tokens = round(
        sum(count_tokens([user(text)]).tokens for text in passages) / max(1, len(passages))
    )
    registry = ToolRegistry()
    registry.add(
        "search", "Search the support and product documents for a phrase.", SearchArgs, str
    )
    system = "Answer from the documents. Search again if what came back is not enough."
    prefix = count_tokens([], system=system, tools=registry.specs())
    question_tokens = round(
        sum(count_tokens([user(row.question)]).tokens for row in every) / len(every)
    )
    print(
        f"measured on this corpus (estimate, not exact: `TokenCount.exact` is "
        f"{prefix.exact})\n"
        f"  prefix  {prefix.tokens:>5} tokens   system prompt plus one tool definition\n"
        f"  question{question_tokens:>5} tokens   re-sent on every call\n"
        f"  passage {passage_tokens:>5} tokens   one retrieved chunk\n"
    )
    facts = {row.question: row.fact for row in every}
    grades = load_grades(DATA / "grades.json")
    measured = score_grader(FactGrader(facts), grades).retry_rate
    for wide, label in ((K * CAP, "equal budget"), (K * 4, "what it takes to match")):
        model = break_even(
            prefix=prefix.tokens,
            question=question_tokens,
            passage=passage_tokens,
            narrow=K,
            wide=wide,
            cap=CAP,
        )
        print(f"-- {label}: k={K} in the loop against one call at k={wide} --")
        print(f"   {model.summarise()}")
        for rate in sorted({0.0, 0.25, 0.5, measured, 1.0}):
            print(f"     {model.cheaper_at(rate)}")
        print()
    print(
        f"This corpus's own retry rate under the best grader available is {measured:.3f}.\n"
        "Read the sign of the answer rather than the size: the loop is cheaper when it\n"
        "is RARELY needed, because what it buys is the right not to pay for a wide\n"
        "context on the questions that did not want one -- and it pays a whole call to\n"
        "find out. A team reaching for an agentic loop *because* half their questions\n"
        "need a second hop has reached for the arm that is losing at that rate."
    )
    print(
        f"\nAnd the cap is not the cost: at a retry rate of {measured:.3f} under a cap of "
        f"{CAP},\nthe loop averages {expected_attempts(measured, CAP):.2f} retrievals, not {CAP}. "
        "Part 15's `horizon`\nrule -- the edge of a simulation read as a bound that fired."
    )
    print("\ncalls a loop made after the answer was already in its hands:\n")
    singles = [row for row in every if row.kind == "single"]
    read = reader()
    rewrite = rewriter()
    for label, grader in (
        ("oracle", FactGrader(facts)),
        ("overlap", OverlapGrader()),
        ("never-relevant", NeverRelevant()),
    ):
        arm = GradeAndRewrite(
            retriever, read, grader, rewrite, k=K, cap=CAP, policy="accumulate", name=label
        )
        wasted = sum(wasted_after(arm.run(row.question), row.fact) for row in singles)
        print(f"  {label:<16} {wasted:>3} wasted call(s) over {len(singles)} single-hop questions")
    print(
        "\nPart 15's `lead` column, inverted. There a detector that fires on the last\n"
        "call is a true positive that prevented nothing. Here a loop that retries after\n"
        "it already held the answer ends *correct*, so no confusion matrix has a column\n"
        "for what it cost. The overlap grader scores zero here, which is a fact about\n"
        "this corpus and not a property of lexical graders: its false rejects land on\n"
        "the joins, not the lookups. `never-relevant` is the positive control and prices\n"
        "the ceiling -- what a grader with a false-reject rate of 1.000 charges you on\n"
        "questions it was going to get right anyway."
    )
    _ = book


# --- lab seven: the rewrite that cannot change its mind ------------------------


def _lab_seven() -> None:
    print("\n=== 7. what a rewrite is allowed to know ===\n")
    print(f"the six things a loop computes: {', '.join(EVIDENCE)}\n")
    for template in TEMPLATES:
        carried = slots_of(template)
        print(
            f"  {template.name:<12} carries {len(carried)}/{len(EVIDENCE)}: "
            f"{', '.join(carried) or 'nothing'}"
        )
        print(f"  {'':<12} blind to  {', '.join(blind(template)) or 'nothing'}")
        print(f"  {'':<12} must repeat itself: {repeats(template)}\n")
    print(
        "The shipped template is a function of the original question alone, so a\n"
        "deterministic rewriter returns the same query on attempt two and attempt\n"
        "three. The loop ends by exhausting its cap rather than by converging, and\n"
        "nothing reports the difference. This is not a quality judgement about a\n"
        "prompt -- it is `fsllm.decide.slots_of` counting placeholders in a string,\n"
        "which is Part 18's `structural` and Part 17's `losses` at a third boundary."
    )
    print(
        "\nEvery field the second template carries is already computed by the first\n"
        "template's own loop. `GradingResult.reasoning` is filled in on every attempt\n"
        "and read by the tracer and by nothing else."
    )


def main() -> int:
    indexed = chunks()
    print(f"corpus: {len(corpus())} documents, {len(indexed)} chunks, arm {ARM!r}, k={K}")
    _lab_one(indexed)
    _lab_two(indexed)
    _lab_three()
    _lab_four(indexed)
    book = ledger(indexed)
    _lab_five(book, indexed)
    _lab_six(indexed, book)
    _lab_seven()
    print("\ndone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
