"""Three arms, one corpus, and the three columns that stop them being one table."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from fsllm.agent import Limits, ToolLoop, ToolRegistry
from fsllm.agentic import (
    POLICIES,
    AgenticLoop,
    BehaviourReader,
    GradeAndRewrite,
    RagLedger,
    RagRow,
    Retrieval,
    SingleShot,
    _unit,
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
from fsllm.chunk import Chunk
from fsllm.decide import AlwaysRelevant, FactGrader, NeverRelevant
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.react import Action
from fsllm.rewrite import Rewrite

# --- a tiny corpus, so every number below can be checked by eye ----------------

NEAR = "SKU-0907 is supplied by Meridian Components under the components contract."
FAR = "Meridian Components replace a failed unit within nine working days."
NOISE = "Delivery to the UK mainland is free on orders over fifty pounds."
MORE = "Returns are accepted within thirty days of delivery for a full refund."

DOCS = {
    "supply": NEAR,
    "terms": FAR,
    "delivery": NOISE,
    "returns": MORE,
}

QUESTION = "What is the replacement lead time on SKU-0907?"
SECOND = "Meridian Components replace a failed unit"
FACT = "nine working days"


def chunk(doc: str, text: str) -> Chunk:
    return Chunk(text=text, doc_id=doc, start=0, end=len(text), ordinal=0)


class TinyRetriever:
    """Returns whichever chunks share a word with the query, in a fixed order.

    Deliberately not a real retriever: the point of these tests is the arm's
    decision structure, and a real retriever would make a failure ambiguous
    between the two.
    """

    def __init__(self) -> None:
        self.chunks = [chunk(doc, text) for doc, text in DOCS.items()]
        self.queries: list[str] = []

    def index(self, chunks: Sequence[Chunk]) -> None:  # pragma: no cover - protocol
        self.chunks = list(chunks)

    def search(self, query: str, k: int) -> list[Hit]:
        self.queries.append(query)
        words = {w.lower().strip(".,?") for w in query.split()}
        scored = [
            (len(words & {w.lower().strip(".,?") for w in c.text.split()}), i, c)
            for i, c in enumerate(self.chunks)
        ]
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [
            Hit(chunk=c, score=float(score), rank=rank)
            for rank, (score, _, c) in enumerate(scored[:k])
        ]


class SecondHop:
    """A rewriter that knows the bridge. The arm's ceiling, authored."""

    name = "authored"

    def rewrite(self, question: str, history: Sequence[object] = ()) -> Rewrite:
        return Rewrite(question, SECOND, (SECOND,), source="authored")


class Repeater:
    """The shipped template's behaviour: the same query every attempt."""

    name = "identity"

    def rewrite(self, question: str, history: Sequence[object] = ()) -> Rewrite:
        return Rewrite(question, question, (question,), source="identity")


class Echo:
    """A reader that hands the context back, so `held` and `answered` agree."""

    name = "echo"

    def read(self, question: str, context: str) -> str:
        return context


def single(k: int = 2) -> SingleShot:
    return SingleShot(TinyRetriever(), Echo(), k=k)


def loop(
    policy: str = "replace", cap: int = 2, rewriter: object | None = None, k: int = 1
) -> GradeAndRewrite:
    return GradeAndRewrite(
        TinyRetriever(),
        Echo(),
        FactGrader({QUESTION: FACT}),
        rewriter or SecondHop(),  # type: ignore[arg-type]
        k=k,
        cap=cap,
        policy=policy,  # type: ignore[arg-type]
        name=f"loop-{policy}",
    )


# --- the arms are one program --------------------------------------------------


def test_a_loop_with_an_always_relevant_grader_is_single_shot() -> None:
    arm = GradeAndRewrite(
        TinyRetriever(), Echo(), AlwaysRelevant(), SecondHop(), k=2, cap=3, name="degenerate"
    )
    run = arm.run(QUESTION)
    assert run.attempts == 1
    assert [d.point for d in run.decisions] == ["retrieve", "enough"]


def test_the_positive_control_runs_the_loop_to_its_cap() -> None:
    arm = GradeAndRewrite(
        TinyRetriever(), Echo(), NeverRelevant(), SecondHop(), k=2, cap=3, name="ceiling"
    )
    run = arm.run(QUESTION)
    assert run.attempts == 3
    assert run.stop == "capped"


def test_a_cap_below_one_is_refused() -> None:
    with pytest.raises(ConfigError, match="at least one"):
        GradeAndRewrite(TinyRetriever(), Echo(), AlwaysRelevant(), SecondHop(), cap=0)


def test_an_unknown_policy_is_refused() -> None:
    with pytest.raises(ConfigError, match="policy must be"):
        GradeAndRewrite(TinyRetriever(), Echo(), AlwaysRelevant(), SecondHop(), policy="keep")  # type: ignore[arg-type]


# --- what the policy decides ---------------------------------------------------


def test_both_policies_are_shipped_designs() -> None:
    assert POLICIES == ("replace", "accumulate")


def test_replacing_answers_from_the_newest_retrieval_only() -> None:
    run = loop("replace").run(QUESTION)
    assert run.attempts == 2
    assert run.holds(FACT) is True
    assert run.held < run.fetched
    assert run.discarded > 0


def test_replacing_breaks_the_chain_and_accumulating_does_not() -> None:
    # The whole finding, in two lines. Both arms put the figure in front of the
    # reader; only one of them also carries the reason it applies to the question.
    broken = chain(loop("replace").run(QUESTION), ["SKU-0907", FACT])
    whole = chain(loop("accumulate").run(QUESTION), ["SKU-0907", FACT])
    assert broken.whole is False
    assert broken.missing == ("SKU-0907",)
    assert whole.whole is True


def test_accumulating_keeps_every_passage_it_paid_for() -> None:
    run = loop("accumulate").run(QUESTION)
    assert run.discarded == 0
    assert run.held == run.fetched


def test_accumulating_does_not_repeat_a_passage_two_attempts_both_found() -> None:
    run = loop("accumulate", cap=3, rewriter=Repeater()).run(QUESTION)
    texts = [p.text for p in run.context.passages]
    assert len(texts) == len(set(texts))


# --- a rewriter that cannot change its mind ------------------------------------


def test_a_repeating_rewriter_issues_one_query_until_the_cap_stops_it() -> None:
    arm = loop("replace", cap=3, rewriter=Repeater())
    arm.run(QUESTION)
    retriever = arm.retriever
    assert isinstance(retriever, TinyRetriever)
    assert set(retriever.queries) == {QUESTION}
    assert len(retriever.queries) == 3


def test_an_informed_rewriter_reaches_the_second_hop() -> None:
    arm = loop("replace")
    arm.run(QUESTION)
    retriever = arm.retriever
    assert isinstance(retriever, TinyRetriever)
    assert retriever.queries == [QUESTION, SECOND]


# --- the arithmetic ------------------------------------------------------------


def test_single_shot_sends_its_passages_once() -> None:
    form = shape(single(k=5))
    assert (form.calls, form.retrievals, form.passage_sends) == (1, 1, 5)
    assert form.prompt_order == "linear"


def test_replacing_is_linear_in_attempts_and_accumulating_is_quadratic() -> None:
    flat = shape(loop("replace", cap=3))
    grows = shape(loop("accumulate", cap=3))
    assert flat.prompt_order == "linear"
    assert grows.prompt_order == "quadratic"
    assert grows.passage_sends > flat.passage_sends


def test_the_closed_form_counts_a_rewrite_call_as_a_call() -> None:
    # Three attempts is three grades, two rewrites and one answer.
    assert shape(loop("replace", cap=3)).calls == 6


def test_a_shape_is_refused_for_an_arm_it_has_no_closed_form_for() -> None:
    with pytest.raises(ConfigError, match="no closed form"):
        shape(object())  # type: ignore[arg-type]


def test_the_budget_is_the_cap_times_k_and_not_k() -> None:
    # The refusal column. An arm that retrieves three times at k=2 has read six
    # passages, and its honest baseline is single-shot at six.
    assert budget_of(loop("replace", cap=3, k=2)).passages == 6
    assert budget_of(single(k=6)).passages == 6


# --- what the run wasted --------------------------------------------------------


def test_nothing_is_wasted_when_the_first_retrieval_already_answered() -> None:
    arm = GradeAndRewrite(
        TinyRetriever(), Echo(), AlwaysRelevant(), SecondHop(), k=4, cap=3, name="stops"
    )
    assert wasted_after(arm.run(QUESTION), FACT) == 0


def test_calls_after_the_answer_was_in_hand_are_counted() -> None:
    arm = GradeAndRewrite(
        TinyRetriever(), Echo(), NeverRelevant(), Repeater(), k=4, cap=3, name="spirals"
    )
    run = arm.run(QUESTION)
    assert run.holds(FACT) is True
    assert wasted_after(run, FACT) > 0


def test_a_run_that_never_held_the_answer_wasted_nothing_and_gained_nothing() -> None:
    # Zero here is not "efficient". Read it beside `holds`.
    run = single(k=1).run("Delivery to the UK mainland")
    assert run.holds(FACT) is False
    assert wasted_after(run, FACT) == 0


def test_holds_matches_on_token_boundaries() -> None:
    run = single(k=4).run(QUESTION)
    assert run.holds("nine") is True
    assert run.holds("ine") is False


# --- the fixture side ----------------------------------------------------------


def test_a_behaviour_answers_only_when_the_context_carries_what_it_needs() -> None:
    behaviour = {"needs": ["SKU-0907", FACT], "answer": "Nine working days.", "missing": "No."}
    assert script_for(behaviour, NEAR + " " + FAR) == "Nine working days."
    assert script_for(behaviour, FAR) == "No."


def test_a_behaviour_reader_refuses_a_question_it_was_not_written_for() -> None:
    reader = BehaviourReader({})
    with pytest.raises(ConfigError, match="no authored behaviour"):
        reader.read(QUESTION, NEAR)


def test_behaviours_must_declare_what_they_need(tmp_path: Path) -> None:
    path = tmp_path / "behaviours.json"
    path.write_text(
        json.dumps({"source": "authored", "behaviours": {"q1": {"answer": "yes"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="declares no `needs`"):
        load_behaviours(path)


def test_behaviours_must_declare_their_source(tmp_path: Path) -> None:
    path = tmp_path / "behaviours.json"
    path.write_text(json.dumps({"behaviours": {}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="does not declare"):
        load_behaviours(path)


def test_questions_must_declare_their_source(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"questions": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="does not declare"):
        load_questions(path)


def test_questions_round_trip_with_their_layer(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(
            {
                "source": "derived+authored",
                "questions": [
                    {
                        "qid": "g01",
                        "question": QUESTION,
                        "kind": "join",
                        "fact": FACT,
                        "links": ["SKU-0907", FACT],
                        "second": SECOND,
                    },
                    {
                        "qid": "n01",
                        "question": "Good morning.",
                        "kind": "none",
                        "fact": "",
                        "layer": "authored",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    questions = load_questions(path)
    assert questions[0].needs_retrieval is True
    assert questions[1].needs_retrieval is False
    assert questions[1].layer == "authored"


# --- the ledger and its three refusals -----------------------------------------


def row(arm: str, qid: str, *, budget: int, bound: str, tools: bool, held: bool) -> RagRow:
    return RagRow(
        arm=arm,
        qid=qid,
        kind="join",
        held=held,
        whole=held,
        answered=held,
        calls=1 if arm == "single-shot" else 4,
        fetched=budget,
        sent=budget,
        budget=budget,
        bound=bound,
        tools=tools,
    )


def ledger_of(budget_left: int = 5, budget_right: int = 5) -> RagLedger:
    rows = [
        row(
            "single-shot", f"q{i}", budget=budget_left, bound="1 retrieval", tools=False, held=i < 2
        )
        for i in range(4)
    ] + [
        row("loop", f"q{i}", budget=budget_right, bound="1 retrieval", tools=False, held=i < 3)
        for i in range(4)
    ]
    return RagLedger(tuple(rows))


def test_two_arms_with_the_same_budget_are_comparable() -> None:
    assert ledger_of().comparable("single-shot", "loop") == "comparable"


def test_a_different_passage_budget_is_refused_and_the_refusal_says_why() -> None:
    verdict = ledger_of(5, 15).comparable("single-shot", "loop")
    assert "budget" in verdict and "context" in verdict


def test_a_bound_in_a_different_unit_is_refused() -> None:
    rows = list(ledger_of().rows)
    rows[4:] = [replace(r, bound="4 steps") for r in rows[4:]]
    assert "bound" in RagLedger(tuple(rows)).comparable("single-shot", "loop")


def test_more_of_the_same_bound_is_the_treatment_and_is_not_refused() -> None:
    # One retrieval against two is what the comparison is *about*. Refusing on it
    # would fire the refusal on the only question this module exists to answer.
    rows = list(ledger_of().rows)
    rows[4:] = [replace(r, bound="2 retrievals") for r in rows[4:]]
    assert RagLedger(tuple(rows)).comparable("single-shot", "loop") == "comparable"


def test_the_unit_comparison_ignores_the_plural() -> None:
    assert _unit("1 retrieval") == _unit("2 retrievals") == "retrieval"


def test_an_arm_that_can_call_a_tool_is_refused_against_one_that_cannot() -> None:
    rows = list(ledger_of().rows)
    rows[4:] = [replace(r, tools=True) for r in rows[4:]]
    assert "tool" in RagLedger(tuple(rows)).comparable("single-shot", "loop")


def test_the_outcome_column_must_be_named() -> None:
    with pytest.raises(ConfigError, match="held, whole or answered"):
        ledger_of().outcomes("loop", column="accuracy")


def test_the_three_outcome_columns_are_separately_readable() -> None:
    book = ledger_of()
    assert book.outcomes("loop", column="held") == (1.0, 1.0, 1.0, 0.0)
    assert book.totals("loop")["held"] == pytest.approx(0.75)


def test_comparing_arms_scored_on_different_questions_is_refused() -> None:
    rows = list(ledger_of().rows)[:-1]
    with pytest.raises(ConfigError, match="same questions"):
        compare_arms(RagLedger(tuple(rows)), "single-shot", "loop")


def test_earns_its_keep_leads_with_the_refusal_when_there_is_one() -> None:
    verdict = earns_its_keep(ledger_of(5, 15), "single-shot", "loop")
    assert verdict.startswith("NOT COMPARABLE")


def test_earns_its_keep_prices_the_gain_in_calls_and_passage_sends() -> None:
    verdict = earns_its_keep(ledger_of(), "single-shot", "loop")
    assert "x the calls" in verdict and "passage-sends" in verdict


def test_the_table_carries_the_budget_column() -> None:
    assert "budget" in ledger_of().table()


# --- the agentic arm is an adapter, not a second loop --------------------------


class SearchArgs(BaseModel):
    query: str = Field(description="what to search for")


def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.add("search", "Search the documents.", SearchArgs, lambda a: FAR)
    return reg


def test_an_agentic_run_reads_back_as_a_rag_run() -> None:
    reg = registry()
    tool_loop = ToolLoop(
        system="Answer from the documents.", registry=reg, limits=Limits(max_steps=3)
    )
    found = Retrieval(
        query=SECOND, hits=(Hit(chunk=chunk("terms", FAR), score=1.0, rank=0),), step=0
    )
    arm = AgenticLoop(
        loop=tool_loop,
        script={QUESTION: [Action.call("search", {"query": SECOND}), "Nine working days."]},
        retrievals_for={QUESTION: (found,)},
        k=2,
    )
    run = arm.run(QUESTION)
    assert run.arm == "agentic-loop"
    assert run.holds(FACT) is True
    assert run.attempts == 1


def test_an_agentic_arm_refuses_a_question_it_has_no_script_for() -> None:
    tool_loop = ToolLoop(system="s", registry=registry(), limits=Limits(max_steps=2))
    arm = AgenticLoop(loop=tool_loop, script={}, k=2)
    with pytest.raises(ConfigError, match="no script"):
        arm.run(QUESTION)


def test_the_agentic_arms_budget_is_its_step_cap_times_k() -> None:
    tool_loop = ToolLoop(system="s", registry=registry(), limits=Limits(max_steps=4))
    arm = AgenticLoop(loop=tool_loop, script={}, k=3)
    assert budget_of(arm).passages == 12


def test_the_agentic_shape_is_quadratic_because_the_loop_re_sends_everything() -> None:
    tool_loop = ToolLoop(system="s", registry=registry(), limits=Limits(max_steps=3))
    arm = AgenticLoop(loop=tool_loop, script={}, k=2)
    form = shape(arm)
    assert form.prompt_order == "quadratic"
    assert form.passage_sends == 2 * 3 + 2 * 2 + 2 * 1
