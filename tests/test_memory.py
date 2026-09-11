"""Four kinds of memory, the retention they give and the bill they run up."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.embed import BGE_SMALL, HashingEncoder, RecordedEncoder, VectorStore
from fsllm.errors import ConfigError
from fsllm.memory import (
    DEFAULT_SYSTEM,
    KINDS,
    MEMORY_PREDICATES,
    Conversation,
    Episode,
    EpisodicMemory,
    FullBuffer,
    GraphMemory,
    KeepEnds,
    Planted,
    Policy,
    Recalled,
    RecordedRelations,
    RecordedStatements,
    RecordedSummariser,
    Relation,
    SemanticMemory,
    SlidingWindow,
    SummaryBuffer,
    Turn,
    Write,
    band_blind,
    cachable,
    common_prefix,
    earns_its_keep,
    folds,
    load_conflicts,
    load_conversation,
    load_relations,
    load_statements,
    load_summaries,
    price,
    reach,
    recency_drift,
    recency_scores,
    relation_of,
    replay,
    retention,
    shape,
    tokens_of,
)

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-22-agent-memory" / "data"
PART07 = Path(__file__).resolve().parents[1] / "parts" / "part-07-chunking-embeddings" / "data"
MODEL = "claude-opus-5"
PROBE = "Who signs these off?"
"""A probe question the committed recording covers."""


# --- helpers ------------------------------------------------------------------


def _turns(
    count: int, *, session_length: int = 20, plant: dict[int, str] | None = None
) -> tuple[Turn, ...]:
    plant = plant or {}
    out = []
    for index in range(count):
        role = "user" if index % 2 == 0 else "assistant"
        text = plant.get(index, f"Turn {index} says something unremarkable about freight.")
        out.append(Turn(index=index, role=role, text=text, session=index // session_length))
    return tuple(out)


def _convo(count: int = 20, **kwargs: object) -> Conversation:
    plant = {4: "My name is Raghunathan and I run procurement."}
    turns = _turns(count, plant=plant, **kwargs)  # type: ignore[arg-type]
    return Conversation(
        turns=turns,
        planted=(Planted("F01", 4, "Raghunathan", "The user is named Raghunathan."),),
    )


def _summariser() -> RecordedSummariser:
    payload = json.loads((DATA / "summaries.json").read_text(encoding="utf-8"))
    return RecordedSummariser(entries=dict(payload["summaries"]))


def _recorded() -> RecordedEncoder:
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    return RecordedEncoder(
        store=VectorStore.read(PART07 / stem), extra=(VectorStore.read(DATA / stem),)
    )


# --- the conversation ---------------------------------------------------------


def test_kinds_are_the_four_the_part_builds() -> None:
    assert KINDS == ("working", "episodic", "semantic", "graph")


def test_a_conversation_refuses_turns_whose_index_does_not_match_position() -> None:
    turns = (Turn(0, "user", "a.", 0), Turn(7, "assistant", "b.", 0))
    with pytest.raises(ConfigError, match="declares index 7"):
        Conversation(turns=turns, planted=())


def test_sessions_are_reported_in_order_of_appearance() -> None:
    convo = _convo(60, session_length=20)
    assert convo.sessions == (0, 1, 2)


def test_the_fingerprint_moves_when_a_turn_is_edited() -> None:
    first = _convo(8)
    edited = Conversation(
        turns=(*first.turns[:-1], Turn(7, "assistant", "something else entirely.", 0)),
        planted=first.planted,
    )
    assert first.fingerprint != edited.fingerprint


def test_loading_the_committed_conversation_round_trips() -> None:
    convo = load_conversation(DATA / "conversation.json")
    assert len(convo) == 80
    assert convo.sessions == (0, 1, 2, 3)
    assert len(convo.planted) == 10
    assert convo.fact("F09").supersedes == "F04"


def test_a_conversation_file_must_declare_its_source(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"turns": [], "planted": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="declares source"):
        load_conversation(path)


def test_a_planted_answer_appearing_twice_is_refused(tmp_path: Path) -> None:
    """The property that makes the whole measurement mean something."""
    path = tmp_path / "c.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "turns": [
                    {"index": 0, "role": "user", "text": "Call me Hollis.", "session": 0},
                    {"index": 1, "role": "assistant", "text": "Hello Hollis.", "session": 0},
                ],
                "planted": [
                    {
                        "fact_id": "F01",
                        "turn": 0,
                        "answer": "Hollis",
                        "statement": "The user is Hollis.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="appears in 2 turns"):
        load_conversation(path)


def test_a_fact_check_matches_on_token_boundaries() -> None:
    """``47`` must not be found inside ``18,470``. Fifth occurrence of the rule."""
    path = DATA / "conversation.json"
    convo = load_conversation(path)
    text = convo.text()
    assert "18,400" in text
    # The headcount fact is 47 and the ceiling is 18,400; a substring check would
    # find 47 in neither, but it would find 400 inside 18,400.
    assert sum(1 for t in convo.turns if "47" in t.text) == 1


# --- the request --------------------------------------------------------------


def test_the_question_is_in_the_request_and_not_in_the_context() -> None:
    recalled = Recalled(system="S", messages=(), carried=0, question="Who am I?")
    assert "Who am I?" in recalled.render()
    assert "Who am I?" not in recalled.context()


def test_common_prefix_counts_shared_leading_characters() -> None:
    assert common_prefix("abcdef", "abcXYZ") == 3
    assert common_prefix("", "abc") == 0
    assert common_prefix("abc", "abc") == 3


# --- the four working policies ------------------------------------------------


def test_a_full_buffer_keeps_every_turn_and_its_prefix_never_moves() -> None:
    convo = _convo(20)
    trace = replay(FullBuffer(), convo, probe="Who am I?")
    assert trace.prefix_stable
    assert trace.sent[-1].carried == 20


def test_a_sliding_window_keeps_the_last_n_messages() -> None:
    convo = _convo(20)
    trace = replay(SlidingWindow(window=6), convo, probe="Who am I?")
    assert all(call.carried <= 6 for call in trace.sent)
    assert trace.sent[-1].carried == 6


def test_a_sliding_window_refuses_a_single_turn_larger_than_its_budget() -> None:
    """The audited loop stops at one message and sends it over budget anyway."""
    turns = (Turn(0, "user", "x" * 4000 + ".", 0),)
    convo = Conversation(turns=turns, planted=())
    with pytest.raises(ConfigError, match="against a budget"):
        replay(SlidingWindow(by="tokens", budget_tokens=50), convo, probe=PROBE)


def test_a_sliding_window_rejects_an_unknown_mode() -> None:
    with pytest.raises(ConfigError, match="must be 'messages' or 'tokens'"):
        SlidingWindow(by="vibes")


def test_keep_ends_is_the_only_bounded_arm_that_keeps_turn_zero() -> None:
    convo = load_conversation(DATA / "conversation.json")
    question = "Who has just taken over procurement here?"
    ends = retention(KeepEnds(budget_tokens=320), convo, question=question)
    window = retention(SlidingWindow(window=16), convo, question=question)
    assert 0 in ends.kept
    assert 0 not in window.kept


def test_a_summary_buffer_puts_the_summary_in_the_system_prompt() -> None:
    convo = load_conversation(DATA / "conversation.json")
    policy = SummaryBuffer(summarise=_summariser(), keep=6, every=8)
    trace = replay(policy, convo, probe="Who signs these off?")
    assert trace.final is not None
    assert trace.final.injected
    assert trace.final.injected in trace.final.system
    assert not trace.prefix_stable  # which is why it cannot cache


def test_folds_counts_the_exponent_rather_than_the_rate() -> None:
    assert folds(turns=80, every=8, keep=6) == 9
    assert folds(turns=80, every=8, keep=0) == 10
    assert folds(turns=3, every=8, keep=6) == 0


def test_folds_refuses_nonsense_cadences() -> None:
    with pytest.raises(ConfigError):
        folds(turns=10, every=0, keep=1)


def test_a_recorded_summariser_raises_rather_than_inventing() -> None:
    summariser = RecordedSummariser(entries={"0-1": "a summary."})
    assert summariser(("",), [Turn(0, "user", "a.", 0), Turn(1, "assistant", "b.", 0)])
    with pytest.raises(KeyError, match="no authored summary for span 4-5"):
        summariser("", [Turn(4, "user", "a.", 0), Turn(5, "assistant", "b.", 0)])


def test_a_summary_fixture_must_declare_itself_authored(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"summaries": {}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="authored"):
        load_summaries(path)


def test_the_committed_summaries_load() -> None:
    summariser = load_summaries(DATA / "summaries.json")
    assert "Raghunathan" in summariser.entries["0-7"]


# --- retention and the ceiling ------------------------------------------------


def test_retention_is_a_function_of_the_policy_not_of_the_question() -> None:
    convo = load_conversation(DATA / "conversation.json")
    first = retention(SlidingWindow(window=10), convo, question="Who am I?")
    second = retention(SlidingWindow(window=10), convo, question="What is the budget?")
    assert first.kept == second.kept


def test_reach_is_the_ceiling_and_the_full_buffer_reaches_everything() -> None:
    convo = load_conversation(DATA / "conversation.json")
    whole = reach(FullBuffer(), convo, question="Who has just taken over procurement here?")
    assert whole.ceiling == 1.0
    assert not whole.unreachable


def test_reach_falls_as_the_window_narrows() -> None:
    convo = load_conversation(DATA / "conversation.json")
    question = "What is the height limit on the loading dock?"
    wide = reach(SlidingWindow(window=30), convo, question=question)
    narrow = reach(SlidingWindow(window=4), convo, question=question)
    assert wide.ceiling > narrow.ceiling
    assert set(narrow.reachable) <= set(wide.reachable)


def test_retention_reports_what_it_dropped() -> None:
    convo = _convo(10)
    kept = retention(SlidingWindow(window=4), convo, question="?")
    assert len(kept.dropped) == 6
    assert "4/10 turns verbatim" in kept.summarise()


# --- the closed forms ---------------------------------------------------------


@pytest.mark.parametrize(
    "order",
    ["T^2", "T*w", "T*B", "T*(k+s)", "T*k", "T*(k*s + T/S)", "T"],
)
def test_every_arm_has_a_named_growth_order(order: str) -> None:
    convo = load_conversation(DATA / "conversation.json")
    orders = {shape(policy, convo).order for policy in _arms(convo)}
    assert order in orders


def _arms(convo: Conversation) -> tuple[Policy, ...]:
    summariser = _summariser()
    enc = _recorded()
    statements = load_statements(DATA / "statements.json")
    relations = _relations(convo)
    return (
        FullBuffer(),
        SlidingWindow(window=16),
        SlidingWindow(by="tokens", budget_tokens=320),
        KeepEnds(budget_tokens=320),
        SummaryBuffer(summarise=summariser, keep=6, every=8),
        SummaryBuffer(summarise=summariser, keep=0, every=8),
        SemanticMemory(encoder=enc, extract=statements),
        EpisodicMemory(summarise=summariser, encoder=enc, k=2),
        GraphMemory(extract=relations),
    )


def _relations(convo: Conversation) -> RecordedRelations:
    loaded = load_relations(DATA / "relations.json")
    return loaded


def test_the_closed_form_agrees_with_the_run_for_every_arm() -> None:
    convo = load_conversation(DATA / "conversation.json")
    for policy in _arms(convo):
        trace = replay(policy, convo, probe="Who signs these off?")
        assert shape(policy, convo).agrees(trace), policy.name


def test_a_closed_form_with_no_policy_raises() -> None:
    class Nothing:
        @property
        def name(self) -> str:
            return "nothing"

        @property
        def kind(self) -> str:
            return "working"

        def observe(self, turn: Turn) -> None: ...

        def recall(self, question: str) -> Recalled:
            return Recalled(system="", messages=(), carried=0)

        def maintenance(self) -> tuple[Write, ...]:
            return ()

        def reset(self) -> None: ...

    with pytest.raises(ConfigError, match="no closed form"):
        shape(Nothing(), _convo(4))


def test_only_the_full_buffer_is_marked_as_caching() -> None:
    convo = load_conversation(DATA / "conversation.json")
    caching = {p.name for p in _arms(convo) if shape(p, convo).caches}
    assert caching == {"full-buffer"}


def test_a_semantic_store_cannot_be_priced_from_its_constructor() -> None:
    """Its contradiction checks depend on what was said, so writes are a floor."""
    convo = load_conversation(DATA / "conversation.json")
    pairs = load_conflicts(DATA / "conflicts.json")
    lookup = {frozenset(pair) for pair in pairs}
    store = SemanticMemory(
        encoder=_recorded(),
        extract=load_statements(DATA / "statements.json"),
        contradicts=lambda a, b: frozenset((a, b)) in lookup,
    )
    form = shape(store, convo)
    trace = replay(store, convo, probe=PROBE)
    assert form.writes_floor
    assert trace.write_calls > form.write_calls
    assert form.agrees(trace)


# --- the bill -----------------------------------------------------------------


def test_the_cache_floor_comes_from_the_model_spec() -> None:
    assert not cachable(100, model=MODEL)
    assert cachable(100_000, model=MODEL)


def test_a_full_buffer_sends_more_and_costs_less_than_a_window() -> None:
    """The headline, as a regression test."""
    convo = load_conversation(DATA / "conversation.json")
    whole = replay(FullBuffer(), convo, probe="Who signs these off?")
    window = replay(SlidingWindow(window=16), convo, probe="Who signs these off?")
    assert whole.prompt_tokens > 2 * window.prompt_tokens
    whole_bill = price(whole, model=MODEL, basis="cached")
    window_bill = price(window, model=MODEL, basis="cached")
    assert whole_bill.controlled_usd < window_bill.controlled_usd


def test_a_moving_prefix_realises_none_of_its_potential_hit_rate() -> None:
    convo = load_conversation(DATA / "conversation.json")
    trace = replay(SlidingWindow(window=16), convo, probe=PROBE)
    bill = price(trace, model=MODEL, basis="cached")
    assert trace.hit_rate > 0.0  # there is a common prefix
    assert bill.hit_rate == 0.0  # and none of it clears the floor
    assert bill.floor_blocked == bill.calls


def test_caching_a_moving_prefix_costs_more_than_not_caching() -> None:
    convo = load_conversation(DATA / "conversation.json")
    trace = replay(SlidingWindow(window=16), convo, probe=PROBE)
    assert (
        price(trace, model=MODEL, basis="cached").prompt_usd
        > price(trace, model=MODEL, basis="list").prompt_usd
    )


def test_price_refuses_an_unknown_basis() -> None:
    trace = replay(FullBuffer(), _convo(4), probe=PROBE)
    with pytest.raises(ConfigError, match="basis must be"):
        price(trace, model=MODEL, basis="wishful")


def test_output_is_most_of_the_bill_and_no_policy_changes_it() -> None:
    convo = load_conversation(DATA / "conversation.json")
    bill = price(replay(FullBuffer(), convo, probe=PROBE), model=MODEL, basis="cached")
    assert bill.answer_usd / bill.total_usd > 0.5
    assert bill.controlled_usd == bill.prompt_usd + bill.maintenance_usd


def test_earns_its_keep_refuses_two_bases() -> None:
    convo = _convo(20)
    trace = replay(FullBuffer(), convo, probe=PROBE)
    with pytest.raises(ConfigError, match="the cache is the whole question"):
        earns_its_keep(
            price(trace, model=MODEL, basis="cached"),
            price(trace, model=MODEL, basis="list"),
        )


def test_earns_its_keep_prices_the_write_side_against_the_read_side() -> None:
    convo = load_conversation(DATA / "conversation.json")
    pairs = load_conflicts(DATA / "conflicts.json")
    lookup = {frozenset(p) for p in pairs}
    store = SemanticMemory(
        encoder=_recorded(),
        extract=load_statements(DATA / "statements.json"),
        contradicts=lambda a, b: frozenset((a, b)) in lookup,
    )
    store_bill = price(replay(store, convo, probe=PROBE), model=MODEL, basis="cached")
    base_bill = price(
        replay(SlidingWindow(window=16), convo, probe=PROBE), model=MODEL, basis="cached"
    )
    keep = earns_its_keep(store_bill, base_bill)
    assert keep.prompt_saved_usd > 0  # it does shrink the prompt
    assert not keep.earns  # and spends more than that maintaining itself
    assert "does not pay" in keep.summarise()


# --- the semantic store -------------------------------------------------------


def test_the_band_absorbs_half_the_labelled_conflicts() -> None:
    blind = band_blind(load_conflicts(DATA / "conflicts.json"), _recorded())
    assert blind.pairs == 12
    assert len(blind.absorbed) == 6
    assert blind.blind_rate == pytest.approx(0.5)


def test_an_absorbed_conflict_is_never_even_tested() -> None:
    enc = _recorded()
    store = SemanticMemory(
        encoder=enc,
        extract=RecordedStatements(entries={}),
        contradicts=lambda a, b: True,  # an oracle that always says yes
    )
    store._store("Structural items must carry BS-4419 certification.", 0)
    verdict = store.classify("Structural items must carry BS-7671 certification.")
    assert verdict.outcome == "duplicate"
    assert not verdict.checked  # the oracle was never consulted


def test_absorbing_a_conflict_raises_the_stale_fact_s_confidence() -> None:
    enc = _recorded()
    store = SemanticMemory(
        encoder=enc, extract=RecordedStatements(entries={}), contradicts=lambda a, b: True
    )
    store._store("Structural items must carry BS-4419 certification.", 0)
    before = store.facts[0].confidence
    store.extract = RecordedStatements(
        entries={1: ("Structural items must carry BS-7671 certification.",)}
    )
    store.observe(Turn(1, "user", "x.", 0))
    assert store.facts[0].confidence > before
    assert store.facts[0].mentions == 2
    assert len(store.active) == 1  # the correction was discarded


def test_a_conflict_in_the_band_is_tested_and_archives_the_old_fact() -> None:
    enc = _recorded()
    store = SemanticMemory(
        encoder=enc, extract=RecordedStatements(entries={}), contradicts=lambda a, b: True
    )
    store._store("The user's courier is Marlingford Freight.", 0)
    verdict = store.classify("The user's courier is Westbrook Logistics.")
    assert verdict.outcome == "contradiction"
    assert verdict.checked


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ConfigError, match="thresholds must satisfy"):
        SemanticMemory(
            encoder=HashingEncoder(),
            extract=RecordedStatements(entries={}),
            duplicate_at=0.4,
            contradiction_from=0.9,
        )


def test_a_statements_fixture_must_declare_itself(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"statements": {}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="authored"):
        load_statements(path)


def test_a_semantic_store_carries_no_verbatim_history() -> None:
    convo = load_conversation(DATA / "conversation.json")
    store = SemanticMemory(encoder=_recorded(), extract=load_statements(DATA / "statements.json"))
    trace = replay(store, convo, probe="Who signs these off?")
    assert trace.final is not None
    assert trace.final.messages == ()
    assert trace.final.via == "retrieved"


# --- the episodic store -------------------------------------------------------


def test_index_recency_changes_when_an_unrelated_episode_arrives() -> None:
    episodes = tuple(
        Episode(f"e{i}", session=i, first=i * 2, last=i * 2 + 1, summary="s.", at=float(i))
        for i in range(3)
    )
    drift = recency_drift(episodes, position=1, added=2, mode="index")
    assert not drift.stable
    assert drift.before == pytest.approx(0.5)
    assert drift.after == pytest.approx(0.25)


def test_time_recency_does_not() -> None:
    episodes = tuple(
        Episode(f"e{i}", session=i, first=i * 2, last=i * 2 + 1, summary="s.", at=float(i))
        for i in range(3)
    )
    assert recency_drift(episodes, position=1, added=2, mode="time").stable


def test_index_recency_pins_the_ends_whatever_the_gap() -> None:
    near = tuple(
        Episode(f"e{i}", session=i, first=0, last=0, summary="s.", at=float(i)) for i in range(2)
    )
    far = tuple(
        Episode(f"e{i}", session=i, first=0, last=0, summary="s.", at=i * 10_000.0)
        for i in range(2)
    )
    assert recency_scores(near, mode="index") == recency_scores(far, mode="index")
    assert recency_scores(near, mode="time") != recency_scores(far, mode="time")


def test_recency_scores_rejects_an_unknown_mode() -> None:
    with pytest.raises(ConfigError, match="must be 'index' or 'time'"):
        recency_scores((Episode("e", 0, 0, 0, "s.", 0.0),), mode="guesswork")


def test_recency_drift_needs_an_episode() -> None:
    with pytest.raises(ConfigError, match="at least one episode"):
        recency_drift((), mode="index")


def test_an_episode_closes_at_a_session_boundary() -> None:
    convo = load_conversation(DATA / "conversation.json")
    store = EpisodicMemory(summarise=_summariser(), encoder=_recorded(), k=2)
    replay(store, convo, probe=PROBE)
    assert len(store.episodes) == 3
    assert [e.span for e in store.episodes] == [(0, 19), (20, 39), (40, 59)]
    assert len(store.pending) == 20


def test_a_topic_boundary_costs_a_call_a_turn() -> None:
    convo = _convo(10)
    store = EpisodicMemory(
        summarise=RecordedSummariser(entries={}), encoder=HashingEncoder(), boundary="topic"
    )
    replay(store, convo, probe=PROBE)
    assert sum(1 for w in store.maintenance() if w.reason == "boundary") == 9


def test_an_episodic_store_rejects_unknown_knobs() -> None:
    with pytest.raises(ConfigError, match="boundary must be"):
        EpisodicMemory(
            summarise=RecordedSummariser(entries={}), encoder=HashingEncoder(), boundary="vibes"
        )
    with pytest.raises(ConfigError, match="recency must be"):
        EpisodicMemory(
            summarise=RecordedSummariser(entries={}), encoder=HashingEncoder(), recency="vibes"
        )


# --- the graph store ----------------------------------------------------------


def test_the_memory_vocabulary_is_not_part_twelve_s() -> None:
    from fsllm.graph import PREDICATES

    assert not set(MEMORY_PREDICATES) & set(PREDICATES)


def test_a_relation_outside_the_vocabulary_is_refused() -> None:
    with pytest.raises(ConfigError, match="unknown relation"):
        Relation(subject="a", predicate="enjoys", obj="b", turn=0, sentence="a enjoys b.")


def test_relation_of_returns_none_rather_than_guessing() -> None:
    assert relation_of("what is the weather like") is None
    assert relation_of("which courier should we use") == "prefers"
    assert relation_of("what is the budget ceiling") == "budget_of"


def test_a_graph_answers_the_latest_edge_for_a_repeated_relation() -> None:
    convo = load_conversation(DATA / "conversation.json")
    store = GraphMemory(extract=load_relations(DATA / "relations.json"))
    replay(store, convo, probe=PROBE)
    answer = store.answer("Which courier should we switch to from now on?")
    assert answer is not None
    assert "Westbrook" in answer
    assert "Marlingford" not in answer


def test_a_graph_returns_nothing_for_a_relation_it_never_read() -> None:
    convo = load_conversation(DATA / "conversation.json")
    store = GraphMemory(extract=load_relations(DATA / "relations.json"))
    replay(store, convo, probe=PROBE)
    assert store.answer("What is the weather in Doncaster?") is None


def test_a_graph_makes_no_false_merge_on_this_conversation() -> None:
    convo = load_conversation(DATA / "conversation.json")
    store = GraphMemory(extract=load_relations(DATA / "relations.json"))
    replay(store, convo, probe=PROBE)
    surfaces = {r.subject for r in store.relations} | {r.obj for r in store.relations}
    assert len(store.resolution().entities) == len(surfaces)


def test_a_graph_store_pays_an_extraction_call_per_turn() -> None:
    convo = load_conversation(DATA / "conversation.json")
    store = GraphMemory(extract=load_relations(DATA / "relations.json"))
    trace = replay(store, convo, probe=PROBE)
    assert trace.write_calls == len(convo)


def test_a_relations_fixture_must_declare_itself(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"relations": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="authored"):
        load_relations(path)


def test_a_conflicts_fixture_must_declare_itself_and_hold_pairs(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"source": "authored", "conflicts": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="no conflicting pairs"):
        load_conflicts(path)


# --- odds and ends ------------------------------------------------------------


def test_tokens_of_never_returns_zero() -> None:
    assert tokens_of("") == 1
    assert tokens_of("x" * 400) == 100


def test_every_policy_satisfies_the_protocol() -> None:
    convo = load_conversation(DATA / "conversation.json")
    for policy in _arms(convo):
        assert isinstance(policy, Policy), policy.name


def test_the_default_system_prompt_is_short_because_it_is_all_prefix() -> None:
    assert len(DEFAULT_SYSTEM) < 120


def test_resetting_a_policy_clears_everything_it_learned() -> None:
    convo = load_conversation(DATA / "conversation.json")
    for policy in _arms(convo):
        replay(policy, convo, probe=PROBE)
        policy.reset()
        assert policy.maintenance() == ()
