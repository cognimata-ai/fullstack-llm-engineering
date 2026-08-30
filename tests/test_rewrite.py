"""Query resolution, fan-out, and the fixture that says how it was made."""

from __future__ import annotations

import json

import pytest

from fsllm.chunk import Chunk
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.rewrite import (
    HISTORY_TURNS,
    IdentityRewriter,
    MultiQueryRetriever,
    RecordedRewriter,
    Rewrite,
    Rewriter,
    history_key,
    load_rewrites,
)
from fsllm.types import Message, assistant, user


def chunk(name: str) -> Chunk:
    return Chunk(text=f"text of {name}", doc_id=name, start=0, end=10, ordinal=0)


A, B, C = (chunk(n) for n in "abc")


# --- the identity baseline ----------------------------------------------------


def test_the_identity_rewriter_changes_nothing() -> None:
    out = IdentityRewriter().rewrite("How long is the return window?")
    assert out.resolved == out.original
    assert out.variants == (out.original,)
    assert out.changed is False
    assert out.fanned is False
    assert out.source == "identity"


def test_the_identity_rewriter_satisfies_the_protocol() -> None:
    assert isinstance(IdentityRewriter(), Rewriter)


# --- keying -------------------------------------------------------------------


def test_the_key_is_the_user_turns_and_the_question() -> None:
    history = [user("How long is the return window?"), assistant("Thirty days.")]
    assert history_key("and for business?", history) == (
        "How long is the return window? | and for business?"
    )


def test_assistant_turns_are_not_keyed_on() -> None:
    """A fixture keyed on generated text changes when the model does."""
    with_reply = [user("first"), assistant("some answer")]
    without = [user("first")]
    assert history_key("q", with_reply) == history_key("q", without)


def test_only_the_recent_turns_are_keyed_on() -> None:
    history = [user(f"turn {n}") for n in range(HISTORY_TURNS + 3)]
    key = history_key("q", history)
    assert key.count("|") == HISTORY_TURNS
    assert "turn 0" not in key


def test_the_key_ignores_surrounding_whitespace() -> None:
    assert history_key("  q  ", [user(" first ")]) == history_key("q", [user("first")])


# --- the recorded rewriter ----------------------------------------------------


ENTRIES = {
    "and for business accounts?": (
        "How long do business accounts have to return an item?",
        (
            "How long do business accounts have to return an item?",
            "business account return window",
        ),
    )
}


def test_a_recorded_rewrite_replays() -> None:
    out = RecordedRewriter(dict(ENTRIES)).rewrite("and for business accounts?")
    assert out.resolved.startswith("How long do business accounts")
    assert len(out.variants) == 2
    assert out.changed is True
    assert out.fanned is True
    assert out.source == "authored"


def test_a_missing_entry_falls_through_to_the_baseline() -> None:
    """A missing rewrite must degrade to no rewrite, never to no retrieval."""
    rewriter = RecordedRewriter(dict(ENTRIES))
    out = rewriter.rewrite("something nobody wrote down")
    assert out.variants == ("something nobody wrote down",)
    assert out.source == "identity"
    assert rewriter.misses == 1


def test_fall_through_is_counted_so_a_run_can_report_it() -> None:
    rewriter = RecordedRewriter({})
    for question in ("a", "b", "c"):
        rewriter.rewrite(question)
    assert rewriter.misses == 3


def test_an_entry_with_no_variants_still_retrieves_for_the_resolved_question() -> None:
    rewriter = RecordedRewriter({"q": ("resolved q", ())})
    assert rewriter.rewrite("q").variants == ("resolved q",)


def test_a_recorded_rewrite_is_found_through_its_history(tmp_path) -> None:  # type: ignore[no-untyped-def]
    key = history_key("and for business?", [user("How long is the return window?")])
    rewriter = RecordedRewriter({key: ("business return window", ("business return window",))})
    assert rewriter.rewrite("and for business?").changed is False
    resolved = rewriter.rewrite("and for business?", [user("How long is the return window?")])
    assert resolved.resolved == "business return window"


# --- loading ------------------------------------------------------------------


def write(tmp_path, payload: dict[str, object]) -> object:  # type: ignore[no-untyped-def]
    path = tmp_path / "rewrites.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_file_that_does_not_say_how_it_was_made_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = write(tmp_path, {"rewrites": []})
    with pytest.raises(ConfigError, match="does not declare a `source`"):
        load_rewrites(path)  # type: ignore[arg-type]


def test_a_declared_file_loads_and_carries_its_source(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = write(
        tmp_path,
        {
            "source": "authored",
            "rewrites": [{"key": "q", "resolved": "r", "variants": ["r", "s"]}],
        },
    )
    rewriter = load_rewrites(path)  # type: ignore[arg-type]
    assert rewriter.source == "authored"
    assert rewriter.rewrite("q").variants == ("r", "s")


# --- the multi-query retriever ------------------------------------------------


class Arm:
    """A retriever that answers a fixed ranking per query."""

    def __init__(self, name: str, by_query: dict[str, list[Chunk]]) -> None:
        self.name = name
        self.by_query = by_query
        self.queries: list[str] = []

    def index(self, chunks: list[Chunk]) -> None:
        pass

    def search(self, query: str, k: int) -> list[Hit]:
        self.queries.append(query)
        found = self.by_query.get(query, [])
        return [Hit(c, 1.0 - n / 10, n) for n, c in enumerate(found)][:k]


def test_every_variant_is_retrieved_for() -> None:
    arm = Arm("x", {"one": [A], "two": [B]})
    retriever = MultiQueryRetriever(
        arms=(arm,), rewriter=RecordedRewriter({"q": ("one", ("one", "two"))})
    )
    retriever.index([A, B])
    assert {h.chunk.doc_id for h in retriever.search("q", 5)} == {"a", "b"}
    assert arm.queries == ["one", "two"]


def test_variants_and_arms_fuse_in_one_pass() -> None:
    """Two stages of fusion would damp a one-arm one-variant find twice."""
    left = Arm("x", {"one": [A, B]})
    right = Arm("y", {"one": [B, A]})
    retriever = MultiQueryRetriever(arms=(left, right))
    retriever.index([A, B])
    retriever.search("one", 5)
    assert {name for f in retriever.last_fused for name in f.ranks} == {"x#0", "y#0"}


def test_the_history_is_read_from_the_retriever() -> None:
    key = history_key("q", [user("earlier")])
    arm = Arm("x", {"resolved": [C]})
    retriever = MultiQueryRetriever(
        arms=(arm,), rewriter=RecordedRewriter({key: ("resolved", ("resolved",))})
    )
    retriever.index([C])
    assert retriever.search("q", 5) == []
    retriever.history = [Message("user", "earlier")]
    assert [h.chunk.doc_id for h in retriever.search("q", 5)] == ["c"]


def test_the_last_rewrite_is_available_for_reporting() -> None:
    retriever = MultiQueryRetriever(arms=(Arm("x", {"q": [A]}),))
    retriever.index([A])
    retriever.search("q", 1)
    assert retriever.last_rewrite is not None
    assert retriever.last_rewrite.original == "q"


def test_a_retriever_with_no_arms_is_an_error() -> None:
    with pytest.raises(ConfigError, match="at least one arm"):
        MultiQueryRetriever(arms=())


def test_the_name_says_which_rewriter_and_which_arms() -> None:
    retriever = MultiQueryRetriever(arms=(Arm("x", {}), Arm("y", {})))
    assert retriever.name == "multi(identity, rrf(x+y))"


def test_a_rewrite_record_is_a_plain_dataclass() -> None:
    out = Rewrite(
        original="and for business?",
        resolved="business return window",
        variants=("business return window",),
        source="authored",
    )
    assert out.changed is True
    assert out.fanned is False


def test_recasing_a_question_is_not_a_rewrite() -> None:
    """`changed` gates the reporting, so it must not fire on capitalisation."""
    out = Rewrite(original="how long?", resolved="How long? ", variants=(), source="authored")
    assert out.changed is False
