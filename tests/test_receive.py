"""The receiving end: transports, the event-stream grammar, receivers and the screen."""

from __future__ import annotations

import json

import pytest

from fsllm.receive import (
    CHECKS,
    DISPLAY_STATES,
    ENDINGS,
    ENDPOINTS,
    POLICIES,
    PRESETS,
    TRANSPORTS,
    ClientPolicy,
    Endpoint,
    Event,
    EventStreamParser,
    Receiver,
    bytewise,
    carries_conversation,
    damage,
    display,
    ending,
    kind_of,
    per_yield,
    reachable,
    rerender,
    split_at,
    to_frames,
)
from fsllm.serve import Frame, parse, replay

PAYLOADS = [
    {"sources": ["product-sku-0908"], "chunks_used": 3, "search_mode": "hybrid"},
    {"chunk": "It sells for "},
    {"chunk": "17.49 pounds — including VAT."},
    {"done": True, "answer": "It sells for 17.49 pounds — including VAT."},
]


def rendered(payloads: list[dict[str, object]], *, sep: str = "\n") -> list[str]:
    return ["data: " + json.dumps(p, ensure_ascii=False) + sep + sep for p in payloads]


def body_of(payloads: list[dict[str, object]], *, sep: str = "\n") -> bytes:
    return "".join(rendered(payloads, sep=sep)).encode("utf-8")


BODY = body_of(PAYLOADS)


# --- transports -------------------------------------------------------------------


def test_eventsource_is_blocked_from_the_audited_stream_three_ways() -> None:
    reach = reachable(TRANSPORTS["eventsource"], ENDPOINTS["jamwithai-stream"])
    assert reach.blocked_by == ("method", "body", "media-type")
    assert not reach.reads


def test_eventsource_cannot_read_an_endpoint_that_takes_a_conversation() -> None:
    reach = reachable(TRANSPORTS["eventsource"], ENDPOINTS["this-product"])
    assert reach.blocked_by == ("method", "body")


def test_a_fetch_reader_reads_every_endpoint() -> None:
    for endpoint in ENDPOINTS.values():
        assert reachable(TRANSPORTS["fetch-reader"], endpoint).reads


def test_named_events_connect_and_never_reach_onmessage() -> None:
    reach = reachable(TRANSPORTS["eventsource"], ENDPOINTS["sse-starlette-named"])
    assert reach.blocked_by == ()
    assert reach.silent == ("named-events",)
    assert not reach.reads


def test_the_media_type_is_compared_without_parameters() -> None:
    endpoint = Endpoint("x", "GET", "Text/Event-Stream; charset=utf-8", body=False)
    assert reachable(TRANSPORTS["eventsource"], endpoint).reads


def test_only_a_transport_with_a_body_carries_a_conversation() -> None:
    assert carries_conversation(TRANSPORTS["eventsource"]) is False
    assert carries_conversation(TRANSPORTS["fetch-reader"]) is True


def test_the_tables_are_read_only() -> None:
    with pytest.raises(TypeError):
        TRANSPORTS["eventsource"] = TRANSPORTS["fetch-reader"]  # type: ignore[index]
    with pytest.raises(TypeError):
        PRESETS["spec"] = PRESETS["naive"]  # type: ignore[index]


# --- the grammar ------------------------------------------------------------------


def parse_all(*reads: bytes) -> tuple[list[Event], bool]:
    parser = EventStreamParser()
    events: list[Event] = []
    for read in reads:
        events.extend(parser.feed(read))
    finished, discarded = parser.close()
    return [*events, *finished], discarded


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_all_three_line_endings_are_line_endings(eol: str) -> None:
    events, _ = parse_all(f"data: a{eol}data: b{eol}{eol}".encode())
    assert events == [Event(data="a\nb")]


def test_a_crlf_split_across_two_reads_is_one_line_end() -> None:
    events, _ = parse_all(b"data: a\r", b"\ndata: b\r\n\r\n")
    assert events == [Event(data="a\nb")]


def test_one_space_after_the_colon_is_stripped_and_no_more() -> None:
    events, _ = parse_all(b"data:  two\n\ndata:none\n\n")
    assert [e.data for e in events] == [" two", "none"]


def test_comments_are_ignored() -> None:
    events, _ = parse_all(b": ping\n\ndata: x\n: ping\n\n")
    assert events == [Event(data="x")]


def test_a_field_with_no_colon_has_an_empty_value() -> None:
    events, _ = parse_all(b"data\ndata\n\n")
    assert events == [Event(data="\n")]


def test_an_empty_data_field_still_dispatches() -> None:
    events, _ = parse_all(b"data:\n\n")
    assert events == [Event(data="")]


def test_an_event_with_no_data_does_not_dispatch_and_forgets_its_type() -> None:
    events, _ = parse_all(b"event: chunk\n\ndata: x\n\n")
    assert events == [Event(data="x", type="message")]


def test_the_event_type_and_last_id() -> None:
    events, _ = parse_all(b"id: 7\nevent: chunk\ndata: a\n\ndata: b\n\nid: bad\x00\ndata: c\n\n")
    assert [(e.type, e.last_id) for e in events] == [
        ("chunk", "7"),
        ("message", "7"),
        ("message", "7"),
    ]


def test_retry_accepts_ascii_digits_only() -> None:
    parser = EventStreamParser()
    parser.feed(b"retry: 1500\n\nretry: 2s\n\nretry: \xd9\xa3\n\n")
    assert parser.retry_ms == 1500


def test_one_leading_bom_is_stripped() -> None:
    events, _ = parse_all("\ufeffdata: x\n\n".encode())
    assert events == [Event(data="x")]
    events, _ = parse_all("\ufeff".encode(), "\ufeffdata: y\n\n".encode())
    assert events == []


def test_an_unterminated_event_is_discarded() -> None:
    events, discarded = parse_all(b'data: {"chunk": "a"}\n\ndata: {"chunk": "b"}')
    assert [e.data for e in events] == ['{"chunk": "a"}']
    assert discarded is True


def test_a_character_split_across_reads_is_decoded_whole() -> None:
    raw = "data: —\n\n".encode()
    cut = raw.index(b"\xe2") + 1
    events, _ = parse_all(raw[:cut], raw[cut:])
    assert events == [Event(data="—")]


# --- receivers ------------------------------------------------------------------------


def test_the_presets_break_one_buffer_at_a_time() -> None:
    switches = {name: (r.decode, r.carry, r.grammar) for name, r in PRESETS.items()}
    assert switches["naive"] == ("per-read", False, "split")
    assert switches["decoded"] == ("incremental", False, "split")
    assert switches["undecoded"] == ("per-read", True, "spec")
    assert switches["buffered"] == ("incremental", True, "split")
    assert switches["lines"] == ("incremental", True, "lines")
    assert switches["spec"] == ("incremental", True, "spec")
    assert PRESETS["eventsource"].unnamed_only


def test_every_receiver_passes_the_demo() -> None:
    """One read per yield, cut exactly between frames: what a local socket delivers."""
    for receiver in PRESETS.values():
        assert list(receiver.receive(per_yield(rendered(PAYLOADS))).payloads) == PAYLOADS


def test_every_receiver_agrees_with_the_body_in_one_read() -> None:
    for receiver in PRESETS.values():
        assert list(receiver.receive((BODY,)).payloads) == PAYLOADS


def test_the_buffered_receiver_on_one_read_is_part_29s_parse() -> None:
    whole = [dict(frame.data) for frame in parse(BODY.decode(), "sse")]
    assert list(PRESETS["buffered"].receive((BODY,)).payloads) == whole


def test_the_naive_receivers_are_damaged_and_the_carrying_ones_are_not() -> None:
    assert damage(PRESETS["naive"], BODY).rate > 0.5
    assert damage(PRESETS["decoded"], BODY).rate > 0.5
    for name in ("buffered", "lines", "spec", "eventsource"):
        assert damage(PRESETS[name], BODY).damaged == ()


def test_buffer_one_alone_damages_exactly_the_cuts_inside_a_character() -> None:
    interior: list[int] = []
    offset = 0
    for char in BODY.decode():
        width = len(char.encode())
        interior.extend(range(offset + 1, offset + width))
        offset += width
    result = damage(PRESETS["undecoded"], BODY)
    assert result.damaged == tuple(interior)
    assert len(interior) == 4
    assert result.cuts == len(BODY) - 1


def test_damage_can_be_measured_against_the_grammar() -> None:
    crlf = body_of(PAYLOADS, sep="\r\n")
    assert damage(PRESETS["buffered"], crlf).damaged == ()
    assert len(damage(PRESETS["buffered"], crlf, against=PAYLOADS).damaged) == len(crlf) - 1


def test_a_trickle_starves_a_reader_that_does_not_carry() -> None:
    assert PRESETS["naive"].receive(bytewise(BODY)).frames == ()
    assert list(PRESETS["spec"].receive(bytewise(BODY)).payloads) == PAYLOADS


def test_part_29s_parse_reads_nothing_from_a_crlf_server() -> None:
    crlf = body_of(PAYLOADS, sep="\r\n")
    assert parse(crlf.decode(), "sse") == ()
    assert PRESETS["buffered"].receive((crlf,)).frames == ()
    assert list(PRESETS["lines"].receive((crlf,)).payloads) == PAYLOADS
    assert list(PRESETS["spec"].receive((crlf,)).payloads) == PAYLOADS


def test_multi_line_data_is_joined_only_by_the_grammar() -> None:
    raw = b"data: line one\ndata: line two\n\n"
    assert PRESETS["spec"].receive((raw,)).events == (Event(data="line one\nline two"),)
    assert PRESETS["buffered"].receive((raw,)).events == (Event(data="line one\ndata: line two"),)
    assert [e.data for e in PRESETS["lines"].receive((raw,)).events] == ["line one", "line two"]


def test_splitlines_has_line_ends_the_grammar_does_not() -> None:
    raw = ("data: " + json.dumps({"chunk": "a\u2028b"}, ensure_ascii=False) + "\n\n").encode()
    lines = PRESETS["lines"].receive((raw,))
    assert lines.frames == ()
    assert lines.dropped == 1
    assert list(PRESETS["spec"].receive((raw,)).payloads) == [{"chunk": "a\u2028b"}]


def test_an_eventsource_handler_never_hears_a_named_event() -> None:
    raw = b'event: chunk\ndata: {"chunk": "x"}\n\n'
    assert PRESETS["eventsource"].receive((raw,)).frames == ()
    assert list(PRESETS["spec"].receive((raw,)).payloads) == [{"chunk": "x"}]


def test_an_unterminated_event_is_kept_by_a_forgiving_reader_and_dropped_by_the_grammar() -> None:
    raw = b'data: {"chunk": "a"}\n\ndata: {"chunk": "b"}'
    buffered = PRESETS["buffered"].receive((raw,))
    spec = PRESETS["spec"].receive((raw,))
    assert (len(buffered.frames), buffered.unterminated) == (2, "kept")
    assert (len(spec.frames), spec.unterminated) == (1, "discarded")


def test_a_receiver_rejects_unknown_switches() -> None:
    with pytest.raises(ValueError, match="decode"):
        Receiver("x", decode="lazy")
    with pytest.raises(ValueError, match="grammar"):
        Receiver("x", grammar="regex")


def test_split_at_ignores_cuts_outside_the_body_and_repeats() -> None:
    assert split_at(b"abcdef", [3, 0, 6, 3, 99, 1]) == (b"a", b"bc", b"def")
    assert split_at(b"abc", []) == (b"abc",)


def test_to_frames_counts_what_is_not_an_object() -> None:
    frames, dropped = to_frames([Event("[1, 2]"), Event("not json"), Event('{"chunk": "x"}')])
    assert dropped == 2
    assert frames == (Frame("chunk", {"chunk": "x"}),)


@pytest.mark.parametrize(
    "payload",
    [
        {"error": "x", "done": True},
        {"done": True, "sources": []},
        {"chunk": "a"},
        {"sources": ["a"]},
        {"answer": "x"},
        {"done": False, "chunk": "b"},
    ],
)
def test_kind_of_agrees_with_part_29s_parse(payload: dict[str, object]) -> None:
    parsed = parse("data: " + json.dumps(payload) + "\n\n", "sse")
    assert kind_of(payload) == parsed[0].kind


# --- how it ended ---------------------------------------------------------------------


def test_the_endings() -> None:
    chunk = Frame("chunk", {"chunk": "a"})
    assert ENDINGS == ("complete", "errored", "cut", "silent")
    assert ending([chunk, Frame("done", {"done": True})], clean_eof=True).kind == "complete"
    assert ending([chunk, Frame("error", {"error": "x"})], clean_eof=False).kind == "errored"
    assert ending([chunk], clean_eof=False).kind == "cut"
    silent = ending([chunk], clean_eof=True)
    assert silent.kind == "silent"
    assert silent.decidable is False


def test_the_first_terminal_frame_wins() -> None:
    frames = [Frame("error", {"error": "x"}), Frame("done", {"done": True})]
    assert ending(frames, clean_eof=True).kind == "errored"


# --- the screen ---------------------------------------------------------------------


NO_RESULTS = [
    Frame("done", {"answer": "No relevant information found.", "sources": [], "done": True})
]


def test_the_published_client_swallows_its_own_servers_no_results_frame() -> None:
    shown = display(NO_RESULTS, POLICIES["jamwithai-gradio"])
    assert shown.state == "unchanged"
    assert shown.updates == 0
    assert shown.lost == ((0, "done"),)
    assert shown.looks_finished is False


def test_asking_the_terminal_question_first_shows_the_reply() -> None:
    shown = display(NO_RESULTS, POLICIES["this-product"])
    assert shown.state == "complete"
    assert shown.text == "No relevant information found."
    assert shown.lost == ()


def test_an_error_replaces_the_partial_answer_or_keeps_it() -> None:
    frames = [Frame("chunk", {"chunk": "It sells "}), Frame("error", {"error": "search down"})]
    published = display(frames, POLICIES["jamwithai-gradio"])
    ours = display(frames, POLICIES["this-product"])
    assert (published.text, published.erased) == ("Error: search down", "It sells ")
    assert (ours.text, ours.erased, ours.state) == ("It sells ", "", "errored")


def test_a_cut_stream_looks_finished_unless_the_client_waits_for_done() -> None:
    frames = [Frame("chunk", {"chunk": "It sells "})]
    assert display(frames, POLICIES["jamwithai-gradio"]).looks_finished is True
    assert display(frames, POLICIES["this-product"]).looks_finished is False
    assert display(frames, POLICIES["this-product"]).state == "partial"


def test_the_done_answer_repairs_the_cached_whitespace_replay() -> None:
    answer = "Two things:\n  - the lead time\n  - the certification"
    frames = [Frame("chunk", {"chunk": piece}) for piece in replay(answer)]
    frames.append(Frame("done", {"done": True, "answer": answer}))
    assert display(frames, POLICIES["jamwithai-gradio"]).text == answer
    ignoring = ClientPolicy("ignores-answer", done_answer=False)
    assert display(frames, ignoring).text == "".join(replay(answer))


def test_metadata_records_the_sources() -> None:
    frames = [Frame("metadata", {"sources": ["a", "b"]}), Frame("done", {"done": True})]
    assert display(frames, POLICIES["this-product"]).sources == ("a", "b")


def test_a_policy_must_ask_every_question_once() -> None:
    assert sorted(CHECKS) == sorted(POLICIES["this-product"].order)
    with pytest.raises(ValueError, match="permutation"):
        ClientPolicy("x", order=("error", "done", "chunk"))
    with pytest.raises(ValueError):
        ClientPolicy("x", metadata_test="keys")
    with pytest.raises(ValueError):
        ClientPolicy("x", on_error="ignore")
    assert set(DISPLAY_STATES) >= {display(NO_RESULTS, p).state for p in POLICIES.values()}


# --- re-rendering -------------------------------------------------------------------


@pytest.mark.parametrize(("n", "c", "footer"), [(1, 5, 0), (10, 2, 5), (40, 7, 120)])
def test_rerendering_the_whole_answer_is_quadratic(n: int, c: int, footer: int) -> None:
    chunks = ["x" * c] * n
    full = rerender(chunks, mode="full", footer_chars=footer)
    delta = rerender(chunks, mode="delta", footer_chars=footer)
    assert full.sent_chars == c * n * (n + 1) // 2 + n * footer
    assert delta.sent_chars == c * n + footer
    assert full.answer_chars == delta.answer_chars == c * n


def test_rerender_edges() -> None:
    assert rerender([], mode="delta", footer_chars=10).sent_chars == 0
    assert rerender([], mode="full").overhead == 0.0
    with pytest.raises(ValueError, match="mode"):
        rerender(["a"], mode="diff")
