"""Tests for :mod:`fsllm.mcp` -- the protocol, in both revisions."""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsllm.mcp import (
    CAPABILITIES_KEY,
    ENVELOPES,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    NO_CACHE,
    PARSE_ERROR,
    RESOURCE_NOT_FOUND_2025,
    REVISIONS,
    UNSUPPORTED_PROTOCOL_VERSION,
    V2025,
    V2026,
    VERSION_KEY,
    CacheHint,
    Client,
    InProcess,
    Notification,
    Request,
    Response,
    RpcError,
    Server,
    ToolEntry,
    classify_rpc,
    decode,
    desynchronised,
    encode,
    envelope_of,
    exchange,
    handshake_frames,
    is_error_result,
    preamble,
    round_trip,
    wire_bytes,
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "goal_id": {"type": "integer", "description": "The goal."},
        "steps": {"type": "array", "items": {"type": "string"}, "description": "The steps."},
    },
    "required": ["goal_id", "steps"],
    "additionalProperties": False,
}


def plan(args: Any) -> Any:
    if not isinstance(args.get("goal_id"), int):
        raise ValueError("goal_id must be an integer")
    return {"goal_id": args["goal_id"], "step_ids": list(range(len(args.get("steps", []))))}


def tools() -> list[ToolEntry]:
    return [
        ToolEntry("plan_steps", "Break a goal into steps.", SCHEMA, handler=plan),
        ToolEntry(
            "show_todos", "List the board.", {"type": "object", "properties": {}}, lambda a: []
        ),
    ]


def server(revision: str = V2026, **kw: Any) -> Server:
    return Server("probe", tools(), revision=revision, resources={"notes://a": "hello"}, **kw)


CALLS = [
    ("tools/list", {}),
    ("tools/call", {"name": "plan_steps", "arguments": {"goal_id": 1, "steps": ["a"]}}),
]


# -- revisions -------------------------------------------------------------


def test_both_revisions_are_modelled() -> None:
    assert REVISIONS == (V2025, V2026)
    assert set(ENVELOPES) == set(REVISIONS)


def test_an_unmodelled_revision_raises_rather_than_guessing() -> None:
    # Falling back to the newest would be guessing which protocol a peer
    # speaks, which is the mistake the revision axis exists to prevent.
    with pytest.raises(KeyError):
        envelope_of("2019-01-01")


def test_the_two_envelopes_differ_in_seven_fields() -> None:
    assert ENVELOPES[V2025].differences(ENVELOPES[V2026]) == (
        "handshake",
        "meta_required",
        "session_id",
        "discover",
        "result_type",
        "cache_hints",
        "missing_resource",
    )


def test_only_the_new_revision_is_stateless() -> None:
    assert not ENVELOPES[V2025].stateless
    assert ENVELOPES[V2026].stateless


def test_the_handshake_goes_from_two_frames_to_none() -> None:
    assert handshake_frames(V2025) == 2
    assert handshake_frames(V2026) == 0
    assert preamble(V2025) == 2 and preamble(V2026) == 0


def test_the_missing_resource_code_changed_between_revisions() -> None:
    # SEP-2164. The one difference that is silent rather than loud.
    assert ENVELOPES[V2025].missing_resource == RESOURCE_NOT_FOUND_2025
    assert ENVELOPES[V2026].missing_resource == INVALID_PARAMS


# -- frames ----------------------------------------------------------------


def test_a_request_round_trips_unchanged() -> None:
    frame = Request(7, "tools/call", {"name": "x", "arguments": {"a": [1, 2], "b": {"c": None}}})
    assert round_trip(frame) == frame


def test_a_notification_has_no_id_and_survives_the_wire() -> None:
    frame = Notification("notifications/message", {"level": "info"})
    assert "id" not in json.loads(encode(frame))
    assert round_trip(frame) == frame


def test_an_error_response_round_trips_with_its_data() -> None:
    frame = Response(1, None, RpcError(INVALID_PARAMS, "bad", {"where": "goal_id"}))
    assert round_trip(frame) == frame


def test_a_frame_with_both_result_and_error_is_refused() -> None:
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}, "error": {"code": -1}})
    with pytest.raises(ValueError, match="never both"):
        decode(line)


def test_a_frame_without_the_version_marker_is_refused() -> None:
    with pytest.raises(ValueError, match="jsonrpc"):
        decode(json.dumps({"id": 1, "method": "tools/list"}))


def test_a_boolean_id_is_refused() -> None:
    # `isinstance(True, int)` is True, so a naive check admits it.
    with pytest.raises(ValueError, match="id must be"):
        decode(json.dumps({"jsonrpc": "2.0", "id": True, "method": "tools/list"}))


def test_encoding_is_one_line_per_frame() -> None:
    line = encode(Request(1, "tools/list", {}))
    assert line.endswith("\n") and line.count("\n") == 1


def test_wire_bytes_counts_every_frame() -> None:
    frames = [Request(1, "tools/list", {}), Notification("n")]
    assert wire_bytes(frames) == sum(len(encode(f).encode()) for f in frames)


# -- fault classification --------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (UNSUPPORTED_PROTOCOL_VERSION, "protocol"),
        (METHOD_NOT_FOUND, "permanent"),
        (RESOURCE_NOT_FOUND_2025, "permanent"),
        (INVALID_PARAMS, "caller"),
        (INVALID_REQUEST, "caller"),
        (PARSE_ERROR, "caller"),
        (INTERNAL_ERROR, "transient"),
    ],
)
def test_each_code_lands_in_its_class(code: int, expected: str) -> None:
    assert classify_rpc(RpcError(code, "x")) == expected


def test_an_unrecognised_code_is_unknown_and_therefore_not_retried() -> None:
    assert classify_rpc(RpcError(-31000, "who knows")) == "unknown"


# -- the server ------------------------------------------------------------


def test_a_stateless_server_answers_without_any_handshake() -> None:
    ex = exchange(Client(V2026), server(), CALLS)
    assert ex.ok and ex.preamble == 0


def test_a_stateless_server_requires_meta_on_every_request() -> None:
    transport = InProcess(server())
    back = transport.send(Request(1, "tools/list", {}))
    assert isinstance(back[0], Response) and back[0].error is not None
    assert back[0].error.code == INVALID_PARAMS


def test_a_stateless_server_rejects_a_version_it_does_not_speak() -> None:
    transport = InProcess(server())
    meta = {VERSION_KEY: "2019-01-01", CAPABILITIES_KEY: {}}
    back = transport.send(Request(1, "tools/list", {"_meta": meta}))
    assert isinstance(back[0], Response) and back[0].error is not None
    assert classify_rpc(back[0].error) == "protocol"


def test_a_stateless_server_refuses_initialize_as_a_protocol_error() -> None:
    # And not as a missing `_meta`, which is true and useless: what arrived is
    # a client from a different year, and the answer should say so.
    transport = InProcess(server())
    back = transport.send(Request(1, "initialize", {"protocolVersion": V2025}))
    assert isinstance(back[0], Response) and back[0].error is not None
    assert back[0].error.code == UNSUPPORTED_PROTOCOL_VERSION


def test_a_session_server_refuses_a_call_before_the_handshake() -> None:
    transport = InProcess(server(V2025))
    back = transport.send(Request(1, "tools/list", {}))
    assert isinstance(back[0], Response) and back[0].error is not None
    assert back[0].error.code == INVALID_REQUEST


def test_a_notification_produces_no_frame_at_all() -> None:
    assert server().handle(Notification("notifications/initialized")) is None


def test_an_unknown_method_is_a_permanent_fault() -> None:
    ex = exchange(Client(V2026), server(), [("tools/nope", {})])
    assert ex.faults == ("permanent",)


def test_a_stateless_result_carries_result_type_and_server_identity() -> None:
    ex = exchange(Client(V2026), server(), [("tools/list", {})])
    result = ex.responses[0].result or {}
    assert result["resultType"] == "complete"
    assert "_meta" in result


def test_a_session_result_carries_neither() -> None:
    ex = exchange(Client(V2025), server(V2025), [("tools/list", {})])
    assert "resultType" not in (ex.responses[0].result or {})


def test_only_the_new_revision_publishes_cache_hints() -> None:
    old = exchange(Client(V2025), server(V2025, cache=CacheHint(60_000, "public")), CALLS)
    new = exchange(Client(V2026), server(cache=CacheHint(60_000, "public")), CALLS)
    assert "ttlMs" not in (old.responses[0].result or {})
    assert (new.responses[0].result or {})["ttlMs"] == 60_000


def test_discover_exists_only_on_the_new_revision() -> None:
    assert exchange(Client(V2026), server(), [("server/discover", {})]).ok
    assert exchange(Client(V2025), server(V2025), [("server/discover", {})]).faults == (
        "permanent",
    )


def test_a_missing_resource_uses_each_revisions_own_code() -> None:
    new = exchange(Client(V2026), server(), [("resources/read", {"uri": "notes://gone"})])
    old = exchange(Client(V2025), server(V2025), [("resources/read", {"uri": "notes://gone"})])
    assert new.responses[0].error is not None
    assert old.responses[0].error is not None
    assert new.responses[0].error.code == INVALID_PARAMS
    assert old.responses[0].error.code == RESOURCE_NOT_FOUND_2025


# -- the two failure channels ----------------------------------------------


def test_a_tool_that_raises_is_a_successful_frame() -> None:
    ex = exchange(
        Client(V2026), server(), [("tools/call", {"name": "plan_steps", "arguments": {}})]
    )
    assert ex.ok  # the frame succeeded
    assert is_error_result(ex.responses[0])  # the tool did not


def test_an_unknown_tool_and_a_raising_tool_are_the_same_shape() -> None:
    # The finding. A missing tool can never be fixed by a retry and a bad
    # argument sometimes can, and the protocol reports both as one boolean.
    missing, raised = exchange(
        Client(V2026),
        server(),
        [
            ("tools/call", {"name": "nope", "arguments": {}}),
            ("tools/call", {"name": "plan_steps", "arguments": {}}),
        ],
    ).responses
    assert missing.ok == raised.ok
    assert is_error_result(missing) == is_error_result(raised)
    assert set(missing.result or {}) == set(raised.result or {})


def test_a_successful_call_carries_structured_content() -> None:
    ex = exchange(Client(V2026), server(), CALLS)
    assert (ex.responses[1].result or {})["structuredContent"] == {
        "goal_id": 1,
        "step_ids": [0],
    }


# -- the cross-revision matrix ---------------------------------------------


def test_an_old_client_is_refused_loudly_at_the_handshake() -> None:
    ex = exchange(Client(V2025), server(V2026), CALLS)
    assert not ex.ok
    assert ex.refused_at == "handshake"
    assert ex.faults[0] == "protocol"


def test_a_new_client_meeting_a_strict_old_server_is_refused_at_the_call() -> None:
    ex = exchange(Client(V2026), server(V2025, strict=True), CALLS)
    assert ex.refused_at == "call"


def test_a_new_client_meeting_a_lax_old_server_succeeds_without_agreeing() -> None:
    # The silent cell. `_meta` is an extension point, so an unknown key is not
    # an error: the client announces 2026-07-28, nobody reads it, and the call
    # works. One direction fails safely; the other succeeds unsafely.
    ex = exchange(Client(V2026), server(V2025, strict=False), CALLS)
    assert ex.ok and ex.refused_at == ""


def test_same_revision_pairings_always_work() -> None:
    for revision in REVISIONS:
        assert exchange(Client(revision), server(revision), CALLS).ok


def test_describe_names_where_a_pairing_refused() -> None:
    assert "handshake" in exchange(Client(V2025), server(V2026), CALLS).describe()


# -- correlation -----------------------------------------------------------


def test_a_correlating_client_sets_aside_an_interleaved_notification() -> None:
    chatter = {0: [Notification("notifications/message", {"level": "info"})]}
    client = Client(V2026)
    transport = InProcess(server(), chatter)
    response = client.call(transport, "tools/list", {})
    assert response.ok and response.id == 1
    assert len(client.pending) == 1


def test_a_client_that_ignores_the_id_returns_the_notification_instead() -> None:
    chatter = {0: [Notification("notifications/message", {"level": "info"})]}
    client = Client(V2026, correlate=False)
    transport = InProcess(server(), chatter)
    response = client.call(transport, "tools/list", {})
    # Well formed, carries no error, and `result.get("tools", [])` is empty.
    assert response.ok and (response.result or {}).get("tools", []) == []


def test_desynchronisation_costs_an_answer_and_correlation_costs_nothing() -> None:
    chatter = {0: [Notification("notifications/message", {})]}
    correlated, naive = desynchronised(server(), [("tools/list", {}), ("tools/list", {})], chatter)
    assert correlated == 0
    assert naive > 0


# -- transport and accounting ----------------------------------------------


def test_the_in_process_transport_still_serialises_every_frame() -> None:
    # A transport that skips encoding cannot show a serialisation bug, which
    # is most of what a process boundary has to offer.
    transport = InProcess(server())
    client = Client(V2026)
    transport.send(client.build("tools/list", {}))
    assert all(isinstance(f, Request | Response | Notification) for f in transport.sent)
    assert json.loads(encode(transport.sent[0]))["method"] == "tools/list"


def test_a_stateless_conversation_is_smaller_than_a_session_one() -> None:
    old = exchange(Client(V2025), server(V2025), CALLS)
    new = exchange(Client(V2026), server(), CALLS)
    assert old.preamble == 2 and new.preamble == 0
    assert len(old.frames) > len(new.frames)


def test_the_server_records_every_method_it_was_asked_for() -> None:
    peer = server()
    exchange(Client(V2026), peer, CALLS)
    assert peer.seen == ["tools/list", "tools/call"]


def test_sorting_tools_is_what_makes_a_prefix_reproducible() -> None:
    def names(peer: Server) -> list[str]:
        ex = exchange(Client(V2026), peer, [("tools/list", {})])
        return [t["name"] for t in (ex.responses[0].result or {})["tools"]]

    assert names(server()) == sorted(names(server(sort_tools=False)))


def test_no_cache_is_the_specifications_safe_default() -> None:
    assert NO_CACHE.ttl_ms == 0 and NO_CACHE.scope == "private"
    assert not NO_CACHE.cacheable
    assert CacheHint(60_000, "public").cacheable
