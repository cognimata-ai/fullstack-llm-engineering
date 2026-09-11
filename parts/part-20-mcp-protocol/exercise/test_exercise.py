"""Grader for Exercise 20 -- the same server, from three altitudes.

Every check takes the facts it needs as arguments or reads a committed fixture.
No network, no subprocess, no ``mcp`` package, and nothing here consults the
real environment -- which for this exercise is not a constraint so much as the
subject: a protocol is a published document, so what it requires and what it
refuses are decidable from the frames.
"""

from __future__ import annotations

import json
from types import ModuleType
from typing import Any

import pytest
from fixtures import (
    CAPABILITIES_KEY,
    CLIENT_INFO_KEY,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    MISSING_RESOURCE,
    PARSE_ERROR,
    REBUILT_TOOL,
    TOY_TOOLS,
    UNSUPPORTED_PROTOCOL_VERSION,
    V2025,
    V2026,
    VERSION_KEY,
    Param,
    Tool,
    authored_tools,
    sdk_published,
    to_tool,
)


def authored(name: str) -> Tool:
    return next(t for t in authored_tools() if t.name == name)


def published(name: str) -> dict[str, Any]:
    return next(t for t in sdk_published() if t["name"] == name)


# ===========================================================================
# Altitude one -- the frame
# ===========================================================================


def test_a_request_always_carries_the_jsonrpc_version(ex: ModuleType) -> None:
    for revision in (V2025, V2026):
        frame = ex.build_request(revision, 1, "tools/list", {})
        assert frame["jsonrpc"] == "2.0"
        assert frame["id"] == 1
        assert frame["method"] == "tools/list"


def test_a_stateless_request_announces_its_protocol_version(ex: ModuleType) -> None:
    meta = ex.build_request(V2026, 1, "tools/list", {})["params"]["_meta"]
    assert meta[VERSION_KEY] == V2026


def test_a_stateless_request_announces_capabilities_and_identity(ex: ModuleType) -> None:
    meta = ex.build_request(V2026, 1, "tools/list", {}, "probe")["params"]["_meta"]
    assert meta[CAPABILITIES_KEY] == {}
    assert meta[CLIENT_INFO_KEY] == {"name": "probe", "version": "1.0.0"}


def test_a_session_request_carries_no_meta_at_all(ex: ModuleType) -> None:
    # The version was announced once, at the handshake.
    assert "_meta" not in ex.build_request(V2025, 1, "tools/list", {})["params"]


def test_the_callers_params_are_kept_alongside_the_envelope(ex: ModuleType) -> None:
    frame = ex.build_request(V2026, 2, "tools/call", {"name": "echo", "arguments": {"text": "x"}})
    assert frame["params"]["name"] == "echo"
    assert frame["params"]["arguments"] == {"text": "x"}


def test_building_a_request_does_not_mutate_what_it_was_given(ex: ModuleType) -> None:
    params: dict[str, Any] = {"name": "echo"}
    ex.build_request(V2026, 1, "tools/call", params)
    assert params == {"name": "echo"}


def test_a_request_is_json_serialisable(ex: ModuleType) -> None:
    assert json.loads(json.dumps(ex.build_request(V2026, 1, "tools/list", {})))


def test_the_session_revision_needs_two_frames_first(ex: ModuleType) -> None:
    frames = ex.handshake_frames(V2025)
    assert len(frames) == 2
    assert frames[0]["method"] == "initialize"
    assert frames[1]["method"] == "notifications/initialized"


def test_the_initialize_request_announces_the_version_in_its_params(ex: ModuleType) -> None:
    assert ex.handshake_frames(V2025)[0]["params"]["protocolVersion"] == V2025


def test_the_initialized_notification_has_no_id(ex: ModuleType) -> None:
    # Nothing answers it, which is exactly why a client counting lines is
    # already miscounting before anything visibly goes wrong.
    assert "id" not in ex.handshake_frames(V2025)[1]


def test_the_stateless_revision_needs_no_frames_first(ex: ModuleType) -> None:
    assert ex.handshake_frames(V2026) == ()


def test_a_response_with_the_waiting_id_matches(ex: ModuleType) -> None:
    line = json.dumps({"jsonrpc": "2.0", "id": 3, "result": {"tools": []}})
    answer = ex.read_line(line, 3)
    assert answer.matched
    assert answer.result == {"tools": []}
    assert answer.problem is None


def test_a_notification_never_matches(ex: ModuleType) -> None:
    # The rule. A server may log at any moment and a log line answers nothing.
    line = json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
    assert not ex.read_line(line, 3).matched


def test_a_response_to_someone_elses_request_never_matches(ex: ModuleType) -> None:
    line = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {}})
    assert not ex.read_line(line, 3).matched


def test_a_line_that_is_not_json_never_matches(ex: ModuleType) -> None:
    assert not ex.read_line("server starting...", 1).matched


def test_an_error_response_is_matched_and_classified(ex: ModuleType) -> None:
    line = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "error": {"code": INVALID_PARAMS, "message": "bad"}}
    )
    answer = ex.read_line(line, 1)
    assert answer.matched
    assert answer.problem is not None
    assert answer.problem.code == INVALID_PARAMS
    assert answer.fault == "caller"
    assert answer.result is None


def test_the_notification_does_not_become_an_empty_result(ex: ModuleType) -> None:
    # The failure this whole altitude exists to prevent: a client that returns
    # the notification's `result` sees {}, reports "no tools", raises nothing.
    line = json.dumps({"jsonrpc": "2.0", "method": "notifications/message"})
    answer = ex.read_line(line, 1)
    assert not answer.matched
    assert answer.result in (None, {}) and not answer.matched


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (UNSUPPORTED_PROTOCOL_VERSION, "protocol"),
        (METHOD_NOT_FOUND, "permanent"),
        (MISSING_RESOURCE[V2025], "permanent"),
        (INVALID_PARAMS, "caller"),
        (INVALID_REQUEST, "caller"),
        (PARSE_ERROR, "caller"),
        (INTERNAL_ERROR, "transient"),
    ],
)
def test_each_code_lands_in_its_class(ex: ModuleType, code: int, expected: str) -> None:
    assert ex.classify_fault(code) == expected


def test_an_unrecognised_code_is_unknown(ex: ModuleType) -> None:
    assert ex.classify_fault(-31999) == "unknown"


def test_a_version_disagreement_is_not_a_caller_error(ex: ModuleType) -> None:
    # Repairing the arguments cannot help; the fix is a different client.
    assert ex.classify_fault(UNSUPPORTED_PROTOCOL_VERSION) != "caller"


# ===========================================================================
# Altitude two -- the server
# ===========================================================================


def stateless(method: str = "tools/list", **meta: Any) -> dict[str, Any]:
    block = {VERSION_KEY: V2026, CAPABILITIES_KEY: {}}
    block.update(meta)
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": {"_meta": block}}


def test_a_well_formed_stateless_request_is_accepted(ex: ModuleType) -> None:
    assert ex.check_envelope(V2026, stateless(), False) is None


def test_a_stateless_request_with_no_meta_is_refused(ex: ModuleType) -> None:
    bad = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    problem = ex.check_envelope(V2026, bad, False)
    assert problem is not None and problem.code == INVALID_PARAMS


def test_a_stateless_request_with_no_version_is_refused(ex: ModuleType) -> None:
    bad = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {}}}
    problem = ex.check_envelope(V2026, bad, False)
    assert problem is not None and problem.code == INVALID_PARAMS


def test_a_stateless_request_with_no_capabilities_is_refused(ex: ModuleType) -> None:
    bad = {"jsonrpc": "2.0", "id": 1, "method": "x", "params": {"_meta": {VERSION_KEY: V2026}}}
    problem = ex.check_envelope(V2026, bad, False)
    assert problem is not None and problem.code == INVALID_PARAMS


def test_a_version_this_server_does_not_speak_is_a_protocol_error(ex: ModuleType) -> None:
    problem = ex.check_envelope(V2026, stateless(**{VERSION_KEY: "2019-01-01"}), False)
    assert problem is not None
    assert problem.code == UNSUPPORTED_PROTOCOL_VERSION
    assert ex.classify_fault(problem.code) == "protocol"


def test_initialize_at_a_stateless_server_names_the_disagreement(ex: ModuleType) -> None:
    # And does not merely report a missing `_meta`. Both are true; only one
    # tells the reader a client from a different year has arrived.
    old = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": V2025}}
    problem = ex.check_envelope(V2026, old, False)
    assert problem is not None
    assert problem.code == UNSUPPORTED_PROTOCOL_VERSION


def test_a_session_server_refuses_work_before_the_handshake(ex: ModuleType) -> None:
    early = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    problem = ex.check_envelope(V2025, early, False)
    assert problem is not None and problem.code == INVALID_REQUEST


def test_a_session_server_always_allows_its_own_handshake(ex: ModuleType) -> None:
    for method in ("initialize", "notifications/initialized"):
        frame = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {}}
        assert ex.check_envelope(V2025, frame, False) is None


def test_a_session_server_accepts_work_once_initialized(ex: ModuleType) -> None:
    late = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    assert ex.check_envelope(V2025, late, True) is None


def test_a_session_server_ignores_meta_entirely(ex: ModuleType) -> None:
    # The silent cross-revision cell: a 2026 client's envelope is an unknown
    # key, an unknown key is not an error, and nobody reads the version.
    assert ex.check_envelope(V2025, stateless(), True) is None


def test_a_tool_that_works_returns_its_value_as_text(ex: ModuleType) -> None:
    result = ex.answer_tools_call(TOY_TOOLS, {"text": "hi"}, "echo")
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"]) == {"text": "hi"}


def test_a_result_content_block_is_typed_text(ex: ModuleType) -> None:
    result = ex.answer_tools_call(TOY_TOOLS, {"text": "hi"}, "echo")
    assert result["content"][0]["type"] == "text"


def test_a_tool_that_raises_is_still_a_successful_result(ex: ModuleType) -> None:
    result = ex.answer_tools_call(TOY_TOOLS, {"a": 1, "b": 0}, "divide")
    assert result["isError"] is True
    assert "division by zero" in result["content"][0]["text"]


def test_an_unknown_tool_is_reported_by_name(ex: ModuleType) -> None:
    result = ex.answer_tools_call(TOY_TOOLS, {}, "nope")
    assert result["isError"] is True
    assert result["content"][0]["text"] == "Unknown tool: nope"


def test_an_unknown_tool_and_a_raising_tool_are_the_same_shape(ex: ModuleType) -> None:
    # The finding. One can never be fixed by a retry and the other sometimes
    # can, and the protocol reports both as one boolean.
    missing = ex.answer_tools_call(TOY_TOOLS, {}, "nope")
    raised = ex.answer_tools_call(TOY_TOOLS, {"a": 1, "b": 0}, "divide")
    assert set(missing) == set(raised)
    assert missing["isError"] == raised["isError"] is True


def test_a_frame_error_is_the_frame_channel(ex: ModuleType) -> None:
    response = {"jsonrpc": "2.0", "id": 1, "error": {"code": INTERNAL_ERROR, "message": "boom"}}
    assert ex.failure_channel(response) == "frame"


def test_an_is_error_result_is_the_tool_channel(ex: ModuleType) -> None:
    response = {"jsonrpc": "2.0", "id": 1, "result": {"content": [], "isError": True}}
    assert ex.failure_channel(response) == "tool"


def test_a_successful_call_has_no_failure_channel(ex: ModuleType) -> None:
    response = {"jsonrpc": "2.0", "id": 1, "result": {"content": [], "isError": False}}
    assert ex.failure_channel(response) == ""


def test_a_transient_frame_error_is_worth_retrying(ex: ModuleType) -> None:
    response = {"jsonrpc": "2.0", "id": 1, "error": {"code": INTERNAL_ERROR, "message": "boom"}}
    assert ex.retryable(response) is True


def test_a_caller_error_is_not_worth_retrying(ex: ModuleType) -> None:
    # A different request would work. That is Part 04's repair, not a retry.
    response = {"jsonrpc": "2.0", "id": 1, "error": {"code": INVALID_PARAMS, "message": "bad"}}
    assert ex.retryable(response) is False


def test_a_protocol_error_is_not_worth_retrying(ex: ModuleType) -> None:
    response = {"jsonrpc": "2.0", "id": 1, "error": {"code": UNSUPPORTED_PROTOCOL_VERSION}}
    assert ex.retryable(response) is False


def test_a_tool_failure_is_never_retryable_from_the_response_alone(ex: ModuleType) -> None:
    # Not a simplification. Telling an unknown tool from a bad argument means
    # matching substrings against a sentence written for a human.
    response = {"jsonrpc": "2.0", "id": 1, "result": {"content": [], "isError": True}}
    assert ex.retryable(response) is False


def test_a_success_is_not_retryable(ex: ModuleType) -> None:
    assert ex.retryable({"jsonrpc": "2.0", "id": 1, "result": {"isError": False}}) is False


# ===========================================================================
# Altitude three -- the adapter
# ===========================================================================


def test_a_tool_block_keeps_the_servers_schema_untouched(ex: ModuleType) -> None:
    tool = published("plan_steps")
    assert ex.to_tool_block(tool)["parameters"] == tool["inputSchema"]


def test_a_tool_block_trims_the_leaked_docstring(ex: ModuleType) -> None:
    # The one edit worth making: the server put an `Args:` block in the field
    # a provider renders as "when to use this tool".
    block = ex.to_tool_block(published("plan_steps"))
    assert "Args:" not in block["description"]
    assert block["description"] == authored("plan_steps").description


def test_a_tool_block_keeps_the_name(ex: ModuleType) -> None:
    assert ex.to_tool_block(published("show_todos"))["name"] == "show_todos"


def test_a_lossless_block_keeps_the_element_type(ex: ModuleType) -> None:
    block = ex.to_tool_block(published("plan_steps"))
    assert block["parameters"]["properties"]["steps"]["items"] == {"type": "string"}


def test_nothing_authored_is_dropped_by_a_lossless_adapter(ex: ModuleType) -> None:
    tool = published("plan_steps")
    delivered = to_tool(
        {
            "name": tool["name"],
            "description": tool["description"],
            "inputSchema": tool["inputSchema"],
        }
    )
    # The server already dropped the argument descriptions and the closedness;
    # what matters here is that the adapter adds nothing to that list.
    assert "items:steps" not in ex.dropped(authored("plan_steps"), delivered)


def test_a_missing_element_type_is_reported(ex: ModuleType) -> None:
    delivered = to_tool(
        {"name": "plan_steps", "description": "d", "inputSchema": REBUILT_TOOL["parameters"]}
    )
    assert "items:steps" in ex.dropped(authored("plan_steps"), delivered)


def test_a_missing_parameter_is_reported_once_and_not_four_times(ex: ModuleType) -> None:
    delivered = Tool("plan_steps", "d", (Param("goal_id", "integer", None, "The id.", True),))
    lost = ex.dropped(authored("plan_steps"), delivered)
    assert "param:steps" in lost
    assert "type:steps" not in lost


def test_a_dropped_tool_description_is_reported(ex: ModuleType) -> None:
    assert "description:" in ex.dropped(authored("show_todos"), Tool("show_todos", ""))


def test_a_schema_that_stopped_being_closed_is_reported(ex: ModuleType) -> None:
    author = authored("plan_steps")
    assert author.closed
    assert "closed:" in ex.dropped(author, Tool(author.name, author.description, author.params))


def test_losses_are_sorted_so_two_runs_agree(ex: ModuleType) -> None:
    delivered = Tool("plan_steps", "")
    lost = ex.dropped(authored("plan_steps"), delivered)
    assert list(lost) == sorted(lost)


def test_a_manufactured_description_is_an_invention(ex: ModuleType) -> None:
    served = to_tool(published("plan_steps"))
    delivered = to_tool(
        {"name": "plan_steps", "description": "d", "inputSchema": REBUILT_TOOL["parameters"]}
    )
    made_up = ex.invented(served, delivered)
    assert "description:goal_id" in made_up
    assert "description:steps" in made_up


def test_closing_a_schema_the_server_left_open_is_an_invention(ex: ModuleType) -> None:
    served = to_tool(published("plan_steps"))
    assert not served.closed
    delivered = to_tool(
        {"name": "plan_steps", "description": "d", "inputSchema": REBUILT_TOOL["parameters"]}
    )
    assert "closed:" in ex.invented(served, delivered)


def test_a_faithful_adapter_invents_nothing(ex: ModuleType) -> None:
    served = to_tool(published("plan_steps"))
    assert ex.invented(served, served) == ()


def test_inventions_are_measured_against_the_server_not_the_author(ex: ModuleType) -> None:
    # A description the author wrote and the server dropped is a loss; the
    # client putting a different one back is an invention. Against the author
    # alone the two cancel and the crossing looks clean.
    served = Tool("t", "d", (Param("a", "string", None, "", True),))
    delivered = Tool("t", "d", (Param("a", "string", None, "A", True),), closed=False)
    assert ex.invented(served, delivered) == ("description:a",)


def test_a_crossing_counts_every_claim_the_author_made(ex: ModuleType) -> None:
    author = authored("plan_steps")
    got = ex.crossing(author, to_tool(published("plan_steps")), to_tool(published("plan_steps")))
    # description + closed + per param (exists, type, description, required)
    # + one items on `steps`.
    assert got.total == 11


def test_a_perfect_crossing_scores_everything(ex: ModuleType) -> None:
    author = authored("plan_steps")
    got = ex.crossing(author, author, author)
    assert got.faithful == got.total
    assert got.rate == 1.0
    assert got.dropped == () and got.invented == ()


def test_a_manufactured_description_does_not_count_as_faithful(ex: ModuleType) -> None:
    # The whole reason this function scores equality rather than presence.
    author = authored("plan_steps")
    served = to_tool(published("plan_steps"))
    rebuilt = to_tool(
        {"name": "plan_steps", "description": "d", "inputSchema": REBUILT_TOOL["parameters"]}
    )
    got = ex.crossing(author, served, rebuilt)
    assert got.faithful < got.total
    assert "description:goal_id" in got.invented


def test_the_rebuilding_adapter_is_not_more_faithful_than_the_lossless_one(
    ex: ModuleType,
) -> None:
    # An instrument that prefers the adapter which rebuilds every parameter
    # from scratch is not strict, it is broken. This is the check that says so.
    author = authored("plan_steps")
    served = to_tool(published("plan_steps"))
    block = ex.to_tool_block(published("plan_steps"))
    lossless = to_tool(
        {
            "name": block["name"],
            "description": block["description"],
            "inputSchema": block["parameters"],
        }
    )
    rebuilt = to_tool(
        {"name": "plan_steps", "description": "d", "inputSchema": REBUILT_TOOL["parameters"]}
    )
    assert (
        ex.crossing(author, served, rebuilt).faithful
        <= ex.crossing(author, served, lossless).faithful
    )


def test_a_crossing_carries_both_lists(ex: ModuleType) -> None:
    author = authored("plan_steps")
    served = to_tool(published("plan_steps"))
    rebuilt = to_tool(
        {"name": "plan_steps", "description": "d", "inputSchema": REBUILT_TOOL["parameters"]}
    )
    got = ex.crossing(author, served, rebuilt)
    assert got.dropped == ex.dropped(author, rebuilt)
    assert got.invented == ex.invented(served, rebuilt)


def test_a_tool_with_no_claims_has_a_rate_of_one(ex: ModuleType) -> None:
    bare = Tool("bare", "")
    assert ex.crossing(bare, bare, bare).rate == 1.0


def test_every_authored_tool_crosses_without_raising(ex: ModuleType) -> None:
    for author in authored_tools():
        served = to_tool(published(author.name))
        got = ex.crossing(author, served, served)
        assert 0.0 <= got.rate <= 1.0
