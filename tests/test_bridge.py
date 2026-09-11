"""Tests for :mod:`fsllm.bridge` -- the boundaries either side of the wire.

The last section runs against the **real** ``mcp`` SDK. It is an optional extra
that CI installs, for the same reason ``tests/test_lg.py`` installs
``langgraph``: a conformance check that skips in CI is a claim, not a check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fsllm.bridge import (
    ADAPTERS,
    STAGES,
    TOOL_RESULT_FIELDS,
    Observation,
    Prefix,
    adapt,
    available,
    blind_spot,
    cache_value,
    carriage,
    conformance,
    crossing,
    dropped_over_wire,
    faithfulness,
    load_observations,
    observe,
    prefix_of,
    save_observations,
    sdk_version,
    to_contract,
    to_published,
    wire_survives,
)
from fsllm.contract import Contract, Param
from fsllm.mcp import V2026, CacheHint, Server, ToolEntry

DATA20 = Path(__file__).resolve().parents[1] / "parts" / "part-20-mcp-protocol" / "data"

AUTHORED = Contract(
    name="plan_steps",
    description="Break a goal into an ordered checklist of steps on the board.",
    params=(
        Param("goal_id", "integer", None, "The id of the goal to break down.", True),
        Param(
            "steps", "array", "string", "Short descriptions of the steps to take, in order.", True
        ),
    ),
    closed=True,
)

# What the reference SDK published for that function, from `contracts.json`.
SDK_PUBLISHED: dict[str, Any] = {
    "name": "plan_steps",
    "description": (
        "Break a goal into an ordered checklist of steps on the board.\n\n"
        "    Args:\n        goal_id: The id of the goal to break down.\n"
        "        steps: Short descriptions of the steps to take, in order.\n\n"
        "    Returns:\n        The goal id and the ids of the steps created.\n    "
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "goal_id": {"title": "Goal Id", "type": "integer"},
            "steps": {"items": {"type": "string"}, "title": "Steps", "type": "array"},
        },
        "required": ["goal_id", "steps"],
        "title": "plan_stepsArguments",
    },
}


def our_server(**kw: Any) -> Server:
    entry = ToolEntry(
        AUTHORED.name,
        AUTHORED.description,
        to_published(AUTHORED)["inputSchema"],
        handler=lambda a: {"ok": True},
    )
    other = ToolEntry("show_todos", "List the board.", {"type": "object", "properties": {}})
    order = [other, entry] if kw.pop("reversed_registration", False) else [entry, other]
    return Server("probe", order, revision=V2026, **kw)


# -- the shared record type -------------------------------------------------


def test_the_three_stages_are_named_in_crossing_order() -> None:
    assert STAGES == ("derive", "transport", "adapt")


def test_an_authored_contract_survives_our_own_modelling() -> None:
    assert to_contract(to_published(AUTHORED), runtime="authored") == AUTHORED


def test_a_title_is_not_read_as_a_description() -> None:
    # Pydantic gives every argument a title made from its own name. Counting
    # that as documentation scores an undocumented tool as a documented one.
    got = to_contract(SDK_PUBLISHED)
    assert got.param("goal_id") is not None
    assert got.param("goal_id").description == ""  # type: ignore[union-attr]


def test_the_wire_keeps_what_the_server_published() -> None:
    assert wire_survives(SDK_PUBLISHED)
    assert wire_survives(to_published(AUTHORED))


def test_the_keys_we_cannot_model_are_reported_rather_than_ignored() -> None:
    # SEP-2106 lifts inputSchema to full JSON Schema 2020-12, so `oneOf` and
    # `$ref` are legal on the wire and have no slot in `Contract`.
    assert dropped_over_wire(SDK_PUBLISHED) == ("title",)
    rich = {"inputSchema": {"type": "object", "properties": {"a": {"oneOf": [], "enum": []}}}}
    assert dropped_over_wire(rich) == ("enum", "oneOf")


# -- the adapters -----------------------------------------------------------


def test_there_are_three_dialects_and_passthrough_changes_nothing() -> None:
    assert set(ADAPTERS) == {"passthrough", "trimmed", "rebuilt"}
    block = adapt(SDK_PUBLISHED, "passthrough")
    assert block["parameters"] == SDK_PUBLISHED["inputSchema"]


def test_an_unknown_dialect_raises() -> None:
    with pytest.raises(KeyError):
        adapt(SDK_PUBLISHED, "wishful")


def test_trimming_cuts_the_leaked_docstring_back_to_the_summary() -> None:
    block = adapt(SDK_PUBLISHED, "trimmed")
    assert block["description"] == AUTHORED.description
    assert "Args:" not in block["description"]


def test_the_rebuilding_dialect_destroys_the_element_type() -> None:
    # A provider function schema requires `items` on an array, so what comes
    # out is not vaguer -- it is invalid.
    steps = adapt(SDK_PUBLISHED, "rebuilt")["parameters"]["properties"]["steps"]
    assert steps["type"] == "array" and "items" not in steps


def test_the_rebuilding_dialect_closes_a_schema_the_server_left_open() -> None:
    assert "additionalProperties" not in SDK_PUBLISHED["inputSchema"]
    assert adapt(SDK_PUBLISHED, "rebuilt")["parameters"]["additionalProperties"] is False


def test_the_rebuilding_dialect_manufactures_a_description_from_the_name() -> None:
    props = adapt(SDK_PUBLISHED, "rebuilt")["parameters"]["properties"]
    assert props["goal_id"]["description"] == "Goal Id"


def test_a_parameter_with_no_title_at_all_still_gets_one_invented() -> None:
    bare = {"name": "t", "description": "d", "inputSchema": {"properties": {"user_id": {}}}}
    props = adapt(bare, "rebuilt")["parameters"]["properties"]
    assert props["user_id"]["description"] == "User Id"


# -- presence against faithfulness ------------------------------------------


def test_faithfulness_and_fidelity_share_a_denominator() -> None:
    got = crossing(AUTHORED, SDK_PUBLISHED, "passthrough")
    assert got.faithful.total == got.delivered.total


def test_presence_scores_the_worst_adapter_highest() -> None:
    # The reason `faithfulness` exists. An instrument that prefers the adapter
    # which rebuilds every parameter from scratch is not strict, it is broken.
    scored = {d: crossing(AUTHORED, SDK_PUBLISHED, d) for d in ADAPTERS}
    assert scored["rebuilt"].delivered.kept > scored["passthrough"].delivered.kept
    assert scored["rebuilt"].unfaithful > scored["trimmed"].unfaithful


def test_trimming_is_the_only_dialect_that_invents_nothing() -> None:
    assert crossing(AUTHORED, SDK_PUBLISHED, "trimmed").invented == ()
    assert crossing(AUTHORED, SDK_PUBLISHED, "rebuilt").invented != ()


def test_a_leaked_docstring_counts_as_present_and_unfaithful() -> None:
    got = crossing(AUTHORED, SDK_PUBLISHED, "passthrough")
    assert got.invented == ()  # nothing was made up
    assert got.unfaithful == 1  # and the description is still not what was written


def test_an_invention_is_measured_against_the_server_not_the_author() -> None:
    # A description the author wrote and the server dropped is a loss; the
    # client putting a different one back is an invention. Scored against the
    # author alone the two cancel and the round trip looks clean.
    claims = crossing(AUTHORED, SDK_PUBLISHED, "rebuilt").invented
    assert any("manufactured from the parameter name" in c for c in claims)
    assert any("the author wrote" in c for c in claims)


def test_an_adapter_stage_cost_never_goes_negative() -> None:
    for dialect in ADAPTERS:
        assert crossing(AUTHORED, SDK_PUBLISHED, dialect).adapter_cost >= 0


def test_faithfulness_is_perfect_when_nothing_changed() -> None:
    published = to_published(AUTHORED)
    assert faithfulness(AUTHORED, to_contract(published)).rate == 1.0


def test_describe_reports_both_numbers_and_the_inventions() -> None:
    text = crossing(AUTHORED, SDK_PUBLISHED, "rebuilt").describe()
    assert "present" in text and "faithful" in text and "invented" in text


# -- what a process boundary carries ---------------------------------------


def test_every_tool_result_field_has_a_carriage_row() -> None:
    assert tuple(row.field for row in carriage()) == TOOL_RESULT_FIELDS


def test_two_fields_are_absent_and_one_arrives_only_as_prose() -> None:
    kinds = {row.field: row.kind for row in carriage()}
    assert kinds["error"] == "prose"
    assert [f for f, k in kinds.items() if k == "none"] == ["truncated", "elapsed_s"]


def test_the_blind_spot_names_instruments_rather_than_features() -> None:
    reported = blind_spot()
    assert any("classify_fault" in item for item in reported)
    assert any("truncated" in item for item in reported)


# -- the prefix -------------------------------------------------------------


def test_a_prefix_is_stable_in_one_process_and_unstable_in_a_fleet() -> None:
    # The failure statelessness creates: no session means no sticky routing,
    # so consecutive calls are expected to reach different instances.
    one = prefix_of(our_server(sort_tools=False))
    two = prefix_of(
        our_server(sort_tools=False), our_server(sort_tools=False, reversed_registration=True)
    )
    assert one.stable and not two.stable


def test_sorting_makes_two_instances_agree() -> None:
    both = prefix_of(our_server(), our_server(reversed_registration=True))
    assert both.stable


def test_the_server_states_whether_its_prefix_may_be_cached() -> None:
    assert not prefix_of(our_server()).hint.cacheable  # the safe default
    hinted = prefix_of(our_server(cache=CacheHint(60_000, "public")))
    assert hinted.hint.cacheable and hinted.cacheable


def test_caching_a_stable_permitted_prefix_pays() -> None:
    good = Prefix(1000, True, CacheHint(60_000, "public"))
    assert cache_value(good, 10) < 1.0


def test_caching_an_unstable_prefix_costs_more_than_not_caching() -> None:
    # Part 13's 1.24x, at a process boundary: everything written, nothing read.
    bad = Prefix(1000, False, CacheHint(60_000, "public"))
    assert cache_value(bad, 10) > 1.0


def test_a_forbidden_prefix_is_simply_full_price() -> None:
    assert cache_value(Prefix(1000, True, CacheHint(0, "private")), 10) == 1.0


def test_cache_value_refuses_a_meaningless_call_count() -> None:
    with pytest.raises(ValueError, match="positive"):
        cache_value(Prefix(1, True, CacheHint(60_000, "public")), 0)


# -- observations and conformance -------------------------------------------


def test_scenarios_are_data_and_four_of_the_nine_are_refusals() -> None:
    raw = json.loads((DATA20 / "scenarios.json").read_text())["scenarios"]
    assert len(raw) == 9
    assert sum(1 for s in raw if "meta" in s or "nope" in str(s)) >= 3


def test_observing_our_server_answers_every_scenario() -> None:
    raw = json.loads((DATA20 / "scenarios.json").read_text())["scenarios"]
    rows = observe(raw, server=our_server())
    assert len(rows) == len(raw)
    assert all(r.outcome for r in rows)


def test_a_broken_envelope_scenario_actually_sends_a_broken_envelope() -> None:
    rows = {
        r.scenario: r
        for r in observe(
            [
                {"name": "no_meta", "method": "tools/list", "params": {}, "meta": False},
                {"name": "stale", "method": "tools/list", "params": {}, "meta": "2019-01-01"},
                {"name": "fine", "method": "tools/list", "params": {}},
            ],
            server=our_server(),
        )
    }
    assert rows["no_meta"].outcome == "error:-32602"
    assert rows["stale"].outcome == "error:-32022"
    assert rows["fine"].outcome == "ok"


def test_observations_round_trip_through_a_file(tmp_path: Path) -> None:
    rows = (Observation("fsllm", "1", "b", "ok", ("x",)), Observation("mcp", "2", "a", "error:-1"))
    target = tmp_path / "obs.json"
    save_observations(target, rows, note="n")
    assert set(load_observations(target)) == set(rows)


def test_a_recording_is_written_in_a_stable_order(tmp_path: Path) -> None:
    rows = [Observation("mcp", "2", "z", "ok"), Observation("fsllm", "1", "a", "ok")]
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    save_observations(first, rows)
    save_observations(second, list(reversed(rows)))
    assert first.read_text() == second.read_text()


def test_conformance_publishes_disagreements_rather_than_a_rate() -> None:
    ours = [Observation("fsllm", "", "a", "ok", ("x",)), Observation("fsllm", "", "b", "ok")]
    theirs = [Observation("mcp", "", "a", "ok", ("x", "y")), Observation("mcp", "", "b", "ok")]
    report = conformance(ours, theirs)
    assert report.scenarios == 2 and report.agreed == 1
    assert report.disagreements[0][0] == "a"
    assert "ours" in report.describe()


def test_a_scenario_one_side_skipped_is_not_counted_as_agreement() -> None:
    ours = [Observation("fsllm", "", "a", "ok"), Observation("fsllm", "", "b", "ok")]
    theirs = [Observation("mcp", "", "a", "ok")]
    assert conformance(ours, theirs).scenarios == 1


# -- against the real SDK ---------------------------------------------------


def test_the_recorded_sdk_contracts_match_what_the_fixture_claims() -> None:
    raw = json.loads((DATA20 / "contracts.json").read_text())
    names = {t["name"] for t in raw["tools"]}
    assert names == {"show_todos", "plan_steps", "complete_task"}
    assert all("additionalProperties" not in t["inputSchema"] for t in raw["tools"])


def test_our_server_agrees_with_the_recorded_sdk_on_every_scenario() -> None:
    # Offline: the recording stands in, so this runs with no extra installed.
    raw = json.loads((DATA20 / "scenarios.json").read_text())["scenarios"]
    report = conformance(
        observe(raw, server=_fixture_server()), load_observations(DATA20 / "observations.json")
    )
    assert report.rate == 1.0, report.describe()


@pytest.mark.skipif(not available(), reason="the `mcp` extra is not installed")
def test_the_installed_sdk_still_speaks_the_revision_we_implement() -> None:
    # The live half of the bargain. A release that moves these semantics fails
    # the build instead of quietly invalidating the chapter.
    import mcp.types as types

    assert types.LATEST_PROTOCOL_VERSION == V2026
    assert types.UNSUPPORTED_PROTOCOL_VERSION == -32022
    assert types.PROTOCOL_VERSION_META_KEY == "io.modelcontextprotocol/protocolVersion"
    assert sdk_version() != ""


def _fixture_server() -> Server:
    """The three probe tools, as this part's own generator builds them."""
    raw = json.loads((DATA20 / "tools.json").read_text())["tools"]
    contracts = [Contract.from_json(t) for t in raw]

    def handler(name: str) -> Any:
        def run(args: Any) -> Any:
            if name == "show_todos":
                return []
            if name == "plan_steps":
                if not isinstance(args.get("goal_id"), int):
                    raise ValueError("goal_id must be an integer")
                return {
                    "goal_id": args["goal_id"],
                    "step_ids": list(range(len(args.get("steps", [])))),
                }
            return {"task_id": args.get("task_id"), "status": "done"}

        return run

    tools = [
        ToolEntry(c.name, c.description, to_published(c)["inputSchema"], handler=handler(c.name))
        for c in contracts
    ]
    return Server("probe", tools, revision=V2026)
