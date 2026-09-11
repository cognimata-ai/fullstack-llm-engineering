"""The grader for exercise 18. Red against `starter.py`, green against `solution.py`.

Every check takes its facts as arguments or reads a committed fixture. Nothing
here opens a socket, starts a subprocess or reads the real environment, which is
what makes a graded exercise reproducible on a laptop with no key.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    DIALECTS,
    PACKET_FIELDS,
    RECORD_FIELDS,
    Arm,
    Crossing,
    MemberRecord,
    Packet,
    Spec,
    cross,
    load_packets,
    tokens,
)

FULL = Packet(
    role="logistics",
    objective="Find the replacement lead time.",
    context=("SKU-0907 comes from Meridian Components.",),
    tools=("supplier",),
    constraints=("Quote working days.",),
    max_steps=4,
    max_usd=0.02,
    returns=("days",),
    depth=1,
)

BARE = Packet(role="policy", objective="Look into the refund backlog.")

PARENT_TOOLS = ("calculate", "lookup", "search", "supplier")


def stripped(packet: Packet) -> Packet:
    """Only the two fields a prose boundary has room for."""
    return Packet(role=packet.role, objective=packet.objective)


# --- group one: structural_loss -----------------------------------------------


def test_prose_has_no_slot_for_seven_of_the_nine(ex: ModuleType) -> None:
    assert set(ex.structural_loss("prose")) == set(PACKET_FIELDS) - {"role", "objective"}


def test_structural_loss_is_returned_in_field_order(ex: ModuleType) -> None:
    got = ex.structural_loss("prose")
    assert list(got) == [name for name in PACKET_FIELDS if name in set(got)]


def test_the_two_structured_dialects_have_a_slot_for_everything(ex: ModuleType) -> None:
    assert ex.structural_loss("labelled") == ()
    assert ex.structural_loss("json") == ()


def test_an_unknown_dialect_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError, match="dialect"):
        ex.structural_loss("yaml")


# --- group one: crossing_losses -----------------------------------------------


def test_an_identical_crossing_loses_nothing(ex: ModuleType) -> None:
    assert ex.crossing_losses(FULL, FULL) == ()


def test_an_unpopulated_field_is_never_a_loss(ex: ModuleType) -> None:
    """Otherwise an under-specified delegation scores as a lossless one."""
    assert ex.crossing_losses(BARE, BARE) == ()


def test_a_missing_field_is_reported_as_missing(ex: ModuleType) -> None:
    kinds = {(item.kind, item.where) for item in ex.crossing_losses(FULL, stripped(FULL))}
    assert ("field_missing", "context") in kinds
    assert ("field_missing", "tools") in kinds
    assert ("field_missing", "constraints") in kinds


def test_a_changed_field_is_reported_separately(ex: ModuleType) -> None:
    """A constraint that crossed as something else is worse than one that did not."""
    altered = Packet(role=FULL.role, objective="something else entirely")
    kinds = {(item.kind, item.where) for item in ex.crossing_losses(FULL, altered)}
    assert ("field_changed", "objective") in kinds


def test_a_shortened_list_is_flattened_not_missing(ex: ModuleType) -> None:
    sent = Packet(role="a", objective="b", context=("one", "two", "three"))
    got = Packet(role="a", objective="b", context=("one", "two"))
    assert [(i.kind, i.where) for i in ex.crossing_losses(sent, got)] == [
        ("list_flattened", "context")
    ]


def test_a_list_that_arrived_reordered_is_changed(ex: ModuleType) -> None:
    sent = Packet(role="a", objective="b", constraints=("one", "two"))
    got = Packet(role="a", objective="b", constraints=("two", "one"))
    assert [(i.kind, i.where) for i in ex.crossing_losses(sent, got)] == [
        ("field_changed", "constraints")
    ]


def test_one_loss_per_field_at_most(ex: ModuleType) -> None:
    sent = Packet(role="a", objective="b", context=("one", "two"))
    got = Packet(role="a", objective="b", context=("different",))
    found = ex.crossing_losses(sent, got)
    assert len(found) == 1


def test_a_dropped_bound_is_named_as_such(ex: ModuleType) -> None:
    where = {i.where for i in ex.crossing_losses(FULL, stripped(FULL)) if i.kind == "bound_dropped"}
    assert where == {"max_steps", "max_usd"}


def test_a_dropped_result_schema_is_named_as_such(ex: ModuleType) -> None:
    kinds = {(i.kind, i.where) for i in ex.crossing_losses(FULL, stripped(FULL))}
    assert ("schema_dropped", "returns") in kinds


def test_a_partly_dropped_result_schema_still_counts(ex: ModuleType) -> None:
    sent = Packet(role="a", objective="b", returns=("days", "source"))
    got = Packet(role="a", objective="b", returns=("days",))
    assert [(i.kind, i.where) for i in ex.crossing_losses(sent, got)] == [
        ("schema_dropped", "returns")
    ]


def test_a_dropped_depth_means_the_worker_may_spawn_freely(ex: ModuleType) -> None:
    kinds = {(i.kind, i.where) for i in ex.crossing_losses(FULL, stripped(FULL))}
    assert ("depth_dropped", "depth") in kinds


def test_losses_come_back_in_field_order(ex: ModuleType) -> None:
    order = [item.where for item in ex.crossing_losses(FULL, stripped(FULL))]
    assert order == sorted(order, key=PACKET_FIELDS.index)


def test_losses_are_stable_across_two_identical_calls(ex: ModuleType) -> None:
    once = ex.crossing_losses(FULL, stripped(FULL))
    twice = ex.crossing_losses(FULL, stripped(FULL))
    assert [i.describe() for i in once] == [i.describe() for i in twice]


# --- group one: survived and crossing_rate ------------------------------------


def test_survived_is_false_when_anything_was_lost(ex: ModuleType) -> None:
    assert not ex.survived(FULL, stripped(FULL))
    assert ex.survived(FULL, FULL)


def test_json_keeps_every_committed_packet_and_is_the_control(ex: ModuleType) -> None:
    for rows in load_packets().values():
        for _name, packet, _collision in rows:
            assert ex.survived(packet, cross(packet, "json"))


def test_prose_loses_every_committed_packet_that_carries_more_than_two_fields(
    ex: ModuleType,
) -> None:
    for rows in load_packets().values():
        for name, packet, _collision in rows:
            if set(packet.populated) - {"role", "objective"}:
                assert not ex.survived(packet, cross(packet, "prose")), name


def test_the_dialect_that_lost_nothing_is_the_one_with_nothing_to_lose(ex: ModuleType) -> None:
    """A role and an objective is the "look into this" delegation the source warns about."""
    bare = [
        packet
        for _n, packet, collision in load_packets()["authored"]
        if not collision and not set(packet.populated) - {"role", "objective"}
    ]
    assert bare, "the authored layer should carry one packet that collides with nothing"
    for packet in bare:
        assert ex.survived(packet, cross(packet, "prose"))


def test_crossing_rate_counts_kept_and_total(ex: ModuleType) -> None:
    rows = load_packets()["derived"]
    kept, total = ex.crossing_rate(rows, "json")
    assert (kept, total) == (len(rows), len(rows))


def test_crossing_rate_separates_the_layers(ex: ModuleType) -> None:
    """Two layers, never a blended rate: the derived layer is the happy path."""
    layers = load_packets()
    derived = ex.crossing_rate(layers["derived"], "labelled")
    authored = ex.crossing_rate(layers["authored"], "labelled")
    assert derived[0] == derived[1]
    assert authored[0] < authored[1]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_crossing_rate_never_exceeds_its_total(ex: ModuleType, dialect: str) -> None:
    for rows in load_packets().values():
        kept, total = ex.crossing_rate(rows, dialect)
        assert 0 <= kept <= total == len(rows)


# --- group one: tighter -------------------------------------------------------


def test_a_narrower_allowlist_is_tighter(ex: ModuleType) -> None:
    assert ex.tighter(FULL, PARENT_TOOLS)


def test_the_parents_whole_allowlist_is_not_tighter(ex: ModuleType) -> None:
    assert not ex.tighter(Packet(role="a", objective="b", tools=PARENT_TOOLS), PARENT_TOOLS)


def test_naming_no_tools_is_not_tighter(ex: ModuleType) -> None:
    """A worker with everything or nothing, and which one depends on the loop."""
    assert not ex.tighter(BARE, PARENT_TOOLS)


def test_a_tool_the_parent_does_not_have_is_not_tighter(ex: ModuleType) -> None:
    assert not ex.tighter(Packet(role="a", objective="b", tools=("shell",)), PARENT_TOOLS)


# --- group two: calls_for -----------------------------------------------------


def test_solo_is_one_loop(ex: ModuleType) -> None:
    assert ex.calls_for(Spec(kind="solo", max_steps=4)) == (1, 4)


def test_a_pipeline_runs_every_member_on_every_task(ex: ModuleType) -> None:
    assert ex.calls_for(Spec(kind="pipeline", workers=4, max_steps=4)) == (4, 16)


def test_a_blackboard_runs_every_member_every_round(ex: ModuleType) -> None:
    assert ex.calls_for(Spec(kind="blackboard", workers=4, max_steps=4, rounds=2)) == (8, 32)


def test_a_delegated_run_pays_for_its_supervisor(ex: ModuleType) -> None:
    assert ex.calls_for(Spec(kind="delegated", workers=4, max_steps=4, delegations=2)) == (2, 11)


def test_interpretation_calls_land_in_the_ceiling(ex: ModuleType) -> None:
    plain = ex.calls_for(Spec(kind="delegated", workers=4, delegations=3))
    reads = ex.calls_for(Spec(kind="delegated", workers=4, delegations=3, interprets=True))
    assert reads[1] == plain[1] + 3


def test_the_delegated_ceiling_moves_with_a_number_the_model_chose(ex: ModuleType) -> None:
    """Part 14's Plan-and-Solve finding, one level up: capping truncates the list."""
    two = ex.calls_for(Spec(kind="delegated", workers=4, delegations=2))
    four = ex.calls_for(Spec(kind="delegated", workers=4, delegations=4))
    assert four[1] > two[1]


def test_an_unknown_shape_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.calls_for(Spec(kind="swarm", workers=3))


# --- group two: prefixes_for and prompt_order ---------------------------------


def test_a_solo_agent_pays_one_prefix_whatever_it_does(ex: ModuleType) -> None:
    assert ex.prefixes_for(Spec(kind="solo", max_steps=99)) == 1


def test_a_team_pays_one_prefix_per_member(ex: ModuleType) -> None:
    assert ex.prefixes_for(Spec(kind="pipeline", workers=4)) == 4
    assert ex.prefixes_for(Spec(kind="blackboard", workers=4, rounds=3)) == 4


def test_a_supervisor_is_a_prefix_of_its_own(ex: ModuleType) -> None:
    assert ex.prefixes_for(Spec(kind="delegated", workers=4)) == 5


def test_every_shape_has_its_prompt_order_written_down(ex: ModuleType) -> None:
    assert ex.prompt_order(Spec(kind="solo")) == "O(n^2)"
    assert ex.prompt_order(Spec(kind="pipeline", workers=3)) == "O(m*n^2)"
    assert ex.prompt_order(Spec(kind="delegated", workers=3)) == "O(d^2 + d*n^2)"
    assert ex.prompt_order(Spec(kind="blackboard", workers=3)) == "O(r*p^2)"


def test_a_blackboards_prompt_is_quadratic_in_the_participants(ex: ModuleType) -> None:
    """Doubling the team quadruples the bill and the call count says it doubled."""
    assert "p^2" in ex.prompt_order(Spec(kind="blackboard", workers=8))


# --- group two: the tax -------------------------------------------------------


def crossing(
    *,
    context: tuple[str, ...] = (),
    report: str = "",
    returns: tuple[str, ...] = (),
    fields: tuple[str, ...] = (),
) -> Crossing:
    sent = Packet(role="w", objective="do it", context=context, returns=returns)
    return Crossing(member="w", sent=sent, received=sent, report=report, fields=fields)


def test_a_solo_agent_pays_no_tax_at_all(ex: ModuleType) -> None:
    """Zero by construction, not by measurement: the boundaries do not exist."""
    tax = ex.context_tax([], [])
    assert (tax.prefix, tax.restated, tax.reports, tax.interpretation) == (0, 0, 0, 0)
    assert tax.total == 0


def test_the_prefix_column_is_the_sum_it_was_given(ex: ModuleType) -> None:
    assert ex.context_tax([], [100, 250]).prefix == 350


def test_restated_context_is_counted_once_per_crossing(ex: ModuleType) -> None:
    facts = ("the customer is a reseller", "the order shipped on Tuesday")
    tax = ex.context_tax([crossing(context=facts)], [])
    assert tax.restated == tokens("\n".join(facts))


def test_a_workers_prose_is_counted_as_a_report(ex: ModuleType) -> None:
    tax = ex.context_tax([crossing(report="nine working days")], [])
    assert tax.reports == tokens("nine working days")


def test_prose_against_a_result_contract_is_charged_twice(ex: ModuleType) -> None:
    """Once as a report the supervisor reads, once as the call spent reading it."""
    tax = ex.context_tax([crossing(report="nine working days", returns=("days",))], [])
    assert tax.reports == tax.interpretation > 0


def test_a_structured_report_is_not_charged_interpretation(ex: ModuleType) -> None:
    tax = ex.context_tax(
        [crossing(report='{"days": "nine"}', returns=("days",), fields=("days",))], []
    )
    assert tax.interpretation == 0
    assert tax.reports > 0


def test_the_total_is_the_sum_of_the_four(ex: ModuleType) -> None:
    tax = ex.context_tax([crossing(context=("a fact",), report="an answer", returns=("x",))], [42])
    assert tax.total == tax.prefix + tax.restated + tax.reports + tax.interpretation


# --- group two: interpretation_calls -------------------------------------------


def test_prose_back_costs_a_call(ex: ModuleType) -> None:
    assert ex.interpretation_calls([crossing(report="nine", returns=("days",))]) == 1


def test_a_packet_that_asked_for_nothing_cannot_be_disappointed(ex: ModuleType) -> None:
    """Zero here means nothing was promised, not that the contract held."""
    assert ex.interpretation_calls([crossing(report="nine")]) == 0


def test_a_partial_result_still_costs_a_call(ex: ModuleType) -> None:
    rows = [crossing(report="{}", returns=("days", "source"), fields=("days",))]
    assert ex.interpretation_calls(rows) == 1


def test_a_complete_result_costs_nothing(ex: ModuleType) -> None:
    rows = [crossing(report="{}", returns=("days",), fields=("days", "extra"))]
    assert ex.interpretation_calls(rows) == 0


def test_interpretation_calls_counts_every_crossing(ex: ModuleType) -> None:
    rows = [crossing(report="a", returns=("x",)) for _ in range(5)]
    assert ex.interpretation_calls(rows) == 5


# --- group three: opaque and blame ---------------------------------------------


def member(name: str, **numbers: float) -> MemberRecord:
    return MemberRecord(name=name, numbers=dict(numbers))


def test_nothing_is_opaque_when_every_field_is_recorded(ex: ModuleType) -> None:
    full = member("one", **dict.fromkeys(RECORD_FIELDS, 0.0))
    assert ex.opaque([full]) == ()


def test_the_three_fields_no_runtime_carries_show_up_as_opaque(ex: ModuleType) -> None:
    """tool_errors, parse_errors and repeats -- absent from all seven, Part 17."""
    thin = member("one", steps=3.0, usage=120.0, cost_usd=0.01)
    missing = ex.opaque([thin])
    assert {"tool_errors", "parse_errors", "repeats"} <= set(missing)


def test_opaque_is_returned_in_field_order(ex: ModuleType) -> None:
    got = ex.opaque([member("one", steps=1.0)])
    assert list(got) == [name for name in RECORD_FIELDS if name in set(got)]


def test_a_field_any_member_records_is_not_opaque(ex: ModuleType) -> None:
    """A field moves out of opaque the moment somebody records it."""
    rows = [member("one", steps=1.0), member("two", repeats=4.0)]
    assert "repeats" not in ex.opaque(rows)
    assert "steps" not in ex.opaque(rows)


def test_blame_names_the_member_rather_than_returning_a_total(ex: ModuleType) -> None:
    rows = [member("boss", repeats=0.0), member("catalogue", repeats=3.0)]
    assert ex.blame(rows, threshold=2.0) == "catalogue"


def test_blame_returns_the_earliest_member_in_run_order(ex: ModuleType) -> None:
    """A supervisor re-delegating to a stuck worker lights up both."""
    rows = [member("boss", repeats=5.0), member("catalogue", repeats=9.0)]
    assert ex.blame(rows, threshold=2.0) == "boss"


def test_blame_is_empty_when_nothing_reached_the_threshold(ex: ModuleType) -> None:
    assert ex.blame([member("one", repeats=1.0)], threshold=2.0) == ""


def test_blame_fires_exactly_at_the_threshold(ex: ModuleType) -> None:
    assert ex.blame([member("one", repeats=2.0)], threshold=2.0) == "one"


def test_a_member_that_never_recorded_repeats_is_not_blamed(ex: ModuleType) -> None:
    assert ex.blame([member("one", steps=9.0)], threshold=1.0) == ""


# --- group four: comparable ----------------------------------------------------


SOLO = Arm(
    name="solo",
    tools=("calculate", "lookup"),
    bound="per-team",
    agents=1,
    passed=8,
    tasks=8,
    tokens=2876,
)
TEAM = Arm(
    name="delegated",
    tools=("calculate", "lookup"),
    bound="per-member",
    agents=3,
    passed=8,
    tasks=8,
    tokens=4687,
    lost_fields=0,
)


def test_matching_arms_are_comparable(ex: ModuleType) -> None:
    twin = Arm(name="other", tools=SOLO.tools, bound="per-team", agents=1, passed=7, tasks=8)
    assert ex.comparable(SOLO, twin) == ""


def test_different_tool_sets_are_refused(ex: ModuleType) -> None:
    thin = Arm(name="thin", tools=("lookup",), bound="per-team", agents=1, tasks=8)
    verdict = ex.comparable(SOLO, thin)
    assert "not two arms of one experiment" in verdict


def test_a_refusal_names_both_tool_sets(ex: ModuleType) -> None:
    thin = Arm(name="thin", tools=("lookup",), bound="per-team", agents=1, tasks=8)
    verdict = ex.comparable(SOLO, thin)
    assert "calculate" in verdict


def test_different_bounds_are_refused(ex: ModuleType) -> None:
    """ "The same bound" is ambiguous for a team, and the ambiguous reading flatters it."""
    verdict = ex.comparable(SOLO, TEAM)
    assert "per-member" in verdict
    assert "3x" in verdict


def test_the_tool_refusal_wins_when_both_apply(ex: ModuleType) -> None:
    """An arm that could not reach the tool was not competing at all."""
    both = Arm(name="thin", tools=("lookup",), bound="per-member", agents=3, tasks=8)
    assert "not two arms of one experiment" in ex.comparable(SOLO, both)


# --- group four: token_multiple and earns_keep ---------------------------------


def test_the_token_multiple_is_the_ratio(ex: ModuleType) -> None:
    assert ex.token_multiple(SOLO, TEAM) == pytest.approx(4687 / 2876)


def test_a_baseline_that_spent_nothing_gives_zero_rather_than_inf(ex: ModuleType) -> None:
    empty = Arm(name="solo", tools=SOLO.tools, agents=1, tasks=8, tokens=0)
    assert ex.token_multiple(empty, TEAM) == 0.0


def test_earns_keep_reports_the_accuracy_difference(ex: ModuleType) -> None:
    line = ex.earns_keep(SOLO, TEAM)
    assert "delegated vs solo:" in line
    assert "accuracy +0.000" in line


def test_earns_keep_reports_the_token_multiple(ex: ModuleType) -> None:
    assert f"{4687 / 2876:.2f}x the tokens" in ex.earns_keep(SOLO, TEAM)


def test_earns_keep_reports_the_agent_count(ex: ModuleType) -> None:
    assert "3 agents against 1" in ex.earns_keep(SOLO, TEAM)


def test_earns_keep_reports_the_packet_fields_lost(ex: ModuleType) -> None:
    lossy = Arm(
        name="prose-team",
        tools=SOLO.tools,
        bound="per-team",
        agents=3,
        passed=0,
        tasks=8,
        tokens=4000,
        lost_fields=63,
    )
    assert "63 packet field(s) lost" in ex.earns_keep(SOLO, lossy)


def test_earns_keep_attaches_the_caveat_rather_than_dropping_it(ex: ModuleType) -> None:
    """A multiple quoted without it is the number that makes the supervisor look good."""
    lines = ex.earns_keep(SOLO, TEAM).splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("  caveat: ")
    assert "per-member" in lines[1]


def test_earns_keep_is_one_line_when_the_arms_really_do_match(ex: ModuleType) -> None:
    twin = Arm(name="other", tools=SOLO.tools, bound="per-team", agents=1, passed=6, tasks=8)
    assert len(ex.earns_keep(SOLO, twin).splitlines()) == 1


def test_earns_keep_signs_a_real_accuracy_drop(ex: ModuleType) -> None:
    worse = Arm(name="prose", tools=SOLO.tools, bound="per-team", agents=3, passed=4, tasks=8)
    assert "accuracy -0.500" in ex.earns_keep(SOLO, worse)


# --- the whole thing, over the committed packets --------------------------------


def test_the_three_dialects_are_totally_ordered_on_the_committed_packets(
    ex: ModuleType,
) -> None:
    """Unlike Part 13's two text dialects, which lost disjoint cases.

    The reason is the one :func:`structural_loss` measures: those two framed one
    slot two ways, while these differ in how many slots they have at all.
    """
    layers = load_packets()
    rows = [row for layer in layers.values() for row in layer]
    rates = {dialect: ex.crossing_rate(rows, dialect)[0] for dialect in DIALECTS}
    assert rates["prose"] < rates["labelled"] < rates["json"]


def test_the_committed_packets_split_into_two_declared_layers(ex: ModuleType) -> None:
    layers = load_packets()
    assert set(layers) == {"derived", "authored"}
    for dialect in DIALECTS:
        for rows in layers.values():
            assert ex.crossing_rate(rows, dialect)[1] == len(rows)
