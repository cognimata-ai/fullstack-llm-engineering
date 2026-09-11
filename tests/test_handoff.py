"""What a delegation packet loses on its way across, and what it does not."""

from __future__ import annotations

import json

import pytest

from fsllm.contract import Param
from fsllm.errors import ConfigError
from fsllm.handoff import (
    DIALECTS,
    PACKET_FIELDS,
    Packet,
    Report,
    classify_return,
    fidelity,
    losses,
    needs_interpreting,
    parse,
    promised,
    render,
    round_trip,
    structural,
    survives,
    tighter,
    with_context,
)

FULL = Packet(
    role="logistics",
    objective="Find the replacement lead time.",
    context=("SKU-0907 comes from Meridian Components.",),
    tools=("supplier",),
    constraints=("Quote working days.",),
    max_steps=4,
    max_usd=0.02,
    returns=(Param("days", "string", description="the lead time"),),
    depth=1,
)

BARE = Packet(role="policy", objective="Look into the refund backlog.")


# --- the packet itself --------------------------------------------------------


def test_a_packet_needs_a_role_and_an_objective() -> None:
    with pytest.raises(ConfigError, match="role"):
        Packet(role="", objective="do the thing")
    with pytest.raises(ConfigError, match="look into this"):
        Packet(role="worker", objective="")


def test_populated_counts_what_was_sent_not_what_the_type_has_room_for() -> None:
    assert FULL.populated == PACKET_FIELDS
    assert BARE.populated == ("role", "objective")


def test_the_result_contract_is_a_contract() -> None:
    """Literal reuse: Part 17's type, not an analogy."""
    contract = FULL.result_contract()
    assert contract.names == ("days",)
    assert contract.closed is True


def test_a_packet_round_trips_through_json() -> None:
    assert Packet.from_json(json.loads(json.dumps(FULL.to_json()))) == FULL


# --- the dialects -------------------------------------------------------------


def test_prose_has_no_slot_for_seven_of_the_nine_fields() -> None:
    """The structural claim the chapter quotes, checked rather than asserted."""
    assert set(structural("prose")) == set(PACKET_FIELDS) - {"role", "objective"}
    assert structural("labelled") == ()
    assert structural("json") == ()


def test_an_unknown_dialect_is_an_error_everywhere() -> None:
    for call in (
        lambda: render(FULL, dialect="yaml"),  # type: ignore[arg-type]
        lambda: parse("x", dialect="yaml"),  # type: ignore[arg-type]
        lambda: structural("yaml"),  # type: ignore[arg-type]
    ):
        with pytest.raises(ConfigError, match="unknown dialect"):
            call()


def test_json_keeps_every_packet_in_the_fixture_and_is_the_control() -> None:
    for packet in (FULL, BARE):
        assert survives(packet, dialect="json")


def test_labelled_keeps_a_tidy_packet_whole() -> None:
    assert survives(FULL, dialect="labelled")
    assert round_trip(FULL, dialect="labelled") == FULL


def test_prose_drops_everything_it_has_no_slot_for() -> None:
    kinds = {item.kind for item in losses(FULL, round_trip(FULL, dialect="prose"))}
    assert kinds == {"field_missing", "bound_dropped", "schema_dropped", "depth_dropped"}


def test_the_dialect_that_loses_nothing_is_the_one_with_nothing_to_lose() -> None:
    """`BARE` carries only the two fields prose has, so prose keeps all of it.

    Which is the finding rather than a reassurance: a role and an objective is
    the "look into this" delegation the source opens by warning about.
    """
    assert survives(BARE, dialect="prose")
    for dialect in DIALECTS:
        assert survives(BARE, dialect=dialect)


def test_a_newline_inside_a_constraint_is_a_collisional_loss_not_a_structural_one() -> None:
    packet = Packet(role="a", objective="b", constraints=("Quote days.\nNever weeks.",))
    assert "constraints" not in structural("labelled")
    found = losses(packet, round_trip(packet, dialect="labelled"))
    assert [item.kind for item in found] == ["field_changed"]


def test_an_empty_list_item_flattens_rather_than_vanishing() -> None:
    packet = Packet(role="a", objective="b", context=("", "a real fact"))
    found = losses(packet, round_trip(packet, dialect="labelled"))
    assert [item.kind for item in found] == ["list_flattened"]


def test_a_wrapped_objective_survives_labelled_and_not_prose() -> None:
    """The labelled reader treats an unlabelled line as a continuation, so it keeps
    a wrapped objective. Prose partitions on the first newline and loses the tail."""
    packet = Packet(role="a", objective="Find the window,\nand say where it starts.")
    assert survives(packet, dialect="json")
    assert survives(packet, dialect="labelled")
    assert not survives(packet, dialect="prose")


def test_a_second_line_that_looks_like_a_field_label_is_lost_by_labelled() -> None:
    """The continuation rule ends where a known label begins, which is what makes
    this a *collisional* loss: the dialect has a slot for an objective and still
    drops half of one, because the content ran into the framing."""
    packet = Packet(role="a", objective="Find the window.\nContext: the reseller.")
    assert survives(packet, dialect="json")
    assert not survives(packet, dialect="labelled")
    found = losses(packet, round_trip(packet, dialect="labelled"))
    assert [item.kind for item in found] == ["field_changed"]


def test_prose_carries_the_role_in_the_slot_the_source_uses_for_a_reason() -> None:
    """ed-donner's two slots are the search term and the reason for searching.

    The role goes in the second, because that is the only other slot there is --
    which is the whole point: a two-slot boundary carrying a nine-field intent
    has to put something somewhere.
    """
    wire = render(FULL, dialect="prose")
    assert wire.startswith("Search term: Find the replacement lead time.")
    assert "Reason for searching: logistics" in wire


def test_parse_falls_back_to_the_role_it_was_told():  # type: ignore[no-untyped-def]
    """A dialect with nowhere to carry a role must not invent one."""
    got = parse("Objective: do the thing", dialect="labelled", role="policy")
    assert got.role == "policy"


# --- subtraction --------------------------------------------------------------


def test_an_unpopulated_field_is_never_a_loss() -> None:
    """Otherwise an under-specified delegation scores as a lossless one."""
    assert losses(BARE, BARE) == ()
    assert fidelity(BARE, BARE).total == 2


def test_fidelity_denominates_by_what_was_sent() -> None:
    report = fidelity(FULL, round_trip(FULL, dialect="prose"), dialect="prose")
    assert report.total == len(FULL.populated) == 9
    assert report.kept == 9 - len(report.losses)
    assert report.runtime == "prose"
    assert 0.0 < report.rate < 1.0


def test_a_changed_field_is_reported_separately_from_a_missing_one() -> None:
    """A constraint that crossed as something else is worse than one that did not.

    The worker will obey the altered one.
    """
    altered = Packet(role=FULL.role, objective="something else entirely")
    kinds = [item.kind for item in losses(FULL, altered)]
    assert "field_changed" in kinds
    assert kinds.count("field_missing") >= 1


def test_a_dropped_bound_is_named_as_such() -> None:
    stripped = Packet(role=FULL.role, objective=FULL.objective)
    found = {item.where for item in losses(FULL, stripped) if item.kind == "bound_dropped"}
    assert found == {"max_steps", "max_usd"}


def test_depth_dropped_means_the_worker_may_spawn_without_a_limit() -> None:
    stripped = Packet(role=FULL.role, objective=FULL.objective)
    assert any(item.kind == "depth_dropped" for item in losses(FULL, stripped))


def test_losses_are_ordered_so_two_runs_agree() -> None:
    once = losses(FULL, round_trip(FULL, dialect="prose"))
    twice = losses(FULL, round_trip(FULL, dialect="prose"))
    assert [item.describe() for item in once] == [item.describe() for item in twice]


# --- the allowlist ------------------------------------------------------------


def test_tighter_is_the_question_worth_asking_first() -> None:
    parent = ("lookup", "supplier", "search", "calculate")
    assert tighter(FULL, parent)
    assert not tighter(Packet(role="a", objective="b", tools=parent), parent)


def test_a_packet_naming_no_tools_is_not_tighter() -> None:
    """It is a worker with everything or nothing, and which one depends on the loop."""
    assert not tighter(BARE, ("lookup",))


# --- what comes back ----------------------------------------------------------


def test_promised_reads_the_fields_not_the_prose() -> None:
    """A substring scan over an answer is the LLM-judge-as-substring-check."""
    prose = Report(role="logistics", text="The lead time is nine working days.")
    assert promised(prose, FULL) == ()
    structured = Report(role="logistics", text="{}", fields={"days": "nine"})
    assert promised(structured, FULL) == ("days",)


def test_prose_back_from_a_worker_costs_the_supervisor_another_call() -> None:
    prose = Report(role="logistics", text="nine working days")
    assert needs_interpreting(prose, FULL)
    assert not needs_interpreting(prose, BARE)


def test_a_packet_that_asked_for_nothing_cannot_be_disappointed() -> None:
    """And the honest reading of False there is "nothing was promised"."""
    assert not needs_interpreting(Report(role="policy", text="whatever"), BARE)
    assert classify_return(Report(role="policy", text="whatever"), BARE) == "unknown"


def test_classify_return_separates_the_three_the_evidence_supports() -> None:
    failed = Report(role="logistics", text="tool unavailable", ok=False, error="no credential")
    assert classify_return(failed, FULL) == "permanent"

    prose = Report(role="logistics", text="nine working days")
    assert classify_return(prose, FULL) == "recoverable"

    good = Report(role="logistics", text='{"days": "nine"}', fields={"days": "nine"})
    assert classify_return(good, FULL) == "ok"


def test_an_empty_answer_is_recoverable_rather_than_ok() -> None:
    empty = Report(role="logistics", text="   ", fields={"days": "nine"})
    assert classify_return(empty, FULL) == "recoverable"


def test_a_well_shaped_wrong_answer_is_indistinguishable_from_a_right_one() -> None:
    """The class this module honestly cannot reach, stated as a test.

    bryanyzhu calls it *silent*; naming it that here would claim detection. Both
    of these are ``"ok"`` and only a verifier with independent access to the
    evidence can tell them apart.
    """
    right = Report(role="logistics", text="{}", fields={"days": "nine"})
    wrong = Report(role="logistics", text="{}", fields={"days": "four hundred"})
    assert classify_return(right, FULL) == classify_return(wrong, FULL) == "ok"


# --- context ------------------------------------------------------------------


def test_with_context_makes_the_expensive_thing_explicit() -> None:
    carried = with_context(BARE, ("the customer is a reseller",))
    assert carried.context == ("the customer is a reseller",)
    assert "context" in carried.populated
    assert BARE.context == ()
