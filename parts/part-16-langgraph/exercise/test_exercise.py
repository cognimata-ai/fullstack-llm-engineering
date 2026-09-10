"""The grader for Exercise 16. Red against ``starter.py``, green against ``solution.py``.

Every check takes its facts as arguments, and the ones that use this part's real
fixture read committed JSON through ``fixtures.py``. No network, no subprocess,
no clock, no environment -- and, deliberately, no ``langgraph`` either. The
library is an optional extra; a grader that needed it would be a grader that
stops running on the machine of anyone who skipped the install.

What stands in for it is the recording: ``../data/observations.json`` is what
real LangGraph 1.2.11 did with the same ten graphs, produced by a committed
generator that verifies eleven properties before it writes.
"""

from __future__ import annotations

from types import ModuleType

from fixtures import (
    Bound,
    Chan,
    Round,
    Run,
    Schema,
    Write,
    add,
    approval,
    cycle,
    fan_out,
    load_facts,
    load_observations,
    research,
    two_writers,
)

OBSERVATIONS = load_observations()
FACTS = load_facts()


def _union(current, incoming):
    """Combine and sort: the one list reducer a reordering cannot move."""
    return sorted(set(current or []) | set(incoming or []))


def _add_unique(current, incoming):
    """Concatenate, dropping repeats -- but keeping first-arrival order."""
    out = list(current or [])
    for item in incoming or []:
        if item not in out:
            out.append(item)
    return out


# --- group one: the schema is the defect -----------------------------------------


def test_unreduced_finds_the_key_with_no_reducer(pf: ModuleType) -> None:
    assert pf.unreduced(research(parallel=False, reduced=False).schema) == ("findings", "topic")


def test_a_reducer_takes_a_channel_out_of_the_list(pf: ModuleType) -> None:
    assert pf.unreduced(research(parallel=False, reduced=True).schema) == ("topic",)


def test_unreduced_is_sorted(pf: ModuleType) -> None:
    schema = Schema({"z": Chan("z"), "a": Chan("a"), "m": Chan("m", add)})
    assert pf.unreduced(schema) == ("a", "z")


def test_a_schema_with_a_reducer_on_everything_has_nothing_unreduced(pf: ModuleType) -> None:
    assert pf.unreduced(Schema.of(a=add, b=add)) == ()


def test_two_writers_in_one_superstep_collide(pf: ModuleType) -> None:
    assert pf.collides(research(parallel=True, reduced=False)) == ("findings",)


def test_a_reduced_channel_never_collides(pf: ModuleType) -> None:
    assert pf.collides(research(parallel=True, reduced=True)) == ()


def test_the_same_schema_on_a_path_does_not_collide(pf: ModuleType) -> None:
    # This is the finding: the defect is identical, and nothing raises.
    assert pf.collides(research(parallel=False, reduced=False)) == ()


def test_the_log_channel_takes_two_writes_a_round_without_colliding(pf: ModuleType) -> None:
    assert "log" not in pf.collides(research(parallel=True, reduced=False))


def test_a_fan_out_onto_a_reduced_channel_does_not_collide(pf: ModuleType) -> None:
    assert pf.collides(fan_out(200)) == ()


def test_discarded_finds_the_silent_loss(pf: ModuleType) -> None:
    losses = pf.discarded(research(parallel=False, reduced=False))
    assert len(losses) == 1
    assert losses[0].channel == "findings"
    assert losses[0].lost_from == "search"
    assert losses[0].kept_from == "browse"


def test_discarded_names_both_supersteps(pf: ModuleType) -> None:
    loss = pf.discarded(research(parallel=False, reduced=False))[0]
    assert loss.superstep == 0
    assert loss.kept_superstep == 1


def test_a_reducer_discards_nothing(pf: ModuleType) -> None:
    assert pf.discarded(research(parallel=False, reduced=True)) == ()


def test_a_collision_is_not_counted_as_a_loss(pf: ModuleType) -> None:
    # Two writes in ONE superstep are collides()'s business. Reporting them here
    # too would turn one defect into two.
    assert pf.discarded(research(parallel=True, reduced=False)) == ()


def test_three_writes_on_a_path_lose_two(pf: ModuleType) -> None:
    schema = Schema.of(slot=None)
    run = Run(
        schema=schema,
        rounds=tuple(
            Round(i, (n,), (Write(i, n, "slot", [n]),)) for i, n in enumerate(("a", "b", "c"))
        ),
        values={"slot": ["c"]},
    )
    losses = pf.discarded(run)
    assert [(loss.lost_from, loss.kept_from) for loss in losses] == [("a", "b"), ("b", "c")]


def test_losses_come_back_oldest_first(pf: ModuleType) -> None:
    schema = Schema.of(slot=None)
    run = Run(
        schema=schema,
        rounds=tuple(
            Round(i, (n,), (Write(i, n, "slot", [n]),)) for i, n in enumerate(("a", "b", "c"))
        ),
    )
    steps = [loss.superstep for loss in pf.discarded(run)]
    assert steps == sorted(steps)


def test_a_run_that_wrote_a_channel_once_loses_nothing(pf: ModuleType) -> None:
    run = Run(
        schema=Schema.of(slot=None), rounds=(Round(0, ("a",), (Write(0, "a", "slot", [1]),)),)
    )
    assert pf.discarded(run) == ()


def test_an_interrupted_round_contributes_no_loss(pf: ModuleType) -> None:
    first, _ = approval()
    assert pf.discarded(first) == ()


# --- group two: reducers, and the order they combine in --------------------------


def test_writes_combine_in_node_name_order(pf: ModuleType) -> None:
    assert pf.combine_order(["zebra", "alpha"]) == ("alpha", "zebra")


def test_declaration_order_is_not_the_answer(pf: ModuleType) -> None:
    assert pf.combine_order(["browse", "search"]) == ("browse", "search")
    assert pf.combine_order(["zoom", "search"]) == ("search", "zoom")


def test_combine_order_keeps_repeats_from_a_fan_out(pf: ModuleType) -> None:
    assert pf.combine_order(["work", "work", "dispatch"]) == ("dispatch", "work", "work")


def test_one_node_is_its_own_order(pf: ModuleType) -> None:
    assert pf.combine_order(["only"]) == ("only",)


def test_add_depends_on_order(pf: ModuleType) -> None:
    assert pf.depends_on_order(add, [["a"], ["b"]], []) is True


def test_dedup_is_not_commutativity(pf: ModuleType) -> None:
    # The near-miss the docstring warns about: it drops repeats and still keeps
    # first arrival, so a reordering still moves the answer.
    assert pf.depends_on_order(_add_unique, [["a"], ["b"], ["a"]], []) is True


def test_a_sorting_reducer_does_not_depend_on_order(pf: ModuleType) -> None:
    assert pf.depends_on_order(_union, [["a"], ["b"], ["a"]], []) is False


def test_max_does_not_depend_on_order(pf: ModuleType) -> None:
    assert pf.depends_on_order(lambda c, i: i if c is None else max(c, i), [1, 5, 3]) is False


def test_one_write_cannot_be_reordered(pf: ModuleType) -> None:
    assert pf.depends_on_order(add, [["a"]], []) is False


def test_no_writes_cannot_be_reordered(pf: ModuleType) -> None:
    assert pf.depends_on_order(add, [], []) is False


def test_last_value_depends_on_order_which_is_the_whole_problem(pf: ModuleType) -> None:
    assert pf.depends_on_order(lambda c, i: i, [["a"], ["b"]], []) is True


def test_the_initial_value_is_respected(pf: ModuleType) -> None:
    assert pf.depends_on_order(add, [["b"]], ["a"]) is False


# --- group three: depth is not width ---------------------------------------------


def test_shape_reports_one_count_per_superstep(pf: ModuleType) -> None:
    assert pf.shape(research(parallel=False, reduced=True)) == (1, 1, 1)


def test_parallel_is_one_superstep_shorter_and_one_wider(pf: ModuleType) -> None:
    assert pf.shape(research(parallel=True, reduced=True)) == (2, 1)


def test_a_fan_out_is_two_supersteps_and_two_hundred_and_one_tasks(pf: ModuleType) -> None:
    assert pf.shape(fan_out(200)) == (1, 200)
    assert sum(pf.shape(fan_out(200))) == 201


def test_an_interrupted_task_still_ran(pf: ModuleType) -> None:
    first, _ = approval()
    assert pf.shape(first) == (1, 1)


def test_a_superstep_bound_admits_a_wide_run(pf: ModuleType) -> None:
    # The finding: three supersteps is plenty for 201 node bodies.
    assert pf.admits(Bound(max_supersteps=3), fan_out(200)) is True


def test_a_task_bound_is_the_one_that_sees_it(pf: ModuleType) -> None:
    assert pf.admits(Bound(max_supersteps=3, max_tasks=50), fan_out(200)) is False


def test_a_bound_with_nothing_set_admits_everything(pf: ModuleType) -> None:
    assert pf.admits(Bound(), cycle(10_000)) is True


def test_a_superstep_bound_catches_a_cycle(pf: ModuleType) -> None:
    assert pf.admits(Bound(max_supersteps=25), cycle(26)) is False
    assert pf.admits(Bound(max_supersteps=25), cycle(25)) is True


def test_the_task_bound_counts_the_whole_run_not_one_superstep(pf: ModuleType) -> None:
    assert pf.admits(Bound(max_tasks=200), fan_out(200)) is False  # 201 with the dispatcher
    assert pf.admits(Bound(max_tasks=201), fan_out(200)) is True


def test_the_libraries_own_default_would_admit_ten_thousand_rounds(pf: ModuleType) -> None:
    # LangGraph's recursion_limit counts supersteps and ships at 10007, so a
    # runaway cycle gets ten thousand rounds before anything objects -- and a
    # fan-out inside one of them is not counted at all.
    shipped = Bound(max_supersteps=FACTS["default_recursion_limit"])
    assert FACTS["recursion_limit_counts"] == "supersteps"
    assert pf.admits(shipped, cycle(10_000)) is True
    assert pf.admits(shipped, fan_out(500_000)) is True


# --- group four: durability ------------------------------------------------------


def test_bodies_run_counts_every_execution_on_the_thread(pf: ModuleType) -> None:
    first, second = approval()
    assert pf.bodies_run(first, second) == {"after": 1, "before": 1, "review": 2}


def test_one_run_alone_cannot_see_the_replay(pf: ModuleType) -> None:
    first, second = approval()
    assert pf.bodies_run(first) == {"before": 1, "review": 1}
    assert pf.bodies_run(second) == {"after": 1, "review": 1}


def test_bodies_run_is_sorted_by_name(pf: ModuleType) -> None:
    first, second = approval()
    names = list(pf.bodies_run(first, second))
    assert names == sorted(names)


def test_replayed_reports_the_interrupted_node_once(pf: ModuleType) -> None:
    first, second = approval()
    assert pf.replayed(first, second) == {"review": 1}


def test_replayed_omits_nodes_that_ran_once(pf: ModuleType) -> None:
    first, second = approval()
    replays = pf.replayed(first, second)
    assert "before" not in replays
    assert "after" not in replays


def test_a_straight_run_replays_nothing(pf: ModuleType) -> None:
    assert pf.replayed(research(parallel=False, reduced=True)) == {}


def test_neither_half_of_the_thread_replays_on_its_own(pf: ModuleType) -> None:
    first, second = approval()
    assert pf.replayed(first) == {}
    assert pf.replayed(second) == {}


def test_a_cycle_replays_its_node(pf: ModuleType) -> None:
    assert pf.replayed(cycle(4)) == {"spin": 3}


def test_bodies_run_with_no_runs_is_empty(pf: ModuleType) -> None:
    assert pf.bodies_run() == {}


def test_the_library_replays_the_same_node_the_same_number_of_times(pf: ModuleType) -> None:
    first, second = approval()
    assert pf.replayed(first, second) == dict(OBSERVATIONS["interrupt_resume"].replays)


def test_and_the_library_did_not_double_the_channel_writes(pf: ModuleType) -> None:
    # The body ran twice; the channel took one write. That asymmetry is the
    # whole safety story of interrupt(), and it is why replayed() is the
    # instrument rather than the state.
    first, second = approval()
    assert pf.replayed(first, second) == {"review": 1}
    assert second.values["log"] == OBSERVATIONS["interrupt_resume"].values["log"]


# --- group five: what the move costs you ------------------------------------------


def test_a_graph_run_cannot_produce_the_cost(pf: ModuleType) -> None:
    missing = pf.unaccounted(research(parallel=False, reduced=True))
    for gone in ("usage", "cost_usd", "tool_errors", "attempts", "tool_calls"):
        assert gone in missing


def test_the_two_a_graph_does_know_are_not_missing(pf: ModuleType) -> None:
    missing = pf.unaccounted(research(parallel=False, reduced=True))
    assert "steps" not in missing
    assert "stop" not in missing


def test_making_a_number_a_channel_takes_it_off_the_list(pf: ModuleType) -> None:
    metered = Run(
        schema=Schema.of(log=add, usage=add),
        rounds=(Round(0, ("a",), (Write(0, "a", "usage", [{"in": 900}]),)),),
    )
    missing = pf.unaccounted(metered)
    assert "usage" not in missing
    assert "cost_usd" in missing  # nothing else moved, because nothing else was written


def test_unaccounted_keeps_the_record_order(pf: ModuleType) -> None:
    missing = pf.unaccounted(research(parallel=False, reduced=True))
    assert missing == ("tool_calls", "tool_errors", "usage", "cost_usd", "attempts")


def test_a_schema_that_records_everything_is_missing_nothing(pf: ModuleType) -> None:
    everything = Run(
        schema=Schema.of(tool_calls=add, tool_errors=add, usage=add, cost_usd=add, attempts=add),
        rounds=(Round(0, ("a",)),),
    )
    assert pf.unaccounted(everything) == ()


# --- group six: conformance against the recording ---------------------------------


def test_our_sequential_run_matches_the_recording(pf: ModuleType) -> None:
    run = two_writers(parallel=False, reduced=False)
    assert pf.conforms(run, OBSERVATIONS["unreduced_sequential"]) == ()


def test_a_wrong_value_is_reported(pf: ModuleType) -> None:
    run = two_writers(parallel=False, reduced=True)  # both findings kept
    notes = pf.conforms(run, OBSERVATIONS["unreduced_sequential"])
    assert any(note.startswith("values:") for note in notes)


def test_a_missing_node_is_reported(pf: ModuleType) -> None:
    run = research(parallel=False, reduced=False)  # has the extra 'write' node
    notes = pf.conforms(run, OBSERVATIONS["unreduced_sequential"])
    assert any(note.startswith("tasks:") for note in notes)


def test_the_task_comparison_is_a_multiset_not_a_sequence(pf: ModuleType) -> None:
    # Durability destabilises the execution order, so a sequence comparison
    # would fail at random. Measured: 100 runs, one order without a
    # checkpointer and more than one with.
    assert FACTS["distinct_execution_orders_plain"] == 1
    assert FACTS["distinct_execution_orders_durable"] > 1
    assert FACTS["distinct_reduced_values"] == 1
    swapped = Run(
        schema=Schema.of(seq=add),
        rounds=(Round(0, ("search", "browse")),),
        values={"seq": ["B", "S"]},
    )
    assert "tasks" not in " ".join(pf.conforms(swapped, OBSERVATIONS["name_order"]))


def test_an_interrupted_round_is_not_a_completed_superstep(pf: ModuleType) -> None:
    first, second = approval()
    combined = Run(
        schema=first.schema,
        rounds=first.rounds + second.rounds,
        values=second.values,
    )
    notes = pf.conforms(combined, OBSERVATIONS["interrupt_resume"])
    assert not any(note.startswith("supersteps:") for note in notes)


def test_an_interrupted_attempt_is_not_a_completed_task(pf: ModuleType) -> None:
    first, second = approval()
    combined = Run(
        schema=first.schema,
        rounds=first.rounds + second.rounds,
        values=second.values,
    )
    notes = pf.conforms(combined, OBSERVATIONS["interrupt_resume"])
    assert not any(note.startswith("tasks:") for note in notes)


def test_a_run_that_raised_has_no_values_to_compare(pf: ModuleType) -> None:
    # The recording carries an error and no state. Comparing values there would
    # be comparing against nothing.
    observation = OBSERVATIONS["unreduced_parallel"]
    assert observation.error == "InvalidUpdateError"
    run = Run(
        schema=two_writers(parallel=True, reduced=False).schema,
        rounds=(Round(0, ("browse", "search")),),
        values={"anything": ["at all"]},
    )
    assert not any(note.startswith("values:") for note in pf.conforms(run, observation))


def test_a_superstep_count_mismatch_is_reported(pf: ModuleType) -> None:
    run = two_writers(parallel=True, reduced=False)
    notes = pf.conforms(run, OBSERVATIONS["unreduced_sequential"])
    assert any(note.startswith("supersteps:") for note in notes)


def test_the_fan_out_recording_agrees_with_our_shape(pf: ModuleType) -> None:
    observation = OBSERVATIONS["fan_out_wide"]
    assert observation.supersteps == 2
    assert len(observation.tasks) == 201
    assert sum(pf.shape(fan_out(200))) == len(observation.tasks)


# --- the recordings the conformance group is scored against ------------------------
#
# Their integrity is checked in tests/test_lg.py, which is where a fixture guard
# belongs: it cannot go red against a starter, so it is not a graded check.
