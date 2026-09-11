"""Part 18 -- one support-triage task built four ways, and what the extra agents cost.

Run it:

    FSLLM_PATH=fake uv run python parts/part-18-multi-agent/worked_example.py

Everything here is offline and deterministic. The model is *scripted*, which is
the method Part 09 started and Parts 13 and 14 carried: hold the model fixed so
that any difference between two arms belongs to the arms. The scripts are
authored and ``data/behaviours.json`` says so.

Five labs, in the order the findings arrived:

1. **The packet, measured with no model at all.** Render a delegation the way a
   perfectly compliant supervisor would, parse it back the way the worker's loop
   would, and ask whether the same request survived. ``ed-donner``'s prose
   boundary has no slot for seven of the nine fields, which is not carelessness
   -- it is the shape of a two-slot boundary carrying a nine-field intent.

2. **One task, four topologies.** Solo, pipeline, delegated and blackboard over
   the *same* registry, the *same* scripted model and the *same* bound. The
   accuracy column is a fact about the fixture and the chapter says so; the cost
   columns are facts about the topologies.

3. **The same topology, two dialects.** Everything identical except how the
   supervisor writes the packet -- and the delegated team answers three joins out
   of three, or none of them, depending. A join's second hop needs the name the
   first hop found, and ``prose`` has no slot to carry it in.

4. **The context tax.** What the org chart cost, split by which boundary charged
   it: prefixes paid per member, context restated into packets, worker prose the
   supervisor had to read, and the extra model calls spent reading it.

5. **Which member got stuck.** The question Part 17 proved no third-party agent
   runtime can answer, because ``tool_errors``, ``parse_errors`` and ``repeats``
   are absent from all seven of them.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from importlib import util as importlib_util
from pathlib import Path as FilePath
from types import ModuleType
from typing import Any

from pydantic import BaseModel, Field

from fsllm.agent import AgentRun, Limits, ToolLoop, ToolRegistry, scripted
from fsllm.bench import GoldVerifier, Task, load_tasks
from fsllm.handoff import (
    DIALECTS,
    Dialect,
    Packet,
    fidelity,
    losses,
    render,
    round_trip,
    structural,
    survives,
)
from fsllm.stuck import RepeatDetector
from fsllm.team import (
    Blackboard,
    Delegated,
    Member,
    Pipeline,
    Solo,
    TeamLedger,
    TeamRun,
    Topology,
    classify_reports,
    context_tax,
    earns_its_keep,
    load_behaviours,
    prefix_report,
    script_for,
    stuck_member,
    team_shape,
    team_tools,
    visibility,
)

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
PART13 = HERE.parent / "part-13-agent-loop"
DATA13 = PART13 / "data"
"""Every shared fixture path is named by the part that owns it.

``parents[1] / "data"`` was correct in Part 17 and resolves to this part's
delegation packets once a capstone is copied forward. Seven occurrences so far;
the rule is cheap and the failure is a plausible-looking wrong number.
"""


def _module(name: str, path: FilePath) -> ModuleType:
    """Load another part's worked example under an unambiguous name.

    Eight files in this repository are called ``worked_example.py``. A plain
    import resolves to whichever is first on ``sys.path``; Part 08 found that
    out the hard way and the fix is copied forward rather than re-derived.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib_util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - a missing part
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_PART13 = _module("part13_worked_example", PART13 / "worked_example.py")


# --- the tools ----------------------------------------------------------------
# Part 13's three, plus one. Reusing them rather than writing four new ones is
# not thrift: `Solo` has to hold exactly the union of the specialists' tools, and
# the surest way to keep two arms on the same tools is for there to be one set.


class SupplierArgs(BaseModel):
    supplier: str = Field(
        description="A supplier's name, e.g. Meridian Components.",
    )


def load_supply() -> dict[str, dict[str, Any]]:
    """The supplier terms table, derived from the bridge documents by ``make_fixtures``."""
    payload = json.loads((DATA / "supply.json").read_text(encoding="utf-8"))
    rows: dict[str, dict[str, Any]] = payload["rows"]
    return rows


def normalise_supplier(name: str) -> str:
    """``Meridian Components Ltd`` in the catalogue, ``Meridian Components`` in the terms.

    Read from the fixture rather than hard-coded here, so the tool and the
    generator cannot disagree about who a supplier is. Part 12 measured what a
    false merge costs: one cable with two prices, and no retrieval metric that
    can see it.
    """
    payload = json.loads((DATA / "supply.json").read_text(encoding="utf-8"))
    mapping: dict[str, str] = payload["normalise"]
    return mapping.get(name, name)


@lru_cache(maxsize=1)
def build_registry() -> ToolRegistry:
    """Part 13's ``calculate``, ``lookup`` and ``search``, plus ``supplier``.

    Four tools, one per specialist, which is what makes the split into four
    specialists a real division of labour rather than a diagram.

    Cached because building it chunks the fifty-eight-document corpus and every
    lab below wants the same four tools -- and because *the same object* is what
    makes "solo and the team hold the same tools" true rather than asserted.
    """
    registry = _PART13.build_registry()
    supply = load_supply()

    def supplier(args: SupplierArgs) -> str:
        name = normalise_supplier(args.supplier.strip())
        row = supply.get(name)
        if row is None:
            raise KeyError(f"no terms recorded for supplier: {args.supplier}")
        return json.dumps(dict(row, supplier=name), sort_keys=True)

    registry.add(
        "supplier",
        "Read a supplier's replacement lead time and certification.",
        SupplierArgs,
        supplier,
    )
    return registry


ROLE = (
    "You are a support agent for an online electronics retailer. Work out the "
    "answer using the tools, one step at a time. Never guess a price, a stock "
    "code or a lead time: look it up. Answer with the fact and nothing else."
)
"""The system prompt every arm shares.

One string, built once, with no date in it. An agent loop re-sends its whole
conversation every step, so this is the cache prefix -- and a *team* has one of
these per member, which is the first line of the arithmetic this part is about.
"""

SPECIALIST = (
    "You are the {name} specialist. {role} Use only the tools you were given. "
    "Answer with the fact and nothing else."
)


# --- the team -----------------------------------------------------------------


MEMBERS: tuple[Member, ...] = (
    Member(
        name="catalogue",
        role="Read the catalogue row for the stock code in this request.",
        tools=("lookup",),
    ),
    Member(
        name="logistics",
        role="Read the supplier's replacement lead time and certification.",
        tools=("supplier",),
    ),
    Member(
        name="policy",
        role="Find the returns or warranty article that applies.",
        tools=("search",),
    ),
    Member(
        name="pricing",
        role="Do the arithmetic this request needs.",
        tools=("calculate",),
    ),
)
"""Four specialists, each with exactly one tool.

Their union is the solo agent's registry, which is the condition that makes the
comparison about topology. Part 14 found three of four patterns scoring 0/5 on
lookup tasks because they could not call a tool, and reported it as the wiring
fact it was; :func:`fsllm.team.team_tools` is that lesson written as a
constructor.
"""

SUPERVISOR = Member(
    name="coordinator",
    role="Decide which specialists this request needs, and name them in order.",
    tools=(),
)


def system_for(member: Member) -> str:
    return SPECIALIST.format(name=member.name, role=member.role)


def packet_for(member: Member, objective: str, *, context: tuple[str, ...] = ()) -> Packet:
    """The packet a supervisor would build for ``member``.

    Built by asking a team rather than by rebuilding it here, so the packets the
    fixture measures and the packets the topologies actually send cannot drift
    apart. Two builders for one object is how a measurement comes to be of
    something nothing ships.
    """
    team = Pipeline(members=MEMBERS, registry=build_registry(), limits=Limits(max_steps=4))
    return team.packet_for(member, objective, context)


def _with_loops(registry: ToolRegistry, members: tuple[Member, ...]) -> tuple[Member, ...]:
    """Attach a loop to every member. One loop class, one bound, one prompt shape."""
    from dataclasses import replace as _replace

    return tuple(
        _replace(
            member,
            system=system_for(member),
            loop=ToolLoop(system=system_for(member), registry=registry.subset(member.tools)),
        )
        for member in members
    )


def build_topologies(
    registry: ToolRegistry,
    behaviour: dict[str, Any],
    *,
    dialect: Dialect = "labelled",
    limits: Limits | None = None,
) -> dict[str, Topology]:
    """The four arms, over one registry, one scripted model and one bound.

    The scripted model is wired through :class:`fsllm.team.Scripts`, so each
    member's script is rendered from the packet it **actually received**. A
    script that could not see the packet would answer identically whether or not
    the boundary dropped the fact it needed, and the measurement would then be
    of a fixture pretending the boundary is lossless.
    """
    bound = limits or Limits(max_steps=4)
    members = _with_loops(registry, MEMBERS)
    supervisor = _with_loops(registry, (SUPERVISOR,))[0]

    def scripts(name: str, packet: Packet | None) -> Any:
        who = "supervisor" if name == SUPERVISOR.name else name
        return script_for(behaviour, member=who, packet=packet)

    solo_loop = ToolLoop(
        system=ROLE,
        registry=registry,
        limits=bound,
        provider=scripted(script_for(behaviour, member="solo")),
    )
    shared = {
        "members": members,
        "registry": registry,
        "limits": bound,
        "dialect": dialect,
        "scripts": scripts,
    }
    return {
        "solo": Solo(loop=solo_loop),
        "pipeline": Pipeline(**shared),  # type: ignore[arg-type]
        "delegated": Delegated(supervisor=supervisor, **shared),  # type: ignore[arg-type]
        "blackboard": Blackboard(rounds=1, **shared),  # type: ignore[arg-type]
    }


# --- loading the fixtures -----------------------------------------------------


def tasks() -> tuple[Task, ...]:
    return load_tasks(DATA / "tasks.json")


def behaviours() -> dict[str, dict[str, Any]]:
    return load_behaviours(DATA / "behaviours.json")


def packets() -> dict[str, list[tuple[str, Packet, str]]]:
    """The round-trip packets, by declared layer. Never blended into one rate."""
    payload = json.loads((DATA / "packets.json").read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise SystemExit("packets.json declares no source")
    return {
        layer: [
            (str(row["id"]), Packet.from_json(row["packet"]), str(row["collision"])) for row in rows
        ]
        for layer, rows in payload["layers"].items()
    }


def sample_task() -> Task:
    """The first join. Named rather than ``tasks()[0]``, which is whatever sorted first."""
    for task in tasks():
        if "supplier" in task.needs:
            return task
    raise SystemExit("no join task in tasks.json; every table below wants one")


def rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --- lab one: the boundary, with no model in it -------------------------------


def lab_one() -> None:
    rule("1. What a delegation loses on its way out, measured with no model")

    print("The line every multi-agent example in the pool is built on:\n")
    print('    input_message = f"Search term: {item.query}\\n"')
    print('                    f"Reason for searching: {item.reason}"')
    print("    result = await Runner.run(search_agent, input_message)\n")
    print("The planner produced a typed WebSearchItem. The manager flattened it into")
    print("prose. The search agent's own instructions open 'Given a search term', so")
    print("the second of the two fields has no consumer at all.\n")

    for dialect in DIALECTS:
        missing = structural(dialect)
        if missing:
            print(f"  {dialect:<9} has no slot for {len(missing)} of 9 fields: {list(missing)}")
        else:
            print(f"  {dialect:<9} has a slot for all 9")

    layers = packets()
    print(f"\n{'layer':<10}{'dialect':<10}{'survived':>10}{'rate':>8}   the losses")
    print("-" * 78)
    for layer, rows in layers.items():
        for dialect in DIALECTS:
            kept = [row for row in rows if survives(row[1], dialect=dialect)]
            kinds: dict[str, int] = {}
            for _, packet, _collision in rows:
                for item in losses(packet, round_trip(packet, dialect=dialect)):
                    kinds[item.kind] = kinds.get(item.kind, 0) + 1
            summary = ", ".join(f"{k}x{v}" for k, v in sorted(kinds.items())) or "-"
            print(
                f"{layer:<10}{dialect:<10}{len(kept):>4}/{len(rows):<5}"
                f"{len(kept) / len(rows):>8.3f}   {summary}"
            )

    print("\nTwo layers, never one blended rate -- Part 13's rule on its grammar cases.")
    print("And the row worth reading twice:\n")
    for name, packet, collision in layers["authored"]:
        if not collision:
            report = fidelity(packet, round_trip(packet, dialect="prose"))
            print(f"  {name}: {report.describe()}")
            print("    carries only a role and an objective, so prose keeps all of it.")
            print("    The dialect that lost nothing is the one that had nothing to lose,")
            print("    and 'look into this' is the delegation the source warns about.")

    print("\nOne worked crossing, labelled dialect:\n")
    sample = layers["authored"][0][1]
    for line in render(sample, dialect="labelled").splitlines():
        print(f"    {line}")
    for item in losses(sample, round_trip(sample, dialect="labelled")):
        print(f"  -> {item.describe()}")


# --- lab two: one task, four topologies ---------------------------------------


def run_all(registry: ToolRegistry, dialect: Dialect = "labelled") -> tuple[TeamLedger, dict]:
    """Every topology against every task. One model, one registry, one bound."""
    rows = []
    runs: dict[tuple[str, str], TeamRun] = {}
    verifier = GoldVerifier()
    book = behaviours()
    for task in tasks():
        arms = build_topologies(registry, book[task.id], dialect=dialect)
        for name, topology in arms.items():
            run = topology.run(task)
            runs[(name, task.id)] = run
            rows.append(run.row(task, verifier.check(task, run.answer)))
    return TeamLedger(tuple(rows)), runs


def lab_two(registry: ToolRegistry, ledger: TeamLedger, runs: dict) -> None:
    rule("2. One task, four topologies: the ledger")

    print(ledger.table())
    print("\n`passed` is a fact about data/behaviours.json -- one authored behaviour")
    print("per task, rendered into every arm by fsllm.team.script_for. Every other")
    print("column is a fact about the topology, because the model was identical.\n")

    print("The closed forms, written down before any of this ran:\n")
    book = behaviours()
    first = sample_task()
    for name, topology in build_topologies(registry, book[first.id]).items():
        delegations = len(runs[(name, first.id)].delegations)
        shape = team_shape(topology, delegations=delegations)
        measured = runs[(name, first.id)].calls
        fits = "ok" if shape.floor <= measured <= shape.calls else "DISAGREES"
        seen = runs[(name, first.id)].prefixes
        print(f"  {shape.summarise()}")
        print(
            f"    measured on {first.id}: {measured} call(s) [{fits}], {seen} distinct prefix(es)"
        )

    print("\n  Only `delegated` has its budget set by the model: the number of")
    print("  delegations is the output of the supervisor's own first call. Capping")
    print("  it does not bound the work, it truncates the list and the supervisor")
    print("  answers from whichever specialists it reached first. That is Part 14's")
    print("  Plan-and-Solve finding arriving one level up.\n")

    print("Two columns stop these rows being read as one experiment:\n")
    print(f"{'topology':<12}{'tools':<44}{'bound':>12}")
    print("-" * 68)
    for name in ledger.topologies():
        row = ledger.select(topology=name)[0]
        print(f"{name:<12}{list(row.tools)!s:<44}{row.bound:>12}")

    print("\n  Same tools, by construction: `solo`'s registry is the union of the")
    print("  specialists' allowlists. Part 14 measured what happens otherwise --")
    print("  three of four patterns scoring 0/5 for want of a tool loop, which is a")
    print("  wiring fact that reads as a reasoning one.\n")
    print("  The bound is *not* the same, and this is the column nobody states.")
    print("  Every arm was given max_steps=4. The solo agent may take four model")
    print("  calls; the blackboard team may take four each. Nobody writes 'we gave")
    print("  the team four times the budget', and everybody does it.\n")
    for candidate in ("pipeline", "delegated", "blackboard"):
        print(f"  solo vs {candidate:<12} {ledger.comparable('solo', candidate) or 'comparable'}")

    print()
    for topology in ("pipeline", "delegated", "blackboard"):
        for line in earns_its_keep(ledger, "solo", topology).splitlines():
            print(f"  {line}")

    print("\nAnd what came back, against the contract the packet asked for:\n")
    verdicts = classify_reports(runs[("delegated", first.id)])
    for who, verdict in verdicts.items():
        print(f"  {who:<12} {verdict}")
    print("\n  Every one is `recoverable`: the worker ran, and answered in prose")
    print("  against a packet that asked for a field. bryanyzhu's lesson says to")
    print("  retry those once with a corrective prompt. Nobody in the pool does,")
    print("  because nobody checks -- the report is a string and a string always")
    print("  looks like an answer. That is the same missing boolean Part 13 found")
    print("  on ToolResult.ok, one boundary up.")


# --- lab three: the dialect decides whether the team can answer at all ---------


def lab_three(registry: ToolRegistry) -> None:
    rule("3. The same topology, two dialects: where the accuracy actually goes")

    print("Everything identical -- same specialists, same tools, same scripted model,")
    print("same bound -- except how the supervisor writes the packet.\n")

    verifier = GoldVerifier()
    book = behaviours()
    joins = [task for task in tasks() if "supplier" in task.needs]
    rows: dict[str, list] = {}
    for dialect in ("labelled", "prose"):
        made = []
        for task in joins:
            arms = build_topologies(registry, book[task.id], dialect=dialect)  # type: ignore[arg-type]
            run = arms["delegated"].run(task)
            made.append((task, run, verifier.check(task, run.answer)))
        rows[dialect] = made

    print(f"{'dialect':<10}{'task':<18}{'lost':>6}  {'what logistics said':<40}{'ok':>3}")
    print("-" * 80)
    for dialect, made in rows.items():
        for task, run, verdict in made:
            lost = sum(len(item.losses) for item in run.delegations)
            far = next(
                (item.report.text for item in run.members if item.member == "logistics"),
                "(never asked)",
            )
            print(
                f"{dialect:<10}{task.id:<18}{lost:>6}  {far[:38]:<40}"
                f"{'y' if verdict.passed else 'n':>3}"
            )

    for dialect, made in rows.items():
        passed = sum(1 for _, _, verdict in made if verdict.passed)
        print(f"\n  {dialect:<9} {passed}/{len(made)} joins answered")

    print("\n  The mechanism, not a coincidence: a join's second hop needs the name")
    print("  the first hop found. `prose` has no slot for `context`, so the")
    print("  logistics specialist is asked for a lead time and never told whose.")
    print("  It says so, which is the *best* case -- data/behaviours.json authored")
    print("  that refusal, and a worker that guessed instead would be a different")
    print("  and worse authored behaviour. The one thing it would not be is a")
    print("  worker that knew.\n")
    print("  The solo agent never has this problem, because the first hop's answer")
    print("  is already in its conversation. That is what a conversation is.")


# --- lab four: the context tax -------------------------------------------------


def lab_four(runs: dict) -> None:
    rule("4. The context tax: what the org chart charged, and which boundary charged it")

    print(f"{'topology':<12}{'prefix':>9}{'restated':>10}{'reports':>9}{'interpret':>11}{'=':>9}")
    print("-" * 60)
    for name in ("solo", "pipeline", "delegated", "blackboard"):
        totals = [context_tax(run) for (arm, _), run in runs.items() if arm == name]
        print(
            f"{name:<12}{sum(t.prefix for t in totals):>9}"
            f"{sum(t.restated for t in totals):>10}"
            f"{sum(t.reports for t in totals):>9}"
            f"{sum(t.interpretation for t in totals):>11}"
            f"{sum(t.total for t in totals):>9}"
        )

    print("\nSolo's row is zero by construction, not by measurement: there is one")
    print("prefix, no packet and no report, so there is nothing to attribute. That")
    print("is the comparison -- the tax is the definition of what the extra agents")
    print("cost, and the baseline's is empty.\n")
    print("Two of the four are structural and two are fixable. `prefix` is what")
    print("having more than one agent means. `restated` is the price of the worker")
    print("not sharing your conversation. `reports` and `interpret` are what a")
    print("result contract is for, and bryanyzhu names them without pricing them.\n")

    sample = runs[("delegated", sample_task().id)]
    print(prefix_report(sample))
    print("\nPart 13 priced a stable prefix at 0.76x of no cache and an unstable one")
    print("at 1.24x -- more expensive than not caching, with no error and no symptom")
    print("but a hit rate nobody checks. A team has one of these to keep byte-stable")
    print("per member, not one.")


# --- lab five: which member got stuck ------------------------------------------


def lab_five(runs: dict) -> None:
    rule("5. Which member got stuck -- the question no third-party runtime can answer")

    sample = runs[("delegated", sample_task().id)]
    seen = visibility(sample)
    print(seen.table())
    print(f"\n  rolled up: {list(seen.rolled_up)}")
    print(f"  opaque:    {list(seen.opaque) or 'nothing -- TeamRun writes the addition'}")
    print("\nThat roll-up is arithmetic somebody had to write. Part 17 handed seven")
    print("third-party agent runtimes the same three functions and asked what their")
    print("run records carry: tool_errors, parse_errors and repeats are absent from")
    print("all seven. Not hidden -- absent. Those three are what every Part 15")
    print("detector reads, so porting this org chart to any of them keeps the")
    print("diagram and loses the instrument that finds the stuck member.\n")

    detector = RepeatDetector(threshold=2, window=6)
    for name in ("solo", "pipeline", "delegated", "blackboard"):
        run = runs[(name, sample_task().id)]
        hit = stuck_member(run, detector)
        found = f"{hit[0]}: {hit[1].summarise()}" if hit else "nobody is repeating"
        print(f"  {name:<12} {found}")

    print("\nNothing fires on those: the runs are scripted and none of them loops.")
    print("An instrument that has never fired is an assertion -- Part 11's rule --")
    print("so here is one that does. Same team, same tools, same bound; one")
    print("specialist asks the catalogue the same question three times, which is")
    print("what a worker handed an ambiguous objective actually does.\n")

    arms = build_topologies(build_registry(), looping_behaviour())
    run = arms["delegated"].run(sample_task())
    print(visibility(run).table())
    hit = stuck_member(run, detector)
    print(f"\n  stuck_member -> {hit[0]}: {hit[1].summarise()}" if hit else "\n  nothing fired")
    print(f"  the team's own total says: {run.repeats} repeat(s) across {run.agents} agents")
    print("\n  The total is the number every framework reports. The *name* is the")
    print("  one you can act on, and it exists only because TeamRun keeps each")
    print("  member's AgentRun instead of flattening them into a sum.")
    print("  `stuck_member` returns the earliest member in run order rather than")
    print("  every one that fires, because a supervisor re-delegating to a stuck")
    print("  worker lights up both -- Part 09's blame-the-earliest-stage.")


def looping_behaviour() -> dict[str, Any]:
    """One behaviour where a specialist repeats itself. Constructed here, not a fixture.

    It lives in this file rather than in ``data/behaviours.json`` because it is a
    demonstration of the instrument, not a row anybody's accuracy is computed
    from. Keeping the two apart is the same reason the fixture declares its
    layers: a rate over a case built to make a detector fire measures the case.
    """
    sku = "SKU-0907"
    call = {
        "by": "catalogue",
        "tool": "lookup",
        "arguments": {"sku": sku},
        "thought": "Asking again; the objective did not say which field I need.",
    }
    return {
        "answers": {"solo": "nine", "catalogue": f"{sku} is supplied by Meridian Components."},
        "blocked": {},
        "calls": [call, dict(call), dict(call)],
        "needs": {},
        "plan": "catalogue only",
    }


def main() -> None:
    registry = build_registry()
    print(f"registry: {list(registry.names)}")
    print(f"specialists: {[m.name for m in MEMBERS]}")
    print(f"their union: {list(team_tools(MEMBERS))}  <- what `solo` is given")

    lab_one()
    ledger, runs = run_all(registry)
    lab_two(registry, ledger, runs)
    lab_three(registry)
    lab_four(runs)
    lab_five(runs)

    rule("What this part measured")
    print("Arithmetic (a checkpoint cannot move it): team_shape, context_tax, the")
    print("packet round trip, the prefix count.")
    print("Measured (the model was scripted): calls, tokens, cost.")
    print("Fixture (a person wrote it, and data/behaviours.json says so): accuracy.")
    _ = AgentRun


if __name__ == "__main__":
    main()
