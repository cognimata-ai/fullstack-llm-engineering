"""Generate Part 18's four fixtures, and verify each before writing it.

    uv run python parts/part-18-multi-agent/data/make_fixtures.py

Four files, and they are not the same kind of thing:

* ``supply.json`` -- **derived**. Each supplier's replacement lead time and
  certification, read out of Part 12's four bridge documents rather than typed
  beside them. It is what the ``supplier`` tool returns, so a table that drifted
  from the documents would make every join in this part quietly wrong.

* ``tasks.json`` -- **derived and authored, in two declared layers.** The
  support-triage tasks. The derived layer is generated from ``supply.json`` and
  Part 13's ``facts.json``, so no gold is typed: the answer to *"how long until
  the supplier can replace it"* is read back out of the documents. The authored
  layer is the three that need a policy article, where the wording is a person's
  choice.

* ``behaviours.json`` -- **authored**. One model behaviour per task, rendered
  into every topology by :func:`fsllm.team.script_for`. Holding one model fixed
  across four topologies is what makes a difference between two topologies the
  *topology's*; it is also what makes the accuracy column a fact about this
  file, which is why the file declares it and ``load_behaviours`` refuses one
  that does not.

* ``packets.json`` -- **derived and authored, in two declared layers.** The
  delegation packets for the round-trip measurement. Derived are the ones the
  three topologies actually build; authored are the awkward-but-real ones, each
  with a note saying which piece of framing it collides with. Reporting one
  blended rate over the two would hide the finding, exactly as Part 13 recorded
  for its grammar cases.

**Eight properties, verified before anything is written.** The generator exits
rather than writing a file that fails one.

1. Every supplier a task names has terms in ``supplier-terms.md``, after the
   one normalisation the corpus needs (``Meridian Components Ltd`` in the
   catalogue, ``Meridian Components`` in the terms).
2. Every gold is produced by running the real tool, never typed.
3. Every join task genuinely needs two tools: the gold is not in the result of
   the first call.
4. Every behaviour's calls name tools that exist and arguments they accept.
5. Replayed through the solo loop, every behaviour reaches its task's gold.
6. Every behaviour's plan names the members it delegates to, or the supervisor's
   router finds nobody and the run silently becomes a no-op.
7. Every member a behaviour names is a member of the team.
8. The ``prose`` dialect loses at least one field on every packet that carries
   more than a role and an objective -- the structural claim the chapter makes,
   checked rather than asserted.

Regeneration is byte-identical: every dict is written with sorted keys and every
list is built in a fixed order.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PART = HERE.parent
if str(PART) not in sys.path:
    sys.path.insert(0, str(PART))

PARTS = PART.parent
BRIDGE = PARTS / "part-12-graph-rag" / "data" / "bridge"
DATA13 = PARTS / "part-13-agent-loop" / "data"
CORPUS = PARTS / "part-07-chunking-embeddings" / "data" / "corpus"

_LEAD = re.compile(
    r"^(.+?) (?:quotes a replacement lead time of|replaces a faulty unit in) "
    r"([a-z]+) working days\.$",
    re.MULTILINE,
)
_CERT = re.compile(r"^(.+?) holds certification (BS-\d+)\.$", re.MULTILINE)

NORMALISE = {"Meridian Components Ltd": "Meridian Components"}
"""The catalogue's supplier names, as the terms document spells them.

One entry, and it is not tidying. The two documents were written by different
hands about the same company, which is what a join across two sources looks like
in any real system -- Part 12 measured the false-merge rate this creates. It is
here as data so the ``supplier`` tool and the fixture normalise identically.
"""


# --- supply.json --------------------------------------------------------------


def build_supply() -> dict[str, dict[str, Any]]:
    """Lead time and certification per supplier, read from the bridge documents."""
    text = (BRIDGE / "supplier-terms.md").read_text(encoding="utf-8")
    leads = {name.strip(): days for name, days in _LEAD.findall(text)}
    certs = {name.strip(): code for name, code in _CERT.findall(text)}
    if set(leads) != set(certs):
        raise SystemExit(
            f"supplier-terms.md states lead times for {sorted(leads)} and certifications "
            f"for {sorted(certs)}. The document changed; fix the patterns, not the file."
        )
    if not leads:
        raise SystemExit("supplier-terms.md yielded no suppliers; the patterns no longer match")
    return {
        name: {"lead_time_working_days": leads[name], "certification": certs[name]}
        for name in sorted(leads)
    }


def load_facts() -> dict[str, dict[str, Any]]:
    """Part 13's catalogue table. Named by the part that owns it, never ``parents[1]``."""
    payload = json.loads((DATA13 / "facts.json").read_text(encoding="utf-8"))
    rows: dict[str, dict[str, Any]] = payload["rows"]
    return rows


# --- tasks.json ---------------------------------------------------------------

JOIN_SKUS = ("SKU-0907", "SKU-1140", "SKU-2201")
"""One product per supplier, so the derived joins cover all three lead times."""

PRICE_SKUS = ("SKU-0909", "SKU-0908")

AUTHORED_TASKS: list[dict[str, Any]] = [
    {
        "id": "t-policy-window",
        "question": "A customer wants to send back an unused dock. How many days do they have?",
        "gold": "thirty",
        "needs": ["search"],
        "label": "one article, one specialist, nothing to join",
    },
    {
        "id": "t-policy-small",
        "question": (
            "A customer wants to return a cable that cost under twenty pounds. "
            "Do they have to post it back?"
        ),
        "gold": "keep",
        "needs": ["search"],
        "label": "the answer is a policy exception, not a number",
    },
    {
        "id": "t-cert",
        "question": "An auditor asks which certification covers the supplier of SKU-3382.",
        "gold": "BS-6218",
        "needs": ["lookup", "supplier"],
        "label": "a join whose far end is a code rather than a quantity",
    },
]


def build_tasks(registry: Any, facts: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Derive the join and arithmetic tasks; verify each gold by running the tools."""
    from fsllm.types import ToolCall

    def run(tool: str, arguments: dict[str, Any]) -> str:
        result = registry.run(ToolCall(f"gen-{tool}", tool, arguments))
        if not result.ok:
            raise SystemExit(f"{tool}{arguments} failed while deriving a task: {result.content}")
        return str(result.content)

    derived: list[dict[str, Any]] = []
    for sku in JOIN_SKUS:
        row = facts[sku]
        supplier = NORMALISE.get(str(row["supplier"]), str(row["supplier"]))
        catalogue = run("lookup", {"sku": sku})
        terms = json.loads(run("supplier", {"supplier": supplier}))
        gold = str(terms["lead_time_working_days"])

        # Property three: this is a join, so the first call must not answer it.
        if gold in catalogue:
            raise SystemExit(
                f"{sku}: the lead time {gold!r} is already in the catalogue row, so one "
                "lookup answers this and it is not a join."
            )
        derived.append(
            {
                "id": f"t-join-{sku.lower()}",
                "question": (
                    f"{sku} is faulty and needs replacing. How many working days "
                    "does its supplier quote?"
                ),
                "gold": gold,
                "needs": ["lookup", "supplier"],
                "label": f"two hops: {sku} -> {supplier} -> lead time",
            }
        )

    for sku in PRICE_SKUS:
        row = facts[sku]
        total = round(float(row["price_gbp"]) * 3, 2)
        gold = run("calculate", {"expression": f"{row['price_gbp']} * 3"})
        if abs(float(gold) - total) > 1e-9:
            raise SystemExit(f"{sku}: the calculator says {gold}, the arithmetic says {total}")
        derived.append(
            {
                "id": f"t-total-{sku.lower()}",
                "question": f"A customer ordered three of {sku}. What is the line total?",
                "gold": gold,
                "needs": ["lookup", "calculate"],
                "label": f"two hops: {sku} -> price -> arithmetic",
            }
        )

    for task in AUTHORED_TASKS:
        for tool in task["needs"]:
            if tool not in registry:
                raise SystemExit(f"{task['id']} needs {tool!r}, which is not registered")

    return {
        "derived": [dict(row, kind="lookup") for row in derived],
        "authored": [dict(row, kind="lookup") for row in AUTHORED_TASKS],
    }


# --- behaviours.json ----------------------------------------------------------


def build_behaviours(
    tasks: dict[str, list[dict[str, Any]]], facts: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """One authored behaviour per task, in the shape every topology renders from.

    ``needs`` and ``blocked`` are the halves that make the fixture respect the
    mechanism it measures. A specialist asked for a supplier's lead time cannot
    answer when the supplier's *name* did not cross the boundary, so the
    behaviour declares the fact it needs and what it says when that fact is
    missing. Scripting it to answer anyway would let the fixture assert that the
    boundary is lossless, which is the whole thing under test -- Part 14's rule,
    found the same way.
    """
    out: dict[str, dict[str, Any]] = {}
    for row in tasks["derived"] + tasks["authored"]:
        task_id = str(row["id"])
        gold = str(row["gold"])
        needs = list(row["needs"])
        if needs == ["lookup", "supplier"]:
            sku = _sku_in(str(row["question"])) or "SKU-3382"
            supplier = NORMALISE.get(str(facts[sku]["supplier"]), str(facts[sku]["supplier"]))
            out[task_id] = {
                "answers": {
                    "solo": gold,
                    "catalogue": f"{sku} is supplied by {supplier}.",
                    "logistics": gold,
                },
                "blocked": {
                    "logistics": "I was not told which supplier, so I cannot look up its terms."
                },
                "calls": [
                    {
                        "by": "catalogue",
                        "tool": "lookup",
                        "arguments": {"sku": sku},
                        "thought": "Which supplier makes this?",
                    },
                    {
                        "by": "logistics",
                        "tool": "supplier",
                        "arguments": {"supplier": supplier},
                        "thought": "Now the supplier's own terms.",
                    },
                ],
                "needs": {"logistics": [supplier]},
                "plan": "catalogue first, then logistics",
            }
        elif needs == ["lookup", "calculate"]:
            sku = _sku_in(str(row["question"])) or "SKU-0909"
            price = facts[sku]["price_gbp"]
            out[task_id] = {
                "answers": {
                    "solo": gold,
                    "catalogue": f"{sku} sells for {price} pounds.",
                    "pricing": gold,
                },
                "blocked": {"pricing": "I was not told the unit price, so I cannot total it."},
                "calls": [
                    {
                        "by": "catalogue",
                        "tool": "lookup",
                        "arguments": {"sku": sku},
                        "thought": "What does one cost?",
                    },
                    {
                        "by": "pricing",
                        "tool": "calculate",
                        "arguments": {"expression": f"{price} * 3"},
                        "thought": "Three of them.",
                    },
                ],
                "needs": {"pricing": [str(price)]},
                "plan": "catalogue first, then pricing",
            }
        else:
            out[task_id] = {
                "answers": {"solo": gold, "policy": gold},
                "blocked": {},
                "calls": [
                    {
                        "by": "policy",
                        "tool": "search",
                        "arguments": {"query": _query_for(task_id)},
                        "thought": "Which article covers this?",
                    }
                ],
                "needs": {},
                "plan": "policy only",
            }
    return out


def _sku_in(question: str) -> str:
    match = re.search(r"SKU-\d+", question)
    return match.group(0) if match else ""


def _query_for(task_id: str) -> str:
    return {
        "t-policy-window": "returns window thirty days unused",
        "t-policy-small": "cables adapters under twenty pounds do not need to be sent back",
    }.get(task_id, "returns policy")


# --- packets.json -------------------------------------------------------------

AUTHORED_PACKETS: list[dict[str, Any]] = [
    {
        "id": "p-newline-constraint",
        "collision": "a constraint holding a newline; the labelled reader loses the tail",
        "packet": {
            "role": "logistics",
            "objective": "Find the replacement lead time.",
            "constraints": ["Quote working days.\nNever calendar days."],
        },
    },
    {
        "id": "p-empty-context-item",
        "collision": "a filtered context slice that came back empty for one turn",
        "packet": {
            "role": "catalogue",
            "objective": "Read the catalogue row.",
            "context": ["", "The customer ordered twelve units."],
        },
    },
    {
        "id": "p-label-in-context",
        "collision": "a fact that begins with a word the reader treats as a field label",
        "packet": {
            "role": "policy",
            "objective": "Find the returns window.",
            "context": ["Objective: reduce the refund backlog this quarter."],
        },
    },
    {
        "id": "p-multiline-objective",
        "collision": "an objective a person wrapped across two lines",
        "packet": {
            "role": "policy",
            "objective": "Find the returns window,\nand say where it starts counting.",
        },
    },
    {
        "id": "p-bulleted-constraint",
        "collision": "a constraint already written as a bullet by the supervisor",
        "packet": {
            "role": "pricing",
            "objective": "Total the line.",
            "constraints": ["- round to two decimal places"],
        },
    },
    {
        "id": "p-bare",
        "collision": "",
        "packet": {"role": "policy", "objective": "Look into the refund backlog."},
    },
]
"""Six awkward-but-real packets, each with the framing it collides with.

The last one collides with nothing and is the most interesting row in the table:
a role and an objective and nothing else is the *"look into this"* delegation
bryanyzhu's lesson opens by warning about, and it is the one packet every
dialect carries perfectly. The dialect that loses nothing here is the one that
had nothing to lose.
"""


def build_packets(registry: Any) -> dict[str, list[dict[str, Any]]]:
    """The packets the topologies build (derived) and the awkward ones (authored)."""
    import worked_example as we

    from fsllm.handoff import Packet

    derived: list[dict[str, Any]] = []
    for member in we.MEMBERS:
        packet = we.packet_for(member, "SKU-0907 is faulty and needs replacing.", context=())
        derived.append(
            {
                "id": f"p-{member.name}",
                "collision": "",
                "packet": packet.to_json(),
            }
        )
    for name in registry.names:
        if name not in {tool for member in we.MEMBERS for tool in member.tools}:
            raise SystemExit(f"tool {name!r} is registered but reachable by no member")

    authored: list[dict[str, Any]] = []
    for row in AUTHORED_PACKETS:
        packet = Packet.from_json(row["packet"])
        authored.append(
            {"id": row["id"], "collision": row["collision"], "packet": packet.to_json()}
        )
    return {"derived": derived, "authored": authored}


# --- the properties -----------------------------------------------------------


def verify_behaviours(
    tasks: dict[str, list[dict[str, Any]]], behaviours: dict[str, dict[str, Any]], registry: Any
) -> None:
    """Properties four to seven, each by running the thing rather than reading it."""
    import worked_example as we

    from fsllm.agent import Limits, ToolLoop, replay
    from fsllm.bench import GoldVerifier, Task
    from fsllm.team import script_for

    members = {member.name for member in we.MEMBERS} | {"solo", "supervisor"}
    verifier = GoldVerifier()
    for row in tasks["derived"] + tasks["authored"]:
        task_id, behaviour = str(row["id"]), behaviours[str(row["id"])]

        for call in behaviour["calls"]:
            if call["tool"] not in registry:
                raise SystemExit(f"{task_id}: calls {call['tool']!r}, which is not registered")
            if call["by"] not in members:
                raise SystemExit(f"{task_id}: assigns a call to {call['by']!r}, not a member")
        for who in list(behaviour["answers"]) + list(behaviour["needs"]):
            if who not in members:
                raise SystemExit(f"{task_id}: names {who!r}, which is not a member")

        plan = str(behaviour["plan"]).lower()
        delegated = {call["by"] for call in behaviour["calls"]}
        unnamed = sorted(who for who in delegated if who.lower() not in plan)
        if unnamed:
            raise SystemExit(
                f"{task_id}: the plan {behaviour['plan']!r} does not name {unnamed}, so the "
                "supervisor's router would find nobody and the run would answer nothing."
            )

        task = Task(id=task_id, kind="lookup", question=str(row["question"]), gold=str(row["gold"]))
        loop = ToolLoop(system=we.ROLE, registry=registry, limits=Limits(max_steps=8))
        run = replay(loop, task.question, list(script_for(behaviour, member="solo")))
        if not verifier.check(task, run.answer).passed:
            raise SystemExit(
                f"{task_id}: the solo script answers {run.answer!r}, which does not "
                f"contain the gold {row['gold']!r}"
            )
        if list(run.tools_used()) != [call["tool"] for call in behaviour["calls"]]:
            raise SystemExit(
                f"{task_id}: the solo run used {list(run.tools_used())}, the behaviour "
                f"declares {[c['tool'] for c in behaviour['calls']]}"
            )


def verify_packets(packets: dict[str, list[dict[str, Any]]]) -> None:
    """Property eight: the prose dialect's losses are structural, not bad luck."""
    from fsllm.handoff import DIALECTS, Packet, losses, round_trip, structural, survives

    if set(structural("prose")) != {
        "context",
        "tools",
        "constraints",
        "max_steps",
        "max_usd",
        "returns",
        "depth",
    }:
        raise SystemExit("the prose dialect's structural loss set has moved; the chapter quotes it")

    for layer, rows in packets.items():
        for row in rows:
            packet = Packet.from_json(row["packet"])
            carries_more = set(packet.populated) - {"role", "objective"}
            if carries_more and survives(packet, dialect="prose"):
                raise SystemExit(
                    f"{layer}/{row['id']}: prose kept {sorted(carries_more)}, which it has no "
                    "slot for. The dialect or the instrument changed."
                )
            # A packet carrying only the two fields prose *does* have must survive
            # it -- unless the row declares a collision, which is what the column
            # is for. `p-multiline-objective` is the case that separates the two:
            # prose has a slot for an objective and still loses one written across
            # two lines, so its loss there is collisional rather than structural.
            if not carries_more and not row["collision"] and not survives(packet, dialect="prose"):
                raise SystemExit(
                    f"{layer}/{row['id']}: prose lost a packet carrying only a role and an "
                    "objective, and declares no collision to explain it."
                )
            if not survives(packet, dialect="json"):
                raise SystemExit(
                    f"{layer}/{row['id']}: json lost "
                    f"{[item.kind for item in losses(packet, round_trip(packet, dialect='json'))]}; "
                    "the lossless dialect is the control and it must stay lossless."
                )
            for dialect in DIALECTS:
                round_trip(packet, dialect=dialect)  # must not raise on any row


# --- writing ------------------------------------------------------------------


def write(name: str, payload: dict[str, Any]) -> None:
    (HERE / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    supply = build_supply()
    write(
        "supply.json",
        {
            "source": "derived",
            "generator": "parts/part-18-multi-agent/data/make_fixtures.py",
            "from": "supplier-terms.md of Part 12's four bridge documents",
            "normalise": NORMALISE,
            "rows": supply,
        },
    )
    print(f"supply.json: {len(supply)} suppliers, each read from its own sentence")

    facts = load_facts()
    named = {NORMALISE.get(str(row["supplier"]), str(row["supplier"])) for row in facts.values()}
    unknown = sorted(name for name in named if name not in supply and name != "bought direct")
    if unknown:
        raise SystemExit(
            f"the catalogue names {unknown}, which supplier-terms.md does not cover. "
            "Add a normalisation or drop the task; a join to a supplier with no terms "
            "answers nothing and says nothing about why."
        )

    import worked_example as we

    registry = we.build_registry()
    tasks = build_tasks(registry, facts)
    write(
        "tasks.json",
        {
            "source": "derived+authored",
            "generator": "parts/part-18-multi-agent/data/make_fixtures.py",
            "layers": tasks,
        },
    )
    print(f"tasks.json: {len(tasks['derived'])} derived, {len(tasks['authored'])} authored")

    behaviours = build_behaviours(tasks, facts)
    verify_behaviours(tasks, behaviours, registry)
    write(
        "behaviours.json",
        {
            "source": "authored",
            "generator": "parts/part-18-multi-agent/data/make_fixtures.py",
            "note": (
                "One model behaviour per task, rendered per topology by "
                "fsllm.team.script_for. Every accuracy derived from this file is a "
                "fact about this file. `needs` and `blocked` are what stop the "
                "fixture from asserting that the delegation boundary is lossless."
            ),
            "behaviours": behaviours,
        },
    )
    blocked = sum(1 for row in behaviours.values() if row["blocked"])
    print(
        f"behaviours.json: {len(behaviours)} authored, {blocked} declare what a "
        "specialist says when the packet did not carry what it needs"
    )

    packets = build_packets(registry)
    verify_packets(packets)
    write(
        "packets.json",
        {
            "source": "derived+authored",
            "generator": "parts/part-18-multi-agent/data/make_fixtures.py",
            "layers": packets,
        },
    )
    print(
        f"packets.json: {len(packets['derived'])} derived, {len(packets['authored'])} "
        f"authored, prose has no slot for {len(structural_count())} of 9 fields"
    )


def structural_count() -> tuple[str, ...]:
    from fsllm.handoff import structural

    return structural("prose")


if __name__ == "__main__":
    main()
