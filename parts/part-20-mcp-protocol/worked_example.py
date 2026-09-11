"""Seven labs: a protocol from the frame up, and the two adapters nobody audits.

    uv run python parts/part-20-mcp-protocol/worked_example.py

Part 17 measured what a *runtime* makes of the tool you wrote. Part 18 measured
what a *delegation* does to an intent. Both boundaries are inside one process.
This one is not, and a process changes three things at once: the schema is
transported rather than derived, the transport is **versioned**, and the far end
is a program you did not write.

**Lab one -- the frames, and the rule everybody skips.** JSON-RPC 2.0 is four
shapes and one correlation rule. The rule is the ``id``, the audited stdio
client in this curriculum's pool never reads it, and one interleaved
notification is all it takes.

**Lab two -- what statelessness actually removes.** Two frames become zero. The
two revisions differ in seven fields and this prints them as subtraction rather
than prose.

**Lab three -- the cross-revision matrix.** Four pairings, five cells. The
interesting one is not the cell that fails.

**Lab four -- three boundaries, and the one that keeps everything.** The wire is
lossless. Establishing that is what makes every later number blame an adapter
rather than the protocol.

**Lab five -- presence is the wrong instrument here.** Three client adapters
over the reference SDK's own published schemas. The one that rebuilds every
parameter from scratch scores *highest* on Part 17's own fidelity, and it is the
worst of the three.

**Lab six -- what a tool result loses by leaving the process.** Part 13's seven
``ToolResult`` fields, and the four Part 15 instruments that go dark.

**Lab seven -- the prefix is somebody else's deployment now.** Stable in one
process, unstable across two, and ``2026-07-28`` is the first revision where the
server states whether you may cache it at all.

Everything runs offline and nothing here needs a model, a network or the ``mcp``
package. The reference SDK's answers are committed recordings in ``data/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fsllm.bridge import (
    ADAPTERS,
    adapt,
    blind_spot,
    cache_value,
    carriage,
    conformance,
    crossing,
    load_observations,
    observe,
    prefix_of,
    to_published,
    wire_survives,
)
from fsllm.contract import Contract
from fsllm.mcp import (
    ENVELOPES,
    REVISIONS,
    V2025,
    V2026,
    CacheHint,
    Client,
    InProcess,
    Notification,
    Server,
    ToolEntry,
    classify_rpc,
    decode,
    desynchronised,
    encode,
    exchange,
    handshake_frames,
    is_error_result,
)

DATA = Path(__file__).resolve().parent / "data"


# --------------------------------------------------------------------------
# The server both halves of this file talk to
# --------------------------------------------------------------------------


def authored() -> tuple[Contract, ...]:
    """Part 17's three probe tools, as their author meant them."""
    raw = json.loads((DATA / "tools.json").read_text())["tools"]
    return tuple(Contract.from_json(item) for item in raw)


def _handler(name: str) -> Any:
    def run(args: Any) -> Any:
        if name == "show_todos":
            return []
        if name == "plan_steps":
            if not isinstance(args.get("goal_id"), int):
                raise ValueError("goal_id must be an integer")
            return {"goal_id": args["goal_id"], "step_ids": list(range(len(args.get("steps", []))))}
        return {"task_id": args.get("task_id"), "status": "done"}

    return run


def notes_server(revision: str = V2026, *, flipped: bool = False, **kwargs: Any) -> Server:
    """Our stdlib server, carrying the three probe tools.

    ``flipped`` registers them in the other order, which is the second instance
    behind a load balancer. A stateless protocol has no sticky routing, so
    consecutive calls are *expected* to reach different instances -- and that is
    the only way a prefix's instability becomes visible at all.
    """
    order = list(reversed(authored())) if flipped else list(authored())
    tools = [
        ToolEntry(c.name, c.description, to_published(c)["inputSchema"], handler=_handler(c.name))
        for c in order
    ]
    return Server("notes", tools, revision=revision, resources={"notes://a": "hello"}, **kwargs)


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


# --------------------------------------------------------------------------
# Lab one -- the frames, and the rule everybody skips
# --------------------------------------------------------------------------


def _lab_one() -> None:
    rule("Lab 1 -- four shapes and one correlation rule")

    client = Client(V2026)
    request = client.build("tools/call", {"name": "plan_steps", "arguments": {"goal_id": 1}})
    print("A stateless request, as it goes on the wire:")
    print("   ", encode(request).strip()[:150] + "...")
    print(f"    and it reads back identical: {decode(encode(request)) == request}")

    print("\nEvery request carries its own protocol version, because there is no")
    print("session to have announced it once:")
    for key, value in (request.params.get("_meta") or {}).items():
        print(f"    {key} = {json.dumps(value)}")

    # The rule. A server may emit a notification at any time -- progress, a log
    # line, a changed tool list -- and a notification has no id, so it produces
    # a line that answers nothing.
    chatter = {0: [Notification("notifications/message", {"level": "info", "data": "scanning"})]}
    calls = [("tools/list", {}), ("tools/list", {})]
    correlated, naive = desynchronised(notes_server(), calls, chatter)

    print("\nOne log notification arrives between a request and its answer.")
    print(f"    a client that matches on `id`  : {correlated} answers on the wrong question")
    print(f"    a client that reads one line   : {naive} answers on the wrong question")
    print("\n    The second is not an exception. It is `result.get('tools', [])`")
    print("    returning [] -- a well-formed frame, no error anywhere, and an")
    print("    empty tool list that the caller reports as 'the server has no tools'.")

    naive_client = Client(V2026, correlate=False)
    transport = InProcess(notes_server(), chatter)
    answer = naive_client.call(transport, "tools/list", {})
    print(f"\n    demonstrated: ok={answer.ok} tools={(answer.result or {}).get('tools', [])}")


# --------------------------------------------------------------------------
# Lab two -- what statelessness removes
# --------------------------------------------------------------------------


def _lab_two() -> None:
    rule("Lab 2 -- two frames become zero")

    def show(value: Any) -> str:
        if isinstance(value, tuple):
            return " + ".join(value) if value else "(none)"
        return str(value) if value != "" else "(none)"

    print(f"{'field':18} {V2025:>26} {V2026:>26}")
    print("-" * 72)
    for name in ENVELOPES[V2025].differences(ENVELOPES[V2026]):
        print(
            f"{name:18} {show(getattr(ENVELOPES[V2025], name)):>26} "
            f"{show(getattr(ENVELOPES[V2026], name)):>26}"
        )

    print(
        f"\nFrames before the first useful call: {handshake_frames(V2025)} -> {handshake_frames(V2026)}"
    )
    print("Paid on every new connection, which on a serverless deployment is")
    print("every request.\n")

    for revision in REVISIONS:
        ex = exchange(Client(revision), notes_server(revision), [("tools/list", {})])
        print(f"    {revision}: {len(ex.frames)} frames, {ex.bytes_on_wire} bytes on the wire")

    print("\nStateless does not mean your server cannot remember anything. It means")
    print("the *protocol* does not: mint a handle from one call and let the model")
    print("pass it back as an ordinary argument, the way HTTP APIs always have.")


# --------------------------------------------------------------------------
# Lab three -- the matrix
# --------------------------------------------------------------------------


def _lab_three() -> None:
    rule("Lab 3 -- crossing the revisions, and the cell that worries you")

    calls = [("tools/list", {}), ("tools/call", {"name": "show_todos", "arguments": {}})]
    print(f"{'client':12} {'server':12} {'strict':>7} {'ok':>6} {'refused at':>12}  faults")
    print("-" * 72)
    rows = []
    for client_rev in REVISIONS:
        for server_rev in REVISIONS:
            for strict in (True, False) if server_rev == V2025 else (True,):
                ex = exchange(Client(client_rev), notes_server(server_rev, strict=strict), calls)
                rows.append((client_rev, server_rev, strict, ex))
                print(
                    f"{client_rev:12} {server_rev:12} {strict!s:>7} {ex.ok!s:>6} "
                    f"{ex.refused_at or '-':>12}  {'/'.join(ex.faults) or '-'}"
                )

    print("\nThe old client meeting the new server is refused at its very first")
    print("frame, with an error naming both versions. Loud, immediate, and the")
    print("fault class is `protocol` -- so no retry ladder will touch it, which is")
    print("right: the fix is a different client.\n")

    silent = [r for r in rows if r[0] != r[1] and r[3].ok]
    for client_rev, server_rev, strict, _ in silent:
        print(
            f"The cell to worry about: {client_rev} client -> {server_rev} server (strict={strict})"
        )
    print("    It *works*. `_meta` is an extension point, so an unknown key is not")
    print("    an error -- the client announces 2026-07-28, nobody reads it, and")
    print("    the call succeeds. One direction fails safely; the other succeeds")
    print("    unsafely, and only the second one reaches production.")


# --------------------------------------------------------------------------
# Lab four -- three boundaries
# --------------------------------------------------------------------------


def sdk_published() -> list[dict[str, Any]]:
    """What the reference SDK put on the wire for the same three functions."""
    return list(json.loads((DATA / "contracts.json").read_text())["tools"])


def _lab_four() -> None:
    rule("Lab 4 -- three boundaries, and the only one that keeps everything")

    published = sdk_published()
    ours = [t.published() for t in notes_server().tools]
    print("Stage 2, the transport, on every tool from both implementations:")
    print(
        f"    lossless: {all(wire_survives(t) for t in published + ours)}"
        f"  ({len(published) + len(ours)} tools)"
    )
    print("\n    That is the control. Every number below subtracts from it, so")
    print("    'MCP loses your schema' and 'your client loses your schema' stop")
    print("    being the same sentence.\n")

    print("Stage 1, the server's derivation. What the reference SDK made of")
    print("three Google-style docstrings:")
    for tool in published:
        described = sum(
            1
            for s in (tool["inputSchema"].get("properties") or {}).values()
            if s.get("description")
        )
        titled = sum(
            1
            for s in (tool["inputSchema"].get("properties") or {}).values()
            if s.get("title") and not s.get("description")
        )
        leak = "Args:" in tool["description"] or "Returns:" in tool["description"]
        closed = tool["inputSchema"].get("additionalProperties") is False
        print(
            f"    {tool['name']:14} docstring leaked={leak!s:5} "
            f"arg descriptions={described}  titles-from-names={titled}  closed={closed}"
        )

    print("\n    Zero argument descriptions on any tool, and `goal_id` arrives")
    print("    carrying the string 'Goal Id'. Part 17 found `strands` inventing")
    print("    'Parameter goal_id' at a different boundary; the audited stdio")
    print("    client invents the same thing at a third. Every automated check")
    print("    for the *presence* of a description passes on all three.")


# --------------------------------------------------------------------------
# Lab five -- presence against faithfulness
# --------------------------------------------------------------------------


def _lab_five() -> None:
    rule("Lab 5 -- the adapter that scores best is the worst one")

    by_name = {c.name: c for c in authored()}
    published = {t["name"]: t for t in sdk_published()}

    print(
        f"{'tool':14} {'dialect':13} {'present':>9} {'faithful':>9} {'unfaithful':>11} {'invented':>9}"
    )
    print("-" * 72)
    totals: dict[str, list[int]] = {d: [0, 0, 0, 0] for d in ADAPTERS}
    for name, tool in sorted(published.items()):
        for dialect in ADAPTERS:
            got = crossing(by_name[name], tool, dialect)
            print(
                f"{name:14} {dialect:13} {got.delivered.kept:>4}/{got.delivered.total:<4} "
                f"{got.faithful.kept:>4}/{got.faithful.total:<4} "
                f"{got.unfaithful:>11} {len(got.invented):>9}"
            )
            row = totals[dialect]
            row[0] += got.delivered.kept
            row[1] += got.faithful.kept
            row[2] += got.unfaithful
            row[3] += len(got.invented)

    print("-" * 72)
    for dialect, row in totals.items():
        print(f"{'TOTAL':14} {dialect:13} {row[0]:>9} {row[1]:>9} {row[2]:>11} {row[3]:>9}")

    print("\n    `rebuilt` -- the dialect that reconstructs every parameter from")
    print("    `type` and `description` alone -- scores HIGHEST on presence and")
    print("    invents most. It is not better. It fills the fields it is scored")
    print("    on with values nobody wrote, which is why `faithfulness` had to")
    print("    exist: Part 17's `fidelity` measures dropping and this boundary")
    print("    also does inventing, and a metric that cannot fall is not strict.")

    steps = adapt(published["plan_steps"], "rebuilt")["parameters"]["properties"]["steps"]
    print(f"\n    And what it does to `list[str]`: {json.dumps(steps)}")
    print("    An array with no `items` is not a vaguer schema. It is an invalid")
    print("    one -- a provider will refuse the tool block outright.")

    for claim in crossing(by_name["plan_steps"], published["plan_steps"], "rebuilt").invented:
        print(f"    invented: {claim}")


# --------------------------------------------------------------------------
# Lab six -- what a result loses by leaving the process
# --------------------------------------------------------------------------


def _lab_six() -> None:
    rule("Lab 6 -- Part 13's tool result, across a process")

    for row in carriage():
        print(f"    {row.field:12} {row.kind:8} {row.where}")

    print("\n    Two absent, two the caller already had, two carried -- and one,")
    print("    `error`, arriving only as English prose inside the result content.")

    server = notes_server()
    client = Client(V2026)
    transport = InProcess(server)
    missing = client.call(transport, "tools/call", {"name": "nope", "arguments": {}})
    raised = client.call(transport, "tools/call", {"name": "plan_steps", "arguments": {}})

    print("\n    A tool that does not exist, and a tool that raised:")
    for label, response in (("unknown tool", missing), ("tool raised", raised)):
        result = response.result or {}
        text = result["content"][0]["text"]
        print(
            f"      {label:13} frame ok={response.ok}  isError={is_error_result(response)}  "
            f"keys={sorted(k for k in result if k != '_meta')}"
        )
        print(f"      {'':13} text={text!r}")

    print("\n    Identical shape. One can never be fixed by a retry and the other")
    print("    sometimes can, and telling them apart means matching substrings")
    print("    against a sentence a server author wrote for a human -- which is")
    print("    exactly the stop-rule construction Part 14 scored at 4 of 8.\n")

    for item in blind_spot():
        print(f"    goes dark: {item}")

    # And a frame-level error, which *is* classifiable, for contrast.
    bad = client.call(transport, "resources/read", {"uri": "notes://gone"})
    assert bad.error is not None
    print(
        f"\n    For contrast, a frame-level error is classifiable: "
        f"code={bad.error.code} -> {classify_rpc(bad.error)}"
    )
    print("    Note the code moved: 2025-11-25 answered -32002 here and SEP-2164")
    print("    replaced it with the standard -32602. A client matching on the")
    print("    literal -32002 does not start erroring -- it stops recognising.")


# --------------------------------------------------------------------------
# Lab seven -- the prefix
# --------------------------------------------------------------------------


def _lab_seven() -> None:
    rule("Lab 7 -- tools/list is a prefix, and now it is somebody else's fleet")

    cases = [
        ("sorted, one instance", prefix_of(notes_server())),
        ("sorted, two instances", prefix_of(notes_server(), notes_server(flipped=True))),
        ("unsorted, one instance", prefix_of(notes_server(sort_tools=False))),
        (
            "unsorted, two instances",
            prefix_of(notes_server(sort_tools=False), notes_server(sort_tools=False, flipped=True)),
        ),
    ]
    for label, pre in cases:
        print(f"    {label:24} {pre.describe()}")

    print("\n    An unsorted tool list is perfectly stable within one process --")
    print("    a dict preserves insertion order, so calling twice proves nothing.")
    print("    It differs between two processes. And no session means no sticky")
    print("    routing, so hitting two instances is not bad luck, it is the")
    print("    deployment 2026-07-28 exists to enable.\n")

    permitted = CacheHint(60_000, "public")
    priced = [
        (
            "stable, server permits caching",
            prefix_of(notes_server(cache=permitted), notes_server(cache=permitted, flipped=True)),
        ),
        (
            "unstable, server permits caching",
            prefix_of(
                notes_server(cache=permitted, sort_tools=False),
                notes_server(cache=permitted, sort_tools=False, flipped=True),
            ),
        ),
        ("stable, server forbids caching", prefix_of(notes_server())),
    ]
    print("    Priced over ten calls, against not caching at all:")
    for label, pre in priced:
        print(f"      {label:34} {cache_value(pre, 10):.3f}x")

    print("\n    Part 13 measured 1.24x for an unstable prefix in one process.")
    print("    The number survives the move; what changed is who decides it.")
    print("    The reference SDK ships ttlMs=0 -- never cache, the safe default,")
    print("    and the one that forgoes the saving. rohitg00's stdlib server")
    print("    ships sixty seconds, public. Neither is wrong and they disagree.")


# --------------------------------------------------------------------------


def _conformance() -> None:
    rule("Checking our reading of the specification against the reference one")
    scenarios = json.loads((DATA / "scenarios.json").read_text())["scenarios"]
    ours = observe(scenarios, server=notes_server(), implementation="fsllm")
    theirs = load_observations(DATA / "observations.json")
    report = conformance(ours, theirs)
    print(f"    {report.describe()}")
    print(f"\n    {len(scenarios)} scenarios, four of them refusals. Two")
    print("    implementations agreeing on every well-formed request agree about")
    print("    a happy path, not about a protocol.")
    for row in sorted(ours, key=lambda o: o.scenario):
        print(f"      {row.scenario:22} {row.outcome}")


def main() -> int:
    print(f"Part 20 -- MCP from the protocol up ({len(authored())} tools, revisions {REVISIONS})")
    _lab_one()
    _lab_two()
    _lab_three()
    _lab_four()
    _lab_five()
    _lab_six()
    _lab_seven()
    _conformance()
    print("\ndone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
