"""Generate Part 20's fixtures, verifying twelve properties before writing any.

Four files, and the discipline this repository has kept since Part 06: a
fixture whose property is assumed is a fixture that quietly stops demonstrating
what it was built for. Part 19's generator refused its first run because six of
the twelve questions it inherited were answerable in one hop; this one checks
every claim the chapter makes before it writes a byte.

What it writes:

* ``tools.json`` -- the three Part 17 probe tools as **authored** contracts.
  The truth the whole part subtracts from, written by hand here rather than
  derived, because a derivation is one of the things being measured.
* ``scenarios.json`` -- protocol scenarios as data. Neither implementation
  writes the questions, which is Part 16's rule: ten graphs were described as
  data so that neither runtime was the source.
* ``contracts.json`` -- what the reference SDK actually published for those
  three functions, captured over real stdio from a subprocess.
* ``observations.json`` -- what the reference SDK did with every scenario.

The last two need ``mcp`` installed. It is an optional extra CI installs, so
regenerating is a normal ``make setup`` away; the committed recordings are what
make the rest of the part run offline.

Run: ``uv run python parts/part-20-mcp-protocol/data/make_fixtures.py``
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from fsllm.bridge import (  # noqa: E402
    ADAPTERS,
    Observation,
    adapt,
    crossing,
    dropped_over_wire,
    observe,
    prefix_of,
    save_observations,
    to_contract,
    to_published,
    wire_survives,
)
from fsllm.contract import Contract, Param  # noqa: E402
from fsllm.mcp import (  # noqa: E402
    REVISIONS,
    V2025,
    V2026,
    VERSION_KEY,
    CacheHint,
    Client,
    Notification,
    Server,
    ToolEntry,
    desynchronised,
    exchange,
    handshake_frames,
)

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# The stimulus, authored
# --------------------------------------------------------------------------

AUTHORED: tuple[Contract, ...] = (
    Contract(
        name="show_todos",
        description="List every todo on the board, goals and steps, oldest first.",
        params=(),
        closed=True,
    ),
    Contract(
        name="plan_steps",
        description="Break a goal into an ordered checklist of steps on the board.",
        params=(
            Param("goal_id", "integer", None, "The id of the goal to break down.", True),
            Param(
                "steps",
                "array",
                "string",
                "Short descriptions of the steps to take, in order.",
                True,
            ),
        ),
        closed=True,
    ),
    Contract(
        name="complete_task",
        description="Mark a todo done and record a short summary of what was accomplished.",
        params=(
            Param("task_id", "integer", None, "The id of the todo to mark done.", True),
            Param("result", "string", None, "A short summary of what was accomplished.", True),
        ),
        closed=True,
    ),
)
"""Part 17's :data:`fsllm.ports.PROBE_TOOLS`, as their authors meant them.

Identical stimulus, fourth boundary. Part 17 handed these three functions to
eight runtimes; this hands the same three across a process.
"""


SCENARIOS: tuple[dict[str, Any], ...] = (
    {"name": "tools_list", "method": "tools/list", "params": {}},
    {"name": "discover", "method": "server/discover", "params": {}},
    {
        "name": "call_ok",
        "method": "tools/call",
        "params": {"name": "plan_steps", "arguments": {"goal_id": 1, "steps": ["a", "b"]}},
    },
    {
        "name": "call_unknown_tool",
        "method": "tools/call",
        "params": {"name": "no_such_tool", "arguments": {}},
    },
    {
        "name": "call_wrong_type",
        "method": "tools/call",
        "params": {"name": "plan_steps", "arguments": {"goal_id": "one", "steps": ["a"]}},
    },
    {
        "name": "call_extra_argument",
        "method": "tools/call",
        "params": {
            "name": "plan_steps",
            "arguments": {"goal_id": 1, "steps": ["a"], "colour": "blue"},
        },
    },
    {"name": "unknown_method", "method": "tools/nope", "params": {}},
    {"name": "no_meta", "method": "tools/list", "params": {}, "meta": False},
    {"name": "wrong_version", "method": "tools/list", "params": {}, "meta": "2019-01-01"},
)
"""Nine scenarios, four of which are refusals.

The refusals are the half that matters. Two implementations agreeing on every
well-formed request agree about a happy path, not about a protocol -- so a
missing ``_meta``, a stale version, an unknown method and an unknown tool are
all asked, and the answers are compared as carefully as the successes.
"""


def our_server(
    revision: str = V2026, *, reversed_registration: bool = False, **kwargs: Any
) -> Server:
    """Our stdlib server carrying the same three tools.

    ``reversed_registration`` models the second instance behind a load
    balancer: the same tools, registered in a different order. A stateless
    protocol means consecutive calls may reach either, so this is the only way
    to see a prefix that is stable within a process and unstable in a fleet.
    """
    order = list(reversed(AUTHORED)) if reversed_registration else list(AUTHORED)
    tools = [
        ToolEntry(
            name=c.name,
            description=c.description,
            input_schema=to_published(c)["inputSchema"],
            handler=_handler_for(c.name),
        )
        for c in order
    ]
    return Server("probe", tools, revision=revision, **kwargs)


def _handler_for(name: str) -> Any:
    def show_todos(args: Any) -> Any:
        return []

    def plan_steps(args: Any) -> Any:
        if not isinstance(args.get("goal_id"), int):
            raise ValueError("goal_id must be an integer")
        return {"goal_id": args["goal_id"], "step_ids": list(range(len(args.get("steps", []))))}

    def complete_task(args: Any) -> Any:
        return {"task_id": args.get("task_id"), "status": "done"}

    return {
        "show_todos": show_todos,
        "plan_steps": plan_steps,
        "complete_task": complete_task,
    }[name]


# --------------------------------------------------------------------------
# Driving the reference SDK over real stdio
# --------------------------------------------------------------------------

META = {
    "io.modelcontextprotocol/protocolVersion": V2026,
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "fsllm-fixture", "version": "1.0.0"},
}


def drive_sdk() -> tuple[list[dict[str, Any]], list[Observation], str]:
    """Run every scenario against the real SDK server and record the answers.

    A subprocess over real stdio rather than an in-process harness, because the
    point of the recording is what crossed a process boundary. Part 17 found
    that introspecting a runtime's objects and asking it a question give
    different answers; this part has no reason to expect otherwise.
    """
    from importlib.metadata import version

    sdk = version("mcp")
    proc = subprocess.Popen(
        [sys.executable, str(HERE / "probe_server.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def rpc(
        ident: int, method: str, params: dict[str, Any], meta: Any = "default"
    ) -> dict[str, Any]:
        body = dict(params)
        if meta is not False:
            body["_meta"] = dict(META) if meta == "default" else {**META, VERSION_KEY: meta}
        proc.stdin.write(  # type: ignore[union-attr]
            json.dumps({"jsonrpc": "2.0", "id": ident, "method": method, "params": body}) + "\n"
        )
        proc.stdin.flush()  # type: ignore[union-attr]
        line = proc.stdout.readline()  # type: ignore[union-attr]
        if not line:
            raise RuntimeError(f"no response from SDK server: {proc.stderr.read()[:800]}")
        return json.loads(line)

    listed = rpc(1, "tools/list", {})
    published = sorted(listed["result"]["tools"], key=lambda t: t["name"])

    rows: list[Observation] = []
    for index, scenario in enumerate(SCENARIOS, start=2):
        meta = scenario.get("meta", "default")
        answer = rpc(index, str(scenario["method"]), dict(scenario.get("params") or {}), meta)
        if "error" in answer:
            outcome = f"error:{answer['error']['code']}"
            keys: tuple[str, ...] = ()
        else:
            result = answer["result"]
            outcome = "error-result" if result.get("isError") else "ok"
            keys = tuple(sorted(k for k in result if k != "_meta"))
        rows.append(Observation("mcp", sdk, str(scenario["name"]), outcome, keys))

    proc.terminate()
    proc.wait(timeout=10)
    return published, rows, sdk


# --------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {label}{(' -- ' + detail) if detail else ''}")
    if not ok:
        raise SystemExit(f"property failed: {label}")


def verify(published: list[dict[str, Any]], _sdk_rows: list[Observation]) -> None:
    """Twelve properties. Every one of them is a claim the chapter makes."""
    print("Properties:")

    # 1 -- our own modelling is self-consistent, so a later difference is real.
    ok = all(to_contract(to_published(c), runtime="authored") == c for c in AUTHORED)
    check("1. authored contracts survive to_published -> to_contract", ok)

    # 2 -- the control. Every claim about stages 1 and 3 subtracts from this.
    ours = [t.published() for t in our_server().tools]
    check(
        "2. the transport is lossless on every tool, ours and the SDK's",
        all(wire_survives(t) for t in ours + published),
        f"{len(ours) + len(published)} tools",
    )

    # 3 -- the stage-1 finding: the SDK leaks whole docstrings.
    leaks = [t for t in published if "Args:" in t["description"] or "Returns:" in t["description"]]
    check("3. the SDK leaks its docstring into description", len(leaks) == 3, f"{len(leaks)}/3")

    # 4 -- and derives no argument descriptions at all, only titles.
    described = [
        name
        for t in published
        for name, spec in (t["inputSchema"].get("properties") or {}).items()
        if spec.get("description")
    ]
    titled = [
        name
        for t in published
        for name, spec in (t["inputSchema"].get("properties") or {}).items()
        if spec.get("title") and not spec.get("description")
    ]
    check(
        "4. the SDK derives 0 argument descriptions, only titles from the names",
        not described and len(titled) == 4,
        f"{len(described)} described, {len(titled)} titled",
    )

    # 5 -- additionalProperties is absent everywhere, so every schema is open.
    open_schemas = [t["name"] for t in published if "additionalProperties" not in t["inputSchema"]]
    check(
        "5. every SDK schema leaves additionalProperties open",
        len(open_schemas) == 3,
        f"{len(open_schemas)}/3",
    )

    # 6 -- THE inversion. The adapter that rebuilds scores highest on presence
    # and is the worst of the three, which is why `faithfulness` exists.
    plan = next(t for t in published if t["name"] == "plan_steps")
    authored = next(c for c in AUTHORED if c.name == "plan_steps")
    scored = {d: crossing(authored, plan, d) for d in ADAPTERS}
    inverted = (
        scored["rebuilt"].delivered.kept > scored["passthrough"].delivered.kept
        and scored["rebuilt"].unfaithful > scored["trimmed"].unfaithful
    )
    check(
        "6. presence prefers the worst adapter; faithfulness does not",
        inverted,
        " ".join(f"{d}={c.delivered.kept}/{c.faithful.kept}" for d, c in scored.items()),
    )

    # 7 -- `items` is what the rebuilding adapter destroys, and an array
    # without it is not merely vague, it is an invalid provider schema.
    block = adapt(plan, "rebuilt")
    steps = block["parameters"]["properties"]["steps"]
    check(
        "7. the rebuilding adapter drops `items` from list[str]",
        "items" not in steps and steps["type"] == "array",
        json.dumps(steps),
    )

    # 8 -- the handshake, and what statelessness removes.
    check(
        "8. handshake frames 2 -> 0 across the revisions",
        handshake_frames(V2025) == 2 and handshake_frames(V2026) == 0,
    )

    # 9 -- the cross-revision matrix has exactly one silent cell.
    calls = [("tools/list", {})]
    silent = []
    for cr in REVISIONS:
        for sr in REVISIONS:
            for strict in (True, False):
                ex = exchange(Client(cr), our_server(sr, strict=strict), calls)
                if cr != sr and ex.ok:
                    silent.append((cr, sr, strict))
    check(
        "9. exactly one cross-revision pairing succeeds without agreeing",
        len(silent) == 1 and silent[0][:2] == (V2026, V2025),
        str(silent),
    )

    # 10 -- one interleaved notification, and the id nobody reads.
    chat = {0: [Notification("notifications/message", {"level": "info"})]}
    correlated, naive = desynchronised(our_server(), [("tools/list", {}), ("tools/list", {})], chat)
    check(
        "10. correlation costs nothing and its absence costs an answer",
        correlated == 0 and naive > 0,
        f"correlate={correlated} naive={naive}",
    )

    # 11 -- the prefix is stable in one process and unstable in a fleet, which
    # is the failure statelessness creates and a single-process test cannot see.
    one = prefix_of(our_server(sort_tools=False))
    two = prefix_of(
        our_server(sort_tools=False), our_server(sort_tools=False, reversed_registration=True)
    )
    sorted_two = prefix_of(our_server(), our_server(reversed_registration=True))
    check(
        "11. an unsorted prefix is stable in one process, unstable across two",
        one.stable and not two.stable and sorted_two.stable,
        f"1 instance={one.stable} 2 instances={two.stable} sorted={sorted_two.stable}",
    )

    # 12 -- our reading of the specification matches the reference one.
    from fsllm.bridge import conformance as _conformance

    report = _conformance(observe(SCENARIOS, server=our_server()), _sdk_rows)
    check(
        "12. our stdlib server and the reference SDK agree on all nine",
        report.rate == 1.0,
        report.describe().splitlines()[0],
    )


# --------------------------------------------------------------------------


def main() -> None:
    try:
        published, observations, sdk = drive_sdk()
    except Exception as exc:  # pragma: no cover - the SDK is an extra
        raise SystemExit(
            f"the `mcp` extra is required to regenerate these fixtures: {exc}\n"
            "  uv sync --all-extras"
        ) from exc
    print(f"Reference SDK: mcp {sdk}\n")
    verify(published, observations)

    (HERE / "tools.json").write_text(
        json.dumps(
            {
                "note": (
                    "Part 17's three probe tools as their author meant them. The truth "
                    "every fidelity number in Part 20 is subtracted from; authored here, "
                    "never derived, because a derivation is one of the things measured."
                ),
                "tools": [c.to_json() for c in AUTHORED],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (HERE / "scenarios.json").write_text(
        json.dumps(
            {
                "note": (
                    "Protocol scenarios as data, so neither implementation is the source "
                    "of the question. Four of the nine are refusals."
                ),
                "scenarios": list(SCENARIOS),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (HERE / "contracts.json").write_text(
        json.dumps(
            {
                "note": (
                    f"What the reference MCP SDK {sdk} published for those three functions, "
                    "captured over real stdio from a subprocess rather than by "
                    "introspection. Part 17's rule: a field list is not a surface."
                ),
                "sdk_version": sdk,
                "tools": published,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    save_observations(
        HERE / "observations.json",
        observations,
        note=(
            f"What the reference MCP SDK {sdk} did with each of the nine scenarios. "
            "Compared against our stdlib server by fsllm.bridge.conformance; the "
            "recording is what makes the comparison runnable with no extra installed."
        ),
    )

    # What the chapter reports, printed so the numbers in it come from a run.
    print("\nReported:")
    our = observe(SCENARIOS, server=our_server(), implementation="fsllm")
    from fsllm.bridge import conformance

    print("  conformance:", conformance(our, observations).describe())
    # Two instances, registered in different orders -- which is what a
    # horizontally scaled stateless deployment actually looks like.
    a, b = our_server(), our_server(reversed_registration=True)
    print(f"  prefix (sorting on, 2 instances):  {prefix_of(a, b).describe()}")
    a2 = our_server(sort_tools=False)
    b2 = our_server(sort_tools=False, reversed_registration=True)
    print(f"  prefix (sorting off, 1 instance):  {prefix_of(a2).describe()}")
    print(f"  prefix (sorting off, 2 instances): {prefix_of(a2, b2).describe()}")
    hinted = our_server(cache=CacheHint(60_000, "public"))
    hinted2 = our_server(cache=CacheHint(60_000, "public"), reversed_registration=True)
    print(f"  prefix (rohitg00 hint, 2 instances): {prefix_of(hinted, hinted2).describe()}")
    from fsllm.bridge import cache_value

    for tag, pre in (
        ("stable+permitted", prefix_of(hinted, hinted2)),
        (
            "unstable+permitted",
            prefix_of(
                our_server(cache=CacheHint(60_000, "public"), sort_tools=False),
                our_server(
                    cache=CacheHint(60_000, "public"), sort_tools=False, reversed_registration=True
                ),
            ),
        ),
        ("forbidden", prefix_of(a, b)),
    ):
        print(f"  cache_value over 10 calls, {tag}: {cache_value(pre, 10):.3f}x")
    print("  keys we do not model:", dropped_over_wire(published[0]))
    print("\nWrote 4 fixtures to", HERE)


if __name__ == "__main__":
    main()
