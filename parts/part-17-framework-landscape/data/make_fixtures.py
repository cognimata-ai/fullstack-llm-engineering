"""Generate Part 17's fixtures by asking five agent runtimes the same question.

Run it with a network. It creates one throwaway environment per runtime, installs
that runtime **at a pinned version** alongside this package, runs
:func:`fsllm.ports.probe` inside it, and writes what came back.

    uv run python parts/part-17-framework-landscape/data/make_fixtures.py

Three things about that arrangement are deliberate.

**The probe that runs is the library's probe.** ``fsllm`` is installed into each
environment, so the adapters in :mod:`fsllm.ports` are the code that produced
the recording. A generator holding its own copy of the adapters is a generator
whose output can drift from the module the chapter is about.

**The versions are pinned.** A claim about what a framework does to your tool
contract is a claim about a version of that framework, the same way Part 08's
index parameters are quoted with the ``n`` they were measured at and Part 16's
semantics are quoted at LangGraph 1.2.11. Pinning is also what makes this script
regenerate byte-identically.

**It refuses to write.** Twenty properties are checked first, and a failure
prints the property and stops. Part 06 set that rule for a corpus generator and
Parts 12 to 16 have each had it fire at least once; twice in Part 16 the failing
property was the *measuring* code rather than the thing measured, which is
exactly what it is for.

None of this runs in CI. CI runs the arithmetic over the committed recordings,
plus the one row it can re-derive live -- ``langchain_core`` arrives with the
Part 16 extra, so ``tests/test_ports.py`` re-takes that derivation on every push
and a change in it fails the build.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))

from fsllm.contract import (
    Contract,
    absent,
    accounting,
    actionable,
    bounds_a_resource,
    dropped,
    handling,
    invented,
    leaks,
    losses,
    on_failure,
    on_incomplete,
    prefix_chars,
)
from fsllm.ports import (
    AUTHORED_DESCRIPTIONS,
    BOUNDS,
    PROBE_TOOLS,
    RUNTIMES,
    Observation,
    authored,
    available,
    probe,
    save_observations,
    verify_bound,
)

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]

PINS: Mapping[str, str] = {
    "smolagents": "smolagents==1.26.0",
    "openai-agents": "openai-agents==0.22.2",
    "pydantic-ai": "pydantic-ai==2.42.0",
    "strands": "strands-agents[openai]==1.55.1",
    "crewai": "crewai==1.15.21",
}
"""The five runtimes this part installs, once, into throwaway environments.

Pinned at the version every number in this part is quoted at, and pinned to the
**extras the port actually needs**. Only one of the five needs one: base
``strands-agents`` does not install ``openai``, so ``strands.models.openai``
raises ``ModuleNotFoundError`` at import and ``runtimes/worker_strands.py``
would not run. Measuring the base package and shipping a port that needs more
than the base package would make the footprint column quietly wrong, which was
caught by importing every port's module list against its own documented install
line rather than assuming it.

``none`` and both ``langchain`` rows are probed in the repository's own
environment: the first is this package and the second arrives with the Part 16
extra. That asymmetry is the dependency decision showing through, and it is
reported rather than smoothed over -- one row of every table in this part is
re-derived on every push and seven are recordings.
"""


class Refused(Exception):
    """A property did not hold, so nothing was written."""


def run(argv: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(argv), capture_output=True, text=True, check=False, **kwargs)


# --------------------------------------------------------------------------
# Probing a runtime in its own environment
# --------------------------------------------------------------------------


def probe_installed(
    runtime: str, pin: str, workdir: pathlib.Path
) -> tuple[Observation, dict[str, Any]]:
    """Install one runtime beside this package and ask it the question.

    Returns the observation and the footprint: how many wheels the resolver
    chose and how many megabytes they came to. That second number is the
    dependency decision's evidence, and no framework matrix in the audited pool
    carries it -- ``rohitg00``'s lesson says "every framework is another
    dependency" and then moves on.
    """
    venv = workdir / f"venv_{runtime.replace('-', '_')}"
    shutil.rmtree(venv, ignore_errors=True)
    made = run(["uv", "venv", "--quiet", str(venv)])
    if made.returncode:
        raise Refused(f"{runtime}: could not create a venv -- {made.stderr.strip()[:200]}")

    env = dict(os.environ, VIRTUAL_ENV=str(venv))
    # uv prints its resolution plan on stderr, so read both streams. Reading only
    # stdout gave an empty wheel list and a footprint with no dependencies in it,
    # which the last property caught.
    dry = run(["uv", "pip", "install", "--dry-run", pin], env=env)
    plan = f"{dry.stdout}\n{dry.stderr}".splitlines()
    resolved = sorted(line[3:].strip() for line in plan if line.startswith(" + "))
    wheels = len(resolved)
    if not wheels:
        raise Refused(f"{runtime}: uv resolved nothing -- {dry.stderr.strip()[-200:]}")

    got = run(["uv", "pip", "install", "--quiet", pin], env=env)
    if got.returncode:
        raise Refused(f"{runtime}: install failed -- {got.stderr.strip()[:300]}")
    # Measured before this package is added, so the number is the runtime's own.
    size_mb = sum(f.stat().st_size for f in (venv / "lib").rglob("*") if f.is_file()) // (
        1024 * 1024
    )
    beside = run(["uv", "pip", "install", "--quiet", "-e", str(REPO)], env=env)
    if beside.returncode:
        raise Refused(f"{runtime}: could not install fsllm beside it -- {beside.stderr[:300]}")

    script = (
        "import json;from fsllm.ports import probe;"
        f"print(json.dumps(probe({runtime!r}).to_json(), default=str))"
    )
    out = run([str(venv / "bin" / "python"), "-c", script], env=env)
    if out.returncode:
        raise Refused(f"{runtime}: probe failed -- {(out.stderr or out.stdout).strip()[-400:]}")
    observation = Observation.from_json(json.loads(out.stdout.splitlines()[-1]))

    checked = run(
        [
            str(venv / "bin" / "python"),
            "-c",
            f"from fsllm.ports import verify_bound;print(verify_bound({runtime!r}) or 'ok')",
        ],
        env=env,
    )
    complaint = checked.stdout.strip()
    if complaint != "ok":
        raise Refused(f"{runtime}: {complaint or checked.stderr.strip()[-200:]}")

    inference = sorted(
        name
        for name in resolved
        if name.split("==")[0] in ("onnxruntime", "torch", "transformers", "tokenizers", "chromadb")
    )
    footprint = {
        "runtime": runtime,
        "pin": pin,
        "wheels": wheels,
        "size_mb": size_mb,
        "inference_runtime": inference,
    }
    shutil.rmtree(venv, ignore_errors=True)
    return observation, footprint


def probe_local(runtime: str) -> Observation:
    """Probe a runtime that is already here."""
    if not available(runtime):
        raise Refused(f"{runtime} is not importable in this environment")
    complaint = verify_bound(runtime)
    if complaint:
        raise Refused(complaint)
    return probe(runtime)


# --------------------------------------------------------------------------
# The properties
# --------------------------------------------------------------------------


def check(label: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise Refused(f"property failed: {label}{(' -- ' + detail) if detail else ''}")
    print(f"  ok  {label}")


def verify(
    observations: Mapping[str, Observation], footprints: Sequence[Mapping[str, Any]]
) -> None:
    """Twenty properties. Any failure and nothing is written."""
    print("verifying:")

    # 1. Every runtime derived every tool.
    check(
        "every runtime derived all three tools",
        all(
            len(observations[r].contracts) == len(PROBE_TOOLS)
            for r in RUNTIMES
            if r in observations
        ),
        str({r: len(o.contracts) for r, o in observations.items()}),
    )

    # 2. The stimulus and the authored contract agree.
    drift = [
        f"{fn.__name__}/{name}"
        for fn in PROBE_TOOLS
        for name, text in AUTHORED_DESCRIPTIONS[fn.__name__].items()
        if text not in (fn.__doc__ or "")
    ]
    check("the authored contract matches the docstrings it claims to read", not drift, str(drift))

    # 3. The authored contract loses nothing against itself.
    check(
        "the instrument scores the authored contract as lossless",
        all(not losses(authored(fn.__name__), authored(fn.__name__)) for fn in PROBE_TOOLS),
    )

    # 4. Some runtime ran the body with an argument its own schema forbids.
    executed = sorted(
        r
        for r, o in observations.items()
        if o.bad_argument and handling(o.bad_argument) == "executed"
    )
    check(
        "at least one runtime executes the body with a forbidden argument",
        bool(executed),
        f"executed={executed}",
    )

    # 5. ...and that runtime's own derived schema said the argument was an integer.
    for runtime in executed:
        derived = observations[runtime].contract("plan_steps")
        assert derived is not None
        param = derived.param("goal_id")
        check(
            f"{runtime} published a type it does not enforce",
            param is not None and param.type == "integer",
            f"type={param.type if param else None!r}",
        )

    # 6. All three handlings of a bad argument are represented.
    seen = {handling(o.bad_argument) for o in observations.values() if o.bad_argument}
    check(
        "executed, raised and returned all occur",
        seen == {"executed", "raised", "returned"},
        str(sorted(seen)),
    )

    # 7. All three behaviours on an incomplete docstring are represented.
    behaviours = {
        r: on_incomplete(o.incomplete, o.incomplete_error) for r, o in observations.items()
    }
    check(
        "raises, drops and invents all occur",
        set(behaviours.values()) == {"raises", "drops", "invents"},
        str(behaviours),
    )

    # 8. The runtime classified `invents` is the one that invented something.
    inventing = sorted(r for r, b in behaviours.items() if b == "invents")
    for runtime in inventing:
        bare = observations[runtime].incomplete
        assert bare is not None
        made_up = invented(Contract(name="plan_steps_bare"), bare)
        check(
            f"{runtime} wrote descriptions nobody asked for",
            bool(made_up),
            f"invented={made_up}",
        )

    # 9. A runtime that leaks the docstring drops the parameter descriptions.
    leaking = sorted(
        r
        for r, o in observations.items()
        if (c := o.contract("plan_steps")) is not None and leaks(c)
    )
    check("at least one runtime leaks a docstring section", bool(leaking), str(leaking))
    relocated: list[str] = []
    untidy: list[str] = []
    for runtime in leaking:
        derived = observations[runtime].contract("plan_steps")
        assert derived is not None
        lost = dropped(authored("plan_steps"), derived)
        if "Args:" in derived.description:
            check(
                f"{runtime} relocated the descriptions rather than keeping them",
                lost == ("goal_id", "steps"),
                f"dropped={lost}",
            )
            relocated.append(runtime)
        else:
            check(
                f"{runtime} leaked a section without dropping anything",
                lost == (),
                f"dropped={lost}",
            )
            untidy.append(runtime)
    check(
        "leaking and dropping are independent, with an example of each",
        bool(relocated) and bool(untidy),
        f"relocated={relocated} untidy={untidy}",
    )

    # 10. LangChain's default is strictly worse than its opt-in.
    good, default = observations.get("langchain"), observations.get("langchain-default")
    if good and default:
        a = good.contract("plan_steps")
        b = default.contract("plan_steps")
        assert a is not None and b is not None
        check(
            "langchain's default loses strictly more than parse_docstring=True",
            len(losses(authored("plan_steps"), b)) > len(losses(authored("plan_steps"), a)),
            f"default={len(losses(authored('plan_steps'), b))} opt-in={len(losses(authored('plan_steps'), a))}",
        )

    # 11. The same three tools cost materially different prefixes.
    costs = {r: prefix_chars(list(o.contracts)) for r, o in observations.items()}
    spread = max(costs.values()) / min(costs.values())
    check(
        "the same three tools cost measurably different prefixes",
        spread > 1.2,
        f"x{spread:.2f} over {costs}",
    )

    # 12. A tool that fails is data for some runtimes and an exception for others.
    failures = {r: on_failure(o.failing_tool) for r, o in observations.items() if o.failing_tool}
    check(
        "a failing tool reaches the model on some runtimes and not on others",
        set(failures.values()) == {"returned", "raised"},
        str(failures),
    )
    check(
        "the baseline returns a tool failure as data",
        failures.get("none") == "returned",
        str(failures),
    )

    # 13. The bound divides into resources and occasions, and both are populated.
    resourceful = sorted(r for r in observations if bounds_a_resource(BOUNDS[r]))
    countish = sorted(r for r in observations if not bounds_a_resource(BOUNDS[r]))
    check(
        "some runtimes bound a resource and some bound occasions",
        bool(resourceful) and bool(countish),
        f"resource={resourceful} occasions={countish}",
    )

    # 13. Exactly one runtime checks its bound before the request is sent -- besides ours.
    early = sorted(r for r in observations if BOUNDS[r].gate == "before" and r != "none")
    check(
        "the gate-before-the-call invariant is rare rather than standard",
        len(early) == 1,
        f"before={early}",
    )

    # 14. Some of Part 13's record has no source in any third-party runtime.
    gapped = {
        r: set(absent(o.surface)) for r, o in observations.items() if o.surface and r != "none"
    }
    universal = sorted(set.intersection(*gapped.values())) if gapped else []
    check(
        "some record fields are absent from every runtime, not merely from some",
        len(universal) >= 3,
        f"absent everywhere: {universal}",
    )

    # 15. Our own record is complete and at least one runtime's is not.
    gaps = {r: absent(o.surface) for r, o in observations.items() if o.surface}
    check(
        "ours records all nine fields and at least one runtime does not",
        gaps.get("none") == () and any(v for r, v in gaps.items() if r != "none"),
        str(gaps),
    )

    # 15. crewai is the heaviest, and it is the one bringing an inference runtime.
    if footprints:
        heaviest = max(footprints, key=lambda f: int(f["size_mb"]))
        check(
            "the heaviest install is the one that ships an inference runtime",
            bool(heaviest["inference_runtime"]),
            f"{heaviest['runtime']} {heaviest['size_mb']} MB {heaviest['inference_runtime']}",
        )


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def write(observations: Mapping[str, Observation], footprints: Sequence[Mapping[str, Any]]) -> None:
    ordered = [observations[r] for r in RUNTIMES if r in observations]
    save_observations(
        HERE / "contracts.json",
        ordered,
        note=(
            "Eight derivations of the same three functions. Recorded by "
            "data/make_fixtures.py at the pinned versions in facts.json. Nothing "
            "here needed a model, a key or a network call to a provider."
        ),
    )

    (HERE / "footprint.json").write_text(
        json.dumps(
            {
                "source": "recorded",
                "note": (
                    "uv's own resolution and the bytes on disk afterwards, one "
                    "throwaway environment per runtime. This is the evidence for "
                    "Part 17 adding no dependency and no extra."
                ),
                "footprints": sorted(footprints, key=lambda f: str(f["runtime"])),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    facts = {
        "source": "recorded",
        "note": "Version-level facts every number in this part is quoted at.",
        "versions": {r: o.version for r, o in sorted(observations.items())},
        "bad_argument": {
            r: {
                "handling": handling(o.bad_argument),
                "names_the_parameter": actionable(o.bad_argument, "goal_id"),
                "message": o.bad_argument.message or o.bad_argument.raised or "",
                "body_ran": o.bad_argument.body_ran,
            }
            for r, o in sorted(observations.items())
            if o.bad_argument
        },
        "failing_tool": {
            r: {
                "on_failure": on_failure(o.failing_tool),
                "message": o.failing_tool.message or o.failing_tool.raised or "",
            }
            for r, o in sorted(observations.items())
            if o.failing_tool
        },
        "on_incomplete": {
            r: on_incomplete(o.incomplete, o.incomplete_error)
            for r, o in sorted(observations.items())
        },
        "prefix_chars": {
            r: prefix_chars(list(o.contracts)) for r, o in sorted(observations.items())
        },
        "absent_record_fields": {
            r: list(absent(o.surface)) for r, o in sorted(observations.items()) if o.surface
        },
        "accounting": {
            r: {s.field: [s.kind, s.path] for s in accounting(o.surface)}
            for r, o in sorted(observations.items())
            if o.surface
        },
        "bounds": {r: BOUNDS[r].to_json() for r in sorted(observations)},
    }
    (HERE / "facts.json").write_text(
        json.dumps(facts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {HERE / 'contracts.json'}")
    print(f"wrote {HERE / 'footprint.json'}")
    print(f"wrote {HERE / 'facts.json'}")


def main() -> int:
    observations: dict[str, Observation] = {}
    footprints: list[dict[str, Any]] = []

    for runtime in ("none", "langchain", "langchain-default"):
        print(f"probing {runtime} (already here)")
        observations[runtime] = probe_local(runtime)

    with tempfile.TemporaryDirectory(prefix="fsllm-part17-") as tmp:
        workdir = pathlib.Path(tmp)
        for runtime, pin in PINS.items():
            print(f"probing {runtime} ({pin})")
            observation, footprint = probe_installed(runtime, pin, workdir)
            observations[runtime] = observation
            footprints.append(footprint)

    verify(observations, footprints)
    write(observations, footprints)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Refused as refusal:
        print(f"\nREFUSED TO WRITE: {refusal}", file=sys.stderr)
        raise SystemExit(1) from refusal
