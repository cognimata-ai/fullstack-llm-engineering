"""Part 15 -- how agents fail, and how to bound them.

Run it:

    FSLLM_PATH=fake uv run python parts/part-15-bounding-agents/worked_example.py

Offline and deterministic, like everything in Stage 3. The model is scripted and
the trajectory set is labelled by hand, so nothing here moves when a vendor
ships a checkpoint: what is measured is a detector's arithmetic and a cap stack's
order of operations.

Six labs, in the order the findings arrived:

1. **Break it.** Part 13's loop with the step cap raised out of the way and one
   tool that cannot work. It runs until something else stops it, and the bill is
   quadratic in the step count while every cap in the pool is linear in it.

2. **The rule as the source states it.** *"The last three tool calls have
   identical names and identical arguments."* One line away is the ring-buffer
   version. On twenty-six labelled trajectories they differ on exactly two rows
   -- one each way -- which is what a classifier trade looks like when you can
   see it.

3. **The walk, and the walk that arrives.** Two runs generated from the same
   corpus by the same code, byte-identical for three calls. The only difference
   is whether the string being looked for is in the file, and no detector can
   see that.

4. **A detector is a classifier.** Three detectors, both error rates, per
   declared layer, plus the two columns precision and recall cannot express:
   how many calls a firing saved, and how many a miss burned.

5. **Five layers, one of which fires.** ``rohitg00``'s cost-governor stack
   reproduced on our types, with the column it needs: for each cap, how many
   runs it bound that no other cap would have.

6. **Bound it.** The detectors and the caps wired into the loop at the step
   boundary, a permanent fault given zero retries instead of three, and one
   extra call spent turning a run that ends with nothing into a run that ends
   with a best effort.
"""

from __future__ import annotations

import json
import sys
from importlib import util as importlib_util
from pathlib import Path as FilePath
from types import ModuleType

from fsllm.agent import AgentRun, Limits, ToolLoop, price_loop, replay
from fsllm.govern import (
    DetectorCap,
    FaultCap,
    Governor,
    GraceCall,
    Guard,
    Profile,
    RequestCap,
    SpendCap,
    StepCap,
    VelocityCap,
    attribution,
    classify_fault,
    faults,
    simulate,
)
from fsllm.react import Action
from fsllm.stuck import (
    AnyOf,
    RepeatDetector,
    StallDetector,
    WalkDetector,
    disagreements,
    load_trajectories,
    novelty,
    results_of,
    score_detector,
)
from fsllm.tokens import count_tokens

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
PART13 = HERE.parent / "part-13-agent-loop"

RULE = "-" * 78


def _module(name: str, path: FilePath) -> ModuleType:
    """Load another part's worked example under an unambiguous name.

    Seven files in this repository are called ``worked_example.py``; a plain
    import resolves to whichever is first on ``sys.path``.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib_util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_P13 = _module("part13_worked_example", PART13 / "worked_example.py")

TRAJECTORIES = DATA / "trajectories.json"


def trajectories() -> tuple:  # type: ignore[type-arg]
    """The twenty-six labelled trajectories, in two declared layers."""
    return load_trajectories(TRAJECTORIES)


# --- lab 1: break it ------------------------------------------------------------


def unbounded_run(steps: int = 24) -> AgentRun:
    """Part 13's loop, with the bounds moved out of the way and a broken tool.

    Nothing here is exotic. ``web_search`` has no credential, so it fails
    identically every time; the model keeps calling it, because a failure that
    comes back as a result string is a fact to reason about rather than a
    signal to stop. Part 13 counted the failures. This run is what *not acting
    on the count* looks like.
    """
    registry = _P13.build_registry(broken_tool=True)
    loop = ToolLoop(
        system=_P13.ROLE,
        registry=registry,
        limits=Limits(max_steps=steps, max_tool_errors=10_000, repeat_window=steps),
    )
    script = [
        Action.call("web_search", {"query": "HDMI cable 2m price"}, thought="Check the market.")
        for _ in range(steps)
    ]
    return replay(loop, "What are other retailers charging for an HDMI cable?", script)


def lab_one() -> None:
    print(RULE)
    print("LAB 1  Break it: one broken tool, and no bound that can see it")
    print(RULE)
    run = unbounded_run()
    print(f"  {run.summary()}")
    print(
        f"  tool calls {run.tool_calls}, all of them failed: {run.tool_errors}. "
        f"repeats counted: {run.repeats}"
    )
    print(f"  answer: {run.answer or '(none)'}")
    print()
    print("  Part 13 knows everything it needs to know here and acts on none of it:")
    print("  every call has ok=False, every signature is already in the ring buffer,")
    print("  and the run ends only because a step ceiling happened to be set.")
    print()

    prompts = [step.usage.input_tokens for step in run.steps]
    outputs = [step.usage.output_tokens for step in run.steps]
    prefix = count_tokens([], system=_P13.ROLE, path="fake").tokens
    print(f"  prompt tokens per step: {prompts[0]} -> {prompts[-1]} over {len(prompts)} steps")
    print(f"  total prompt tokens: {sum(prompts):,} (a step cap is linear; this is not)")
    print()
    for priced in price_loop(prompts, outputs, model="claude-opus-5", prefix_tokens=prefix):
        print(f"    {priced.summarise()}")
    print()
    print("  A cap on steps prices the linear thing. The bill is the quadratic one,")
    print("  and stopping this run at step 3 rather than step 24 saves the tail.")
    print()


# --- lab 2: the rule, and the rule one line away ----------------------------------


def lab_two() -> None:
    print(RULE)
    print("LAB 2  'The last three tool calls have identical names and arguments'")
    print(RULE)
    rows = trajectories()
    consecutive = RepeatDetector(mode="consecutive")
    window = RepeatDetector(mode="window")

    oscillation = next(row for row in rows if row.id == "stuck-alternate")
    print(f"  {oscillation.id}: {[r.name for r in oscillation.results]}")
    print(f"    consecutive -> {consecutive.check(oscillation.results)}")
    print(f"    window      -> {window.check(oscillation.results)}")
    print()
    print("  Three consecutive identical calls never happen in A-B-A-B-A-B, at any")
    print("  length. The ring buffer catches it -- if the buffer is wide enough:")
    for width in (4, 5, 6):
        hit = RepeatDetector(mode="window", window=width).check(oscillation.results)
        print(f"    window={width}: {'fires at ' + str(hit.at) if hit else 'never fires'}")
    print("  Part 13's Limits.repeat_window defaults to 4. It counts the repeats")
    print("  correctly and is exactly one short of being able to act on them.")
    print()

    edit = next(row for row in rows if row.id == "healthy-editloop")
    print(f"  {edit.id}: {[r.name for r in edit.results]}   (labelled healthy)")
    print(f"    consecutive -> {consecutive.check(edit.results)}")
    print(f"    window      -> {window.check(edit.results)}")
    print("  Read, change, read back, change, read back. The same read three times")
    print("  in six calls, every one of them correct, because the file changed.")
    print()

    left = score_detector(consecutive, rows)
    right = score_detector(window, rows)
    print(f"  over {left.cases} labelled trajectories:")
    print(f"    {left.summarise()}")
    print(f"    {right.summarise()}")
    print(f"  they differ on exactly: {disagreements(consecutive, window, rows)}")
    print("  One event bought, one event paid. That is the whole trade, and it is")
    print("  invisible unless somebody labelled a set.")
    print()


# --- lab 3: the walk, and the walk that arrives -----------------------------------


def lab_three() -> None:
    print(RULE)
    print("LAB 3  Two walks from one corpus, and the difference nothing can see")
    print(RULE)
    rows = {row.id: row for row in trajectories()}
    doomed, arriving = rows["walk-absent"], rows["walk-found"]
    walk = WalkDetector()
    for row in (doomed, arriving):
        offsets = [r.arguments["offset"] for r in row.results]
        hit = walk.check(row.results)
        print(f"  {row.id:<12} [{row.label:<7}] offsets {offsets}")
        print(f"    novelty per page: {', '.join(f'{s:.2f}' for s in novelty(row.results))}")
        print(f"    walk detector   : fires at {hit.at}" if hit else "    walk detector   : silent")
    print()
    print("  Identical shape for three calls. Every page of both is new text, so")
    print("  the novelty heuristic reports progress on both. The walk detector")
    print("  fires on both -- and one of them is a working run that goes on to")
    print("  find what it was looking for three pages later.")
    print()
    print("  The stall detector is silent on both, which is the point of having it:")
    stall = StallDetector()
    for row in (doomed, arriving, rows["stall-reworded"], rows["stall-reworded-k3"]):
        hit = stall.check(row.results)
        print(f"    {row.id:<20} {hit.summarise() if hit else 'silent'}")
    print()
    print("  stall-reworded is four *different* queries returning the same passage.")
    print(f"    equality  : {RepeatDetector().check(rows['stall-reworded'].results)}")
    print(f"    walk check: {WalkDetector().check(rows['stall-reworded'].results)}")
    print("  Neither of the other two can see it. That is why there are three.")
    print()
    print("  And a metric has a domain of validity. stall-reworded-k3 is the same")
    print("  four queries from a search tool that returns three passages instead of")
    print("  one. The answering passage is identical every time and the tail varies:")
    print(
        "    k=1 novelty: " + ", ".join(f"{s:.2f}" for s in novelty(rows["stall-reworded"].results))
    )
    print(
        "    k=3 novelty: "
        + ", ".join(f"{s:.2f}" for s in novelty(rows["stall-reworded-k3"].results))
    )
    print("  Raising the floor to catch it is available, and here is what it costs:")
    for floor in (0.10, 0.20, 0.35):
        caught = [
            r.id for r in rows.values() if r.stuck and StallDetector(floor=floor).check(r.results)
        ]
        killed = [
            r.id
            for r in rows.values()
            if not r.stuck and StallDetector(floor=floor).check(r.results)
        ]
        print(f"    floor={floor:.2f}: catches {len(caught)} stuck, kills {killed or 'nothing'}")
    print("  The floor that reaches the k=3 loop also refuses an edit-and-verify")
    print("  loop -- and so does every loosening of the equality check. The same")
    print("  healthy run is the price of both.")
    print()


# --- lab 4: a detector is a classifier ----------------------------------------------


def lab_four() -> None:
    print(RULE)
    print("LAB 4  Both error rates, per layer, plus the two columns they leave out")
    print(RULE)
    rows = trajectories()
    stuck = sum(1 for row in rows if row.stuck)
    print(f"  {len(rows)} trajectories: {stuck} stuck, {len(rows) - stuck} healthy")
    print(f"  layers: {sorted({row.layer for row in rows})}")
    print()
    detectors = [RepeatDetector(), WalkDetector(), StallDetector()]
    detectors.append(AnyOf(*detectors))
    print(
        f"  {'detector':<28}{'layer':<10}{'n':<4}{'recall':<8}"
        f"{'fp-rate':<9}{'lead':<7}{'wasted':<8}kappa"
    )
    for detector in detectors:
        for layer in ("derived", "authored", None):
            score = score_detector(detector, rows, layer=layer)
            print(
                f"  {score.detector:<28}{score.layer:<10}{score.cases:<4}"
                f"{score.recall:<8.3f}{score.false_positive_rate:<9.3f}"
                f"{score.lead:<7.1f}{score.wasted:<8.1f}{score.agreement.kappa:+.3f}"
            )
        print()
    print("  Four things worth saying out loud:")
    print()
    print("  * The union is the best detector here and it aborts one working run in")
    print("    six. That is not a bug in the union: it is the union of three")
    print("    false-positive sets, and a union's precision is the price of its recall.")
    print()
    print("  * The stall detector has a false-positive rate of zero and the highest")
    print("    kappa in the table, and a lead of 0.2 calls. It is right, and it is")
    print("    right too late to save anything. Every summary statistic here likes")
    print("    it except the one that asks what it bought.")
    print()
    walk = {
        layer or "all": score_detector(WalkDetector(), rows, layer=layer).agreement.kappa
        for layer in ("derived", "authored", None)
    }
    print(f"  * The walk detector's kappa is {walk['authored']:+.3f} on the authored layer")
    print(f"    -- exactly chance -- and {walk['derived']:+.3f} on the derived one. The blend")
    print(f"    is {walk['all']:+.3f} and describes neither. Part 13 shipped 1.000 and 0.800")
    print("    side by side rather than 0.941 for the same reason.")
    print()
    print("  * The expensive direction is not the obvious one. A miss costs the tail")
    print("    of lab 1's quadratic. A false positive costs the answer.")
    print()


# --- lab 5: five layers, one of which fires -----------------------------------------

ROHIT = Governor(
    (
        RequestCap(10_000),
        StepCap(200),
        SpendCap(50.0),
        VelocityCap(5.0, 10.0),
        SpendCap(500.0),
    )
)
"""``rohitg00``'s five-layer stack, translated one cap at a time.

The settings are its settings: 10,000 tokens per request, 200 turns, $50 a
session, $5/min, $500 a month.
"""


def lab_five() -> None:
    print(RULE)
    print("LAB 5  A layered cost governor, and the column that audits it")
    print(RULE)
    profile = Profile()
    print(f"  profile: {profile.normal_tokens} tokens a turn until turn {profile.loop_at},")
    print(f"           then {profile.loop_tokens} forever, at {profile.minutes_per_turn} min/turn")
    print()
    for label, governor in (
        ("no caps but the horizon", Governor((StepCap(profile.horizon),))),
        ("monthly cap only", Governor((SpendCap(500.0),))),
        ("iteration cap only", Governor((StepCap(200),))),
        ("the five-layer stack", ROHIT),
    ):
        run = simulate(profile, governor)
        print(f"  {label:<24} {run.summarise()}")
    print()
    print("  Rows one and two are the same run. The second is not bounded -- it")
    print("  reached the edge of the simulation, which is not a cap, and the source")
    print("  prints that as `stopped_by=ran out of simulated turns`.")
    print("  Rows three and four are also the same run.")
    print()
    run = simulate(profile, ROHIT)
    print(f"  attribution over the {len(run.traces)} decision points of the stacked run:")
    for row in attribution(ROHIT, run.traces):
        print(f"    {row.summarise()}")
    print()
    print("  Four of the five layers never fire once, and the one that binds is the")
    print("  plain iteration cap the chapter calls the weakest of the five.")
    print("  An instrument that has never fired is an assertion (Part 11).")
    print()
    tight = Governor((RequestCap(4_000), StepCap(200), SpendCap(50.0)))
    caught = simulate(profile, tight)
    print(f"  request cap at 4,000 instead of 10,000: {caught.summarise()}")
    print(f"    it stops the runaway at the turn it starts (turn {profile.loop_at}),")
    print(f"    for ${caught.usd:.2f} against ${simulate(profile, ROHIT).usd:.2f}.")
    print()
    rate = Governor((StepCap(2_000), VelocityCap(0.03, 10.0)))
    fired = simulate(profile, rate)
    print(f"  a velocity cap set between the two rates: {fired.summarise()}")
    print("    normal traffic burns $0.015/min and the loop burns $0.048/min, so")
    print("    $0.03/min catches the loop and never touches the traffic. A session")
    print("    cap of $50 would take about 2,000 more turns to reach the same run.")
    print("    That is the layering argument, and it needs the numbers to be true.")
    print()


# --- lab 6: bound it -----------------------------------------------------------------


def bounded_loop(supervisor: Guard, *, steps: int = 28) -> AgentRun:
    registry = _P13.build_registry(broken_tool=True)
    loop = ToolLoop(
        system=_P13.ROLE,
        registry=registry,
        limits=Limits(max_steps=steps, max_tool_errors=10_000, repeat_window=steps),
        supervisor=supervisor,
    )
    script = [
        Action.call("web_search", {"query": "HDMI cable 2m price"}, thought="Check the market.")
        for _ in range(steps)
    ]
    return replay(loop, "What are other retailers charging for an HDMI cable?", script)


def lab_six() -> None:
    print(RULE)
    print("LAB 6  Bound it: the same run, at the step boundary")
    print(RULE)
    loose = unbounded_run()
    print(f"  unbounded : {loose.summary()}")

    for label, governor in (
        ("faults    ", Governor((FaultCap(),))),
        ("doom loop ", Governor((DetectorCap(RepeatDetector()),))),
        ("both      ", Governor((FaultCap(), DetectorCap(RepeatDetector())))),
    ):
        guard = Guard(governor)
        run = bounded_loop(guard, steps=24)
        print(f"  {label}: {run.summary()}")
        print(f"              stopped by -> {run.detail}")
    print()
    print("  Part 13's own bound on this run is max_tool_errors=3, which would have")
    print("  stopped it too -- and would have stopped a run of three network")
    print("  timeouts identically. One counter over two populations:")
    print()
    results = results_of(loose)
    print(f"    faults in the run above : {dict(faults(results))}")
    print(f"    first result classified : {classify_fault(results[0])}")
    print("    a permanent fault gets zero attempts, a transient one gets three,")
    print("    and `ok` is the field WenyuChiou's loop computes and discards into")
    print("    an underscore: `args, obs, _ = execute_tool(...)`.")
    print()

    print("  The grace call: one more call, spent asking for an answer.")
    registry = _P13.build_registry()
    script = [
        Action.call("lookup", {"sku": "SKU-0907"}, thought="Price it."),
        Action.call("lookup", {"sku": "SKU-3383"}, thought="And the tray."),
        Action.call("calculate", {"expression": "9.99 + 19.50"}, thought="Sum."),
    ]
    for label, grace in (("without", None), ("with   ", GraceCall())):
        guard = Guard(Governor((StepCap(3),)), grace=grace)
        loop = ToolLoop(
            system=_P13.ROLE,
            registry=registry,
            limits=Limits(max_steps=9),
            supervisor=guard,
        )
        run = replay(loop, "What does a cable and a tray come to?", script)
        print(
            f"    {label} grace: {len(run.steps)} steps, stop={run.stop!r}, "
            f"answer={run.answer or '(none)'!r}"
        )
    print()
    print("  Three steps of evidence and no answer is the worst outcome available")
    print("  for a run that already paid for three steps of evidence. One more call")
    print("  converts it into a best effort. What the best effort is worth is the")
    print("  model's business, and this measures the loop rather than the model.")
    print()


def main() -> None:
    if not TRAJECTORIES.is_file():
        raise SystemExit(
            f"{TRAJECTORIES} is missing. Run data/make_fixtures.py first -- a path that "
            "resolves to nothing fails by producing less output, and less output does "
            "not look like a failure."
        )
    lab_one()
    lab_two()
    lab_three()
    lab_four()
    lab_five()
    lab_six()
    print(RULE)
    print("What Part 15 leaves behind")
    print(RULE)
    print("  * A detector is a classifier, and this one aborts a working run in six.")
    print("  * The three detectors lose disjoint cases, so report the members.")
    print("  * A cap that has never fired is a line in a config file.")
    print("  * Bounds are checked before the spend, or they are reports.")
    print("  * `stuck` and `governed` are endings a loop could not previously name.")
    print()
    print(f"  fixture: {TRAJECTORIES.relative_to(HERE.parent.parent)}")
    print(f"  {json.loads(TRAJECTORIES.read_text(encoding='utf-8'))['source']}")


if __name__ == "__main__":
    main()
