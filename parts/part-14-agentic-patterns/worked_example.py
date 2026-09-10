"""Part 14 -- four patterns, one benchmark, one ledger.

Run it:

    FSLLM_PATH=fake uv run python parts/part-14-agentic-patterns/worked_example.py

Everything here is offline and deterministic. The model is *scripted* -- one
authored behaviour per task, rendered into whatever shape each pattern asks for
-- which is the whole method: holding the model fixed is what makes a difference
between two patterns a property of the patterns. Part 09 held the reader fixed
and stupid for the same reason; Part 13 scripted the loop one layer down.

What that buys and what it does not: **the cost columns of the ledger are facts
about the patterns and the accuracy column is a fact about the fixture.** A
scripted model cannot show that reflection improves an answer, only what the
machinery costs and what the machinery does with a verdict. Every claim below is
one of those two, and each lab says which.

Seven labs:

1. **The bill, before the task.** Four closed forms. Only one of them is set by
   the model, and it is set by the *first call's output*.

2. **One task, four patterns, one ledger.** Including the column no source has:
   whether the pattern could call a tool at all. Three of the four cannot.

3. **Reflection, with a verifier and without one.** The same loop, the same
   candidates, two different algorithms.

4. **The stop rule, measured on labelled critiques.** No model. The pool's rule
   is a substring test on free prose and the negation control fires.

5. **The plan, and what actually happened.** ``bryanyzhu`` names the metric and
   nobody implements it. Four cells, and the two off-diagonal ones are why.

6. **A debate that is a pipeline, and one that is not.** Whether anyone changed
   their mind is on the record; on an unshared debate it is empty by
   construction.

7. **The whole benchmark.** Ten tasks, five arms, the ledger, and an interval
   that says ten tasks are not enough.
"""

from __future__ import annotations

import json
import sys
from importlib import util as importlib_util
from pathlib import Path as FilePath
from types import ModuleType

from fsllm.agent import Limits, ToolLoop, ToolRegistry, scripted
from fsllm.bench import (
    GoldVerifier,
    Ledger,
    NoVerifier,
    Task,
    TestVerifier,
    Verifier,
    compare_patterns,
    load_critiques,
    load_tasks,
    run_python,
)
from fsllm.patterns import (
    Debate,
    Direct,
    NeverStop,
    Pattern,
    PlanAndSolve,
    ReActPattern,
    Reflect,
    SentinelStop,
    VerifierStop,
    changed_minds,
    contributions,
    cost_shape,
    followed,
    measure,
    parse_plan,
    reading,
    with_script,
)
from fsllm.providers.fake import FakeProvider
from fsllm.react import Action

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
PART13 = HERE.parent / "part-13-agent-loop"
"""Part 13's directory, named by the part that owns it.

``parents[1] / "data"`` would resolve to *this* part's data directory, which
exists and is full of different files. That is the fourth time in this
curriculum a shared fixture path has been written relative to the reading part
instead of the owning one, and every previous time the symptom was less output
rather than an error.
"""


def _module(name: str, path: FilePath) -> ModuleType:
    """Load another part's worked example under an unambiguous name.

    Eight files in this repository are called ``worked_example.py``. A plain
    import resolves to whichever is first on ``sys.path``.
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

ROLE = _PART13.ROLE
"""The system prompt. Part 13's, unchanged -- the patterns are what moved."""

PLANNER_ROLE = (
    "You are a planning assistant for an online electronics retailer. Break the "
    "request into a short ordered list of steps, each naming an outcome and the "
    "tool that reaches it."
)
"""A separate role for the planning call.

``bryanyzhu``'s Ch.09 separates a *plan* profile from a *build* profile: the
planner gets read-only tools and a cheap model, the builder gets the rest. The
separation is real and this is the smallest version of it -- a different system
prompt for the call that plans, which is also a different cache prefix, which is
worth knowing before you decide the planner and the executor share a session.
"""


def build_registry() -> ToolRegistry:
    """The three tools, from Part 13. Calculator, catalogue lookup, corpus search."""
    return _PART13.build_registry()


def load_behaviours() -> dict[str, dict[str, object]]:
    """The authored model behaviours, one per task."""
    from fsllm.bench import load_behaviours as _load

    return _load(DATA / "behaviours.json")


def verifier_for(task: Task) -> Verifier:
    """Which instrument checks this task.

    Not one verifier for the benchmark: the two halves are checked by different
    things and pretending otherwise is exactly how a blended rate is made. A
    ``lookup`` answer is compared against a string a person wrote down; a
    ``code`` answer is *run*.
    """
    return TestVerifier() if task.kind == "code" else GoldVerifier()


def arms(registry: ToolRegistry) -> list[Pattern]:
    """The five arms of the benchmark, configured once.

    ``Direct`` is here because nothing in the pool runs it, and without it every
    claim about a pattern is unfalsifiable: "reflection improved the answer"
    needs a row where reflection did not happen.
    """
    loop = ToolLoop(system=ROLE, registry=registry, limits=Limits(max_steps=8))
    return [
        Direct(system=ROLE),
        Reflect(system=ROLE, rounds=2, keep="best", stop=VerifierStop()),
        Reflect(
            system=ROLE,
            rounds=2,
            keep="last",
            stop=SentinelStop("no need for improvement"),
            name="reflect-pool",
        ),
        PlanAndSolve(system=PLANNER_ROLE, max_steps=8, known_tools=registry.names),
        Debate(system=ROLE, participants=("analyst", "sceptic", "pricer"), rounds=2, share=True),
        ReActPattern(loop=loop),
    ]


# --- lab one ------------------------------------------------------------------


def lab_one_the_bill_before_the_task(registry: ToolRegistry) -> None:
    """Four closed forms, and which of them the model gets to choose.

    A pattern is a spending shape. Written out, three of the four are priced from
    the constructor and the fourth is priced from the *output of its first call*
    -- ``1 + len(plan)``, where nothing bounds ``len(plan)``.

    The prompt column is the one a step cap does not reach. An agent loop
    re-sends its conversation every step, so a linear cap sits over a quadratic
    prompt; a debate is worse, because every participant reads every other and
    the total goes as ``r * p^2``. Part 13 priced the loop's version of this and
    found 3,200 / 11,520 / 43,520 tokens at ``max_steps`` 4 / 8 / 16.
    """
    print("\n=== 1. what each pattern costs, before it has seen the task ===\n")
    print(f"{'pattern':<16} {'formula':<22} {'calls':<9} {'prompt':<10} budget set by")
    print("-" * 78)
    for pattern in arms(registry):
        shape = cost_shape(pattern, plan_steps=3)
        print(
            f"{shape.pattern:<16} {shape.formula:<22} "
            f"{f'{shape.floor}..{shape.calls}':<9} {shape.prompt_order:<10} {shape.chosen_by}"
        )
    print(
        "\nThree of these are decided when you construct the object. Plan-and-Solve's\n"
        "is decided by the planner's reply, and the source has no cap: a planner that\n"
        "emits forty steps costs forty-one calls. Adding a cap does not fix it -- it\n"
        "truncates the plan, and the executor answers step three of eleven and returns\n"
        "whatever that step said. A partial plan reports a wrong answer, not a partial\n"
        "one, which is the shape Part 12 met in a partial graph."
    )


# --- lab two ------------------------------------------------------------------


def lab_two_one_task_four_patterns(
    registry: ToolRegistry, tasks: tuple[Task, ...], behaviours: dict[str, dict[str, object]]
) -> None:
    """The same lookup question through every arm, with the column that matters.

    ``tools`` is not a footnote. ``hello-agents``' ``Executor`` answers each
    planned step with a bare model call and its ``ReflectionAgent`` never runs
    the code it criticises, so on a question whose answer is a number in a
    catalogue those two patterns are not competing with ReAct -- they are
    guessing, at four and five times the price.
    """
    print("\n=== 2. one lookup task, six arms, and the tools column ===\n")
    task = next(t for t in tasks if t.kind == "lookup")
    print(f"task {task.id}: {task.question}\n  gold: {task.gold}\n")
    rows = []
    for pattern in arms(registry):
        run = with_script(pattern, behaviours[task.id]).run(task, verifier=verifier_for(task))
        rows.append(run.row(task))
        print(f"  {run.summary()}")
    print()
    print(Ledger(tuple(rows)).table())
    print(
        "\nEvery arm that cannot call a tool fails, and the two that fail most\n"
        "expensively are the two that look most sophisticated. This is not a\n"
        "measurement of the patterns' reasoning -- the model is scripted -- it is a\n"
        "measurement of what each pattern is *able* to do, which no amount of\n"
        "prompting changes."
    )


# --- lab three ----------------------------------------------------------------


def lab_three_reflection_with_and_without_a_verifier(
    tasks: tuple[Task, ...], behaviours: dict[str, dict[str, object]]
) -> None:
    """The same loop, the same candidates, two different algorithms.

    Reflection's critic is the same model that just answered. What it can catch
    is bounded by what it can see, and Part 11 measured this pool's LLM-judge
    against a hand-labelled set at Cohen's kappa +0.115 -- the majority baseline,
    which is to say it added nothing. Give the loop a verifier that *runs the
    code* and the critique stops being an opinion.

    The second half of the lab is a two-line difference: ``keep="last"`` returns
    the final revision, which is what ``hello-agents`` does
    (``self.memory.get_last_execution()``), and with a verifier present that can
    hand back a candidate the loop has already measured as worse.
    """
    print("\n=== 3. reflection, with a verifier and without one ===\n")
    task = next(t for t in tasks if t.kind == "code" and t.id.endswith("bulk-price"))
    behaviour = behaviours[task.id]
    print(f"task {task.id}: {task.question}\n")

    print("  the authored candidate trajectory, scored by the hidden tests:")
    for index, candidate in enumerate(behaviour["candidates"]):  # type: ignore[index]
        verdict = TestVerifier().check(task, str(candidate["answer"]))
        print(f"    candidate {index}: {verdict.checks[0]}/{verdict.checks[1]} tests pass")
    print()

    for label, pattern in (
        (
            "keep=best, stops on the verifier",
            Reflect(system=ROLE, rounds=2, keep="best", stop=VerifierStop()),
        ),
        (
            "keep=last, runs every round",
            Reflect(system=ROLE, rounds=2, keep="last", stop=NeverStop(), name="reflect-last"),
        ),
        (
            "keep=best, runs every round",
            Reflect(system=ROLE, rounds=2, keep="best", stop=NeverStop(), name="reflect-ratchet"),
        ),
    ):
        run = with_script(pattern, behaviour).run(task, verifier=TestVerifier())
        kept = run.answer.splitlines()[-1].strip()
        print(f"  {label:<34} {run.calls} calls, score {run.verdict.score:.2f}  kept: {kept!r}")

    print(
        "\n  keep='last' shipped the candidate it had already scored lowest. That is\n"
        "  not a subtle bug: the loop computed the number and threw it away. It is\n"
        "  only possible because there was a number -- with NoVerifier every\n"
        "  candidate scores the same and 'best' means nothing, which is why:"
    )
    try:
        Reflect(system=ROLE, rounds=2, keep="best", verifier=NoVerifier())
    except Exception as exc:
        print(f"\n    ConfigError: {str(exc).splitlines()[0]}")

    print(
        "\n  Unrepresentable beats tested-for. The same move as Part 10's Hit objects\n"
        "  carrying their own chunk, one layer up."
    )


# --- lab four -----------------------------------------------------------------


def lab_four_the_stop_rule() -> None:
    """The pool's convergence test, measured against labelled critiques. No model.

    ``hello-agents`` stops when a phrase appears in the critic's free prose::

        if "无需改进" in feedback or "no need for improvement" in feedback.lower():

    Two failures, both structural, both measurable here with nothing running:

    * A substring is not a claim. *"This is not a case of no need for
      improvement"* contains the sentinel and stops the loop. Token boundaries do
      not help -- the phrase really is there.
    * A sentinel in one language never fires in another. The prompt that invites
      it is Chinese; point the same agent at an English critic and the converged
      branch is unreachable, and nothing reports that it never ran.
    """
    print("\n=== 4. the stop rule, measured with no model at all ===\n")
    critiques = load_critiques(DATA / "critiques.json")
    rules = (
        SentinelStop("no need for improvement"),
        SentinelStop("no need for improvement", word_boundary=True),
        SentinelStop("无需改进"),
    )
    names = ("substring", "token boundary", "the Chinese sentinel")
    print(f"{'critique':<26}{'label':>10}" + "".join(f"{n:>22}" for n in names))
    print("-" * (36 + 22 * len(rules)))
    scores = [[0, 0] for _ in rules]  # [agreements, total]
    from fsllm.bench import Verdict

    blank = Verdict(False)
    for critique in critiques:
        cells = []
        for index, rule in enumerate(rules):
            fired = rule.stops(critique.text, blank)
            cells.append("stop" if fired else "keep going")
            scores[index][1] += 1
            scores[index][0] += int(fired == critique.converged)
        label = "converged" if critique.converged else "more work"
        print(f"{critique.id:<26}{label:>10}" + "".join(f"{c:>22}" for c in cells))
    print()
    for name, (agree, total) in zip(names, scores, strict=True):
        print(f"  {name:<22} agrees with the label on {agree}/{total}")
    wrong = [c for c in critiques if not c.converged and rules[0].stops(c.text, blank)]
    for critique in wrong:
        print(f"\n  the control fires -- {critique.id}: {critique.note}")
        print(f'    "{critique.text}"')
    print(
        "\n  A stop rule is a classifier and ships both error rates, the same as Part\n"
        "  09's retrieval gate and Part 11's judge. The cheap direction here is a\n"
        "  wasted round; the expensive one is shipping a first draft the critic had\n"
        "  just told you to rewrite."
    )


# --- lab five -----------------------------------------------------------------


def lab_five_plan_versus_execution(registry: ToolRegistry) -> None:
    """Did the agent do what it said it would? Both halves are already on the record.

    ``bryanyzhu``'s Ch.09 lists three planning measurements worth logging from
    day one and implements none of them; this is the second, *plan versus
    execution divergence*. The plan is a string the model produced and the trace
    is :meth:`fsllm.agent.AgentRun.tools_used`. Nothing here needs a model.

    The number alone says nothing. Read with the outcome it makes four cells, and
    the two off the diagonal are the reason to compute it: a plan followed
    exactly to a wrong answer is a **planner** failure that no executor work
    fixes, and a plan ignored on the way to a right answer means the planning
    call bought nothing -- the cheapest saving in an agent and invisible to every
    metric that reads only the answer.
    """
    print("\n=== 5. the plan, and what actually happened ===\n")
    known = registry.names
    cases = (
        (
            "followed it",
            "```python\n['look up SKU-2201 with lookup', 'calculate two of them']\n```",
            ["lookup", "calculate"],
            True,
        ),
        (
            "plan was wrong",
            "```python\n['search for the price', 'calculate the total']\n```",
            ["search", "calculate"],
            False,
        ),
        (
            "plan was ignored",
            "```python\n['search the articles', 'search again', 'calculate']\n```",
            ["lookup", "calculate"],
            True,
        ),
        (
            "off plan and wrong",
            "```python\n['lookup the code', 'calculate the total']\n```",
            ["search"],
            False,
        ),
    )
    for label, raw, trace, passed in cases:
        plan = parse_plan(raw)
        divergence = followed(plan, trace, known=known)
        print(f"  {label:<20} {divergence.rate:>5.3f}  {reading(divergence, passed=passed)}")
    print(
        "\n  The 'ignored the plan' row is the interesting one. The run was right, so\n"
        "  every answer-level metric reports success, and the planning call -- one\n"
        "  model call on every single request -- contributed nothing. You only see it\n"
        "  by comparing two records the agent already kept."
    )


def lab_five_b_a_planner_with_tools(
    registry: ToolRegistry, tasks: tuple[Task, ...], behaviours: dict[str, dict[str, object]]
) -> None:
    """Plan-and-Solve given a tool loop per step: what it costs to make it competitive.

    The pool's executor is a bare model call, so the pattern cannot answer a
    lookup. Give each step its own :class:`fsllm.agent.ToolLoop` and it can --
    and the call count stops being ``1 + len(plan)`` and becomes ``1 + the sum of
    each step's own loop``, which is a number nobody set.
    """
    print("\n=== 5b. the same pattern, with a tool loop under each step ===\n")
    task = next(t for t in tasks if t.id.endswith("two-docks"))

    # Three steps, each with its own loop turns. Written out here rather than
    # taken from behaviours.json because the third step is the point: the
    # source's Executor assigns `final_answer = response_text` inside the loop,
    # so whatever the *last* step says is what the pattern returns -- and a plan
    # whose last step is "check the result" returns the check.
    plan = [
        "lookup the price of SKU-2201",
        "calculate two of them",
        "check the result looks reasonable",
    ]
    turns = [
        Action.call("lookup", {"sku": "SKU-2201"}, thought="read the stock record"),
        Action.answer_with("89.99"),
        Action.call("calculate", {"expression": "89.99 * 2"}, thought="two of them"),
        Action.answer_with("179.98"),
        Action.answer_with("Checked: that is in the right range."),
    ]
    executor = ToolLoop(
        system=ROLE,
        registry=registry,
        limits=Limits(max_steps=4),
        provider=scripted(turns, dialect=None),
    )
    pattern = PlanAndSolve(
        system=PLANNER_ROLE,
        max_steps=8,
        executor=executor,
        known_tools=registry.names,
        provider=FakeProvider(script=["```python\n" + json.dumps(plan) + "\n```"]),
        name="plan-and-solve+tools",
    )
    run = pattern.run(task, verifier=verifier_for(task))
    print(f"  {run.summary()}")
    for attempt in run.attempts:
        print(f"    step {attempt.index}: {attempt.answer!r}")
    if run.divergence is not None:
        print(f"  {run.divergence.summarise()}")
    shape = cost_shape(pattern, plan_steps=len(plan))
    print(
        f"\n  Step 1 reached the answer, {task.gold}. The pattern returned step 2's\n"
        "  reply, because the source assigns the final answer inside the loop and the\n"
        "  last assignment wins. A plan whose last step verifies is a plan whose\n"
        "  answer is the verification.\n"
    )
    print(
        f"  The closed form said {shape.floor}..{shape.calls} calls and the run made "
        f"{run.calls}.\n  The formula prices the *planner's* steps; each step then runs "
        "a loop priced by\n  its own max_steps. Two bounds nobody quoted together is how "
        "an agent bill\n  surprises people -- and neither of them is wrong on its own."
    )


# --- lab six ------------------------------------------------------------------


def lab_six_debate_or_pipeline(
    tasks: tuple[Task, ...], behaviours: dict[str, dict[str, object]]
) -> None:
    """Whether the collaboration collaborated, on the record.

    The ToC's authored line for this part is that every multi-agent
    implementation in the pool is a fixed pipeline, parent-child delegation, or
    framework-managed. The distinction is one flag and it is structural: with
    ``share=False`` each participant answers the same question with the same
    prompt every round, so nothing they say can be a response to anything, and
    :func:`changed_minds` is empty **by construction** rather than by
    measurement. Three participants and two rounds cost six calls to produce
    three claims.
    """
    print("\n=== 6. a debate that is a pipeline, and one that is not ===\n")
    task = next(t for t in tasks if t.id.endswith("dock-and-arm"))
    behaviour = behaviours[task.id]
    roles = ("analyst", "sceptic", "pricer")

    for share in (False, True):
        debate = Debate(
            system=ROLE,
            participants=roles,
            rounds=2,
            share=share,
            majority=True,
            name="debate" if share else "pipeline",
        )
        run = with_script(debate, behaviour).run(task, verifier=verifier_for(task))
        shape = cost_shape(debate)
        print(f"  share={share!s:<6} {run.calls} calls (formula {shape.formula}) -> {run.answer!r}")
        for position in run.positions:
            mark = " <- changed" if position.changed else ""
            print(f"      r{position.round} {position.participant:<9} {position.claim}{mark}")
        print(f"      changed minds: {list(changed_minds(run)) or 'nobody'}")
        print()

    debate = Debate(system=ROLE, participants=roles, rounds=2, share=True, majority=True)
    moved = contributions(
        debate,
        task,
        script={k: list(v) for k, v in behaviour["positions"].items()},  # type: ignore[union-attr]
        verifier=verifier_for(task),
    )
    print("  contribution by ablation -- mute one participant and re-run:")
    for role, decisive in moved.items():
        verb = "changed the answer" if decisive else "changed nothing"
        print(f"      without {role:<9} {verb}")
    print(
        "\n  This measures aggregation, not persuasion, so it is a lower bound: muting\n"
        "  somebody removes their vote and cannot remove the effect they had on what\n"
        "  the others said. changed_minds() is the column that would show that, which\n"
        "  is why the two belong in one table."
    )


# --- lab seven ----------------------------------------------------------------


def lab_seven_the_whole_benchmark(
    registry: ToolRegistry, tasks: tuple[Task, ...], behaviours: dict[str, dict[str, object]]
) -> None:
    """Ten tasks, six arms, one ledger -- and which columns may be quoted.

    Read the two halves separately. They are checked by different instruments and
    only one of them has a verifier, so a blended rate would be a number nobody
    can reproduce -- the rule Part 13 stated on its own two-layer case set.
    """
    print("\n=== 7. the whole benchmark ===\n")
    ledger = Ledger(measure(arms(registry), tasks, behaviours, verifier_for=verifier_for))
    for kind, title in (
        ("lookup", "the arithmetic-plus-lookup half"),
        ("code", "the code half, where there is a verifier"),
    ):
        print(f"  {title} -- {len([t for t in tasks if t.kind == kind])} tasks\n")
        print("  " + ledger.table(kind=kind).replace("\n", "\n  "))
        print()

    print("  the whole ledger, which is the number you should not quote:\n")
    print("  " + ledger.table().replace("\n", "\n  "))

    print("\n  two comparisons, with intervals:\n")
    for baseline, candidate in (("direct", "react"), ("reflect-pool", "reflect")):
        result = compare_patterns(ledger, baseline, candidate)
        print(f"    {result.summarise()}")
    print(
        "\n  Read those two rows differently, and this is the discipline the whole\n"
        "  part turns on. The first is a fact about behaviours.json: a person decided\n"
        "  that the tool-free arms guess and the ReAct arm looks the price up, so the\n"
        "  interval measures the fixture. The second is not, because both arms were\n"
        "  handed the *same* authored candidates and differ only in a stop rule and a\n"
        "  choice of which candidate to keep -- so the gap is the two lines of code."
    )
    for task_id in sorted({r.task_id for r in ledger.rows if r.kind == "code"}):
        pair = {
            r.pattern: r
            for r in ledger.rows
            if r.task_id == task_id and r.pattern in {"reflect", "reflect-pool"}
        }
        if pair["reflect"].passed != pair["reflect-pool"].passed:
            print(
                f"\n  the one task they differ on is {task_id}: the pool arm stopped after "
                f"{pair['reflect-pool'].calls} calls\n  and kept a candidate it had scored "
                f"{pair['reflect-pool'].score:.2f}, because the critic's rejection\n"
                "  contained the phrase the loop watches for. One event, so the interval\n"
                "  shrugs -- and the mechanism is deterministic, which is a different kind\n"
                "  of evidence and the only kind ten tasks can carry."
            )
    print(
        "\n  And the cost column is a fact about the patterns whichever way the\n"
        "  accuracy fell: debate spent 70 calls to direct's 10 on every single task,\n"
        "  before anyone knew whether it was right."
    )
    for pattern in ("plan-and-solve", "react"):
        planned = [r for r in ledger.rows if r.pattern == pattern and r.divergence is not None]
        if not planned:
            continue
        exact = sum(1 for r in planned if r.divergence == 0.0)
        print(
            f"\n  plan versus execution -- {pattern}: {exact} of {len(planned)} runs did "
            "what they said"
        )
    print(
        "\n  Plan-and-Solve diverges from its own plan on every task it planned, and\n"
        "  the reason is the tools column: its plan names tools its executor cannot\n"
        "  call. That is a planner-executor mismatch nothing in the answer reports.\n"
        "  The instrument abstains on the code half -- an empty plan and an empty\n"
        "  trace score a perfect 0.000 and mean nothing, so Divergence.applicable is\n"
        "  False and the ledger records None. A metric has a domain of validity."
    )


# --- the sandbox, shown once ---------------------------------------------------


def lab_zero_what_the_verifier_will_and_will_not_run() -> None:
    """The bound, because the code half of the benchmark needs one.

    Part 13 allowlisted an expression grammar and recorded the half it did not
    implement: *a closed grammar is not a closed cost*. A generated function adds
    loops, so the bound has to be on **work**, and the only place work can be
    counted exactly is inside the thing performing it. Hence an interpreter
    rather than a validated ``exec``.
    """
    print("\n=== 0. what runs a generated function, and what stops it ===\n")
    cases = (
        ("a correct answer", "def f(n):\n    return n * 2", "f", (21,)),
        (
            "recursion, bounded",
            "def f(n):\n    return 1 if n < 2 else f(n - 1) + f(n - 2)",
            "f",
            (10,),
        ),
        ("a loop that never ends", "def f(n):\n    while True:\n        n += 1", "f", (1,)),
        ("four tokens of arithmetic", "def f():\n    return 2 ** 10 ** 10", "f", ()),
        ("an import", "import os\ndef f():\n    return 1", "f", ()),
        ("the usual escape", "def f():\n    return ().__class__", "f", ()),
        ("a big allocation", "def f():\n    return list(range(10 ** 12))", "f", ()),
    )
    for label, source, entry, args in cases:
        outcome = run_python(source, entry=entry, args=args, max_ops=20_000)
        verdict = repr(outcome.value) if outcome.ok else outcome.error
        gate = "grammar" if outcome.rejected else ("budget" if not outcome.ok else "ran")
        print(f"  {label:<26} {gate:<8} {outcome.ops:>6} ops  {verdict[:52]}")
    print(
        "\n  There is no denylist here. `().__class__` names nothing suspicious and is\n"
        "  refused because ast.Attribute is not on the allowlist -- so every escape\n"
        "  that goes through an attribute is gone without anyone having thought of it.\n"
        "  Read run_python's note before pointing it at code a stranger wrote: it is a\n"
        "  budget, and it says so."
    )


def main() -> None:
    registry = build_registry()
    tasks = load_tasks(DATA / "tasks.json")
    behaviours = load_behaviours()

    lab_zero_what_the_verifier_will_and_will_not_run()
    lab_one_the_bill_before_the_task(registry)
    lab_two_one_task_four_patterns(registry, tasks, behaviours)
    lab_three_reflection_with_and_without_a_verifier(tasks, behaviours)
    lab_four_the_stop_rule()
    lab_five_plan_versus_execution(registry)
    lab_five_b_a_planner_with_tools(registry, tasks, behaviours)
    lab_six_debate_or_pipeline(tasks, behaviours)
    lab_seven_the_whole_benchmark(registry, tasks, behaviours)

    print(
        "\n--- what this measured, and what it did not ---\n\n"
        "The cost columns are facts about the patterns: a closed form, checked\n"
        "against the measurement, that no vendor's next checkpoint can move. The\n"
        "accuracy column is a fact about data/behaviours.json, which is authored and\n"
        "says so. A scripted model cannot show that reflection improves an answer.\n"
        "What it can show -- and what four of the five findings above are -- is what\n"
        "each pattern does with a verdict once it has one.\n"
    )


if __name__ == "__main__":
    main()
