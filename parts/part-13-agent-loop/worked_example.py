"""Part 13 -- the agent loop, and the five things it is worth measuring.

Run it:

    FSLLM_PATH=fake uv run python parts/part-13-agent-loop/worked_example.py

Everything here is offline and deterministic. The model is *scripted*, which is
the whole method: Part 09 held the reader fixed and stupid so that every failure
it showed belonged to the pipeline rather than to a model that may be a
different model next month. This does the same one layer up. The scripts are
authored and ``data/scenarios.json`` says so; the grammar cases are mostly
derived from the corpus and the file says which are which.

Five labs, in the order the findings arrived:

1. **The grammar, measured without a model.** Render a request the way a
   perfectly compliant model would, parse it back, and ask whether the same
   request survived. No model is involved, so the number is a property of the
   format. Two layers, reported separately, because a case set drawn from one
   tool's happy path averages the awkward arguments away.

2. **Two loops, one task.** Twelve scenarios through three loops -- native tool
   calls, and both text dialects. On the eight that collide with nothing, all
   three agree exactly. The other four are the finding.

3. **The stop sequence, and the trap on both sides of it.** A text loop must
   cut the model off at ``Observation:``, or the model writes the tool result
   itself. Cutting there destroys a legitimate argument that contains the same
   word. There is no setting that is right, because there is one channel.

4. **`max_steps` is not a budget.** Steps are linear, the prompt is quadratic,
   and the two runs that invert the ordering are in the table.

5. **What the record carries.** A failing tool, a repeated call, and a run that
   gave up -- three things that are indistinguishable from success in a loop
   that keeps only the message array.
"""

from __future__ import annotations

import ast
import json
import sys
from importlib import util as importlib_util
from pathlib import Path as FilePath
from types import ModuleType

from pydantic import BaseModel, Field

from fsllm.agent import (
    AgentRun,
    Limits,
    ReActLoop,
    Scenario,
    ToolLoop,
    ToolRegistry,
    divergence,
    load_scenarios,
    price_loop,
    replay,
)
from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy, chunk_corpus
from fsllm.embed import Bm25Retriever
from fsllm.react import DIALECTS, Action, survives, system_prompt
from fsllm.tokens import count_tokens
from fsllm.tools import ToolSpec

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
PART12 = HERE.parent / "part-12-graph-rag"

ARM = "structural"
POLICY = ChunkPolicy(target_words=70, prepend_heading=True)
SEARCH_K = 3
"""Passages the search tool returns. Small on purpose: a tool result is prompt."""


def _module(name: str, path: FilePath) -> ModuleType:
    """Load another part's worked example under an unambiguous name.

    Seven files in this repository are called ``worked_example.py``. A plain
    import resolves to whichever is first on ``sys.path``; Part 08 found that
    out the hard way and the fix is copied rather than re-derived.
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


_PART12 = _module("part12_worked_example", PART12 / "worked_example.py")


def corpus_chunks() -> list[Chunk]:
    """The shared fifty-eight-document corpus, chunked as the product chunks it.

    Stage 3 is built on Stage 2's corpus rather than beside it. An agent whose
    only tools are a calculator and a table is not the agent this curriculum is
    building towards -- ``search`` is here so that retrieval becomes something
    the loop *decides* to do, which is the whole of v2.
    """
    return chunk_corpus(_PART12.corpus(), CHUNKERS[ARM], POLICY)


# --- the tools ----------------------------------------------------------------
# Three, and each takes exactly one argument. That is not a tidy coincidence: it
# is what the bracket dialect forces, and noticing it is half of lab one.


class LookupArgs(BaseModel):
    sku: str = Field(description="A stock code, exactly as written, e.g. SKU-0907.")


class CalculateArgs(BaseModel):
    expression: str = Field(
        description="An arithmetic expression over numbers, e.g. '9.99 * 2 + 19.50'."
    )


class SearchArgs(BaseModel):
    query: str = Field(description="Words to look for in the support and product articles.")


MAX_POWER = 64
"""Largest exponent the calculator will evaluate.

A closed set of syntax nodes is not a closed set of *costs*: ``2 ** 10 ** 10``
is four tokens of perfectly valid arithmetic and it is a denial of service.
Whitelisting the grammar and then not bounding the work is the second half of
the same mistake.
"""


def calculate(expression: str) -> float:
    """Evaluate arithmetic, without evaluating anything else.

    The tool the pool writes as ``eval(expression)``, which is arbitrary code
    execution driven by a string a model wrote -- and in an agent loop that
    string can have come from a document the model just retrieved.

    Walking the parse tree and refusing every node outside a fixed set is the
    fix, and it is fifteen lines. Note what it does *not* rely on: there is no
    denylist of dangerous names here, because a denylist over a string is a
    guess about what an attacker will type. This is a list of what is allowed.

    Raises:
        ValueError: The expression is not arithmetic, or is arithmetic that
            would take an unreasonable amount of work.
    """
    tree = ast.parse(expression, mode="eval")
    return _evaluate(tree.body)


def _evaluate(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ValueError("division by zero")
            return left / right
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_POWER:
                raise ValueError(f"exponent {right} is above the {MAX_POWER} limit")
            return left**right
    raise ValueError(
        f"{type(node).__name__} is not arithmetic. This tool evaluates numbers and + - * / ** only."
    )


def load_facts() -> dict[str, dict[str, object]]:
    """The catalogue table, derived from the corpus by ``data/make_fixtures.py``."""
    payload = json.loads((DATA / "facts.json").read_text(encoding="utf-8"))
    rows: dict[str, dict[str, object]] = payload["rows"]
    return rows


def build_registry(*, chunks: list[Chunk] | None = None, broken_tool: bool = False) -> ToolRegistry:
    """The three tools, plus optionally one that is misconfigured.

    Args:
        chunks: The corpus to search. Loaded when not given.
        broken_tool: Register a fourth tool with no credentials, which fails
            every call. Off by default, because offering a tool that always
            fails wastes a step every single time it is chosen -- which is
            exactly what makes lab five worth running.
    """
    facts = load_facts()
    bm25 = Bm25Retriever()
    bm25.index(chunks if chunks is not None else corpus_chunks())

    def lookup(args: LookupArgs) -> str:
        row = facts.get(args.sku.upper())
        if row is None:
            raise KeyError(f"no such stock code: {args.sku}")
        return json.dumps(row, sort_keys=True)

    def search(args: SearchArgs) -> str:
        hits = bm25.search(args.query, SEARCH_K)
        return json.dumps(
            [{"document": h.chunk.doc_id, "text": h.chunk.text} for h in hits], sort_keys=True
        )

    def web_search(args: SearchArgs) -> str:
        # The audited implementation returns this as an ordinary result string,
        # so a missing key becomes a fact the model reasons about rather than a
        # failure anything can count. Raising is what makes `ok` false.
        raise RuntimeError("WEB_SEARCH_API_KEY is not configured")

    registry = ToolRegistry()
    registry.add(
        "calculate",
        "Evaluate an arithmetic expression over numbers.",
        CalculateArgs,
        lambda a: str(calculate(a.expression)),
    )
    registry.add(
        "lookup",
        "Read the catalogue row for one stock code: name, price, warranty and supplier.",
        LookupArgs,
        lookup,
    )
    registry.add(
        "search", "Search the product and support articles for a phrase.", SearchArgs, search
    )
    if broken_tool:
        registry.add("web_search", "Search the public web for a phrase.", SearchArgs, web_search)
    return registry


ROLE = (
    "You are a support agent for an online electronics retailer. Work out the "
    "answer using the tools, one step at a time. Never guess a price or a stock "
    "code: look it up. Answer with the number and nothing else."
)
"""The role half of the system prompt.

A module constant, built once, with no date in it and no step counter. An agent
loop re-sends its whole conversation every step, so this string is the cache
prefix and a prefix that moves costs the whole cache with no error to say so.
One of the audited implementations interpolates ``Path.cwd()`` into its system
prompt, which is stable within a session and different in every deployment.
"""


def loops(registry: ToolRegistry, **kwargs: object) -> dict[str, ToolLoop | ReActLoop]:
    """One loop per dialect, identical in everything else.

    The native loop's system prompt is the role alone. Each text loop's is the
    role plus the cycle instructions and the tool listing, because a text
    dialect exists only in the prompt -- which is also why the text loops send a
    larger prefix on every step.
    """
    built: dict[str, ToolLoop | ReActLoop] = {
        "native": ToolLoop(system=ROLE, registry=registry, **kwargs)  # type: ignore[arg-type]
    }
    for dialect in DIALECTS:
        system = ROLE + "\n\n" + system_prompt(registry.specs(), dialect=dialect)
        built[dialect] = ReActLoop(system=system, registry=registry, dialect=dialect, **kwargs)  # type: ignore[arg-type]
    return built


def scenarios() -> tuple[Scenario, ...]:
    return load_scenarios(DATA / "scenarios.json")


def grammar_cases() -> dict[str, list[tuple[str, Action]]]:
    """The round-trip case set, in its two declared layers."""
    payload = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    out: dict[str, list[tuple[str, Action]]] = {}
    for layer, rows in payload["layers"].items():
        out[layer] = [
            (
                row["label"],
                Action.call(row["tool"], row.get("arguments", {}), thought=row.get("thought", "")),
            )
            for row in rows
        ]
    return out


def rule(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


# --- lab one: the grammar, with no model involved -----------------------------


def lab_one(specs: tuple[ToolSpec, ...]) -> None:
    rule("1. What survives being written down")
    layers = grammar_cases()
    print(
        "Render each request the way a perfectly compliant model would, parse it\n"
        "back with the most forgiving parser the grammar allows, and ask whether\n"
        "the same request came out. No model is involved, so a failure here is a\n"
        "property of the format rather than of anything that can be prompted.\n"
    )
    print(f"{'layer':<10} {'cases':>6}  {'bracket':>8} {'json':>8}")
    for layer, cases in layers.items():
        rates = {
            dialect: survives(cases, dialect=dialect, tools=specs).rate for dialect in DIALECTS
        }
        print(f"{layer:<10} {len(cases):>6}  {rates['bracket']:>8.3f} {rates['json']:>8.3f}")

    everything = [case for cases in layers.values() for case in cases]
    print(f"{'blended':<10} {len(everything):>6}", end="  ")
    for dialect in DIALECTS:
        print(f"{survives(everything, dialect=dialect, tools=specs).rate:>8.3f}", end=" ")
    print("\n")
    print(
        "   Read the layers, not the blend. The derived cases are every lookup the\n"
        "   catalogue can express, and they all survive; blending them in moves the\n"
        "   number towards whichever layer is larger and says nothing about either.\n"
        "   Part 12 printed extraction recall per relation for the same reason.\n"
    )
    for dialect in DIALECTS:
        report = survives(everything, dialect=dialect, tools=specs)
        print(f"   {dialect} lost:")
        for label, why in report.lost:
            print(f"     - {label}: {why}")
    print(
        "\n   Native tool calling loses none of them, and not because it is cleverer.\n"
        "   The request travels in a different field from the prose, so there is no\n"
        "   punctuation to collide with and nothing to escape.\n"
    )


# --- lab two: two loops, one task ---------------------------------------------


def run_all(registry: ToolRegistry, cases: tuple[Scenario, ...]) -> dict[str, list[AgentRun]]:
    built = loops(registry, limits=Limits(max_steps=8))
    return {
        name: [replay(loop, case.question, list(case.script)) for case in cases]
        for name, loop in built.items()
    }


def lab_two(registry: ToolRegistry, cases: tuple[Scenario, ...]) -> dict[str, list[AgentRun]]:
    rule("2. Two loops, one task")
    runs = run_all(registry, cases)
    native = runs["native"]

    correct = {
        name: sum(r.answer == c.gold for r, c in zip(rs, cases, strict=True))
        for name, rs in runs.items()
    }
    print(f"{len(cases)} scenarios, one script each, three loops reading the same script.\n")
    print(f"{'loop':<10} {'right':>6} {'agrees with native':>20}")
    for name, rs in runs.items():
        agree = sum(not divergence(b, r) for b, r in zip(native, rs, strict=True))
        print(f"{name:<10} {correct[name]:>6} {agree:>20}")

    clean = [c for c in cases if not c.collision]
    print(
        f"\n   On the {len(clean)} scenarios whose arguments collide with nothing, all three\n"
        "   loops take the same path and return the same answer. That is the honest\n"
        "   null and it is worth saying plainly: native tool calling is not a\n"
        "   capability upgrade. It is a failure-mode upgrade.\n"
        "\n"
        "   Read the second column, not the first. A dialect can lose a tool call and\n"
        "   still reach the right answer, because the *rest* of the script still runs\n"
        "   -- so the run looks correct and did less work than it reported. Only the\n"
        "   tool trace on the record says so, which is the argument for keeping one.\n"
    )
    for index, case in enumerate(cases):
        if not case.collision:
            continue
        print(f"   {case.id} -- {case.label}")
        for name in ("bracket", "json"):
            why = divergence(native[index], runs[name][index])
            print(f"     {name:<8} {why or 'agrees'}")
    print(
        "\n   Four scenarios, four different combinations, and none of them is a\n"
        "   model being weak. Each is a user quoting a string that happens to be\n"
        "   this dialect's framing -- an error message, a code fence, a phrase from\n"
        "   a support macro. Users paste those all day.\n"
    )
    return runs


# --- lab three: the stop sequence, from both sides -----------------------------

INVENTED = (
    "Thought: I already know this one.\n"
    'Action:\n```\n{"action": "lookup", "action_input": {"sku": "SKU-0907"}}\n```\n'
    'Observation: {"price_gbp": 4.00}\n'
    "Thought: I now know the final answer\n"
    "Final Answer: 8.00"
)


def lab_three(registry: ToolRegistry, cases: tuple[Scenario, ...]) -> None:
    rule("3. The stop sequence, and the trap on both sides of it")
    system = ROLE + "\n\n" + system_prompt(registry.specs(), dialect="json")
    question = "What do two of SKU-0907 cost?"
    script: list[Action | str] = [INVENTED, Action.answer_with("19.98")]

    cut = ReActLoop(system=system, registry=registry, dialect="json")
    trusting = ReActLoop(system=system, registry=registry, dialect="json", trust_stop=True)

    print(
        "A text loop asks the provider to stop generating at `Observation:`. If it\n"
        "does not -- a proxy that drops the parameter, a local server that ignores\n"
        "it, a streaming path that emits the token anyway -- the model writes the\n"
        "tool result itself and then answers from it.\n"
    )
    for name, loop in (("cut by the loop", cut), ("provider trusted", trusting)):
        run = replay(loop, question, script)
        invented = sum(
            1 for m in run.messages if m.role == "assistant" and "Observation:" in m.content
        )
        print(
            f"   {name:<18} answer {run.answer!r:<10} cut {run.fabricated}  "
            f"invented observations left in the transcript: {invented}"
        )
    print(
        "\n   Note what the trusting run is *not*: it is not obviously broken. The\n"
        "   tool still ran, the answer is still right, and the only trace is a line\n"
        "   of the model's own prose sitting one turn above the real result, in the\n"
        "   same channel and the same shape. Nothing downstream can tell which of\n"
        "   the two a later answer was drawn from.\n"
    )

    quoted = next((c for c in cases if c.collision == "observation"), None)
    if quoted is not None:
        print("   And now the same defence, applied to a question that needs the word:\n")
        print(f"     Q: {quoted.question}")
        for dialect in DIALECTS:
            loop = ReActLoop(
                system=ROLE + "\n\n" + system_prompt(registry.specs(), dialect=dialect),
                registry=registry,
                dialect=dialect,
                limits=Limits(max_steps=4),
            )
            run = replay(loop, quoted.question, list(quoted.script))
            print(f"     {dialect:<8} {run.parse_errors} unparsed  ran {list(run.tools_used())}")
        native = ToolLoop(system=ROLE, registry=registry, limits=Limits(max_steps=4))
        run = replay(native, quoted.question, list(quoted.script))
        print(f"     {'native':<8} {run.parse_errors} unparsed  ran {list(run.tools_used())}")
        print(
            "\n   Cutting at the marker destroys the argument that contains it, and not\n"
            "   cutting lets the model write its own results. There is no setting that\n"
            "   is right, because there is one channel. That is the entire case for\n"
            "   native tool calls, and it is a structural case rather than a\n"
            "   statistical one.\n"
        )


# --- lab four: max_steps is not a budget ---------------------------------------


_SPECS: tuple[ToolSpec, ...] = ()
"""Filled in by :func:`main`, so lab four can price the prefix it actually sent."""


def lab_four(runs: dict[str, list[AgentRun]], cases: tuple[Scenario, ...]) -> None:
    rule("4. `max_steps` is not a budget")
    native = runs["native"]
    rows = sorted(
        ((r.usage.prompt_tokens, len(r.steps), c.id) for r, c in zip(native, cases, strict=True)),
        reverse=True,
    )
    print("Every scenario's step count against the prompt tokens it actually sent.\n")
    print(f"{'scenario':<22} {'steps':>6} {'prompt tokens':>14}")
    for tokens, steps, name in rows:
        print(f"{name:<22} {steps:>6} {tokens:>14}")

    inversions = [
        (a, b)
        for a in rows
        for b in rows
        if a[1] < b[1] and a[0] > b[0]  # fewer steps, more tokens
    ]
    print(f"\n   {len(inversions)} pair(s) where the run with fewer steps sent more prompt.")
    if inversions:
        (few_t, few_s, few), (many_t, many_s, many) = inversions[0]
        print(
            f"     {few} took {few_s} steps and sent {few_t} tokens;\n"
            f"     {many} took {many_s} and sent {many_t}."
        )
    print(
        "   A step is not a unit of anything: one step that searches returns three\n"
        "   passages, and three steps of arithmetic return nine characters. A step\n"
        "   cap bounds the number of times you are billed, not the amount.\n"
    )

    print("   And the shape of the bill, which is the other half:\n")
    turn = 320
    for steps in (4, 8, 16):
        total = sum(turn * (i + 1) for i in range(steps))
        print(f"     max_steps={steps:<3} sends {total:>7} prompt tokens at {turn} tokens a turn")
    print(
        "\n   A loop re-sends its whole conversation every step, so doubling the step\n"
        "   ceiling roughly quadruples the prompt. The cap is linear in the thing\n"
        "   the bill is quadratic in.\n"
    )

    longest = max(native, key=lambda r: len(r.steps))
    prompts = [s.usage.prompt_tokens for s in longest.steps]
    outputs = [s.usage.output_tokens for s in longest.steps]
    if len(prompts) >= 2:
        # Counted the way the trajectory was counted -- system only. On a real
        # provider the tool definitions render *before* the system block and are
        # part of the same prefix, which makes it larger and caching worth more,
        # not less. `price_loop` refuses a prefix bigger than the smallest prompt
        # that supposedly contained it, which is how the mismatch was found.
        prefix = count_tokens([], system=ROLE, path="fake").tokens
        priced = price_loop(prompts, outputs, model="claude-opus-5", prefix_tokens=prefix)
        print(f"   The longest run here ({len(prompts)} steps), {prefix} of it a fixed prefix:\n")
        for row in priced:
            print(f"     {row.summarise()}")
        plain, _, rolling, unstable = priced
        print(
            f"\n   A rolling breakpoint takes it to {rolling.cost_usd / plain.cost_usd:.2f}x of no cache.\n"
            f"   The same markers over a prefix that moves cost {unstable.cost_usd / plain.cost_usd:.2f}x -- more than\n"
            "   not caching at all, because every token is written at 1.25x and none\n"
            "   is ever read. There is no error for this. The hit rate is the symptom.\n"
            "   The ratios are the finding and they do not depend on the token counter's\n"
            "   calibration, because both rows count the same tokens. The dollars are\n"
            "   arithmetic on a published rate card over an offline estimate, and a real\n"
            "   cache also misses on the first call and on every TTL expiry -- so read\n"
            "   this as the ceiling on what caching can do for a loop, not as what it did.\n"
        )


# --- lab five: what the record carries -----------------------------------------


def lab_five(chunks: list[Chunk]) -> None:
    rule("5. What the record carries")
    registry = build_registry(chunks=chunks, broken_tool=True)
    system = ROLE
    question = "What is the current market price of a Northgate HDMI Cable 2m?"

    keeps_trying: list[Action | str] = [
        Action.call("web_search", {"query": "northgate hdmi cable 2m price"}),
        Action.call("web_search", {"query": "northgate hdmi cable 2m price"}),
        Action.call("web_search", {"query": "northgate hdmi cable 2m price"}),
        Action.answer_with("I could not find it."),
    ]
    loop = ToolLoop(system=system, registry=registry, limits=Limits(max_steps=6, max_tool_errors=3))
    run = replay(loop, question, keeps_trying)
    print(
        "A tool with no credentials. The audited implementation returns that as an\n"
        "ordinary result string, so the model reads a sentence about a missing key\n"
        "and reasonably decides to try again.\n"
    )
    print(run.transcript())
    print(f"\n   {run.summary()}")
    print(
        f"\n   stop={run.stop!r}  tool_errors={run.tool_errors}  repeats={run.repeats}\n"
        "\n   Three numbers a loop that keeps only the message array cannot produce.\n"
        "   Without `ok` the failures are results; without a stop reason 'gave up'\n"
        "   and 'finished' are the same return value; without the ring buffer\n"
        "   nothing has noticed that the last three calls were byte-identical.\n"
        "   Part 13 counts the repeats and does **not** act on them -- deciding what\n"
        "   a repeat means is Part 15's subject, and baking one answer in here would\n"
        "   settle it by accident.\n"
    )

    print("   The same question with the broken tool simply not offered:\n")
    working = build_registry(chunks=chunks)
    good: list[Action | str] = [
        Action.call("lookup", {"sku": "SKU-0907"}),
        Action.answer_with("9.99"),
    ]
    fine = replay(ToolLoop(system=system, registry=working), question, good)
    print(f"     {fine.summary()}")
    print(
        "\n   Offering a tool that always fails costs a step every time it is chosen.\n"
        "   The registry's job is to make that visible; deciding not to register it\n"
        "   is the fix.\n"
    )


# --- main ----------------------------------------------------------------------


def main() -> None:
    global _SPECS
    chunks = corpus_chunks()
    registry = build_registry(chunks=chunks)
    _SPECS = registry.specs()
    cases = scenarios()
    print(
        f"corpus: {len(chunks)} chunks over {len(_PART12.corpus())} documents | "
        f"tools: {', '.join(registry.names)} | scenarios: {len(cases)}"
    )
    lab_one(registry.specs())
    runs = lab_two(registry, cases)
    lab_three(registry, cases)
    lab_four(runs, cases)
    lab_five(chunks)

    rule("What this part does not claim")
    print(
        "The scenario scripts are **authored**: a person decided what the model\n"
        "would do at each step, and `data/scenarios.json` declares it. So the four\n"
        "collisions out of twelve is a fact about this fixture, not a failure rate\n"
        "you should expect. What transfers is the mechanism, which is structural:\n"
        "a grammar whose delimiters are ordinary characters cannot carry an\n"
        "argument that contains them, and no prompt fixes that.\n"
        "\n"
        "Nothing here measures whether a real model *follows* either format, which\n"
        "is the other half of choosing between them and needs a model. On a small\n"
        "local model with no tool-calling API the text dialects are not a legacy\n"
        "choice, they are the only choice, and the right reading of lab one is\n"
        "which arguments to keep away from them rather than which loop to delete.\n"
    )


if __name__ == "__main__":
    main()
