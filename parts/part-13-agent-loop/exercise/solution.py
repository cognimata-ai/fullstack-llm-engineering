"""Exercise 13 -- two loops, one task. The reference answer.

Generated from ``starter.py`` by ``make_solution``: only the bodies differ, so
a signature or a docstring cannot drift between the two files.

Do not read this before attempting the exercise; the grader runs against
``starter.py`` by default and against this file in CI.

Original brief:

Eleven functions in five groups.

**The format.** Write a request down the way a compliant model would, read it
back, and find out what the grammar lost on the way. No model is involved, so
whatever you measure is a property of the format rather than of anything a
better prompt could fix.

**The registry.** Validate before you execute, and return a failure as *data*
that is still marked as a failure. Both audited implementations get the first
half of that right and neither gets the second, which is why an agent stuck on
a misconfigured tool looks exactly like an agent working.

**The bounds.** A rule that is a function of facts, so it can be tested without
running an agent. `max_steps` is the weakest of the four and the only one the
pool has.

**The loop.** Thirty lines, and the gate goes *before* the call.

**The bill.** A loop re-sends its whole conversation every step, so the prompt
is quadratic in the step count while the step cap is linear in it. Price one
trajectory four ways and the caching decision stops being a matter of taste.

Nothing here calls a real model, opens a socket or reads the environment. Every
check takes the facts it needs as arguments.

"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Sequence

from fixtures import (
    PLANS,
    Ask,
    Bounds,
    Outcome,
    Priced,
    Rates,
    Report,
    Run,
    State,
    Tool,
)
from pydantic import ValidationError

from fsllm.react import Action, Dialect
from fsllm.structured import describe_errors, validate_tool_call
from fsllm.tools import ToolSpec
from fsllm.types import Message, ToolCall, tool_result, user

__all__ = [
    "count_repeats",
    "cut_at_stop",
    "divergence",
    "exceeded",
    "parse_action",
    "prefix_sha",
    "price_steps",
    "render_action",
    "run_loop",
    "run_tool",
    "survives",
    "tool_specs",
]

THOUGHT = "Thought:"
ACTION = "Action:"
OBSERVATION = "Observation:"
FINAL = "Final Answer:"
FINISH = "Finish"
SLOT = "input"
"""The name the bracket grammar cannot carry, so the parser has to invent one."""


# --- your work: the format -----------------------------------------------------


def render_action(action: Action, *, dialect: Dialect) -> str:
    """Write ``action`` the way a perfectly compliant model would.

    The optimistic half. Pairing it with :func:`parse_action` is what turns "the
    format promises to carry this" into a number.

    ``"bracket"``::

        Thought: I must not guess a price.
        Action: lookup[SKU-0907]

    and ``Action: Finish[19.98]`` to stop.

    ``"json"``::

        Thought: I must not guess a price.
        Action:
        ```
        {"action": "lookup", "action_input": {"sku": "SKU-0907"}}
        ```

    and ``Final Answer: 19.98`` to stop. Serialise the blob with sorted keys, so
    two renders of the same request are the same bytes.

    A ``Thought:`` line is written only when there is a thought. An action of
    kind ``"none"`` renders as the thought alone.

    Args:
        action: The request to write down.
        dialect: Which grammar to write it in.

    Returns:
        The reply text.

    Raises:
        ValueError: The bracket dialect was asked for a call with anything other
            than exactly one argument. There is nowhere to put a second value
            and no key to name it with, so this is not a limitation you can
            parse your way out of -- it is the reason every tool in this
            exercise's registry takes one argument.
    """
    head = f"{THOUGHT} {action.thought}\n" if action.thought else ""
    if action.kind == "none":
        return head.rstrip("\n")
    if dialect == "bracket":
        if action.kind == "answer":
            return f"{head}{ACTION} {FINISH}[{action.answer}]"
        arguments = dict(action.arguments)
        if len(arguments) != 1:
            raise ValueError(
                f"the bracket dialect has one slot, and {action.tool!r} was called "
                f"with {len(arguments)} argument(s): {sorted(arguments) or '[]'}. "
                "There is nowhere to put a second value and no key to name it with."
            )
        return f"{head}{ACTION} {action.tool}[{next(iter(arguments.values()))}]"
    if action.kind == "answer":
        return f"{head}{FINAL} {action.answer}"
    blob = json.dumps(
        {"action": action.tool, "action_input": dict(action.arguments)}, sort_keys=True
    )
    return f"{head}{ACTION}\n```\n{blob}\n```"


def parse_action(text: str, *, dialect: Dialect) -> Action:
    """Recover the request from a model's reply. Never raises.

    Be as forgiving as the grammar allows, because the interesting part of this
    exercise is what is still broken *after* careful parsing:

    * Accept a bare ``{...}`` where a fenced blob was asked for, and tolerate
      ```` ```json ```` as well as ```` ``` ````.
    * Ignore prose after the action.
    * Scan for a balanced closing brace rather than calling ``json.loads`` on
      the whole reply, and do it quote-aware so a ``}`` inside a string value
      does not end the object early.
    * In the bracket dialect, be greedy to the **last** ``]`` so an input
      containing one survives.

    An unreadable reply comes back as ``Action.unparsed(reason)`` rather than an
    exception: the loop has to tell the model what was wrong with it, and an
    exception carries that nowhere useful.

    What you cannot do is disambiguate. ``Final Answer:`` inside a thought is
    the same characters as ``Final Answer:`` ending the run. Take the **first**
    marker; taking the last one moves the failure to a different reply rather
    than removing it.

    Args:
        text: The reply, as generated.
        dialect: Which grammar to read it as.

    Returns:
        An :class:`~fsllm.react.Action`. The bracket dialect has no key for its
        one value, so put it under :data:`SLOT`.
    """
    thought_match = re.search(
        rf"{re.escape(THOUGHT)}\s*(.*?)(?=\n\s*(?:{re.escape(ACTION)}|{re.escape(FINAL)})|\Z)",
        text,
        re.DOTALL,
    )
    thought = thought_match.group(1).strip() if thought_match else ""

    def after(marker: str) -> str | None:
        at = text.find(marker)
        return None if at < 0 else text[at + len(marker) :]

    if dialect == "bracket":
        body = after(ACTION)
        if body is None:
            return Action.unparsed(f"no {ACTION!r} line in the reply", thought=thought)
        pattern = re.compile(r"^\s*([A-Za-z_]\w*)\s*\[(.*)\]\s*$", re.DOTALL)
        lines = body.strip().splitlines()
        match = pattern.match(lines[0]) if lines else None
        if match is None:
            match = pattern.match(body)
        if match is None:
            return Action.unparsed(
                f"{ACTION} was not of the form tool_name[input]", thought=thought
            )
        name, payload = match.group(1), match.group(2)
        if name == FINISH:
            return Action.answer_with(payload, thought=thought)
        return Action.call(name, {SLOT: payload}, thought=thought)

    final, action_at, final_at = after(FINAL), text.find(ACTION), text.find(FINAL)
    if final is not None and (action_at < 0 or final_at < action_at):
        return Action.answer_with(final.strip(), thought=thought)
    body = after(ACTION)
    if body is None:
        if final is not None:
            return Action.answer_with(final.strip(), thought=thought)
        return Action.unparsed(f"no {ACTION!r} and no {FINAL!r} in the reply", thought=thought)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", body, re.DOTALL)
    raw = fenced.group(1) if fenced else body
    blob, error = _first_object(raw)
    if blob is None:
        return Action.unparsed(error, thought=thought)
    name = blob.get("action")
    if not isinstance(name, str) or not name:
        return Action.unparsed("the action blob has no `action` name", thought=thought)
    arguments = blob.get("action_input", {})
    if not isinstance(arguments, dict):
        arguments = {SLOT: arguments}
    return Action.call(name, arguments, thought=thought)


def survives(
    cases: Sequence[tuple[str, Action]],
    *,
    dialect: Dialect,
    tools: Sequence[ToolSpec] = (),
) -> Report:
    """Round-trip every case and report the rate, and *which* cases were lost.

    Render, parse, and ask whether the same request came back --
    :meth:`~fsllm.react.Action.same_request_as` is the comparison, because the
    thought differs every turn and means nothing to a tool.

    One kindness to the bracket dialect, and it matters: its one slot arrives
    with no key, so when ``tools`` names a tool with **exactly one** parameter,
    rename the slot to that parameter before comparing. Without it every named
    single-argument call fails, which is a harsher measurement than the format
    deserves. A tool with two parameters gets no such rescue -- there is no
    correct guess when one value arrived for two names.

    A case the dialect cannot express at all counts as lost rather than raising:
    the question is "can this request be made", and it cannot.

    Returns:
        A :class:`~fixtures.Report`. ``lost`` holds the labels in the order they
        were given -- report the labels, not only the count, because the two
        dialects here lose the same *number* of cases and different ones.
    """
    lost: list[str] = []
    for label, action in cases:
        try:
            rendered = render_action(action, dialect=dialect)
        except ValueError:
            lost.append(label)
            continue
        back = parse_action(rendered, dialect=dialect)
        if dialect == "bracket":
            back = _bind(back, tools)
        if not back.same_request_as(action):
            lost.append(label)
    return Report(
        dialect=dialect, total=len(cases), survived=len(cases) - len(lost), lost=tuple(lost)
    )


def cut_at_stop(text: str) -> tuple[str, bool]:
    """Apply the ``Observation:`` stop sequence yourself, and say whether it fired.

    A text loop asks the provider to stop generating there. Asking is not the
    same as it having happened: a proxy that drops the parameter, a local server
    that ignores it or a streaming path that emits the token anyway all end with
    the model having written the tool result it was supposed to wait for -- and
    then answering from it.

    Returns:
        ``(text up to the marker, whether the marker was found)``. The cut text
        is what goes into the **transcript** as well as into the parser: a loop
        that truncates only what it parses, and then writes the full reply back
        into the conversation, has done the check and kept the thing it was
        checking for.
    """
    at = text.find(OBSERVATION)
    return (text, False) if at < 0 else (text[:at], True)


# --- your work: the registry ---------------------------------------------------


def tool_specs(tools: Sequence[Tool]) -> tuple[ToolSpec, ...]:
    """The tool list as it should be sent: sorted by name.

    Not tidiness. Tools render at position 0 of a prompt, before the system
    block, so a list assembled from a set or a dict iteration is a cache prefix
    that differs between two runs of the same program. There is no error for
    that and no symptom except a hit rate of zero.
    """
    return tuple(tool.spec for tool in sorted(tools, key=lambda t: t.spec.name))


def run_tool(call: ToolCall, tools: Sequence[Tool]) -> Outcome:
    """Validate the arguments, run the tool, and never raise.

    Five outcomes, and the four failures are told apart on purpose -- a model
    told only "error" retries the same broken call, and a model told
    "``expression`` must be a string" fixes it:

    1. **No such tool.** Say so, and list the ones that exist.
    2. **Undecodable arguments.** ``call.raw_arguments`` is set when a provider
       sent a JSON string that would not parse. Ask for a JSON object.
    3. **Invalid arguments.** Validate with
       :func:`fsllm.structured.validate_tool_call` against the tool's model and
       put :func:`fsllm.structured.describe_errors` in the reply.
    4. **The tool raised.** Report the exception type and message. A tool that
       raises through the loop kills a run the model could have recovered from.
    5. **It worked.**

    Every one of the five returns ``content`` the model can read, and the four
    failures return ``ok=False``. Both halves matter and the pool ships only the
    first: without ``ok`` a missing credential is a fact the model reasons about
    rather than a failure anything can count.

    Include a ``retry_hint`` in each failure's content, and serialise the
    content as JSON so the model reads structure rather than a Python ``repr``.
    """
    arguments = dict(call.arguments)

    def fail(payload: dict[str, object], error: str) -> Outcome:
        return Outcome(
            name=call.name,
            arguments=arguments,
            content=json.dumps(payload, sort_keys=True, default=str),
            ok=False,
            error=error,
        )

    tool = next((t for t in tools if t.spec.name == call.name), None)
    if tool is None:
        return fail(
            {
                "error": f"no tool named {call.name!r}",
                "available": sorted(t.spec.name for t in tools),
                "retry_hint": "call one of the listed tools",
            },
            "unknown tool",
        )
    if call.raw_arguments is not None:
        return fail(
            {
                "error": "the arguments were not valid JSON",
                "received": call.raw_arguments[:200],
                "retry_hint": "send the arguments as a JSON object",
            },
            "undecodable arguments",
        )
    try:
        validated = validate_tool_call(call, tool.args)
    except ValidationError as exc:
        return fail(
            {
                "error": "arguments failed validation",
                "detail": describe_errors(exc),
                "retry_hint": "call the tool again with arguments matching its schema",
            },
            "invalid arguments",
        )
    try:
        content = tool.run(validated)
    except Exception as exc:
        return fail(
            {
                "error": f"{type(exc).__name__}: {exc}",
                "retry_hint": "the tool failed; try different arguments or another tool",
            },
            type(exc).__name__,
        )
    return Outcome(name=call.name, arguments=arguments, content=content, ok=True)


def prefix_sha(system: str, specs: Sequence[ToolSpec]) -> str:
    """Fingerprint the part of the prompt that is supposed to never change.

    An agent loop re-sends its whole conversation every step, which makes this
    the single place in a product where prompt caching is worth the most and
    breaks the most quietly.

    Hash the system prompt together with the tool specs **in the order given**
    -- ``ToolSpec.to_anthropic()`` is a good rendering of one. Do *not* sort
    inside the hash: sorting would give an unsorted tool list a stable
    fingerprint and hide the exact defect the fingerprint is for.

    Returns:
        A short hex digest. Sixteen characters is plenty.
    """
    payload = json.dumps(
        {"system": system, "tools": [spec.to_anthropic() for spec in specs]}, sort_keys=True
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# --- your work: the bounds -----------------------------------------------------


def exceeded(state: State, bounds: Bounds) -> tuple[str, str] | None:
    """The reason to stop now, or ``None`` to take another step.

    A function of facts, so it can be tested without running an agent.

    Order the checks so that ``aborted`` is reported ahead of anything else the
    run also crossed: a caller who asked it to stop should not be told about a
    token cap instead.

    Then steps, then tokens, then cost, then tool errors, then parse errors.

    Args:
        state: What the run has spent so far.
        bounds: The caps. ``None`` on a cap disables it.

    Returns:
        ``(reason, detail)`` where the reason is one of :data:`~fixtures.STOPS`
        and the detail is a sentence naming the numbers, or ``None``.

        Both halves. A stop reason with no detail is half a record, and the
        difference between "reached the 8-step ceiling" and "spent $0.51 of
        $0.50" is the difference between raising a cap and finding a bug.
    """
    if state.aborted:
        return "aborted", "the caller aborted the run"
    if state.steps >= bounds.max_steps:
        return "step_limit", f"reached the {bounds.max_steps}-step ceiling"
    if bounds.max_tokens is not None and state.tokens >= bounds.max_tokens:
        return "token_limit", f"spent {state.tokens} of {bounds.max_tokens} tokens"
    if bounds.max_usd is not None and state.cost_usd >= bounds.max_usd:
        return "cost_limit", f"spent ${state.cost_usd:.4f} of ${bounds.max_usd:.4f}"
    if state.tool_errors >= bounds.max_tool_errors:
        return "tool_errors", f"{state.tool_errors} tool call(s) failed"
    if state.parse_errors >= bounds.max_parse_errors:
        return "parse_errors", f"{state.parse_errors} repl(ies) could not be parsed"
    return None


def count_repeats(signatures: Sequence[str], window: int) -> int:
    """How many calls repeated one already inside a sliding window of ``window``.

    A ring buffer of the last few tool calls, byte-compared. The whole of what
    Part 13 does about doom loops: it *counts* them. Deciding what a repeat means
    -- a stuck agent, or a sensible re-read after an edit -- is Part 15's
    subject, and answering it here would settle it by accident.

    Args:
        signatures: Each call's ``(name, arguments)`` rendering, in order.
        window: How many recent calls the buffer holds. A repeat that falls out
            of the window is not a repeat.

    Returns:
        The count. Three identical calls in a row with ``window=4`` is **2**.
    """
    seen: list[str] = []
    repeats = 0
    for signature in signatures:
        if signature in seen[-window:]:
            repeats += 1
        seen.append(signature)
    return repeats


# --- your work: the loop -------------------------------------------------------


def run_loop(
    ask: Ask,
    question: str,
    *,
    tools: Sequence[Tool],
    bounds: Bounds,
    dialect: Dialect | None = None,
) -> Run:
    """Ask, act, append, repeat -- until something says stop.

    The shape::

        messages = [user(question)]
        while True:
            stop = exceeded(state, bounds)     # BEFORE the call, not after it
            if stop: break
            completion = ask(messages)
            ... decide what it asked for
            ... run the tools, append both halves
            ... or it answered, and the run is over

    Two dialects behind one loop:

    **Native** (``dialect=None``). ``completion.tool_calls`` is the request.
    Append the assistant turn *carrying the calls*, then one
    :func:`fsllm.tool_result` per call. Both halves, in that order: a tool
    result whose call is not in the transcript is rejected by both real
    providers. No tool calls means the model answered.

    **Text** (``"bracket"`` or ``"json"``). Run the reply through
    :func:`cut_at_stop`, then :func:`parse_action`. Append the assistant turn
    with the **cut** text, then the result as an ordinary user turn reading
    ``Observation: ...`` -- which is the entire difference between the two
    designs, in one line. An unparseable reply is counted and answered with a
    user turn telling the model what was wrong.

    In the bracket dialect, bind the slot to the tool's schema when the tool has
    exactly one parameter, exactly as :func:`survives` does. When it has two,
    let validation fail loudly rather than guessing.

    Accumulate ``tokens`` and ``cost_usd`` from each completion's ``usage`` and
    ``cost_usd`` and feed them into :func:`exceeded`, so the run stops for the
    reason it actually crossed.

    Returns:
        A :class:`~fixtures.Run`. Return one in **every** case, including the
        failures -- a run that hit its ceiling with no answer is the result you
        most need to see, and raising there throws away the transcript that says
        why.
    """
    specs = tool_specs(tools)
    messages: list[Message] = [user(question)]
    replies: list[str] = []
    used: list[str] = []
    outcomes: list[Outcome] = []
    tokens = 0
    cost = 0.0
    tool_errors = 0
    parse_errors = 0
    answer = ""
    stop, detail = "step_limit", "no step was taken"

    while True:
        breach = exceeded(
            State(
                steps=len(replies),
                tokens=tokens,
                cost_usd=cost,
                tool_errors=tool_errors,
                parse_errors=parse_errors,
            ),
            bounds,
        )
        if breach is not None:
            stop, detail = breach
            break

        completion = ask(messages)
        tokens += completion.usage.total_tokens
        cost += completion.cost_usd

        if dialect is None:
            replies.append(completion.text)
            if not completion.tool_calls:
                answer = completion.text
                messages.append(Message("assistant", completion.text))
                stop, detail = "answer", "the model stopped asking for tools"
                break
            messages.append(Message("assistant", completion.text, tool_calls=completion.tool_calls))
            for call in completion.tool_calls:
                outcome = run_tool(call, tools)
                used.append(outcome.name)
                outcomes.append(outcome)
                tool_errors += 0 if outcome.ok else 1
                messages.append(tool_result(call, outcome.content))
            continue

        text, _fabricated = cut_at_stop(completion.text)
        replies.append(text)
        action = parse_action(text, dialect=dialect)
        messages.append(Message("assistant", text))
        if action.kind == "answer":
            answer = action.answer
            stop, detail = "answer", "the model stopped asking for tools"
            break
        if action.kind == "none":
            parse_errors += 1
            messages.append(
                user(
                    f"Your last reply could not be read: {action.error}. "
                    "Reply again using the exact format."
                )
            )
            continue
        bound = _bind(action, specs)
        call = ToolCall(f"react-{len(replies)}", bound.tool, dict(bound.arguments))
        outcome = run_tool(call, tools)
        used.append(outcome.name)
        outcomes.append(outcome)
        tool_errors += 0 if outcome.ok else 1
        messages.append(user(f"{OBSERVATION} {outcome.content}"))

    return Run(
        answer=answer,
        stop=stop,
        detail=detail,
        used=tuple(used),
        outcomes=tuple(outcomes),
        replies=tuple(replies),
        messages=tuple(messages),
        parse_errors=parse_errors,
    )


def divergence(baseline: Run, other: Run) -> str:
    """How ``other`` differs from ``baseline`` on the same task, or ``""``.

    Compare the three things a caller acts on -- why the run stopped, which
    tools ran, and the answer -- and *not* the token counts, which differ
    between dialects for reasons that have nothing to do with whether the loop
    worked.

    Check them in that order and return the **first** difference rather than all
    of them: a run that stopped differently has an answer that differs for that
    reason, and reporting both reads as two findings when it is one.

    The tool list matters more than the answer here, and that is the point of
    the function. A dialect can lose a tool call and still reach the right
    answer, because the rest of the run still happens -- so it looks correct and
    did less work than it claimed. Only the trace says so.
    """
    if baseline.stop != other.stop:
        return f"stopped on {other.stop!r}, not {baseline.stop!r}"
    if baseline.used != other.used:
        return f"ran {list(other.used)}, not {list(baseline.used)}"
    if baseline.answer != other.answer:
        return f"answered {other.answer!r}, not {baseline.answer!r}"
    return ""


# --- your work: the bill -------------------------------------------------------


def price_steps(
    prompt_tokens: Sequence[int],
    output_tokens: Sequence[int],
    *,
    rates: Rates,
    prefix_tokens: int,
) -> tuple[Priced, ...]:
    """Price one run's measured token trajectory four ways.

    An *n*-step run sends its whole conversation *n* times, so the prompt total
    is quadratic in *n* while a step cap is linear in it. That is the arithmetic
    behind "doubling max_steps quadrupled the bill", and it is why caching is
    worth more inside an agent loop than anywhere else in a product.

    Four strategies, in :data:`~fixtures.PLANS` order:

    1. ``no cache`` -- every prompt token fresh, every step.
    2. ``prefix only`` -- one breakpoint after the system and tool blocks. The
       prefix is written once and read on every later step; the rest of the
       prompt is fresh every time, so the quadratic term is undiminished.
    3. ``prefix + rolling`` -- a second breakpoint moved to the end of the
       conversation each step, so step *i* **reads** everything step *i-1* sent
       and **writes** only what is new. This is what takes the quadratic term
       to a tenth.
    4. ``unstable prefix`` -- the same markers over a prefix that changes every
       request. Nothing is ever read, everything is written at 1.25x, and it
       costs *more* than not caching at all. No error, no warning; the hit rate
       is the only symptom.

    Raises:
        ValueError: The two sequences differ in length -- a run has one prompt
            and one reply per step -- or ``prefix_tokens`` is larger than the
            smallest prompt, which would mean reading more than was ever sent.
            Both mean the numbers were measured with two different counters.
    """
    if len(prompt_tokens) != len(output_tokens):
        raise ValueError(
            f"{len(prompt_tokens)} prompt counts and {len(output_tokens)} output counts; "
            "a run has one of each per step"
        )
    if prompt_tokens and prefix_tokens > min(prompt_tokens):
        raise ValueError(
            f"a {prefix_tokens}-token prefix cannot sit inside a {min(prompt_tokens)}-token "
            "prompt; the two were measured with different counters"
        )

    def price(name: str, fresh: int, read: int, written: int) -> Priced:
        cost = (
            fresh * rates.input_per_mtok
            + read * rates.read_per_mtok
            + written * rates.write_per_mtok
            + sum(output_tokens) * rates.output_per_mtok
        ) / 1_000_000
        return Priced(name, fresh, read, written, sum(output_tokens), cost)

    steps = len(prompt_tokens)
    plain = sum(prompt_tokens)
    prefix_read = prefix_tokens * max(0, steps - 1)
    prefix_fresh = sum(max(0, p - prefix_tokens) for p in prompt_tokens)
    rolling_read = sum(prompt_tokens[:-1])
    rolling_write = prompt_tokens[0] + sum(
        max(0, b - a) for a, b in itertools.pairwise(prompt_tokens)
    )
    return (
        price(PLANS[0], plain, 0, 0),
        price(PLANS[1], prefix_fresh, prefix_read, prefix_tokens),
        price(PLANS[2], 0, rolling_read, rolling_write),
        price(PLANS[3], 0, 0, plain),
    )


# --- helpers shared by the functions above -------------------------------------


def _bind(action: Action, specs: Sequence[ToolSpec]) -> Action:
    """Give the bracket dialect's unnamed slot the name its tool expects.

    The charitable reading of a one-slot grammar, and as far as it can be
    pushed: the parser cannot know the key, but the registry holds the schema,
    so a tool with exactly one parameter can still be validated. A tool with two
    is left alone and fails validation loudly, which is the honest outcome --
    one value arrived for two names and there is no correct guess.
    """
    if action.kind != "call" or set(action.arguments) != {SLOT}:
        return action
    spec = next((s for s in specs if s.name == action.tool), None)
    if spec is None:
        return action
    properties = spec.parameters.get("properties") or {}
    if len(properties) != 1:
        return action
    name = str(next(iter(properties)))
    if name == SLOT:
        return action
    return Action.call(action.tool, {name: action.arguments[SLOT]}, thought=action.thought)


def _first_object(raw: str) -> tuple[dict[str, object] | None, str]:
    """Decode the first balanced ``{...}`` in ``raw``, quote-aware."""
    start = raw.find("{")
    if start < 0:
        return None, "no JSON object after the action marker"
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    decoded = json.loads(raw[start : index + 1])
                except ValueError as exc:
                    return None, f"the action blob is not valid JSON: {exc}"
                if not isinstance(decoded, dict):
                    return None, "the action blob is not an object"
                return decoded, ""
    return None, "the action blob is never closed"
