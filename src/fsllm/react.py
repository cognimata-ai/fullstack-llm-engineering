"""The ReAct text dialect, and the measurement that prices it.

Before providers had a tool-calling API, an agent asked for a tool by *writing
about it* -- a fixed prose format the loop parsed back out of the reply:

    Thought: I need the price before I can multiply it.
    Action: lookup[SKU-0907]
    Observation: 9.99            <- the loop writes this line, not the model

Two dialects of that idea are in this curriculum's audited pool and they are
different enough to measure separately:

* ``"bracket"`` -- ``tool_name[input]`` with ``Finish[answer]`` to stop. One
  slot, so a tool takes exactly one string.
* ``"json"`` -- ``Action:`` followed by a fenced JSON object with ``action`` and
  ``action_input`` keys, and ``Final Answer:`` to stop. Arguments are a real
  object, so a tool can take several.

Both still work, and on a small local model with no tool API they are the only
thing that works, so this module is not a museum. But both share one property
and this module exists to put a number on it: **the control channel and the
payload channel are the same channel.** ``Action:``, ``Observation:``,
``Final Answer:``, the brackets and the fence are ordinary characters with no
escape, so an argument that contains one is indistinguishable from the framing
that carries it.

That is a fact about the grammar, not about the model, which means it can be
measured without a model:

    >>> from fsllm.react import Action, round_trip
    >>> round_trip(Action.call("lookup", {"sku": "SKU-0907"}), dialect="json")
    True
    >>> round_trip(Action.call("search", {"query": "the ``` fence"}), dialect="json")
    False

:func:`survives` runs that over a labelled case set and reports the rate.
:mod:`fsllm.agent` runs both dialects and the native tool-calling loop over the
same scripted scenarios, which is where the difference stops being a curiosity.

Authored here. The two dialects are re-implemented from their published
descriptions rather than adapted -- see ``parts/part-13-agent-loop/REFERENCES.md``
for what was read and what each source's own parser does differently.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from fsllm.errors import ConfigError
from fsllm.tools import ToolSpec

Dialect = Literal["bracket", "json"]
"""Which text format the loop speaks. ``"native"`` is not here -- it is not text."""

DIALECTS: tuple[Dialect, ...] = ("bracket", "json")

THOUGHT = "Thought:"
ACTION = "Action:"
OBSERVATION = "Observation:"
FINAL = "Final Answer:"
FINISH = "Finish"

STOP_SEQUENCES = (OBSERVATION,)
"""What the loop must pass as ``stop=`` on every text-dialect call.

Load-bearing, and the single most consequential line in a text-dialect loop.
Without it the model writes ``Observation:`` and then writes the observation
too -- inventing the tool result rather than waiting for it -- and the run comes
back fluent, fast, and sourced from nothing. :class:`fsllm.agent.AgentRun`
records ``tool_calls`` partly so that failure has a symptom: a run that answered
a two-lookup question with zero tool calls did not do the lookups.
"""


@dataclass(frozen=True, slots=True)
class Action:
    """What one model turn asked for, once the prose is off it.

    Attributes:
        kind: ``"call"`` to run a tool, ``"answer"`` to stop, ``"none"`` when
            nothing parseable was found.
        tool: Tool name, on a ``"call"``.
        arguments: Decoded arguments, on a ``"call"``. Always a dict, even in
            the bracket dialect, where the grammar has one slot -- see
            :data:`SLOT`.
        answer: The final answer, on an ``"answer"``.
        thought: Whatever the model wrote before the action. Recorded because it
            is billed output whether or not anything reads it.
        error: Why parsing failed, on a ``"none"``. Never empty there, because
            "the model said something I could not parse" and "the model said
            nothing" are different failures and a loop that conflates them
            retries the wrong one.
    """

    kind: Literal["call", "answer", "none"]
    tool: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)
    answer: str = ""
    thought: str = ""
    error: str = ""

    @classmethod
    def call(
        cls, tool: str, arguments: Mapping[str, Any] | None = None, *, thought: str = ""
    ) -> Action:
        """A request to run ``tool``."""
        return cls("call", tool=tool, arguments=dict(arguments or {}), thought=thought)

    @classmethod
    def answer_with(cls, answer: str, *, thought: str = "") -> Action:
        """A final answer, which ends the run."""
        return cls("answer", answer=answer, thought=thought)

    @classmethod
    def unparsed(cls, error: str, *, thought: str = "") -> Action:
        """Nothing usable was found. ``error`` says what was wrong."""
        return cls("none", error=error, thought=thought)

    def same_request_as(self, other: Action) -> bool:
        """Whether two actions ask for the same thing, ignoring the prose.

        The comparison :func:`round_trip` makes, and the one a repeat detector
        wants: the thought differs every turn and means nothing to a tool.
        """
        if self.kind != other.kind:
            return False
        if self.kind == "call":
            return self.tool == other.tool and dict(self.arguments) == dict(other.arguments)
        return self.answer == other.answer


SLOT = "input"
"""The single argument name the bracket dialect can express.

``Action: search[socket wrench]`` has one slot and no key, so the parser has to
invent a name for it. Every tool in a bracket-dialect registry therefore takes
one string, and the source this dialect is read from does exactly that: its
registry stores ``{name, description, func}`` and no schema at all, because
there is no schema a one-slot grammar could carry.

That is the deepest of the three limits in this module and the only one that
cannot be fixed by parsing more carefully. :func:`bind_slot` is as far as it can
be pushed: if the tool takes exactly one argument, the loop knows what to call
the slot even though the grammar does not.
"""


def sole_parameter(spec: ToolSpec) -> str | None:
    """The name of ``spec``'s only argument, or ``None`` if it has several.

    The question the bracket dialect forces on every call, because the value
    arrived without one.
    """
    properties = spec.parameters.get("properties") or {}
    if len(properties) != 1:
        return None
    return str(next(iter(properties)))


def bind_slot(action: Action, spec: ToolSpec | None) -> Action:
    """Give the bracket dialect's unnamed slot the name its tool expects.

    The charitable reading of a one-slot grammar, and the right thing for a loop
    to do: the parser cannot know the key, but the *registry* holds the schema,
    so a tool with exactly one parameter can still be validated.

    Left alone when the action did not come from a slot, when the tool is
    unknown, or when the tool takes more than one argument -- the last of which
    then fails validation loudly rather than being guessed at, which is the
    honest outcome. There is no correct guess: the grammar sent one value for
    two parameters.
    """
    if action.kind != "call" or spec is None or set(action.arguments) != {SLOT}:
        return action
    name = sole_parameter(spec)
    if name is None or name == SLOT:
        return action
    return Action.call(action.tool, {name: action.arguments[SLOT]}, thought=action.thought)


# --- rendering ----------------------------------------------------------------


def render_action(action: Action, *, dialect: Dialect) -> str:
    """Write ``action`` the way a perfectly compliant model would.

    This is the optimistic half. It is what the format *promises*, and pairing
    it with :func:`parse_action` is what turns the promise into a number --
    if rendering and parsing do not round-trip, no amount of prompting will fix
    it, because the model was not the thing that lost the information.

    Raises:
        ConfigError: ``dialect`` is not one of :data:`DIALECTS`, or the action
            cannot be expressed in it at all.
    """
    _check_dialect(dialect)
    head = f"{THOUGHT} {action.thought}\n" if action.thought else ""
    if action.kind == "none":
        return head.rstrip("\n")
    if dialect == "bracket":
        if action.kind == "answer":
            return f"{head}{ACTION} {FINISH}[{action.answer}]"
        payload = _bracket_payload(action)
        return f"{head}{ACTION} {action.tool}[{payload}]"
    if action.kind == "answer":
        return f"{head}{FINAL} {action.answer}"
    blob = json.dumps(
        {"action": action.tool, "action_input": dict(action.arguments)},
        sort_keys=True,
    )
    return f"{head}{ACTION}\n```\n{blob}\n```"


def _bracket_payload(action: Action) -> str:
    """The one string the bracket grammar has room for.

    Raises:
        ConfigError: The call has anything other than exactly one argument.
            Not a limitation of this function -- there is nowhere to put a
            second value and no key to name it with.
    """
    arguments = dict(action.arguments)
    if len(arguments) != 1:
        raise ConfigError(
            f"the bracket dialect has one slot, and {action.tool!r} was called with "
            f"{len(arguments)} argument(s): {sorted(arguments) or '[]'}.\n"
            "  `tool_name[input]` cannot name a key or separate two values, so a "
            "registry written for it has one string parameter per tool and no "
            "schema to validate against. Use the json dialect, or native tool calls."
        )
    return str(next(iter(arguments.values())))


def describe_tools(tools: Sequence[ToolSpec], *, dialect: Dialect) -> str:
    """The tool list as the text dialects put it in the system prompt.

    Sorted by name, and that is load-bearing rather than tidy: this string goes
    into the system prompt, the system prompt is the cache prefix, and a prefix
    assembled from an unordered collection is a prefix that differs between two
    runs of the same program. :func:`fsllm.agent.prefix_sha` is the check.
    """
    _check_dialect(dialect)
    lines = []
    for spec in sorted(tools, key=lambda t: t.name):
        if dialect == "bracket":
            # Name the slot after the tool's own parameter when it has exactly
            # one. When it has two there is nothing honest to write here, and
            # `<unsupported>` in a prompt is better than a format the model
            # will try to follow and cannot.
            slot = sole_parameter(spec) or "<two or more arguments: unsupported>"
            lines.append(f"- {spec.name}[{slot}]: {spec.description}")
        else:
            schema = json.dumps(spec.parameters.get("properties", {}), sort_keys=True)
            lines.append(f"- {spec.name}: {spec.description} args: {schema}")
    return "\n".join(lines)


def system_prompt(tools: Sequence[ToolSpec], *, dialect: Dialect) -> str:
    """The cycle instructions plus the tool list, as one byte-stable block.

    Deliberately contains no date, no session id and no step counter. Everything
    that varies per request belongs in a message, not here -- see
    :mod:`fsllm.caching`, where the same rule is a cost result rather than a
    style preference.
    """
    _check_dialect(dialect)
    listing = describe_tools(tools, dialect=dialect)
    if dialect == "bracket":
        stop = f"{ACTION} {FINISH}[your final answer]"
        shape = f"{ACTION} tool_name[input]"
    else:
        stop = f"{FINAL} your final answer"
        shape = f'{ACTION}\n```\n{{"action": "tool_name", "action_input": {{...}}}}\n```'
    return (
        "Answer the question using the tools below. You have access to:\n"
        f"{listing}\n\n"
        "Always use this format:\n\n"
        f"{THOUGHT} your reasoning about the single next step\n"
        f"{shape}\n"
        f"{OBSERVATION} the result, which is given to you -- never write it yourself\n\n"
        "Repeat as needed. When you have the answer, write:\n\n"
        f"{THOUGHT} I now know the final answer\n"
        f"{stop}"
    )


# --- parsing ------------------------------------------------------------------

_BRACKET = re.compile(r"^\s*([A-Za-z_]\w*)\s*\[(.*)\]\s*$", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_action(text: str, *, dialect: Dialect) -> Action:
    """Recover the request from a model's reply.

    Written to be as forgiving as the grammar allows, because the point of this
    module is what remains broken *after* careful parsing. Specifically it
    accepts a bare JSON object where a fenced one was asked for, tolerates
    ``json`` after the fence marker, ignores trailing prose after a bracket
    action, and never raises -- an unparseable reply comes back as
    ``kind="none"`` carrying the reason, because a loop needs to tell the model
    what went wrong and an exception carries that nowhere useful.

    What it cannot do is disambiguate. ``Final Answer:`` inside a thought is
    the same six characters as ``Final Answer:`` ending the run, and no parser
    recovers an intent the format did not encode.

    Args:
        text: The model's reply, as generated.
        dialect: Which grammar to read it as.

    Returns:
        An :class:`Action`. Never ``None``, never raises.
    """
    _check_dialect(dialect)
    thought = _thought(text)
    if dialect == "bracket":
        return _parse_bracket(text, thought)
    return _parse_json(text, thought)


def _thought(text: str) -> str:
    """Everything the model wrote before it committed to an action."""
    match = re.search(
        rf"{re.escape(THOUGHT)}\s*(.*?)(?=\n\s*(?:{re.escape(ACTION)}|{re.escape(FINAL)})|\Z)",
        text,
        re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def _parse_bracket(text: str, thought: str) -> Action:
    body = _after(text, ACTION)
    if body is None:
        return Action.unparsed(f"no {ACTION!r} line in the reply", thought=thought)
    # One line first, then the whole body. A bracket action is written on one
    # line, so trying that first stops a later line being swallowed; falling
    # back keeps an input that legitimately spans lines readable.
    lines = body.strip().splitlines()
    match = _BRACKET.match(lines[0]) if lines else None
    if match is None:
        match = _BRACKET.match(body)
    if match is None:
        return Action.unparsed(f"{ACTION} was not of the form tool_name[input]", thought=thought)
    name, payload = match.group(1), match.group(2)
    if name == FINISH:
        return Action.answer_with(payload, thought=thought)
    return Action.call(name, {SLOT: payload}, thought=thought)


def _parse_json(text: str, thought: str) -> Action:
    final = _after(text, FINAL)
    action_at = text.find(ACTION)
    final_at = text.find(FINAL)
    if final is not None and (action_at < 0 or final_at < action_at):
        return Action.answer_with(final.strip(), thought=thought)
    body = _after(text, ACTION)
    if body is None:
        if final is not None:
            return Action.answer_with(final.strip(), thought=thought)
        return Action.unparsed(f"no {ACTION!r} and no {FINAL!r} in the reply", thought=thought)
    fenced = _FENCE.search(body)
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


def _after(text: str, marker: str) -> str | None:
    """Everything after the *first* ``marker``, or ``None`` if there is none.

    The first, not the last, and that is where a whole class of failure lives:
    a thought that mentions the marker is picked up in preference to the action
    that follows it. Taking the last one just moves the failure to a different
    reply. There is no correct choice, which is the finding.
    """
    at = text.find(marker)
    if at < 0:
        return None
    return text[at + len(marker) :]


def _first_object(raw: str) -> tuple[dict[str, Any] | None, str]:
    """Decode the first balanced ``{...}`` in ``raw``.

    Scanning for balance rather than calling ``json.loads`` on the whole string
    is what lets a reply carry prose after the blob, which models do constantly.
    Quote-aware, so a brace inside a string value does not end the object early.
    """
    start = raw.find("{")
    if start < 0:
        return None, "no JSON object after the action marker"
    depth = 0
    in_string = False
    escaped = False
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


def _check_dialect(dialect: str) -> None:
    if dialect not in DIALECTS:
        raise ConfigError(f"unknown dialect {dialect!r}; expected one of {DIALECTS}")


# --- the measurement ----------------------------------------------------------


def round_trip(action: Action, *, dialect: Dialect, tools: Sequence[ToolSpec] = ()) -> bool:
    """Does this request survive being written down and read back?

    Render the action the way a perfectly compliant model would, parse it with
    the most forgiving parser the grammar allows, bind the bracket dialect's
    unnamed slot to the tool's schema where that is possible, and ask whether
    the same request came back. A ``False`` here is a request that **cannot** be
    made in this dialect by any model, however well prompted, because the loss
    happened in the format rather than in the model.

    Args:
        action: The request to test.
        dialect: The grammar to test it against.
        tools: The registry, so :func:`bind_slot` can recover an argument name
            the bracket grammar did not carry. Without it, *every* named
            single-argument call fails the bracket round-trip -- which is true
            of the sources' own parsers and is a harsher measurement than the
            format deserves.

    An action the dialect cannot express at all -- a two-argument call in the
    bracket dialect -- is a ``False`` rather than an exception, since the
    question being asked is "can this request be made", and it cannot.
    """
    try:
        rendered = render_action(action, dialect=dialect)
    except ConfigError:
        return False
    back = parse_action(rendered, dialect=dialect)
    if dialect == "bracket":
        back = bind_slot(back, _spec_for(back.tool, tools))
    return back.same_request_as(action)


def _spec_for(name: str, tools: Sequence[ToolSpec]) -> ToolSpec | None:
    return next((spec for spec in tools if spec.name == name), None)


@dataclass(frozen=True, slots=True)
class GrammarReport:
    """What a dialect did to a set of requests.

    Attributes:
        dialect: Which grammar was measured.
        total: Cases tried.
        survived: Cases that round-tripped.
        lost: ``(label, why)`` for each case that did not, so the failures can
            be read rather than only counted.
    """

    dialect: str
    total: int
    survived: int
    lost: tuple[tuple[str, str], ...] = ()

    @property
    def rate(self) -> float:
        """Share that survived. ``1.0`` on an empty set, which says nothing."""
        return self.survived / self.total if self.total else 1.0

    def summarise(self) -> str:
        return f"{self.dialect:<8} {self.survived}/{self.total} survived ({self.rate:.3f})"


def survives(
    cases: Sequence[tuple[str, Action]],
    *,
    dialect: Dialect,
    tools: Sequence[ToolSpec] = (),
) -> GrammarReport:
    """Round-trip a labelled case set and report the rate and the losses.

    Args:
        cases: ``(label, action)`` pairs. The label is what appears in
            :attr:`GrammarReport.lost`, so make it say which case it was.
        dialect: The grammar under test.
        tools: Passed through to :func:`round_trip` so the bracket dialect is
            measured with its slot bound rather than at its worst.

    Returns:
        A :class:`GrammarReport`.

    Note:
        Report this **per layer** rather than blended. A case set drawn from
        one tool's happy path survives everything and averages away the awkward
        arguments that are the whole question -- the same reasoning that made
        Part 12 print extraction recall per relation instead of one number.
    """
    _check_dialect(dialect)
    lost: list[tuple[str, str]] = []
    for label, action in cases:
        if round_trip(action, dialect=dialect, tools=tools):
            continue
        try:
            rendered = render_action(action, dialect=dialect)
        except ConfigError as exc:
            lost.append((label, str(exc).splitlines()[0]))
            continue
        back = parse_action(rendered, dialect=dialect)
        if dialect == "bracket":
            back = bind_slot(back, _spec_for(back.tool, tools))
        if back.kind == "none":
            lost.append((label, back.error))
        elif back.kind != action.kind:
            lost.append((label, f"read back as a {back.kind!r}, not a {action.kind!r}"))
        elif back.tool != action.tool:
            lost.append((label, f"read back as tool {back.tool!r}, not {action.tool!r}"))
        else:
            lost.append((label, f"arguments changed to {dict(back.arguments)!r}"))
    return GrammarReport(
        dialect=dialect, total=len(cases), survived=len(cases) - len(lost), lost=tuple(lost)
    )
