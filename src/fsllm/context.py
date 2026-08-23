"""Fitting a conversation into a window that is smaller than the conversation.

Every capstone since v0.1 has ended with the same admission: ``history`` grows
without bound, prompt tokens climb every turn, and cost climbs faster than turn
count. This is where that stops.

Three things can be done with a turn that no longer fits, and they are not
interchangeable:

* **Keep it.** Free, until it isn't.
* **Drop it.** Free, and the information is gone. Correct for the eleventh
  "thanks!", wrong for the sentence where the user gave you their order number.
* **Compact it.** Replace a span of turns with a summary. Costs a model call and
  keeps the gist, which is worth it exactly when the span was long and the gist
  is small.

The default policy here is **keep the ends, drop the middle**, because the
extremes carry most of the value: the earliest turns establish the task and the
latest carry the current thread. That is also where models attend best -- the
"lost in the middle" effect makes the middle both the cheapest thing to lose and
the least reliably used.

Two constraints make this less trivial than a slice.

**A tool result cannot outlive its call.** Part 04 established that a
``tool_result`` referring to a call the provider has no record of is a hard
error. Trimming a conversation at an arbitrary index will produce one about as
often as not, so :func:`fit` only ever cuts at boundaries where the pairing
survives.

**Trimming from the front destroys the cache.** Part 05's other half: the prompt
cache is a *prefix* match, so dropping turn 3 invalidates every cached turn after
it. A trim is therefore not free even when it drops nothing you needed -- it is
paid for in cache misses on the next call, which is why it is worth doing rarely
and in large steps rather than one turn at a time.

Architecture adapted from ``NirDiamant/Agent_Memory_Techniques`` (Apache-2.0),
``all_techniques/12_working_memory_context_window`` and ``15_memory_compaction``.
The salience scoring in the source ranks turns by embedding similarity to the
current query; that needs embeddings, which arrive in Part 07, so this keeps the
structure and scores on position and role instead. See REFERENCES.md.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from fsllm.errors import ConfigError
from fsllm.tokens import TokenCount, estimate
from fsllm.tools import ToolSpec
from fsllm.types import Message

Summariser = Callable[[Sequence[Message]], str]
"""Turns a span of messages into one paragraph. A model call, usually."""

Counter = Callable[[Sequence[Message]], TokenCount]
"""Measures a conversation. Defaults to the estimate; pass the real one."""


@dataclass(frozen=True, slots=True)
class ContextPolicy:
    """How much room there is, and what to give up first.

    Attributes:
        limit_tokens: The window. Not the model's maximum -- the model's maximum
            minus what the reply needs, which is what ``reserve_output`` is for.
        reserve_output: Room left for the answer. A window filled to the brim
            with prompt has nowhere to put the reply, and the provider's error
            for that names ``max_tokens`` rather than your history.
        keep_first: Turns after the system prompt that are never dropped. The
            opening turns establish the task; losing them is how a session
            forgets what it is doing.
        keep_last: Most recent turns that are never dropped. Below about four
            the model loses the current thread.
        compact: Summarise the dropped span instead of discarding it. Costs one
            model call per trim.
        min_compact_turns: Do not spend a call summarising two turns.
    """

    limit_tokens: int
    reserve_output: int = 1024
    keep_first: int = 2
    keep_last: int = 6
    compact: bool = False
    min_compact_turns: int = 4

    def __post_init__(self) -> None:
        if self.limit_tokens <= self.reserve_output:
            raise ConfigError(
                f"limit_tokens ({self.limit_tokens}) must exceed reserve_output "
                f"({self.reserve_output}); there would be no room for a prompt"
            )
        if self.keep_first < 0 or self.keep_last < 1:
            raise ConfigError("keep_first must be >= 0 and keep_last >= 1")

    @property
    def prompt_budget(self) -> int:
        """What the prompt may actually occupy."""
        return self.limit_tokens - self.reserve_output


@dataclass(frozen=True, slots=True)
class Fitted:
    """The conversation that fits, and what it cost to make it fit.

    Attributes:
        messages: What to send.
        dropped: Turns removed, in their original order. Kept rather than
            discarded so a session can archive them -- a dropped turn is only
            gone if you throw it away.
        summary: The compaction, when one was made.
        before: Tokens before fitting.
        after: Tokens after.
        trimmed: Whether anything was removed at all.
    """

    messages: list[Message]
    dropped: list[Message] = field(default_factory=list)
    summary: str | None = None
    before: int = 0
    after: int = 0

    @property
    def trimmed(self) -> bool:
        return bool(self.dropped)

    @property
    def saved(self) -> int:
        return max(0, self.before - self.after)

    def summarise(self) -> str:
        if not self.trimmed:
            return f"fits: {self.after} tokens, nothing dropped"
        how = "compacted" if self.summary else "dropped"
        return (
            f"{how} {len(self.dropped)} turn(s): {self.before} -> {self.after} "
            f"tokens (saved {self.saved})"
        )


def _cut_points(messages: Sequence[Message]) -> set[int]:
    """Indices where the conversation may legally be cut.

    A cut at index ``i`` keeps ``messages[:i]`` and ``messages[i:]``. It is legal
    when the *suffix* contains no tool result whose call is not also in the
    suffix -- otherwise Part 04's :func:`~fsllm.providers.base.check_tool_turns`
    rejects the request, and the provider's own message is about content-block
    ordering rather than about the turn you removed.
    """
    legal: set[int] = set()
    for index in range(len(messages) + 1):
        issued: set[str] = set()
        ok = True
        for message in messages[index:]:
            if message.role == "assistant":
                issued.update(call.id for call in message.tool_calls)
            elif message.role == "tool" and message.tool_call_id not in issued:
                ok = False
                break
        if ok:
            legal.add(index)
    return legal


def _snap(index: int, legal: set[int], *, upper: int) -> int:
    """Move a cut forward to the next legal boundary, never backward.

    Forward, because moving backward would keep *more* history and could leave
    the prompt over budget -- a trim that does not trim is worse than one that
    takes an extra turn.
    """
    for candidate in range(index, upper + 1):
        if candidate in legal:
            return candidate
    return upper


def fit(
    messages: Sequence[Message],
    policy: ContextPolicy,
    *,
    system: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
    counter: Counter | None = None,
    summarise: Summariser | None = None,
) -> Fitted:
    """Trim a conversation until its prompt fits ``policy.prompt_budget``.

    Keeps the system prompt (which is not in ``messages``), the first
    ``keep_first`` turns and the last ``keep_last``, and removes from the middle
    outward until the count fits or there is nothing left to remove.

    Args:
        messages: The conversation, oldest first. System turns are counted but
            never dropped.
        policy: Budget and what to protect.
        system: The system prompt, counted separately because that is where it
            goes on the wire.
        tools: Tool definitions, counted because they are re-sent every turn.
        counter: How to measure. Defaults to the character estimate; pass
            :func:`fsllm.tokens.count_tokens` bound to your model for the real
            number.
        summarise: Required when ``policy.compact`` is set. Called with the
            dropped span and expected to return one paragraph.

    Returns:
        A :class:`Fitted`.

    Raises:
        ConfigError: ``compact`` is set without a ``summarise`` callable, or the
            protected turns alone exceed the budget -- which is not a trimming
            problem and cannot be solved by trimming harder.
    """
    if policy.compact and summarise is None:
        raise ConfigError("policy.compact needs a `summarise` callable")

    turns = list(messages)
    measure: Counter = counter or (lambda m: estimate(m, system=system, tools=tools))
    before = measure(turns).tokens
    if before <= policy.prompt_budget:
        return Fitted(messages=turns, before=before, after=before)

    protected_head = policy.keep_first
    protected_tail = len(turns) - policy.keep_last
    if protected_tail <= protected_head:
        # Nothing between the two protected regions. The only honest answer is
        # that the policy cannot be satisfied by dropping turns.
        floor = measure(turns).tokens
        raise ConfigError(
            f"the protected turns alone are {floor} tokens against a budget of "
            f"{policy.prompt_budget}. Lower keep_first/keep_last, raise the "
            f"limit, or shorten the system prompt -- trimming cannot help here."
        )

    legal = _cut_points(turns)
    head = protected_head
    summary: str | None = None

    # Grow the cut from the smallest that could help to the largest allowed, and
    # stop at the first that fits. Starting from the largest and shrinking would
    # also terminate, and would throw away most of the conversation to save a
    # few hundred tokens -- the cheapest trim that works is the one to take.
    for cut_end in range(head + 1, protected_tail + 1):
        candidate_tail = _snap(cut_end, legal, upper=protected_tail)
        if candidate_tail <= head:
            continue
        trial_dropped = turns[head:candidate_tail]
        kept = [*turns[:head], *turns[candidate_tail:]]
        summary = None
        if policy.compact and len(trial_dropped) >= policy.min_compact_turns:
            assert summarise is not None
            summary = summarise(trial_dropped)
            digest = Message("user", f"[earlier conversation, summarised]\n{summary}")
            kept = [*turns[:head], digest, *turns[candidate_tail:]]
        after = measure(kept).tokens
        if after <= policy.prompt_budget:
            return Fitted(
                messages=kept,
                dropped=trial_dropped,
                summary=summary,
                before=before,
                after=after,
            )

    # Everything droppable is dropped and it still does not fit.
    kept = [*turns[:head], *turns[protected_tail:]]
    dropped = turns[head:protected_tail]
    after = measure(kept).tokens
    raise ConfigError(
        f"even with {len(dropped)} turn(s) dropped the prompt is {after} tokens "
        f"against a budget of {policy.prompt_budget}. The protected turns are "
        f"too large -- lower keep_last, or compact rather than drop."
    )


def would_overflow(
    messages: Sequence[Message],
    policy: ContextPolicy,
    *,
    system: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
    counter: Counter | None = None,
) -> bool:
    """Whether the next call needs trimming, without doing it.

    Cheap enough to call every turn when the counter is the estimate; a network
    round trip when it is the real one.
    """
    measure: Counter = counter or (lambda m: estimate(m, system=system, tools=tools))
    return measure(list(messages)).tokens > policy.prompt_budget
