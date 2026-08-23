"""Counting tokens, and admitting when you are guessing.

Part 01 shipped ``estimate_tokens`` -- characters divided by four -- and
quarantined it to one job: pricing the worst case before a call, where being
wrong in the safe direction is fine. Part 02 said the distinction out loud: *a
number that only has to be conservative and a number that has to be right are
different numbers, and conflating them is how a budget silently stops working.*

This is the number that has to be right. It arrives now because Part 05 is where
the context window starts to bind, and a window you are managing with a guess is
a window you are not managing.

The honest complication is that only one of the three paths can be exact.

* **frontier** — ``POST /v1/messages/count_tokens`` returns the real count for
  the model you are about to call, including the system prompt and the tool
  definitions. It is a network round trip and it is free.
* **local** — Ollama's OpenAI-compatible surface exposes no tokenizer. The
  estimate is all there is *before* the call; after it, ``usage.prompt_tokens``
  is exact and can be used to calibrate.
* **fake** — the estimate, deterministically.

So :func:`count_tokens` returns a :class:`TokenCount` that says which it was.
Code that needs an exact number can check; code that only needs a gate can
ignore it. What nothing can do is receive a guess believing it is a measurement.

**Do not reach for ``tiktoken``.** It is OpenAI's tokenizer, it undercounts
Claude by roughly 15-20% on prose and much more on code, and the source this
part adapts uses it throughout.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fsllm.config import Path, Settings, get_settings
from fsllm.tools import ToolSpec
from fsllm.types import Completion, Message

DEFAULT_CHARS_PER_TOKEN = 4.0
"""English prose. Code runs lower (more tokens), non-Latin scripts much lower."""

TOOL_OVERHEAD_TOKENS = 12
"""Per tool, for the wrapper the provider adds around name/description/schema."""


@dataclass(frozen=True, slots=True)
class TokenCount:
    """A token count, and whether it is a measurement or a guess.

    Attributes:
        tokens: The count.
        exact: ``True`` only when a tokenizer produced it.
        source: How it was obtained -- ``"count_tokens"``, ``"usage"`` or
            ``"chars/N"``. Worth logging: a budget that turns out to have been
            running on an estimate is a different bug from one that was wrong.
    """

    tokens: int
    exact: bool
    source: str

    def __int__(self) -> int:
        return self.tokens

    def __str__(self) -> str:
        mark = "" if self.exact else "~"
        return f"{mark}{self.tokens} tokens ({self.source})"


def estimate(
    messages: Sequence[Message],
    *,
    system: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> TokenCount:
    """Character-count estimate, including system and tool definitions.

    Tools are the part people forget. Their definitions are re-sent on every
    request (Part 04), so a budget that counts only the conversation is under by
    the size of the tool list on every single turn.
    """
    characters = sum(len(m.content) for m in messages)
    characters += len(system or "")
    overhead = 0
    for tool in tools or ():
        characters += len(tool.name) + len(tool.description)
        characters += len(str(tool.parameters))
        overhead += TOOL_OVERHEAD_TOKENS
    tokens = int(characters / chars_per_token) + overhead
    return TokenCount(max(1, tokens), exact=False, source=f"chars/{chars_per_token:g}")


def count_tokens(
    messages: Sequence[Message],
    *,
    system: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
    model: str | None = None,
    path: Path | str | None = None,
    settings: Settings | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> TokenCount:
    """The real count where one is available, a labelled estimate where not.

    Args:
        messages: The conversation as it would be sent.
        system: The system prompt, which counts and is often forgotten.
        tools: Tool definitions, which count on every turn.
        model: Defaults to the configured model for the path.
        path: Defaults to ``FSLLM_PATH``.
        settings: Injected settings, for tests.
        chars_per_token: Ratio for the estimate. See :func:`calibrate`.

    Returns:
        A :class:`TokenCount`. Check ``.exact`` before treating it as a
        measurement.

    Note:
        The frontier count is a real HTTP request. It is free and fast, but it
        is not free of *latency*, so counting before every turn in a hot loop is
        a choice rather than a default. Count when the answer changes a
        decision -- when you are about to trim, compact, or refuse.
    """
    settings = settings or get_settings()
    resolved = Path(path) if path is not None else Path(settings.path)
    if resolved is not Path.FRONTIER:
        return estimate(messages, system=system, tools=tools, chars_per_token=chars_per_token)

    model = model or settings.frontier.model
    from fsllm.providers.frontier import AnthropicProvider

    key = settings.frontier.api_key
    provider = AnthropicProvider(api_key=key.get_secret_value() if key else None)
    return provider.count_tokens(list(messages), model=model, system=system, tools=tools)


def observed(completion: Completion) -> TokenCount:
    """The exact prompt size, after the fact.

    Every provider reports what it actually charged for. On the local path this
    is the only exact number available, and it is worth reading even where an
    exact pre-count exists: the difference between what you counted and what you
    were billed is the overhead the provider added, and it is not always zero.
    """
    return TokenCount(completion.usage.prompt_tokens, exact=True, source="usage")


def calibrate(
    completions: Sequence[Completion],
    prompts: Sequence[str],
    *,
    default: float = DEFAULT_CHARS_PER_TOKEN,
) -> float:
    """Characters per token, measured from calls you already made.

    The local path cannot count before a call, but it reports the truth after
    one. Feed a handful of completions and the prompts that produced them and
    this returns a ratio fitted to *your* model and *your* text -- which for code
    or non-English input is nowhere near four.

    Args:
        completions: Completions whose usage to read.
        prompts: The prompt text for each, same order and length.
        default: Returned when there is nothing to fit.

    Raises:
        ValueError: The two sequences differ in length.
    """
    if len(completions) != len(prompts):
        raise ValueError("need one prompt per completion")
    characters = sum(len(p) for p in prompts)
    tokens = sum(c.usage.prompt_tokens for c in completions)
    if not tokens or not characters:
        return default
    return characters / tokens
