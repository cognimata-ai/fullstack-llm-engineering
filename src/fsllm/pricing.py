"""Model capabilities and per-token prices.

Two jobs, deliberately in one table.

*Prices* let the cost meter report real money instead of token counts. They are
list rates for Anthropic's first-party API in USD per million tokens; Bedrock,
Vertex and Foundry bill separately and are not modelled here.

*Capabilities* stop the harness from sending a parameter the model rejects. This
is not hypothetical tidiness: ``temperature`` is **removed** on Claude Opus 5,
Sonnet 5, Fable 5 and the Opus 4.7/4.8 family -- sending it returns a 400, not a
warning. A dual-path harness that forwards its ``temperature`` knob to both
paths therefore works locally and fails on every frontier call, which is exactly
the class of drift this curriculum exists to catch.

Prices verified 2026-08-23 against the Anthropic pricing reference. When they
move, this file moves; nothing else should hard-code a rate.

``cache_min_tokens`` is the third job this table does, added in Part 05. A
``cache_control`` marker on a prefix shorter than the model's minimum is ignored
without an error, so the only way to know caching did not happen is to have
written the threshold down -- which makes it a capability, and capabilities
belong here beside the others.
"""

from __future__ import annotations

from dataclasses import dataclass

from fsllm.types import Usage

# Anthropic cache multipliers, relative to the model's input rate.
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25
"""Five-minute TTL, the default."""
CACHE_WRITE_MULTIPLIER_1H = 2.0
"""One-hour TTL. Break-even moves from two requests to three -- see Part 05."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """What a model costs and what request parameters it will accept.

    Attributes:
        input_per_mtok: USD per million uncached input tokens.
        output_per_mtok: USD per million output tokens.
        context_tokens: Maximum input window.
        max_output_tokens: Maximum ``max_tokens`` the model accepts.
        supports_sampling: Whether ``temperature``/``top_p``/``top_k`` are
            accepted. ``False`` on every 4.7-and-later Claude model.
        supports_adaptive_thinking: Whether ``thinking={"type": "adaptive"}``
            is valid. Pre-4.6 models need the deprecated ``budget_tokens`` form
            instead, which this harness does not emit.
        supports_effort: Whether ``output_config.effort`` is accepted.
        thinking_on_by_default: Whether omitting ``thinking`` still thinks.
        supports_server_fallbacks: Whether the server-side ``fallbacks``
            parameter is accepted (refusal rescue).
        cache_min_tokens: Shortest prefix that will actually cache. Below it a
            ``cache_control`` marker is **silently** ignored -- no error, and
            ``cache_creation_input_tokens`` comes back ``0``. The value is *not*
            monotonic across generations (512 on Opus 5, 4096 on Opus 4.6 and
            Haiku 4.5), so it has to be per model rather than a constant.
    """

    input_per_mtok: float
    output_per_mtok: float
    context_tokens: int
    max_output_tokens: int
    supports_sampling: bool = False
    supports_adaptive_thinking: bool = True
    supports_effort: bool = True
    thinking_on_by_default: bool = False
    supports_server_fallbacks: bool = False
    cache_min_tokens: int = 1024

    @property
    def cache_read_per_mtok(self) -> float:
        return self.input_per_mtok * CACHE_READ_MULTIPLIER

    @property
    def cache_write_per_mtok(self) -> float:
        return self.input_per_mtok * CACHE_WRITE_MULTIPLIER

    def cache_write_rate(self, *, ttl: str = "5m") -> float:
        """Write rate per MTok for a TTL. ``"1h"`` costs 2x, not 1.25x."""
        multiplier = CACHE_WRITE_MULTIPLIER_1H if ttl == "1h" else CACHE_WRITE_MULTIPLIER
        return self.input_per_mtok * multiplier


# Frontier models. Keys are exact API model IDs -- never append a date suffix.
FRONTIER_MODELS: dict[str, ModelSpec] = {
    "claude-opus-5": ModelSpec(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        context_tokens=1_000_000,
        max_output_tokens=128_000,
        thinking_on_by_default=True,
        supports_server_fallbacks=True,
        cache_min_tokens=512,
    ),
    "claude-opus-4-8": ModelSpec(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        context_tokens=1_000_000,
        max_output_tokens=128_000,
        cache_min_tokens=1024,
    ),
    "claude-opus-4-7": ModelSpec(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        context_tokens=1_000_000,
        max_output_tokens=128_000,
        cache_min_tokens=2048,
    ),
    "claude-opus-4-6": ModelSpec(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        context_tokens=1_000_000,
        max_output_tokens=128_000,
        supports_sampling=True,
        cache_min_tokens=4096,
    ),
    "claude-sonnet-5": ModelSpec(
        # Standard rate. An introductory $2.00/$10.00 ran through 2026-08-31;
        # the standard rate is encoded so cost reports do not silently
        # under-report once the promotion lapses.
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        context_tokens=1_000_000,
        max_output_tokens=128_000,
        cache_min_tokens=1024,
    ),
    "claude-sonnet-4-6": ModelSpec(
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        context_tokens=1_000_000,
        max_output_tokens=128_000,
        supports_sampling=True,
        cache_min_tokens=1024,
    ),
    "claude-haiku-4-5": ModelSpec(
        input_per_mtok=1.00,
        output_per_mtok=5.00,
        context_tokens=200_000,
        max_output_tokens=64_000,
        supports_sampling=True,
        supports_adaptive_thinking=False,
        supports_effort=False,
        cache_min_tokens=4096,
    ),
    "claude-fable-5": ModelSpec(
        input_per_mtok=10.00,
        output_per_mtok=50.00,
        context_tokens=1_000_000,
        max_output_tokens=128_000,
        thinking_on_by_default=True,
        supports_server_fallbacks=True,
        cache_min_tokens=512,
    ),
}

# Local models cost nothing per token. The spec still carries a context window,
# because a budget that never binds teaches nothing -- Part 05 makes it bind.
LOCAL_DEFAULT = ModelSpec(
    input_per_mtok=0.0,
    output_per_mtok=0.0,
    context_tokens=8192,
    max_output_tokens=4096,
    supports_sampling=True,
    supports_adaptive_thinking=False,
    supports_effort=False,
)

LOCAL_MODELS: dict[str, ModelSpec] = {
    "llama3.2:1b": LOCAL_DEFAULT,
    "llama3.2:3b": LOCAL_DEFAULT,
    "qwen2.5:3b": LOCAL_DEFAULT,
    "phi3:mini": LOCAL_DEFAULT,
}

FREE = ModelSpec(
    input_per_mtok=0.0,
    output_per_mtok=0.0,
    context_tokens=8192,
    max_output_tokens=4096,
    supports_sampling=True,
    supports_adaptive_thinking=False,
    supports_effort=False,
)


def spec_for(model: str, *, path: str) -> ModelSpec:
    """Look up a model's spec.

    Unknown *frontier* models raise, because guessing a price is worse than
    refusing to quote one -- a silent $0.00 on a paid call is a budget that does
    not bind. Unknown *local* models fall back to the free spec, because a local
    model genuinely costs nothing per token and pulling a new Ollama tag should
    not require a code change.

    Raises:
        KeyError: The model is unknown on the frontier path.
    """
    if path == "frontier":
        return FRONTIER_MODELS[model]
    if path == "local":
        return LOCAL_MODELS.get(model, LOCAL_DEFAULT)
    return FREE


def cost_usd(model: str, usage: Usage, *, path: str) -> float:
    """Price a usage record. Local and fake paths are always ``0.0``.

    Args:
        model: Model ID.
        usage: A :class:`fsllm.types.Usage`.
        path: ``"local"``, ``"frontier"`` or ``"fake"``.
    """
    try:
        spec = spec_for(model, path=path)
    except KeyError:
        if path == "frontier":
            raise
        spec = FREE
    per_token = 1_000_000
    return (
        usage.input_tokens * spec.input_per_mtok
        + usage.output_tokens * spec.output_per_mtok
        + usage.cache_read_tokens * spec.cache_read_per_mtok
        + usage.cache_write_tokens * spec.cache_write_per_mtok
    ) / per_token


def estimate_tokens(text: str) -> int:
    """A crude character-count estimate, used only for pre-call budget reservation.

    Roughly four characters per token for English prose. It is wrong for code,
    wrong for non-Latin scripts, and wrong by up to 35% between Claude tokenizer
    generations -- which is fine here, because the only consumer is a worst-case
    reservation that errs toward refusing a call. Part 05 replaces it with a real
    ``count_tokens`` call; nothing else in the harness should use it.
    """
    return max(1, (len(text) + 3) // 4)
