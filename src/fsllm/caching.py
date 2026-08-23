"""Prompt caching: where to put the breakpoints, and how to know it worked.

The highest-leverage cost technique in production, and implemented by nothing in
the forty-one repositories this curriculum audits -- one of them has prose about
it and two SVGs.

Everything follows from one property: **the cache is a prefix match.** The key is
the exact bytes of the rendered prompt up to each breakpoint, and the render
order is ``tools`` -> ``system`` -> ``messages``. Change one byte at position N
and every breakpoint at or after N misses.

That makes caching mostly a question of *ordering*, not of markers. Stable
content first, volatile content last, and the markers fall out. Put a timestamp
in the system prompt and no marker anywhere will save you.

Two failure modes are silent, which is why this module exists rather than a
`cache_control` dict written inline at the call site:

**Too short to cache.** Below the model's minimum prefix a marker is ignored
without an error -- no exception, and ``cache_creation_input_tokens`` comes back
zero. The minimum is per model and is *not* monotonic across generations: 512
tokens on Opus 5, 1024 on Opus 4.8 and Sonnet 5, 2048 on Opus 4.7, 4096 on Opus
4.6 and Haiku 4.5. :meth:`CachePolicy.check` refuses rather than letting a
"cached" call quietly not be.

**Written but never read.** A breakpoint at the end of a prompt whose tail
changes every request writes a fresh entry every time and reads none of them,
which costs 1.25x forever. :class:`CacheReport` is how you notice.

Authored here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fsllm.errors import ConfigError
from fsllm.types import Completion

MAX_BREAKPOINTS = 4
"""The API's limit. Four is plenty; the useful ones are tools, system and turn."""

TTLS = ("5m", "1h")


@dataclass(frozen=True, slots=True)
class CachePolicy:
    """Where to place cache breakpoints.

    Attributes:
        tools: Cache the tool list. Tools render first, so a marker on the last
            tool covers all of them. Worth it as soon as the list is more than a
            couple of tools, and free of risk only if the list is stable --
            adding, removing or reordering a tool invalidates everything.
        system: Cache the system prompt, together with the tools before it.
            This is the single highest-value breakpoint in most applications.
        ttl: ``"5m"`` (write costs 1.25x) or ``"1h"`` (2x). Five minutes breaks
            even at two requests; an hour needs three. The hour is for bursty
            traffic with gaps, not for higher volume.
    """

    tools: bool = True
    system: bool = True
    ttl: str = "5m"

    def __post_init__(self) -> None:
        if self.ttl not in TTLS:
            raise ConfigError(f"ttl must be one of {TTLS}, got {self.ttl!r}")

    @property
    def breakpoints(self) -> int:
        return int(self.tools) + int(self.system)

    def marker(self) -> dict[str, str]:
        """The ``cache_control`` block this policy writes."""
        marker = {"type": "ephemeral"}
        if self.ttl != "5m":
            marker["ttl"] = self.ttl
        return marker

    def check(self, prefix_tokens: int, *, model: str, path: str = "frontier") -> None:
        """Refuse a policy that will silently do nothing.

        Args:
            prefix_tokens: Size of the content before the last breakpoint.
            model: The model that will serve the request.
            path: Only ``"frontier"`` has a cache to address.

        Raises:
            ConfigError: The prefix is below the model's minimum, or the policy
                asks for more breakpoints than the API allows.
        """
        if self.breakpoints > MAX_BREAKPOINTS:
            raise ConfigError(
                f"{self.breakpoints} breakpoints requested, the API allows {MAX_BREAKPOINTS}"
            )
        if path != "frontier":
            return
        from fsllm.pricing import spec_for

        minimum = spec_for(model, path=path).cache_min_tokens
        if prefix_tokens < minimum:
            raise ConfigError(
                f"{prefix_tokens} tokens is below {model}'s {minimum}-token cache "
                f"minimum, so the marker would be ignored without an error and "
                f"`cache_creation_input_tokens` would come back 0.\n"
                f"  cache a larger prefix, or set cache=None and stop paying "
                f"attention to a cache that is not happening."
            )


NO_CACHE = CachePolicy(tools=False, system=False)
"""For a prompt whose first tokens differ every request. Caching it costs and saves nothing."""


@dataclass(frozen=True, slots=True)
class CacheReport:
    """What the cache actually did, over a run.

    ``usage.input_tokens`` is the **uncached remainder only** -- the trap that
    makes people think a long session was cheap. Total prompt size is
    ``input + cache_read + cache_write``, and reading the single field
    understates it by everything the cache served.
    """

    calls: int = 0
    input_tokens: int = 0
    read_tokens: int = 0
    write_tokens: int = 0
    cost_usd: float = 0.0
    uncached_cost_usd: float = 0.0

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.read_tokens + self.write_tokens

    @property
    def hit_rate(self) -> float:
        """Share of prompt tokens served from cache."""
        return self.read_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    @property
    def saved_usd(self) -> float:
        """Against the same calls with no cache at all. Negative means it cost you."""
        return self.uncached_cost_usd - self.cost_usd

    def summarise(self) -> str:
        verdict = "saved" if self.saved_usd >= 0 else "COST"
        return (
            f"{self.calls} calls | {self.prompt_tokens} prompt tokens "
            f"({self.input_tokens} fresh / {self.read_tokens} read / "
            f"{self.write_tokens} written) | hit rate {self.hit_rate:.0%} | "
            f"${self.cost_usd:.4f}, {verdict} ${abs(self.saved_usd):.4f}"
        )


def report(completions: Sequence[Completion], *, model: str | None = None) -> CacheReport:
    """Summarise cache behaviour across a run, and price the counterfactual.

    The counterfactual is the point. A hit rate on its own says nothing about
    whether caching paid: writes cost 1.25x, so a run that writes constantly and
    reads occasionally can show a respectable hit rate and still be more
    expensive than not caching at all.
    """
    from fsllm.pricing import cost_usd, spec_for
    from fsllm.types import Usage

    if not completions:
        return CacheReport()
    first = completions[0]
    model = model or first.model
    spec = spec_for(model, path=first.path)

    totals = CacheReport(
        calls=len(completions),
        input_tokens=sum(c.usage.input_tokens for c in completions),
        read_tokens=sum(c.usage.cache_read_tokens for c in completions),
        write_tokens=sum(c.usage.cache_write_tokens for c in completions),
        cost_usd=sum(c.cost_usd for c in completions),
    )
    # What the same prompts would have cost with every token at full input rate.
    uncached = sum(
        cost_usd(
            model,
            Usage(
                input_tokens=c.usage.prompt_tokens,
                output_tokens=c.usage.output_tokens,
            ),
            path=c.path,
        )
        for c in completions
    )
    _ = spec  # priced through cost_usd; spec_for above validates the model
    return CacheReport(
        calls=totals.calls,
        input_tokens=totals.input_tokens,
        read_tokens=totals.read_tokens,
        write_tokens=totals.write_tokens,
        cost_usd=totals.cost_usd,
        uncached_cost_usd=uncached,
    )


def break_even_calls(*, ttl: str = "5m") -> int:
    """How many requests must share a prefix before caching pays.

    Five-minute TTL: write 1.25x + read 0.1x = 1.35x against 2x uncached, so two
    requests. One-hour TTL: 2x + 0.2x = 2.2x against 3x, so three. Below that,
    caching is a premium you pay for nothing.
    """
    return 3 if ttl == "1h" else 2
