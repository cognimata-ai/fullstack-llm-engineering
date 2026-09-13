"""What a workload costs, why the cache is not firing, and what routing does to both.

The table of contents says this is the topic where the audited pool is thinnest
relative to the promise, and the specific charge is that **not one of the
forty-one repositories reads ``cache_creation_input_tokens`` or
``cache_read_input_tokens`` off a real response.** That is true. It is also not
quite the right complaint, and finding out why is most of this module.

Reading those two fields tells you *that* the cache did not fire. It does not
tell you **which** of the three separately-fixable things went wrong, and two of
the three are indistinguishable on the wire:

* **You never asked.** No ``cache_control`` marker anywhere.
* **You asked and it was ignored.** The prefix is below the model's
  ``cache_min_tokens`` -- 512 on Opus 5, 4096 on Opus 4.6 and Haiku 4.5, and
  *not* monotonic across generations. No error, no warning.
* **You asked, it was honoured, and the key moved.** A byte changed in the
  prefix, so every request writes a fresh entry and reads none of them. This one
  costs **1.25x of not caching at all**.

A response with ``cache_read_input_tokens == 0`` is consistent with all three.
``cache_creation_input_tokens`` splits them one-to-two -- non-zero means the
marker was honoured -- and then **cannot tell a healthy first write from an
unstable prefix**, because those are the same two numbers. It takes two
consecutive responses to separate them, which is exactly what a per-request log
does not give you.

So the instrument is the other way round. :func:`diagnose` answers all three
questions **before the call**, from the rendered bytes, the model's own table and
the policy -- no network, no key, no money. :func:`evidence` then says what the
wire could have proved afterwards, and reports the pair it cannot separate.
:func:`fsllm.agent.price_loop` has carried a note since Part 13 saying its
numbers are *"the ceiling on what caching can do"*; this is what turns that
ceiling into a number.

The second half is routing. The audited chapter's biggest cost lever is *not
calling a model at all*, its second is a cheap auxiliary tier, and its stated
worst failure is that rotating the model per call destroys the prompt cache.
None of the three is priced anywhere. :func:`bill` prices all three over one
workload, and the interaction is the finding: **splitting traffic across tiers
divides each tier's request rate by its share, and a tier whose calls are
further apart than the cache TTL writes an entry every time and reads none of
them.** Cheap rate, expensive prefix. :func:`break_even_share` says where the
line is.

Direction is ``spend -> latency``, never the reverse.

Authored here, on the rate card in :mod:`fsllm.pricing`. Nothing reaches a
network or a model.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import pathlib
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from fsllm.caching import CachePolicy
from fsllm.latency import Resolution, resolvable
from fsllm.pricing import CACHE_WRITE_MULTIPLIER, spec_for
from fsllm.types import Usage

# --- the prefix, layer by layer -------------------------------------------------

LAYERS = ("identity", "tools", "context", "memory")
"""The stable prefix, in the order it renders, least volatile first.

The audited chapter describes exactly this stack and then describes logging one
fingerprint per layer beside the whole-prefix one, so that *"the cache broke"*
becomes *"someone edited a tool description"* in one log line. It describes it;
nobody implements it. :func:`fingerprints` is four lines.

The order is pinned here rather than taken from a dict at the call site, because
an unordered iteration is one of the ways the bytes move on their own.
"""


@dataclass(frozen=True, slots=True)
class Rendered:
    """One turn's stable prefix, as bytes, layer by layer.

    Attributes:
        turn: Which turn of the session this is.
        layers: Text per layer. Missing layers render as empty, which is not the
            same as absent -- an empty layer still holds its position, so adding
            content to it later does not move anything after it.
    """

    turn: int
    layers: Mapping[str, str]

    def __post_init__(self) -> None:
        unknown = set(self.layers) - set(LAYERS)
        if unknown:
            raise KeyError(f"not prefix layers: {sorted(unknown)}")

    @property
    def text(self) -> str:
        """The prefix as the provider sees it: layers concatenated in :data:`LAYERS` order."""
        return "".join(self.layers.get(name, "") for name in LAYERS)

    @property
    def chars(self) -> int:
        return len(self.text)

    def fingerprint(self) -> str:
        """Twelve hex characters of SHA-256 over the whole prefix."""
        return _sha(self.text)

    def fingerprints(self) -> Mapping[str, str]:
        """One fingerprint per layer, plus ``"prefix"`` for the whole thing.

        The per-layer view is what turns a drift into a diagnosis. A tools hash
        that moves across a deploy is an edited description; a memory hash that
        moves *inside* a session is the immutability rule being broken.
        """
        table = {name: _sha(self.layers.get(name, "")) for name in LAYERS}
        table["prefix"] = self.fingerprint()
        return table


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True, slots=True)
class Drift:
    """What moved between two renderings of the same prefix.

    Attributes:
        before: Turn number of the earlier rendering.
        after: Turn number of the later one.
        changed: Layers whose bytes differ, in :data:`LAYERS` order.
        delta_chars: How much longer the later prefix is. A drift of zero
            characters is the dangerous kind: a swapped digit or a reordered
            key changes the cache key and changes nothing you would notice.
    """

    before: int
    after: int
    changed: tuple[str, ...]
    delta_chars: int

    @property
    def moved(self) -> bool:
        return bool(self.changed)

    def describe(self) -> str:
        if not self.moved:
            return f"turn {self.before} -> {self.after}: prefix stable"
        return (
            f"turn {self.before} -> {self.after}: {', '.join(self.changed)} moved "
            f"({self.delta_chars:+d} chars)"
        )


def drift(before: Rendered, after: Rendered) -> Drift:
    """Compare two renderings and name the layers that moved."""
    changed = tuple(
        name for name in LAYERS if before.layers.get(name, "") != after.layers.get(name, "")
    )
    return Drift(
        before=before.turn,
        after=after.turn,
        changed=changed,
        delta_chars=after.chars - before.chars,
    )


def localise(renderings: Sequence[Rendered]) -> tuple[Drift, ...]:
    """Drift between every consecutive pair. Empty for a session of one turn."""
    return tuple(drift(a, b) for a, b in itertools.pairwise(renderings))


# --- the three causes of a zero -------------------------------------------------

CAUSES = ("no-marker", "below-floor", "prefix-drift", "expired")
"""Why ``cache_read_input_tokens`` came back zero. Reported earliest-first.

The order is the order in which fixing one makes the next one meaningful, which
is the same discipline as :func:`fsllm.rag.triage`: a prefix that drifts is
still a prefix nobody marked, and reporting the drift first sends you to
stabilise bytes that were never going to be cached.

The fourth is the one that is not a bug in your configuration at all. An entry
lives for a TTL after it is last touched, so a prefix whose next request arrives
later than that has expired -- and whether it does is a property of your
**traffic**, not your prompt. It is the cause routing creates, and the only one
of the four that :func:`diagnose` cannot see without the arrival times.
"""

COST_MULTIPLIER: Mapping[str, float] = {
    "no-marker": 1.0,
    "below-floor": 1.0,
    "prefix-drift": CACHE_WRITE_MULTIPLIER,
    "expired": CACHE_WRITE_MULTIPLIER,
}
"""What each failure costs on the prefix, relative to not caching at all.

Two of the four are free -- you simply do not save, because the marker was never
honoured and nothing was written. The other two are the expensive ones, and they
are the only ones that look like they are working: every request writes a fresh
entry at 1.25x and reads none of them, so the bill is **higher** than turning
caching off, with no error and no symptom but a hit rate nobody checks. Part 13
measured 1.24x over a real trajectory; the difference is the first call, which a
long enough run amortises away.
"""


@dataclass(frozen=True, slots=True)
class Zero:
    """Why a prompt cache is not reading, decided before any request is sent.

    Attributes:
        causes: Every cause that holds, in :data:`CAUSES` order.
        model: The model the request would go to.
        prefix_tokens: Size of the content before the last breakpoint.
        minimum: That model's ``cache_min_tokens``.
        drifted: Layers that moved since the previous turn.
        multiplier: What this is costing on the prefix, relative to no cache.
    """

    causes: tuple[str, ...]
    model: str
    prefix_tokens: int
    minimum: int
    drifted: tuple[str, ...]
    multiplier: float

    @property
    def cause(self) -> str | None:
        """The earliest cause, or ``None`` when the cache should fire."""
        return self.causes[0] if self.causes else None

    @property
    def will_read(self) -> bool:
        return not self.causes

    @property
    def marker_honoured(self) -> bool:
        """Whether anything was written at all.

        ``False`` costs nothing and saves nothing. ``True`` with no read is the
        expensive failure, and it is what a hit rate of zero beside a non-zero
        write count means.
        """
        return not ({"no-marker", "below-floor"} & set(self.causes))

    def describe(self) -> str:
        if not self.causes:
            return (
                f"{self.model}: {self.prefix_tokens} >= {self.minimum} tokens, prefix stable, "
                f"marker present -- the cache will read"
            )
        detail = {
            "no-marker": "no breakpoint was requested",
            "below-floor": (
                f"{self.prefix_tokens} tokens is below {self.model}'s {self.minimum}-token "
                f"floor, so the marker is ignored without an error"
            ),
            "prefix-drift": f"the prefix moved in {', '.join(self.drifted) or 'some layer'}",
            "expired": "the entry expired before this request arrived",
        }
        joined = "; ".join(detail[c] for c in self.causes)
        return f"{self.model}: {joined} (costs {self.multiplier:.2f}x of no cache)"


def diagnose(
    *,
    model: str,
    prefix_tokens: int,
    policy: CachePolicy | None,
    drifted: Sequence[str] = (),
    gap_s: float | None = None,
    ttl_s: float = 300.0,
    path: str = "frontier",
) -> Zero:
    """Say why the cache will not read, from the bytes and the table.

    This is the whole argument for not needing an API key. The three failures are
    decidable from things you already hold -- the policy you passed, the token
    count you measured, the model's own published floor, and whether the prefix
    you rendered this turn equals the one you rendered last turn. A live call
    confirms the answer and costs money to do it.

    Args:
        model: The model the request goes to.
        prefix_tokens: Content before the last breakpoint.
        policy: The cache policy, or ``None`` for "no caching requested".
        drifted: Layer names that moved since the previous turn. Empty means
            byte-stable, which is what :func:`drift` reports.
        gap_s: Seconds since the same prefix was last written or read, or
            ``None`` when this is the first request of the run. This is the one
            input that is not in the prompt, and it is why the fourth cause is
            the one a per-request log cannot diagnose.
        ttl_s: How long an entry lives after it is last touched.
        path: Only ``"frontier"`` has a provider cache. On the local and fake
            paths there is nothing to diagnose and nothing to save, so this
            reports no causes and a multiplier of 1.0.

    Raises:
        KeyError: Unknown frontier model -- the same refusal
            :func:`fsllm.pricing.spec_for` makes, because a guessed floor is
            worse than no floor.
    """
    if path != "frontier":
        return Zero(
            causes=(),
            model=model,
            prefix_tokens=prefix_tokens,
            minimum=0,
            drifted=tuple(drifted),
            multiplier=1.0,
        )
    minimum = spec_for(model, path=path).cache_min_tokens
    causes: list[str] = []
    if policy is None or policy.breakpoints == 0:
        causes.append("no-marker")
    if prefix_tokens < minimum:
        causes.append("below-floor")
    if drifted:
        causes.append("prefix-drift")
    if gap_s is not None and gap_s > ttl_s:
        causes.append("expired")
    ordered = tuple(c for c in CAUSES if c in causes)
    honoured = not ({"no-marker", "below-floor"} & set(ordered))
    multiplier = max((COST_MULTIPLIER[c] for c in ordered), default=1.0) if honoured else 1.0
    return Zero(
        causes=ordered,
        model=model,
        prefix_tokens=prefix_tokens,
        minimum=minimum,
        drifted=tuple(drifted),
        multiplier=multiplier,
    )


@dataclass(frozen=True, slots=True)
class Evidence:
    """What a run's usage records could have proved, after the fact.

    The counterpart to :func:`diagnose`, and the reason this module exists in
    the shape it does. Attributes:

        calls: How many responses were read.
        read_tokens: Total served from cache.
        write_tokens: Total written to cache.
        consistent_with: The causes this evidence cannot rule out. May contain
            :data:`COLD_START`, which is not a fault.
    """

    calls: int
    read_tokens: int
    write_tokens: int
    consistent_with: tuple[str, ...]

    @property
    def decided(self) -> bool:
        return len(self.consistent_with) == 1

    @property
    def healthy(self) -> bool:
        return not self.consistent_with

    def describe(self) -> str:
        if self.healthy:
            return f"{self.calls} calls, {self.read_tokens} tokens read -- the cache is working"
        names = " or ".join(self.consistent_with)
        verdict = "names it" if self.decided else "cannot separate"
        return (
            f"{self.calls} calls, {self.read_tokens} read / {self.write_tokens} written: "
            f"{verdict} {names}"
        )


COLD_START = "cold-start"
"""Not a fault. The first request of any session writes and reads nothing."""


def evidence(usages: Sequence[Usage]) -> Evidence:
    """What the two cache fields on a sequence of responses can and cannot establish.

    The point of the function is the pairs it refuses to separate, and there are
    two of them. Over four causes the wire carries **one bit**: whether the
    marker was honoured. It halves the search space and stops.

    * **Nothing written, nothing read.** The marker was never honoured -- either
      *no-marker* or *below-floor*, and the two responses are byte-identical
      because the API does not report an ignored marker.
    * **Something written, nothing read.** The marker *was* honoured and the key
      never matched -- either *prefix-drift* or *expired*, and the usage record
      carries no timing at all, so nothing in it can say which. On a single
      response it is also indistinguishable from a healthy cold start, which is
      why the argument takes at least two.
    * **Something read.** The cache is working, whatever else is true.

    Raises:
        ValueError: No responses.
    """
    if not usages:
        raise ValueError("no responses; there is nothing to conclude")
    read = sum(u.cache_read_tokens for u in usages)
    written = sum(u.cache_write_tokens for u in usages)
    if read > 0:
        return Evidence(len(usages), read, written, ())
    if written == 0:
        return Evidence(len(usages), read, written, ("no-marker", "below-floor"))
    if len(usages) == 1:
        return Evidence(len(usages), read, written, (COLD_START, "prefix-drift", "expired"))
    return Evidence(len(usages), read, written, ("prefix-drift", "expired"))


# --- pricing one call -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Priced:
    """One call, split into the four things you are charged for."""

    model: str
    usage: Usage
    fresh_usd: float
    read_usd: float
    write_usd: float
    output_usd: float

    @property
    def total_usd(self) -> float:
        return self.fresh_usd + self.read_usd + self.write_usd + self.output_usd

    @property
    def prompt_usd(self) -> float:
        """Everything the prompt cost. The half a memory or routing policy controls."""
        return self.fresh_usd + self.read_usd + self.write_usd

    def describe(self) -> str:
        return (
            f"{self.model:<20s} {self.usage.prompt_tokens:>7} in / "
            f"{self.usage.output_tokens:>5} out  ${self.total_usd:.6f} "
            f"(prompt ${self.prompt_usd:.6f})"
        )


def price(usage: Usage, *, model: str, ttl: str = "5m", path: str = "frontier") -> Priced:
    """Price one usage record, keeping the four lines apart.

    :func:`fsllm.pricing.cost_usd` returns the total; this keeps the split,
    because the whole argument of this part is about which line a technique
    moves. Caching moves ``fresh`` into ``read``; routing moves every line at
    once; skipping the call removes all four.
    """
    spec = spec_for(model, path=path)
    per_mtok = 1_000_000
    return Priced(
        model=model,
        usage=usage,
        fresh_usd=usage.input_tokens * spec.input_per_mtok / per_mtok,
        read_usd=usage.cache_read_tokens * spec.cache_read_per_mtok / per_mtok,
        write_usd=usage.cache_write_tokens * spec.cache_write_rate(ttl=ttl) / per_mtok,
        output_usd=usage.output_tokens * spec.output_per_mtok / per_mtok,
    )


# --- the other cache ------------------------------------------------------------

KINDS = ("prompt", "response")
"""Two mechanisms, one word, and completely different economics.

A **prompt** cache is the provider's. The call still happens; you still pay for
every output token; the prompt's cached prefix is billed at a tenth. It cannot
be wrong, because the model still generates the answer.

A **response** cache is yours. On a hit the call does not happen at all, so the
saving is total and so is the latency win -- and the answer is whatever you
stored, which may be stale, may be for a different user, and is definitely not a
fresh reading of anything. The audited notebook's *"150-400x faster"* is this
one; the audited chapter's *"cache_read_input_tokens"* is the other. They are
quoted in the same breath in the same course and share no arithmetic.
"""


@dataclass(frozen=True, slots=True)
class Request:
    """One inbound request, for the response cache to key on.

    Attributes:
        t_s: Arrival time, seconds from the start of the run.
        query: The user's text.
        params: Everything else that changes the answer. The audited
            implementation keys on the query **and** the retrieval parameters,
            which is right -- and it is also why the hit rate is low, because
            two of anything differing makes a new key.
    """

    t_s: float
    query: str
    params: Mapping[str, Any] = field(default_factory=dict)


def key_of(request: Request) -> str:
    """The exact-match cache key: query plus every parameter, sorted.

    Sorted, because ``{"k": 3, "hybrid": True}`` and ``{"hybrid": True, "k": 3}``
    are the same request and an unsorted render of the two says otherwise --
    :attr:`fsllm.agent.ToolResult.signature` for the same reason.
    """
    payload = json.dumps([request.query, dict(sorted(request.params.items()))], sort_keys=True)
    return _sha(payload)


@dataclass(frozen=True, slots=True)
class CacheStats:
    """What a response cache did over a run.

    Attributes:
        requests: Inbound requests.
        hits: Requests served from the cache.
        expired: Requests whose key was present but past its TTL. Counted apart
            from a plain miss, because the two have different fixes: a longer
            TTL rescues one and nothing rescues the other.
        distinct: How many distinct keys the traffic contained. This is the
            ceiling -- a run of ``n`` requests over ``d`` distinct keys can
            never hit more than ``n - d`` times, whatever the TTL.
    """

    requests: int
    hits: int
    expired: int
    distinct: int

    @property
    def misses(self) -> int:
        return self.requests - self.hits

    @property
    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    @property
    def ceiling(self) -> float:
        """The best hit rate this traffic admits, at any TTL. A property of repetition."""
        return (self.requests - self.distinct) / self.requests if self.requests else 0.0

    def describe(self) -> str:
        return (
            f"{self.requests} requests over {self.distinct} distinct keys: "
            f"{self.hits} hits ({self.hit_rate:.1%}), {self.expired} expired, "
            f"ceiling {self.ceiling:.1%}"
        )


def replay(requests: Sequence[Request], *, ttl_s: float) -> CacheStats:
    """Run an exact-match response cache over recorded traffic.

    No model, no store, no Redis -- the hit rate of an exact-match cache is a
    property of the traffic and the TTL, and both are data. That is worth
    knowing before standing up a cache: the ceiling is fixed by how often your
    users ask the *same* question with the *same* parameters, and on real
    traffic that is a much smaller number than a demonstration that asks the
    same question twice suggests.
    """
    if ttl_s <= 0:
        raise ValueError(f"ttl_s must be positive, got {ttl_s}")
    last_seen: dict[str, float] = {}
    hits = expired = 0
    for request in requests:
        key = key_of(request)
        previous = last_seen.get(key)
        if previous is not None:
            if request.t_s - previous <= ttl_s:
                hits += 1
            else:
                expired += 1
        last_seen[key] = request.t_s
    return CacheStats(
        requests=len(requests),
        hits=hits,
        expired=expired,
        distinct=len({key_of(r) for r in requests}),
    )


# --- auditing a published speedup ------------------------------------------------


@dataclass(frozen=True, slots=True)
class Claim:
    """A published performance claim, with the measurement behind it.

    Attributes:
        name: Where the claim appears.
        stated: The claimed speedup range, low and high.
        cold_ms: The measured "before".
        warm_ms: The measured "after".
        n_cold: How many times the "before" was measured.
        n_warm: How many times the "after" was measured.
        expected_cold_ms: What the same document says a cold run takes. This is
            the field that catches the interesting failure: when the measured
            baseline is two orders of magnitude below the author's own stated
            expectation, the baseline was not cold.
    """

    name: str
    stated: tuple[float, float]
    cold_ms: float
    warm_ms: float
    n_cold: int = 1
    n_warm: int = 1
    expected_cold_ms: float | None = None

    def __post_init__(self) -> None:
        if self.cold_ms <= 0 or self.warm_ms <= 0:
            raise ValueError("durations must be positive")
        if self.stated[0] > self.stated[1]:
            raise ValueError("stated range is inverted")


@dataclass(frozen=True, slots=True)
class Audit:
    """Whether a published speedup survives its own numbers.

    Attributes:
        claim: What was claimed.
        observed: ``cold_ms / warm_ms``.
        supported: Whether ``observed`` falls inside the stated range.
        shortfall: How many times smaller the observed speedup is than the
            bottom of the stated range.
        baseline_ratio: ``cold_ms`` over the author's own expected cold time.
            Far below one means the "before" was already warm.
        resolution: What a sample this size can express at all.
    """

    claim: Claim
    observed: float
    supported: bool
    shortfall: float
    baseline_ratio: float | None
    resolution: Resolution

    @property
    def baseline_suspect(self) -> bool:
        """Whether the measured baseline is an order of magnitude off its own expectation."""
        return self.baseline_ratio is not None and self.baseline_ratio < 0.1

    def describe(self) -> str:
        state = "supported" if self.supported else "NOT SUPPORTED"
        parts = [
            f"{self.claim.name}: claims {self.claim.stated[0]:g}-{self.claim.stated[1]:g}x, "
            f"measured {self.observed:.1f}x -- {state}"
        ]
        if not self.supported:
            parts.append(f"short by {self.shortfall:.0f}x")
        if self.baseline_suspect and self.baseline_ratio is not None:
            parts.append(
                f"and the baseline is {1 / self.baseline_ratio:.0f}x faster than the "
                f"document's own cold estimate, so it was not cold"
            )
        parts.append(f"n={self.claim.n_warm} ({self.resolution.describe()})")
        return "; ".join(parts)


def audit_claim(claim: Claim) -> Audit:
    """Check a published speedup against the numbers published with it.

    Two independent checks, and the second is the one that matters. A claim can
    be unsupported because the improvement was smaller than advertised -- or it
    can be unsupported because the *baseline* was not a baseline, which makes
    the measurement a comparison of one warm path against another warm path and
    the number it produces noise.
    """
    observed = claim.cold_ms / claim.warm_ms
    low, high = claim.stated
    return Audit(
        claim=claim,
        observed=observed,
        supported=low <= observed <= high,
        shortfall=low / observed if observed else float("inf"),
        baseline_ratio=(
            None if claim.expected_cold_ms is None else claim.cold_ms / claim.expected_cold_ms
        ),
        resolution=resolvable(0.95, claim.n_warm),
    )


# --- the workload ----------------------------------------------------------------

PURPOSES = ("answer", "classify", "title", "summarise", "grade", "rewrite")
"""What a call in an agentic product is *for*.

The audited chapter's clearest instruction is that these do not all deserve the
same model, and its clearest failure case is that in practice they all get one.
Splitting a bill by purpose is the measurement that makes the instruction
actionable -- and it is the one column neither audited cost record carries.
"""

TIERS = ("deep", "balanced", "fast", "skip")
"""Named profiles, not model names, so a rate-card change is one line.

``skip`` is a tier. That is the whole point of the audited chapter's largest
table: for a query with a deterministic answer, the right model is no model.
"""

TIER_MODELS: Mapping[str, str] = {
    "deep": "claude-opus-5",
    "balanced": "claude-sonnet-5",
    "fast": "claude-haiku-4-5",
    "skip": "",
}
"""The default mapping from profile to model ID. Override it; do not edit it."""


@dataclass(frozen=True, slots=True)
class Call:
    """One model call a workload makes.

    Attributes:
        id: Stable identifier.
        purpose: One of :data:`PURPOSES`.
        t_s: When it happened, seconds from the start of the run. The cache
            model needs it: an entry lives for a TTL, so *when* the next call
            with the same prefix arrives decides whether it reads.
        prompt_tokens: Everything sent.
        output_tokens: Everything generated.
        prefix_tokens: How much of the prompt is the stable prefix.
        deterministic_ok: Whether a non-model implementation got **this call**
            right. **Measured by the fixture, never asserted** -- a workload
            that declares its own skippability has assumed the finding. Note
            that this is not a routing input: you decide to skip a *purpose*,
            and then this column is what that decision costs.
        correct: Per tier, whether that tier answers this call correctly.
    """

    id: str
    purpose: str
    t_s: float
    prompt_tokens: int
    output_tokens: int
    prefix_tokens: int
    deterministic_ok: bool = False
    correct: Mapping[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}, got {self.purpose!r}")
        if self.prefix_tokens > self.prompt_tokens:
            raise ValueError(
                f"call {self.id}: a {self.prefix_tokens}-token prefix cannot sit inside a "
                f"{self.prompt_tokens}-token prompt"
            )

    def answers(self, tier: str) -> bool:
        """Whether this tier gets this call right. Unknown tiers are refused, not guessed."""
        if tier not in self.correct:
            raise KeyError(f"call {self.id} carries no label for tier {tier!r}")
        return self.correct[tier]


@dataclass(frozen=True, slots=True)
class Workload:
    """A recorded call mix.

    Attributes:
        name: What it is.
        source: ``"derived"`` or ``"authored"``, declared per the rule this
            repository has enforced since Part 10.
        calls: Every call, in time order.
    """

    name: str
    source: str
    calls: tuple[Call, ...]

    @property
    def purposes(self) -> tuple[str, ...]:
        return tuple(p for p in PURPOSES if any(c.purpose == p for c in self.calls))

    def of(self, purpose: str) -> tuple[Call, ...]:
        return tuple(c for c in self.calls if c.purpose == purpose)


def load_workload(path: str | pathlib.Path) -> Workload:
    """Read a workload fixture, refusing one that does not declare its source."""
    payload: Any = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "source" not in payload:
        raise KeyError(
            "workload declares no source; a call mix measured from a run and one somebody "
            "typed are different claims and the file has to say which"
        )
    return Workload(
        name=payload["name"],
        source=payload["source"],
        calls=tuple(
            Call(
                id=row["id"],
                purpose=row["purpose"],
                t_s=float(row["t_s"]),
                prompt_tokens=int(row["prompt_tokens"]),
                output_tokens=int(row["output_tokens"]),
                prefix_tokens=int(row["prefix_tokens"]),
                deterministic_ok=bool(row.get("deterministic_ok", False)),
                correct=dict(row.get("correct", {})),
            )
            for row in payload["calls"]
        ),
    )


# --- routing ---------------------------------------------------------------------


@runtime_checkable
class Router(Protocol):
    """Chooses a tier for a call.

    ``overhead`` is the part every published cascade leaves out: a router that
    *asks a model* which model to use pays for that question on every call, and
    saves only on the share it routes down. A deterministic router's overhead is
    zero, which is most of why it wins.
    """

    @property
    def name(self) -> str: ...

    @property
    def overhead(self) -> Usage:
        """What deciding costs, per call routed."""
        ...

    def route(self, call: Call) -> str: ...


@dataclass(frozen=True, slots=True)
class Fixed:
    """One tier for everything. The baseline, and what most products ship."""

    tier: str = "deep"

    @property
    def name(self) -> str:
        return f"fixed:{self.tier}"

    @property
    def overhead(self) -> Usage:
        return Usage()

    def route(self, call: Call) -> str:
        _ = call
        return self.tier


@dataclass(frozen=True, slots=True)
class ByPurpose:
    """A tier per purpose. The audited chapter's level one, and it costs nothing to run."""

    table: Mapping[str, str]
    default: str = "balanced"

    def __post_init__(self) -> None:
        bad = {t for t in self.table.values() if t not in TIERS}
        if bad or self.default not in TIERS:
            raise ValueError(f"tiers must be drawn from {TIERS}")

    @property
    def name(self) -> str:
        return "by-purpose"

    @property
    def overhead(self) -> Usage:
        return Usage()

    def route(self, call: Call) -> str:
        return self.table.get(call.purpose, self.default)


@dataclass(frozen=True, slots=True)
class SkipDeterministic:
    """Send named purposes to no model at all, and route the rest.

    The decision a team actually makes is per **purpose**: *"title generation
    does not need a model"*. It is not per call, because nothing at request time
    knows whether the deterministic answer will be right -- a router that knew
    that would be :class:`Oracle`. So this skips a whole purpose and
    :attr:`Call.deterministic_ok` is what that decision costs, call by call.
    """

    purposes: frozenset[str]
    inner: Router

    def __post_init__(self) -> None:
        unknown = self.purposes - set(PURPOSES)
        if unknown:
            raise ValueError(f"not purposes: {sorted(unknown)}")

    @property
    def name(self) -> str:
        # The inner router's name is part of this one. Two arms that skip the same
        # purposes over two different routings are two arms, and a ledger whose
        # rows share a label cannot be read -- found by running the worked example.
        return f"skip:{'+'.join(sorted(self.purposes))}/{self.inner.name}"

    @property
    def overhead(self) -> Usage:
        return self.inner.overhead

    def route(self, call: Call) -> str:
        return "skip" if call.purpose in self.purposes else self.inner.route(call)


@dataclass(frozen=True, slots=True)
class ModelRouter:
    """Ask a small model which tier to use. Pays on every call it inspects.

    This is the shape every "LLM router" product ships, and the reason it is in
    this module is the arithmetic rather than the idea: the classifier's own
    call is charged at the classifier's rate on **every** request, while the
    saving applies only to the share it successfully routes down. It is
    :func:`fsllm.decide.break_even` again, one layer up.
    """

    table: Mapping[str, str]
    classifier: str = "fast"
    prompt_tokens: int = 220
    output_tokens: int = 4
    default: str = "balanced"

    @property
    def name(self) -> str:
        return "model-router"

    @property
    def overhead(self) -> Usage:
        return Usage(input_tokens=self.prompt_tokens, output_tokens=self.output_tokens)

    def route(self, call: Call) -> str:
        return self.table.get(call.purpose, self.default)


@dataclass(frozen=True, slots=True)
class Oracle:
    """The cheapest tier that still answers each call correctly.

    Not a router anybody can ship -- it reads the labels. It is the ceiling, and
    publishing a routing result without it is publishing a number with no idea
    how much was left on the table.
    """

    order: tuple[str, ...] = ("skip", "fast", "balanced", "deep")

    @property
    def name(self) -> str:
        return "oracle"

    @property
    def overhead(self) -> Usage:
        return Usage()

    def route(self, call: Call) -> str:
        for tier in self.order:
            if tier == "skip":
                if call.deterministic_ok:
                    return "skip"
                continue
            if call.correct.get(tier, False):
                return tier
        return "deep"


# --- the bill ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CallCost:
    """One call as the bill saw it.

    Attributes:
        call: The call.
        tier: Where it was routed.
        model: What served it, or ``""`` when it was skipped.
        usage: What it consumed, cache split included.
        priced: The four charge lines.
        zero: Why the prompt cache did not read, when it did not.
        correct: Whether the answer was right.
    """

    call: Call
    tier: str
    model: str
    usage: Usage
    priced: Priced | None
    zero: Zero | None
    correct: bool

    @property
    def usd(self) -> float:
        return self.priced.total_usd if self.priced else 0.0


@dataclass(frozen=True, slots=True)
class Bill:
    """A workload priced end to end under one routing and caching policy."""

    arm: str
    rows: tuple[CallCost, ...]
    cached: bool
    router_calls: int
    router_usd: float

    @property
    def total_usd(self) -> float:
        return sum(row.usd for row in self.rows) + self.router_usd

    @property
    def model_calls(self) -> int:
        return sum(1 for row in self.rows if row.tier != "skip")

    @property
    def skipped(self) -> int:
        return sum(1 for row in self.rows if row.tier == "skip")

    @property
    def correct(self) -> int:
        return sum(1 for row in self.rows if row.correct)

    @property
    def accuracy(self) -> float:
        return self.correct / len(self.rows) if self.rows else 0.0

    @property
    def usage(self) -> Usage:
        total = Usage()
        for row in self.rows:
            total = total + row.usage
        return total

    @property
    def read_share(self) -> float:
        """Realised prompt-cache hit rate: read tokens over prompt tokens."""
        usage = self.usage
        return usage.cache_read_tokens / usage.prompt_tokens if usage.prompt_tokens else 0.0

    def by_purpose(self) -> Mapping[str, float]:
        table = {p: 0.0 for p in PURPOSES}
        for row in self.rows:
            table[row.call.purpose] += row.usd
        return {p: v for p, v in table.items() if any(r.call.purpose == p for r in self.rows)}

    def by_tier(self) -> Mapping[str, float]:
        table = {t: 0.0 for t in TIERS}
        for row in self.rows:
            table[row.tier] += row.usd
        return {t: v for t, v in table.items() if any(r.tier == t for r in self.rows)}

    def causes(self) -> Mapping[str, int]:
        """How many calls missed the prompt cache for each reason."""
        table: dict[str, int] = {}
        for row in self.rows:
            if row.zero is not None and row.zero.cause:
                table[row.zero.cause] = table.get(row.zero.cause, 0) + 1
        return table

    def describe(self) -> str:
        return (
            f"{self.arm:<22s} {self.model_calls:>3d} calls ({self.skipped} skipped) "
            f"${self.total_usd:.4f}  accuracy {self.accuracy:.3f}  "
            f"cache read {self.read_share:.1%}"
        )


def bill(
    workload: Workload,
    router: Router,
    *,
    tiers: Mapping[str, str] = TIER_MODELS,
    policy: CachePolicy | None = None,
    ttl_s: float = 300.0,
    ttl: str = "5m",
    cached: bool = True,
    drifting: bool = False,
) -> Bill:
    """Price a workload under a routing policy, with the prompt cache modelled.

    The cache model is the part worth reading. A provider's prompt cache is
    keyed on the exact prefix bytes **and the model**, so each tier owns its own
    entry, and an entry lives for the TTL after the last touch. That makes the
    interaction between routing and caching computable rather than rhetorical:

    * A call reads from cache when the previous call **to the same model** with
      the same prefix arrived within ``ttl_s``, the prefix clears that model's
      ``cache_min_tokens`` floor, and a marker was requested.
    * Otherwise it writes -- at 1.25x, or 2x on the hour TTL -- and reads
      nothing, and :attr:`CallCost.zero` says which of the three causes applied.

    So spreading traffic across three tiers divides each tier's arrival rate by
    its share, and a tier whose calls are further apart than the TTL pays the
    write premium on every single one of them. That is the audited chapter's
    *"most common cost-blowup in agent systems"*, as arithmetic.

    Args:
        workload: The calls.
        router: How to pick a tier.
        tiers: Profile-to-model mapping.
        policy: Cache policy, or ``None`` for no caching at all.
        ttl_s: Cache lifetime in seconds, for the arrival-gap test.
        ttl: ``"5m"`` or ``"1h"``, for the write rate.
        cached: Set ``False`` to price the identical run with the cache off.
        drifting: Set ``True`` to model a prefix that moves every turn -- the
            expensive failure, where every call writes and none reads.
    """
    effective = policy if cached else None
    last_write: dict[str, float] = {}
    rows: list[CallCost] = []
    router_calls = 0
    router_usd = 0.0
    overhead = router.overhead
    for call in workload.calls:
        tier = router.route(call)
        if overhead.total_tokens:
            router_calls += 1
            router_usd += price(
                overhead, model=tiers[getattr(router, "classifier", "fast")], ttl=ttl
            ).total_usd
        if tier == "skip":
            rows.append(
                CallCost(
                    call=call,
                    tier=tier,
                    model="",
                    usage=Usage(),
                    priced=None,
                    zero=None,
                    correct=call.deterministic_ok,
                )
            )
            continue
        model = tiers[tier]
        drifted = ("context",) if drifting else ()
        warm = last_write.get(model)
        zero = diagnose(
            model=model,
            prefix_tokens=call.prefix_tokens,
            policy=effective,
            drifted=drifted,
            gap_s=None if warm is None else call.t_s - warm,
            ttl_s=ttl_s,
        )
        fresh_tail = call.prompt_tokens - call.prefix_tokens
        if not zero.marker_honoured:
            # Nothing was written, so nothing can be read and nothing was charged
            # for trying. This is the cheap half of the failure: you do not save.
            usage = Usage(input_tokens=call.prompt_tokens, output_tokens=call.output_tokens)
            reason: Zero | None = zero
        elif warm is None or zero.causes:
            # A write. With no causes this is a healthy cold start, which is the
            # reading `evidence` cannot tell apart from an unstable prefix.
            usage = Usage(
                input_tokens=fresh_tail,
                output_tokens=call.output_tokens,
                cache_write_tokens=call.prefix_tokens,
            )
            reason = zero if zero.causes else None
            last_write[model] = call.t_s
        else:
            usage = Usage(
                input_tokens=fresh_tail,
                output_tokens=call.output_tokens,
                cache_read_tokens=call.prefix_tokens,
            )
            reason = None
            last_write[model] = call.t_s
        rows.append(
            CallCost(
                call=call,
                tier=tier,
                model=model,
                usage=usage,
                priced=price(usage, model=model, ttl=ttl),
                zero=reason,
                correct=call.answers(tier),
            )
        )
    return Bill(
        arm=router.name + ("" if cached else " (no cache)") + (" (drifting)" if drifting else ""),
        rows=tuple(rows),
        cached=cached,
        router_calls=router_calls,
        router_usd=router_usd,
    )


# --- where routing and caching cross ---------------------------------------------


@dataclass(frozen=True, slots=True)
class Crossing:
    """The traffic share below which a tier's own prompt cache never pays.

    Attributes:
        tier: The profile.
        model: Its model.
        window_s: How long the run is.
        calls: How many calls the run makes in total.
        ttl_s: Cache lifetime.
        share: The share of traffic this tier receives.
        gap_s: Mean arrival gap for this tier at that share.
        pays: Whether the gap is inside the TTL.
        min_share: The smallest share whose gap still fits inside the TTL.
    """

    tier: str
    model: str
    window_s: float
    calls: int
    ttl_s: float
    share: float
    gap_s: float
    pays: bool
    min_share: float

    def describe(self) -> str:
        state = "reads" if self.pays else "WRITES EVERY TIME"
        return (
            f"{self.tier:<9s} at {self.share:.0%} of traffic: one call every "
            f"{self.gap_s:.0f}s against a {self.ttl_s:.0f}s TTL -- {state} "
            f"(needs >= {self.min_share:.0%})"
        )


def break_even_share(
    *, tier: str, model: str, calls: int, window_s: float, ttl_s: float, share: float
) -> Crossing:
    """When does splitting traffic across tiers stop paying for each tier's prefix?

    A prompt cache entry is per model. Give a tier a share ``s`` of ``n`` calls
    spread over ``w`` seconds and its mean arrival gap is ``w / (s*n)``; if that
    exceeds the TTL, the entry has expired before the next call arrives and the
    tier writes a fresh one every time. The cheap model's *rate* saving is then
    fighting a 1.25x premium on its whole prefix.

    The line does not depend on how cheap the tier is, which is the surprise:
    it is set by arrival rate, run length and TTL alone.
    """
    if calls <= 0 or window_s <= 0 or ttl_s <= 0:
        raise ValueError("calls, window_s and ttl_s must be positive")
    if not 0.0 < share <= 1.0:
        raise ValueError(f"share must be in (0, 1], got {share}")
    gap = window_s / (share * calls)
    return Crossing(
        tier=tier,
        model=model,
        window_s=window_s,
        calls=calls,
        ttl_s=ttl_s,
        share=share,
        gap_s=gap,
        pays=gap <= ttl_s,
        min_share=min(1.0, window_s / (ttl_s * calls)),
    )


# --- the ledger -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpendRow:
    """One arm's bill, with the two columns that make it readable.

    Attributes:
        arm: What was run.
        basis: ``"cached"`` or ``"list"``. A ledger refuses to average across
            it, the way Part 22's does -- the ordering by tokens and the
            ordering by dollars are different orderings and the cache is why.
        column: What kind of number the accuracy is. ``"fixture"`` means it is a
            fact about the labels, ``"measured"`` that it came out of a run.
            Part 18's rule: a negative result that rests on accuracy has a shelf
            life, so the table has to say which columns are arithmetic.
    """

    arm: str
    basis: str
    column: str
    calls: int
    skipped: int
    usd: float
    accuracy: float
    read_share: float

    def describe(self) -> str:
        return (
            f"{self.arm:<32s} {self.calls:>3d} calls ({self.skipped:>2d} skipped) "
            f"${self.usd:.4f}  acc {self.accuracy:.3f}  cache {self.read_share:.0%}  "
            f"[{self.basis}/{self.column}]"
        )


@dataclass(frozen=True, slots=True)
class SpendLedger:
    """Rows over one workload, and the refusal that keeps them honest."""

    rows: tuple[SpendRow, ...]

    def comparable(self) -> str | None:
        bases = {row.basis for row in self.rows}
        if len(bases) > 1:
            return (
                f"rows mix {sorted(bases)}; list and cached prices rank these arms "
                f"differently and a single table cannot say which won"
            )
        return None

    def cheapest(self) -> SpendRow:
        refusal = self.comparable()
        if refusal:
            raise ValueError(refusal)
        return min(self.rows, key=lambda row: row.usd)

    def cheapest_at(self, accuracy: float) -> SpendRow | None:
        """The cheapest arm that still answers at least ``accuracy`` of the calls."""
        refusal = self.comparable()
        if refusal:
            raise ValueError(refusal)
        eligible = [row for row in self.rows if row.accuracy >= accuracy]
        return min(eligible, key=lambda row: row.usd) if eligible else None

    def describe(self) -> str:
        lines = [row.describe() for row in self.rows]
        refusal = self.comparable()
        if refusal:
            lines.append(f"  REFUSED: {refusal}")
        return "\n".join(lines)


def compare_arms(
    bills: Sequence[Bill], *, basis: str = "cached", column: str = "fixture"
) -> SpendLedger:
    """Turn bills into a ledger."""
    if basis not in ("cached", "list"):
        raise ValueError(f"basis must be 'cached' or 'list', got {basis!r}")
    return SpendLedger(
        rows=tuple(
            SpendRow(
                arm=b.arm,
                basis=basis,
                column=column,
                calls=b.model_calls,
                skipped=b.skipped,
                usd=b.total_usd,
                accuracy=b.accuracy,
                read_share=b.read_share,
            )
            for b in bills
        )
    )


@dataclass(frozen=True, slots=True)
class Keep:
    """Whether a candidate arm earns the change against a baseline."""

    candidate: str
    baseline: str
    saving: float
    ratio: float
    accuracy_delta: float
    verdict: str

    def describe(self) -> str:
        return (
            f"{self.candidate} vs {self.baseline}: ${self.saving:+.4f} "
            f"({self.ratio:.2f}x), accuracy {self.accuracy_delta:+.3f} -- {self.verdict}"
        )


def earns_its_keep(candidate: Bill, baseline: Bill, *, tolerance: float = 0.0) -> Keep:
    """Price a cost change against what it did to the answers.

    ``tolerance`` is the accuracy a team is willing to give up, and it has to be
    stated rather than defaulted to something generous: the brief is *cut the
    bill without losing the answers*, and an arm that is cheaper because it is
    wrong has not cut anything.
    """
    saving = baseline.total_usd - candidate.total_usd
    delta = candidate.accuracy - baseline.accuracy
    if delta < -tolerance:
        verdict = f"REFUSED: accuracy fell {abs(delta):.3f}, tolerance {tolerance:.3f}"
    elif saving <= 0:
        verdict = "no saving"
    else:
        verdict = (
            f"keeps {saving / baseline.total_usd:.0%} of the bill"
            if baseline.total_usd
            else ("baseline was free")
        )
    return Keep(
        candidate=candidate.arm,
        baseline=baseline.arm,
        saving=saving,
        ratio=candidate.total_usd / baseline.total_usd if baseline.total_usd else float("inf"),
        accuracy_delta=delta,
        verdict=verdict,
    )


# --- the anomaly rule everybody quotes ---------------------------------------------


@dataclass(frozen=True, slots=True)
class Alarm:
    """One day's verdict from a rolling cost-anomaly rule.

    Attributes:
        day: Index into the series.
        spend: What was spent.
        baseline: The rolling mean it was compared against.
        ratio: ``spend / baseline``.
        fired: Whether the rule alerted.
    """

    day: int
    spend: float
    baseline: float
    ratio: float
    fired: bool


@dataclass(frozen=True, slots=True)
class AlarmRun:
    """A rolling anomaly rule over a spend series, and the two things it misses.

    Attributes:
        alarms: One per day past the warm-up.
        fired: Days it alerted.
        final_ratio: Where the series ended, relative to where it started.
    """

    alarms: tuple[Alarm, ...]
    window: int
    factor: float
    final_ratio: float

    @property
    def fired(self) -> tuple[int, ...]:
        return tuple(a.day for a in self.alarms if a.fired)

    @property
    def silent(self) -> bool:
        return not self.fired

    def describe(self) -> str:
        where = ", ".join(str(d) for d in self.fired) or "never"
        return (
            f"{self.factor:g}x of a {self.window}-day rolling mean: fired on day(s) {where}; "
            f"the series ended {self.final_ratio:.1f}x where it started"
        )


def anomaly(daily_usd: Sequence[float], *, window: int = 7, factor: float = 3.0) -> AlarmRun:
    """Run the cost-anomaly rule the audited chapter specifies, and watch it miss.

    *"Alert at three times the rolling seven-day mean"* has two failure modes and
    both are structural rather than tuning:

    * **The baseline contains the regression.** Yesterday's spike is in today's
      window, so a sustained doubling fires once -- if at all -- and is then the
      new normal. Part 25's rolling-versus-pinned baseline, in the cost column.
    * **A gradual climb never fires at any factor.** Growing ten per cent a day
      triples in under two weeks while no single day is ever three times the
      week before it.

    Raises:
        ValueError: The series is shorter than the window.
    """
    if window < 2:
        raise ValueError("a rolling window of one is yesterday, not a baseline")
    if len(daily_usd) <= window:
        raise ValueError(f"{len(daily_usd)} days cannot fill a {window}-day window")
    alarms: list[Alarm] = []
    for day in range(window, len(daily_usd)):
        baseline = statistics.fmean(daily_usd[day - window : day])
        spend = daily_usd[day]
        ratio = spend / baseline if baseline else float("inf")
        alarms.append(Alarm(day, spend, baseline, ratio, ratio >= factor))
    first = daily_usd[0] or 1.0
    return AlarmRun(
        alarms=tuple(alarms),
        window=window,
        factor=factor,
        final_ratio=daily_usd[-1] / first,
    )


# --- reporting ---------------------------------------------------------------------


def cache_multiplier(bill_cached: Bill, bill_plain: Bill) -> float:
    """What caching did to the bill. Below one is a saving; above one is the drift failure."""
    return bill_cached.total_usd / bill_plain.total_usd if bill_plain.total_usd else float("inf")


def read_ceiling(
    workload: Workload, router: Router, *, tiers: Mapping[str, str] = TIER_MODELS
) -> float:
    """The best prompt-cache read share this workload admits, ignoring TTL and floors.

    Every prefix token of every call after the first to each model. Publishing a
    realised hit rate without it is Part 22's mistake -- there the *possible*
    rate was 0.853 and the realised one was exactly 0.000.
    """
    seen: set[str] = set()
    readable = 0
    total = 0
    for call in workload.calls:
        tier = router.route(call)
        if tier == "skip":
            continue
        model = tiers[tier]
        total += call.prompt_tokens
        if model in seen:
            readable += call.prefix_tokens
        seen.add(model)
    return readable / total if total else 0.0
