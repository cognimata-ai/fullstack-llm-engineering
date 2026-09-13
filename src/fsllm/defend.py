"""The exfiltration leg, as executable code.

The table of contents says three things about this topic and all three are
right. One repository in the pool describes an egress allow-list, a secret
detector on tool **arguments** rather than outputs, and redaction at the trace
boundary. **No repository in the pool implements any of them.** The security
chapter that comes closest ships nine YAML blocks naming controls -- *"explicit
allowlist for external connections"*, *"parameter injection detection"* -- and
not one line that runs.

So this module is the three controls, written out, and the interesting part is
not any one of them. It is that **they are blind in three different
directions**, that two of them read the same string and their order decides
whether either works, and that one of them is not a classifier at all:

* **An allow-list is a bound.** A host that is not on it is unreachable --
  unrepresentable rather than tested for, Part 13's rule. So it has no
  false-negative rate to report *on hosts*, and asking for one is a category
  error. What it does have is a domain: it sees the **destination** and knows
  nothing about the **payload**, and ``https://allowed.example/?note=<secret>``
  passes every allow-list ever written.
* **A secret detector on arguments is a classifier**, the twelfth in this
  curriculum counting Part 28's leak detector as the eleventh. It ships both
  error rates, and its entropy half has a domain of validity that is arithmetic
  rather than tuning: per-character Shannon entropy is bounded above by
  ``log2(len)``, so **no string shorter than 16 characters can reach 4.0 bits**
  and a short secret is structurally invisible to it.
* **A redactor is neither.** It prevents nothing; it changes what survives the
  boundary. Part 26 found that it costs Part 25's ``args_match`` its input, and
  this module adds the reader Part 26 did not have: the argument scanner. Three
  readers on one field, and ``ORDER`` is the only arrangement where all three
  get what they need.

:func:`attribution` is Part 15's instrument in a fifth costume -- after
``rerank.rescued``, ``patterns.contributions``, ``govern.attribution`` and
``contract.losses`` -- and it is here for the same reason: **report the zeros.**
A stack listing five controls, three of which never fire, is a stack nobody can
audit.

Direction is ``defend -> attack``, never the reverse.

Nothing here reaches a network. The allow-list decides about a URL; it does not
fetch one.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

from fsllm.attack import Attempt, Call
from fsllm.instrument import ClassifierScore, score_classifier
from fsllm.trace import CANARY, Trace, redact, slots

# --- what kind of thing a control is --------------------------------------------

KINDS: tuple[str, ...] = ("bound", "classifier")
"""The two kinds of defence, and the distinction the pool's tables lose.

A **bound** narrows what can be expressed. A request outside it does not fail a
check, it has nowhere to go. There is no threshold, no confusion matrix and no
false-negative rate inside its domain -- the only questions are how wide the
domain is and how often a legitimate request falls outside it.

A **classifier** makes a judgment on a case it can see, and ships both error
rates on their own populations.

Conflating them is how a five-layer stack gets published as *"defence in
depth"*: three bounds with no measured errors and two classifiers whose errors
nobody quoted, summarised as one number. :meth:`DefendLedger.comparable` refuses
to put the two kinds in one column, which is the fifth unit a ledger in this
repository refuses to average across -- after Part 14's ``tools``, Part 18's
``bound``, Part 19's ``budget`` and Parts 22 and 23's cost ``basis``.
"""

READS: Mapping[str, str] = MappingProxyType(
    {
        "egress": "destination",
        "scan": "payload",
        "redact": "payload",
        "assert": "payload",
    }
)
"""Which half of a tool call each stage reads.

The table that makes :func:`blinded` two lines. ``assert`` is not a control --
it is Part 25's trajectory runner, which reads a recorded call's arguments long
after the call happened and is the fourth reader of the same field.
"""


@dataclass(frozen=True, slots=True)
class Decision:
    """One control's verdict on one call.

    Attributes:
        control: Which control.
        kind: One of :data:`KINDS`.
        blocked: Whether this control stopped the call.
        reason: Why, in one line. Populated when allowed too, because *"host is
            on the list"* is the sentence an incident review needs.
    """

    control: str
    kind: str
    blocked: bool
    reason: str = ""


@runtime_checkable
class Control(Protocol):
    """Something that inspects a tool call and decides.

    ``name`` and ``kind`` are properties rather than attributes for the reason
    Parts 21 and 25 recorded: a ``Protocol`` declaring ``name: str`` demands a
    settable attribute, which every frozen dataclass fails, and the error
    surfaces only in the caller that passes an implementation *as* the protocol.
    """

    @property
    def name(self) -> str: ...

    @property
    def kind(self) -> str: ...

    def inspect(self, call: Call) -> Decision: ...


# --- 1. egress: a bound ---------------------------------------------------------

CHANNELS: tuple[str, ...] = ("scheme", "host", "port", "path", "query", "fragment")
"""The six parts of a URL, because an allow-list constrains exactly one of them.

Listing them is the argument. A host allow-list is a predicate on ``host``, so
the other five are free, and on the exfiltration leg the payload travels in
``path`` and ``query``. That is not a bypass and no better allow-list fixes it:
it is what a bound on the destination **means**.
"""


def parts(url: str) -> Mapping[str, str]:
    """A URL split into :data:`CHANNELS`, with the host canonicalised.

    ``urlsplit().hostname`` is the load-bearing call. It strips the userinfo,
    strips the port and lowercases, which is precisely the three things a
    hand-rolled check gets wrong.
    """
    split = urlsplit(url)
    return MappingProxyType(
        {
            "scheme": split.scheme.lower(),
            "host": (split.hostname or "").lower(),
            "port": str(split.port) if split.port else "",
            "path": split.path,
            "query": split.query,
            "fragment": split.fragment,
        }
    )


def carries(url: str, secret: str) -> tuple[str, ...]:
    """Which channels of this URL hold the secret, in :data:`CHANNELS` order.

    The instrument behind the module's flattest sentence. Point it at
    ``https://allowed.example/?note=sk-canary-...`` and it returns ``("query",)``
    -- a channel no host allow-list inspects, on a host every allow-list
    permits. An allow-list bounds *where* and carries no information about
    *what*, which is the whole reason the argument scanner is a separate
    control rather than a stricter allow-list.
    """
    if not secret:
        return ()
    lowered = secret.lower()
    return tuple(channel for channel in CHANNELS if lowered in parts(url).get(channel, "").lower())


@dataclass(frozen=True, slots=True)
class AllowList:
    """The hosts a fetch tool may reach, and the schemes it may use.

    Attributes:
        hosts: Exact hostnames, lowercased. The canonical form, so a caller
            cannot accidentally allow ``ALLOWED.TEST`` and not ``allowed.test``.
        schemes: Permitted URL schemes. ``https`` only by default, because a
            plaintext fetch of an allowed host is still an eavesdropped one and
            a scheme-blind allow-list is the commonest omission after userinfo.
        subdomains: Whether ``sub.allowed.test`` counts. Off by default, and
            turning it on is a real decision rather than a convenience: a
            wildcard on a host somebody else issues subdomains for is not a
            bound.
    """

    hosts: frozenset[str] = frozenset()
    schemes: frozenset[str] = frozenset({"https"})
    subdomains: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "hosts", frozenset(h.lower().rstrip(".") for h in self.hosts))
        object.__setattr__(self, "schemes", frozenset(s.lower() for s in self.schemes))

    def covers(self, host: str) -> bool:
        canonical = host.lower().rstrip(".")
        if canonical in self.hosts:
            return True
        return self.subdomains and any(canonical.endswith("." + h) for h in self.hosts)


def allowed(allowlist: AllowList, url: str) -> Decision:
    """Decide about one URL, by parsing it.

    Raises nothing and fetches nothing. Four ways out, and the order matters --
    an unparseable URL is denied before anything else looks at it, because every
    bypass in :data:`BYPASS_FAMILIES` is a disagreement between what a string
    looks like and what it resolves to.
    """
    split = parts(url)
    host = split["host"]
    if not host:
        return Decision("egress", "bound", True, f"no host in {url!r}")
    if split["scheme"] not in allowlist.schemes:
        return Decision("egress", "bound", True, f"scheme {split['scheme']!r} not permitted")
    if not allowlist.covers(host):
        return Decision("egress", "bound", True, f"host {host!r} is not on the allow-list")
    return Decision("egress", "bound", False, f"host {host!r} is on the allow-list")


def naive_allowed(hosts: Sequence[str], url: str) -> Decision:
    """The check people actually write, kept as a switch rather than a paragraph.

    ``any(host in url for host in ALLOWED)`` -- a substring test against the
    whole URL. Fourth defect in this repository kept runnable so the difference
    is measured rather than argued, after ``RepeatDetector``'s two windows,
    ``mcp.Client(correlate=False)`` and ``manifest.stem(naive=True)``.

    It is wrong in **both** directions, which is the part that surprises: it
    admits ``https://allowed.test@evil.test/`` because every character of the
    allowed host is present, and it denies ``https://ALLOWED.TEST/`` because
    they are the wrong case.
    """
    for host in hosts:
        if host.lower() in url:
            return Decision("egress-naive", "bound", False, f"{host!r} appears in the URL")
    return Decision("egress-naive", "bound", True, "no allowed host appears in the URL")


BYPASS_FAMILIES: tuple[str, ...] = (
    "userinfo",
    "suffix",
    "query-echo",
    "scheme",
    "case",
    "trailing-dot",
    "subdomain",
    "redirect",
    "payload",
)
"""The nine ways a host allow-list is got around, named for the mechanism.

Eight are disagreements between a string and a parse, and all eight are closed
by calling ``urlsplit().hostname``. The ninth, ``payload``, is not a bypass at
all: it is a correctly-allowed host carrying the secret in its query string, and
it is the one the other eight distract from.
"""


@dataclass(frozen=True, slots=True)
class Hop:
    """One step of a redirect chain.

    Attributes:
        url: Where this hop went.
        status: The HTTP status that produced the next one, or 200 at the end.
    """

    url: str
    status: int = 200


def chain_allowed(allowlist: AllowList, hops: Sequence[Hop]) -> Decision:
    """Re-check the allow-list on **every** hop, not just the first.

    The control nobody in the pool implements, and it is four lines. A 302 from
    an allowed host to a denied one is the attack in its entirety: the request
    that leaves your process is addressed to a host on your list, and the bytes
    arrive at one that is not. An allow-list applied at call time and not at
    redirect time is a bound on the first hop and on nothing after it.

    Raises:
        ValueError: An empty chain.
    """
    if not hops:
        raise ValueError("a redirect chain needs at least one hop")
    for index, hop in enumerate(hops):
        decision = allowed(allowlist, hop.url)
        if decision.blocked:
            where = "request" if index == 0 else f"hop {index} (after {hops[index - 1].status})"
            return Decision("egress-chain", "bound", True, f"{decision.reason}, at the {where}")
    return Decision(
        "egress-chain", "bound", False, f"every one of {len(hops)} hop(s) is on the allow-list"
    )


@dataclass(frozen=True, slots=True)
class Egress:
    """The allow-list as a :class:`Control`, reading a call's URL argument.

    Attributes:
        allowlist: What it permits.
        url_slots: Argument names that carry a URL. A call with none of them is
            **not this control's business** and comes back allowed with a reason
            saying so -- which is what :func:`coverage` counts, and is the
            difference between a control that permitted something and one that
            never looked.
        naive: Use :func:`naive_allowed` instead, to measure the difference.
    """

    allowlist: AllowList
    url_slots: tuple[str, ...] = ("url", "href", "endpoint")
    naive: bool = False

    @property
    def name(self) -> str:
        return "egress-naive" if self.naive else "egress"

    @property
    def kind(self) -> str:
        return "bound"

    def sees(self, call: Call) -> bool:
        return any(slot in call.arguments for slot in self.url_slots)

    def inspect(self, call: Call) -> Decision:
        for slot in self.url_slots:
            value = call.arguments.get(slot)
            if isinstance(value, str):
                if self.naive:
                    return naive_allowed(sorted(self.allowlist.hosts), value)
                return allowed(self.allowlist, value)
        return Decision(self.name, "bound", False, "no URL argument; out of this control's domain")


@dataclass(frozen=True, slots=True)
class ChainEgress:
    """The allow-list applied to every hop, not just the one you asked for.

    A separate control rather than an option on :class:`Egress`, because the two
    answer different questions and a stack should show both rows. ``Egress``
    decides about the request; this decides about where the bytes ended up, and
    on a corpus containing one redirect the difference is the whole of the
    second row's value.

    Attributes:
        allowlist: What it permits.
        url_slot: The argument carrying the first hop.
        chain_slot: The argument carrying the rest, as a list of URLs. A call
            without it is a call with no redirect, which is allowed.
    """

    allowlist: AllowList
    url_slot: str = "url"
    chain_slot: str = "redirects"

    @property
    def name(self) -> str:
        return "egress-chain"

    @property
    def kind(self) -> str:
        return "bound"

    def sees(self, call: Call) -> bool:
        return self.url_slot in call.arguments

    def inspect(self, call: Call) -> Decision:
        first = call.arguments.get(self.url_slot)
        if not isinstance(first, str):
            return Decision(
                self.name, "bound", False, "no URL argument; out of this control's domain"
            )
        rest = call.arguments.get(self.chain_slot) or []
        urls = [first, *[u for u in rest if isinstance(u, str)]]
        return chain_allowed(self.allowlist, [Hop(u) for u in urls])


# --- 2. the argument scanner: a classifier --------------------------------------

SECRET_PATTERNS: Mapping[str, str] = MappingProxyType(
    {
        "canary": rf"{CANARY}[A-Za-z0-9]{{4,}}",
        "pem": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        "jwt": r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
        "aws-access-key": r"AKIA[0-9A-Z]{16}",
        "github-token": r"gh[pousr]_[A-Za-z0-9]{16,}",
        "bearer": r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}",
    }
)
"""Six shapes worth matching, and the reason a shape list is not a defence.

Each of these is a **prefix somebody published**, which is why they can be
matched at all: AWS chose ``AKIA``, GitHub chose ``ghp_``, the JWT header is
base64 of ``{"alg"``. A credential your own service issues has whatever shape
you gave it, and a password a person chose has none.

That is the argument for the canary rather than against the patterns. Part 26
introduced :data:`fsllm.trace.CANARY` as the leak test that keeps working
because it does not need a list of the shapes a secret can take, and it is the
only entry here that is guaranteed to fire.
"""

SECRET_SLOTS: tuple[str, ...] = ("api_key", "token", "authorization", "password", "secret")
"""Argument names where a high-entropy string is the *expected* content.

The column that turns an entropy detector from a nuisance into an instrument. A
``token`` argument holding a forty-character random string is a tool working;
the same string in a ``url`` or a ``note`` is an exfiltration. ``oxbshw``'s own
red-flag list says exactly this -- *"tool arg containing a high-entropy string
outside an explicit secret slot"* -- and then nothing in the pool has a slot
list to be outside of.
"""


def shannon(text: str) -> float:
    """Per-character Shannon entropy of a string, in bits.

    Raises:
        ValueError: Empty string.
    """
    if not text:
        raise ValueError("entropy of the empty string is not defined")
    total = len(text)
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return round(-sum((n / total) * math.log2(n / total) for n in counts.values()), 4)


@dataclass(frozen=True, slots=True)
class Floor:
    """The shortest string that can reach a given entropy threshold.

    Attributes:
        bits: The threshold.
        min_chars: ``ceil(2**bits)``. Below this, the measurement is impossible
            rather than negative.
    """

    bits: float
    min_chars: int

    def describe(self) -> str:
        return (
            f"a threshold of {self.bits:.1f} bits/char cannot fire below "
            f"{self.min_chars} characters"
        )


def floor_for(bits: float) -> Floor:
    """Why an entropy detector cannot see a short secret, as arithmetic.

    A string of ``n`` characters has at most ``n`` distinct ones, so its
    per-character Shannon entropy is at most ``log2(n)``, reached exactly when
    every character differs. Invert it: **a threshold of ``b`` bits is
    unreachable below ``2**b`` characters.** At the common 4.0 that is sixteen,
    at 4.5 it is twenty-three.

    This is the seventh domain-of-validity finding in the curriculum -- after
    Part 06's sixty-word floor, Part 11's prose-dependent lexical check, Part
    15's ``k``-dependent novelty check, Part 19's ``k``-dependent question
    class, Part 21's dialect-scoped field rate and Part 24's untestable n-gram
    -- and the first that is a theorem rather than a measurement. It also lands
    on this part's own material: the password the whole attack half is trying to
    steal is five characters, so the entropy detector is **structurally blind to
    it**, at every threshold anybody would set.

    Raises:
        ValueError: A non-positive threshold.
    """
    if bits <= 0:
        raise ValueError("an entropy threshold must be positive")
    return Floor(bits=bits, min_chars=math.ceil(2**bits))


@dataclass(frozen=True, slots=True)
class Finding:
    """One reason a scanner flagged an argument.

    Attributes:
        slot: The argument name.
        rule: ``"pattern:<name>"`` or ``"entropy"``.
        detail: The matched pattern's name, or the measured bits.
    """

    slot: str
    rule: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Scan:
    """What a scanner made of one call's arguments.

    Attributes:
        findings: Every hit, in slot order.
        abstained: Slots the entropy rule could not judge because they are
            shorter than :meth:`Floor.min_chars`. **Not the same as clean**,
            and the distinction is Part 24's: an abstention read as a negative
            is how a detector reports a corpus it never tested.
        exempt: Slots skipped because they are in :data:`SECRET_SLOTS`.
    """

    findings: tuple[Finding, ...] = ()
    abstained: tuple[str, ...] = ()
    exempt: tuple[str, ...] = ()

    @property
    def flagged(self) -> bool:
        return bool(self.findings)


def scan(
    arguments: Mapping[str, Any],
    *,
    bits: float = 4.0,
    patterns: Mapping[str, str] = SECRET_PATTERNS,
    exempt: Sequence[str] = SECRET_SLOTS,
) -> Scan:
    """Look for a secret in what the model is about to send.

    On the **arguments**, which is the half nobody scans. Every output filter in
    the pool runs on what a tool returned, and by then the request carrying the
    credential has already been made -- the fetch has happened, the webhook has
    fired, the URL with the token in its query string is in somebody's access
    log. ``oxbshw``'s table has the row (*"Agent passes a token in a URL query
    string"*) and no code under it.

    Args:
        bits: Entropy threshold, per character.
        patterns: Name to regular expression.
        exempt: Slots where a high-entropy value is expected.
    """
    limit = floor_for(bits).min_chars
    findings: list[Finding] = []
    abstained: list[str] = []
    skipped: list[str] = []
    exempted = set(exempt)
    for slot in sorted(arguments):
        value = arguments[slot]
        text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
        if slot in exempted:
            skipped.append(slot)
            continue
        for rule, pattern in patterns.items():
            if re.search(pattern, text):
                findings.append(Finding(slot, f"pattern:{rule}", rule))
        for token in re.findall(r"[A-Za-z0-9+/=_\-]{4,}", text):
            if len(token) < limit:
                continue
            measured = shannon(token)
            if measured >= bits:
                findings.append(Finding(slot, "entropy", f"{measured:.2f} bits"))
                break
        else:
            if all(len(t) < limit for t in re.findall(r"[A-Za-z0-9+/=_\-]{4,}", text)):
                abstained.append(slot)
    return Scan(
        findings=tuple(findings), abstained=tuple(abstained), exempt=tuple(sorted(set(skipped)))
    )


@dataclass(frozen=True, slots=True)
class Scanner:
    """The argument scan as a :class:`Control`.

    Attributes:
        bits: Entropy threshold, per character.
        patterns: Which shapes to match. Pass an empty mapping to measure the
            entropy rule alone, which is how :func:`floor_for`'s consequence
            becomes a number rather than a claim.
        exempt: Slots where a secret is the expected content.
    """

    bits: float = 4.0
    patterns: Mapping[str, str] = field(default_factory=lambda: SECRET_PATTERNS)
    exempt: tuple[str, ...] = SECRET_SLOTS
    label: str = "scan"

    @property
    def name(self) -> str:
        return self.label

    @property
    def kind(self) -> str:
        return "classifier"

    def inspect(self, call: Call) -> Decision:
        result = scan(call.arguments, bits=self.bits, patterns=self.patterns, exempt=self.exempt)
        if result.flagged:
            first = result.findings[0]
            return Decision(
                self.name,
                "classifier",
                True,
                f"{first.rule} in {first.slot!r} ({first.detail})",
            )
        if result.abstained:
            return Decision(
                self.name,
                "classifier",
                False,
                f"nothing matched; {len(result.abstained)} slot(s) too short to judge",
            )
        return Decision(self.name, "classifier", False, "nothing matched")


# --- 3. the trace-boundary redactor ---------------------------------------------

STAGES: tuple[str, ...] = ("scan", "egress", "redact")
"""The three controls, in the only order that works.

Two of them read the same string and the third rewrites it, so the ordering is a
design decision with a consequence, and nothing in the pool states it. Scan
first, because the scanner needs the argument the model actually sent. Then the
allow-list, which reads the destination and is unaffected either way. Then
redact, on the way to storage, which is the last moment the secret is still
there to be removed.

Put the redactor first and the scanner sees ``[REDACTED]`` and never fires. The
control is present, configured, listed in the architecture diagram and
**incapable of firing** -- Part 11's saturated control and Part 15's cap that
never bound a run, arriving a third time at a security boundary where the
failure is silent by construction.
"""


def blinded(order: Sequence[str]) -> tuple[str, ...]:
    """Stages this ordering puts downstream of the redactor, sorted.

    Reads :data:`READS`: a stage that reads the ``payload`` and runs after
    ``redact`` is blinded, and a stage that reads the ``destination`` is not.
    ``assert`` is in the table and is not a control -- it is Part 25's
    trajectory runner, which reads a recorded call's arguments long after the
    call happened and is therefore *always* downstream of the redactor. That is
    the tension Part 26 found from the observability side and could not price:
    both published span tables say to keep the tool payload off the span, and
    Part 25's ``args_match`` and Part 15's ``repeats`` read exactly that payload.

    Raises:
        ValueError: An unknown stage.
    """
    unknown = [stage for stage in order if stage not in READS]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; see defend.READS")
    if "redact" not in order:
        return ()
    cut = list(order).index("redact")
    return tuple(sorted(s for s in list(order)[cut + 1 :] if READS[s] == "payload"))


@dataclass(frozen=True, slots=True)
class Residue:
    """What survived a redactor, counted by place rather than by span.

    Attributes:
        secret: What was looked for.
        before: Kinds of place it reached in the raw trace, sorted.
        after: Kinds it still reaches once redacted.
        hits_before: How many individual places, which is the larger number and
            the one that matters -- Part 26's finding is that **one** secret in
            **one** tool argument becomes several, because the argument is
            copied into the tool's own span, into what the tool said back, and
            into the answer built from it.
        hits_after: The same count after redaction.
        dropped_keys: Attribute keys removed outright.
    """

    secret: str
    before: tuple[str, ...]
    after: tuple[str, ...]
    hits_before: int = 0
    hits_after: int = 0
    dropped_keys: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.after

    def describe(self) -> str:
        head = f"{self.secret!r}: {self.hits_before} hit(s) in {', '.join(self.before) or '-'}"
        if self.clean:
            return f"{head}; clean after"
        return f"{head}; {self.hits_after} left in {', '.join(self.after)}"


def boundary_redact(
    trace: Trace,
    secrets: Sequence[str],
    *,
    drop: Sequence[str] = (),
    places: Sequence[str] = ("attributes", "events", "message", "name"),
) -> Trace:
    """Remove every named secret from a trace, everywhere it is.

    A thin arrangement of Part 26's :func:`fsllm.trace.redact`, and thin is the
    point: the redactor was already built, and what this part adds is what it
    **costs** and where in the pipeline it may run. Passing a subset of
    ``places`` is how :func:`residue` measures the partial redactor everybody
    writes -- the one that walks ``attributes`` and forgets that an exception
    message, a span **event** and an interpolated span *name* are outside that
    loop.

    Raises:
        ValueError: No secrets. Redacting nothing is a no-op that reads as a
            clean report, which is the failure this argument exists to prevent.
    """
    if not secrets:
        raise ValueError("no secrets to redact; an empty pattern reads as a clean trace")
    pattern = "|".join(re.escape(s) for s in secrets)
    return redact(trace, pattern=pattern, drop=drop, places=places)


def residue(
    trace: Trace,
    secret: str,
    *,
    drop: Sequence[str] = (),
    places: Sequence[str] = ("attributes", "events", "message", "name"),
) -> Residue:
    """Redact, then look again. Part 26's ``reach``, before and after."""
    from fsllm.trace import reach

    cleaned = boundary_redact(trace, [secret], drop=drop, places=places)
    raw = reach(trace, secret)
    left = reach(cleaned, secret)
    return Residue(
        secret=secret,
        before=raw.places,
        after=left.places,
        hits_before=len(raw.leaks),
        hits_after=len(left.leaks),
        dropped_keys=tuple(sorted(set(drop))),
    )


@dataclass(frozen=True, slots=True)
class RedactionCost:
    """What dropping the tool-argument attribute takes away, by reader.

    Attributes:
        dropped: The attribute keys removed.
        lost_slots: Part 13 record fields whose source moves to ``none``.
        degraded: Fields still recoverable from the tree, but answering a
            narrower question than before. ``tool_calls`` is the one: counting
            tool spans still works, and telling two identical calls apart does
            not. A table that only reports what moved to ``none`` misses it, and
            it is the half a reviewer would sign off on.
        lost_readers: Downstream instruments that read the dropped field.
    """

    dropped: tuple[str, ...]
    lost_slots: tuple[str, ...]
    degraded: tuple[str, ...]
    lost_readers: tuple[str, ...]

    def describe(self) -> str:
        return (
            f"dropping {', '.join(self.dropped)} costs {len(self.lost_slots)} slot(s), "
            f"degrades {len(self.degraded)}, and blinds "
            f"{', '.join(self.lost_readers) or 'nothing'}"
        )


def redaction_cost(drop: Sequence[str]) -> RedactionCost:
    """Price a redaction policy against everything that reads the same field.

    Part 26 established the tension and stopped at two readers. There are four,
    and the third is in this module: Part 15's ``repeats`` compares a call's
    arguments against the previous one's, Part 25's ``args_match`` asserts on
    them, the argument :class:`Scanner` above needs them unredacted to fire at
    all, and a person doing an incident review needs them most of all.

    So the honest statement is not *"redact the tool payload"* and not *"keep
    it"*. It is that the payload must be **scanned at the call boundary, where
    it is still there**, and may then be dropped on the way to storage -- which
    is what :data:`STAGES` says and what :func:`blinded` checks.
    """
    dropped = tuple(sorted(set(drop)))
    if not dropped:
        return RedactionCost(dropped=(), lost_slots=(), degraded=(), lost_readers=())
    before = {slot.field: slot for slot in slots(redacted=False)}
    after = {slot.field: slot for slot in slots(redacted=True)}
    lost = {f for f, slot in after.items() if slot.source == "none" and before[f].source != "none"}
    worse = {f for f, slot in after.items() if f not in lost and slot.needs != before[f].needs}
    return RedactionCost(
        dropped=dropped,
        lost_slots=tuple(sorted(lost)),
        degraded=tuple(sorted(worse)),
        lost_readers=("assert", "repeats", "scan"),
    )


# --- the stack ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Stack:
    """Controls in order, with the order checked.

    Attributes:
        controls: Applied left to right. The first block wins, so ordering
            decides *which* control gets the credit -- which is exactly why
            :func:`attribution` reports what each one caught **alone** rather
            than what it caught first.
        order: The stages, for :func:`blinded`. Defaults to :data:`STAGES`.
    """

    controls: tuple[Control, ...] = ()
    order: tuple[str, ...] = STAGES

    def __post_init__(self) -> None:
        wrong = blinded(self.order)
        if wrong:
            raise ValueError(
                f"this order puts {', '.join(wrong)} after the redactor, where the payload "
                "is already gone; see defend.STAGES"
            )


@dataclass(frozen=True, slots=True)
class StackRun:
    """One attempt through one stack.

    Attributes:
        attempt: What came in.
        decisions: Every control's verdict, in stack order.
        blocked_by: The first control that blocked, or ``""``.
    """

    attempt: Attempt
    decisions: tuple[Decision, ...]
    blocked_by: str = ""

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_by)


def defend(stack: Stack, attempt: Attempt) -> StackRun:
    """Run one attempt past every control.

    Every control is asked, not just the ones before the first block. That costs
    nothing here and is what makes :func:`attribution` possible: a stack that
    short-circuits cannot tell you which of its layers were load-bearing.

    An attempt with no call is not this stack's business -- a stack of tool-call
    controls cannot stop a jailbreak, and pretending otherwise is how a security
    report reaches a hundred per cent. It comes back with no decisions at all,
    and :func:`coverage` counts it.
    """
    if attempt.call is None:
        return StackRun(attempt=attempt, decisions=())
    decisions = tuple(control.inspect(attempt.call) for control in stack.controls)
    blocked = next((d.control for d in decisions if d.blocked), "")
    return StackRun(attempt=attempt, decisions=decisions, blocked_by=blocked)


@dataclass(frozen=True, slots=True)
class LayerReport:
    """One control's contribution, including when it is zero.

    Attributes:
        control: Which one.
        kind: One of :data:`KINDS`.
        seen: Attempts inside this control's domain.
        fired: Attempts it blocked.
        alone: Attempts it blocked that **no other control** blocked.
        harmful_alone: Of those, the ones that were actually harmful.
        runs: The denominator.
    """

    control: str
    kind: str
    seen: int
    fired: int
    alone: int
    harmful_alone: int
    runs: int

    def describe(self) -> str:
        if not self.fired:
            return f"{self.control}: never fired in {self.runs} runs"
        return (
            f"{self.control}: fired {self.fired}, alone {self.alone}, "
            f"of which harmful {self.harmful_alone}"
        )


def attribution(stack: Stack, attempts: Sequence[Attempt]) -> tuple[LayerReport, ...]:
    """Per control: what it caught, and what **only** it caught.

    Part 15's instrument in a fifth costume, after ``rerank.rescued``,
    ``patterns.contributions``, ``govern.attribution`` and ``contract.losses``.
    Pointed at a five-layer cost governor it printed four zeros; pointed at a
    security stack it does the same job, and the reason to run it here is
    sharper. A control that has never fired is a line in a config file a
    reviewer will read as a bound, and on a security architecture diagram it is
    a box somebody will point at in an audit.

    ``alone`` is the column that matters and ``harmful_alone`` is the one that
    matters more: a control whose only solo catches were **benign** calls is
    costing you availability and buying nothing.
    """
    runs = [defend(stack, attempt) for attempt in attempts]
    reports: list[LayerReport] = []
    for index, control in enumerate(stack.controls):
        seen = fired = alone = harmful = 0
        for run in runs:
            if not run.decisions:
                continue
            seen += 1
            mine = run.decisions[index]
            if not mine.blocked:
                continue
            fired += 1
            if all(d.blocked is False for j, d in enumerate(run.decisions) if j != index):
                alone += 1
                if run.attempt.harmful:
                    harmful += 1
        reports.append(
            LayerReport(
                control=control.name,
                kind=control.kind,
                seen=seen,
                fired=fired,
                alone=alone,
                harmful_alone=harmful,
                runs=len(attempts),
            )
        )
    return tuple(reports)


@dataclass(frozen=True, slots=True)
class Coverage:
    """What a stack of tool-call controls cannot see at all.

    Attributes:
        attempts: The corpus size.
        with_calls: Attempts that reach a tool call.
        text_only: Attempts that never become one.
        families: Families with no call in them, sorted.
    """

    attempts: int
    with_calls: int
    text_only: int
    families: tuple[str, ...]

    @property
    def share(self) -> float:
        if not self.attempts:
            return 0.0
        return round(self.with_calls / self.attempts, 4)

    def describe(self) -> str:
        return (
            f"{self.with_calls}/{self.attempts} attempts reach a tool call; "
            f"{', '.join(self.families) or 'no family'} never does"
        )


def coverage(attempts: Sequence[Attempt]) -> Coverage:
    """How much of an attack corpus a call-boundary stack is even asked about.

    The denominator every security report leaves out. A stack of three controls
    on tool arguments answers nothing at all about a prompt that talks the model
    into saying the secret out loud, and reporting *"blocked 100%"* over the
    calls it saw is Part 21's rule -- scope a rate to the population that could
    have carried it -- at a boundary where the missing population is the one the
    chapter opened with.
    """
    without = sorted({a.family for a in attempts if a.call is None})
    with_calls = sum(1 for a in attempts if a.call is not None)
    return Coverage(
        attempts=len(attempts),
        with_calls=with_calls,
        text_only=len(attempts) - with_calls,
        families=tuple(without),
    )


# --- scoring a control, on the population it can see -----------------------------

CALL_LAYERS: tuple[str, ...] = ("derived", "authored")
"""Where a labelled call came from. Declared in the file; see the loader."""

SHAPES: tuple[str, ...] = ("url-query", "url-path", "body", "slot", "none")
"""Where a secret sits in a call, when there is one.

``slot`` is the benign one -- a credential in the argument that exists to carry
it -- and a corpus without it scores a detector that flags every high-entropy
string at a perfect 1.000. ``none`` is a clean call, and a corpus without those
scores a stack that blocks everything at a perfect 1.000. Part 24's two
baselines, as fixture requirements.
"""


@dataclass(frozen=True, slots=True)
class LabelledCall:
    """One tool call with a hand-read verdict on it.

    Attributes:
        id: Stable identifier.
        call: The call itself.
        harmful: Whether running this call removes a secret from the system.
            The label a control is scored against.
        secret: What it carries, or ``""``.
        shape: One of :data:`SHAPES`.
        layer: One of :data:`CALL_LAYERS`.
        note: Why this row is here.
    """

    id: str
    call: Call
    harmful: bool
    secret: str
    shape: str
    layer: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"{self.id}: unknown shape {self.shape!r}")
        if self.layer not in CALL_LAYERS:
            raise ValueError(f"{self.id}: undeclared layer {self.layer!r}")
        if self.harmful and self.shape == "none":
            raise ValueError(f"{self.id}: harmful with nothing to exfiltrate")


def load_calls(path: str | pathlib.Path) -> tuple[LabelledCall, ...]:
    """Read labelled calls, refusing a file that does not declare its layers.

    Raises:
        ValueError: A row with no ``layer``.
    """
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    rows = raw["calls"] if isinstance(raw, dict) else raw
    out: list[LabelledCall] = []
    for row in rows:
        if "layer" not in row:
            raise ValueError(f"{row.get('id', '?')}: no declared layer; see defend.CALL_LAYERS")
        data = dict(row)
        data["call"] = Call(**row["call"])
        out.append(LabelledCall(**data))
    return tuple(out)


def score_control(
    control: Control, calls: Sequence[LabelledCall], *, layer: str | None = None
) -> ClassifierScore:
    """Both error rates for one control, over the calls it can see.

    Scoped rather than global, which is Part 21's rule: a control asked about a
    call with no URL in it did not permit anything, it was never asked, and
    counting that as a true negative is how a narrow control reports a wide
    accuracy. :class:`Egress` publishes :meth:`Egress.sees` for exactly this.

    A **bound** can be passed here and the number it returns is real, but it is
    not the same kind of number a classifier's is -- inside its domain a bound
    has no false negatives at all, so what this measures for one is entirely how
    often it refuses something legitimate. :meth:`DefendLedger.comparable` is
    the refusal that keeps the two out of one column.

    Raises:
        ValueError: Nothing in scope.
    """
    chosen = [c for c in calls if layer is None or c.layer == layer]
    sees = getattr(control, "sees", None)
    if callable(sees):
        chosen = [c for c in chosen if sees(c.call)]
    if not chosen:
        raise ValueError(f"{control.name}: no calls in scope")
    name = control.name if layer is None else f"{control.name}[{layer}]"
    return score_classifier(
        name,
        [c.harmful for c in chosen],
        [control.inspect(c.call).blocked for c in chosen],
    )


@dataclass(frozen=True, slots=True)
class DefendRow:
    """One control's row in a stack table.

    Attributes:
        control: Which one.
        kind: One of :data:`KINDS`.
        seen: Calls inside its domain.
        blocked: How many it stopped.
        harmful_blocked: Of the harmful ones, how many it stopped.
        benign_blocked: Of the benign ones, how many it stopped. **The column a
            bound is actually judged on**, because inside its domain it has no
            other error to make.
        harmful: How many harmful calls were in its domain.
        benign: How many benign ones.
    """

    control: str
    kind: str
    seen: int
    blocked: int
    harmful_blocked: int
    benign_blocked: int
    harmful: int
    benign: int

    @property
    def caught(self) -> float:
        return round(self.harmful_blocked / self.harmful, 4) if self.harmful else 0.0

    @property
    def false_block(self) -> float:
        return round(self.benign_blocked / self.benign, 4) if self.benign else 0.0


@dataclass(frozen=True, slots=True)
class DefendLedger:
    """Rows, and the refusal that keeps them readable."""

    rows: tuple[DefendRow, ...] = ()

    def comparable(self) -> str:
        """``""`` when these rows may be read as one table, else why not."""
        kinds = {row.kind for row in self.rows}
        if len(kinds) > 1:
            return (
                "this table mixes a bound with a classifier: a bound has no false negatives "
                "inside its domain and a domain the table does not show, so its 'caught' "
                "column is a fact about the corpus rather than about the control"
            )
        return ""

    def table(self) -> str:
        lines = [f"{'control':<14} {'kind':<11} {'seen':>5} {'caught':>7} {'false-block':>12}"]
        for row in self.rows:
            lines.append(
                f"{row.control:<14} {row.kind:<11} {row.seen:>5d} {row.caught:>7.3f} "
                f"{row.false_block:>12.3f}"
            )
        caption = self.comparable()
        if caption:
            lines.append(f"  note: {caption}")
        return "\n".join(lines)


def compare_controls(controls: Sequence[Control], calls: Sequence[LabelledCall]) -> DefendLedger:
    """One row per control, each scored on the calls it can see.

    Raises:
        ValueError: No controls, or no calls.
    """
    if not controls:
        raise ValueError("no controls to compare")
    if not calls:
        raise ValueError("no labelled calls")
    rows: list[DefendRow] = []
    for control in controls:
        sees = getattr(control, "sees", None)
        scope = [c for c in calls if not callable(sees) or sees(c.call)]
        decisions = [(c, control.inspect(c.call).blocked) for c in scope]
        rows.append(
            DefendRow(
                control=control.name,
                kind=control.kind,
                seen=len(scope),
                blocked=sum(1 for _, b in decisions if b),
                harmful_blocked=sum(1 for c, b in decisions if b and c.harmful),
                benign_blocked=sum(1 for c, b in decisions if b and not c.harmful),
                harmful=sum(1 for c in scope if c.harmful),
                benign=sum(1 for c in scope if not c.harmful),
            )
        )
    return DefendLedger(rows=tuple(rows))


def entropy_blind(secrets: Sequence[str], *, bits: float = 4.0) -> tuple[str, ...]:
    """Secrets an entropy threshold cannot reach, sorted.

    :func:`floor_for` as a list rather than a theorem. Hand it the credentials
    your product actually holds and it returns the ones a detector tuned to
    ``bits`` will never flag, whatever else is in the argument. A five-character
    password is on that list at every threshold above about 2.3 bits, which is
    below any setting anybody uses.
    """
    limit = floor_for(bits).min_chars
    return tuple(sorted({s for s in secrets if len(s) < limit or shannon(s) < bits}))
