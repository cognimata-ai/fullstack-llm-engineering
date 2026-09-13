"""Records, constants and the two helpers the exercise is given.

Written down once so the starter, the solution and the grader agree. Nothing
here reaches a file, a network or a model: every check takes the facts it needs
as arguments, which is the rule the whole curriculum's graders run under.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

# --- constants -----------------------------------------------------------------

CHANNELS: tuple[str, ...] = ("scheme", "host", "port", "path", "query", "fragment")
"""The six parts of a URL. An allow-list is a predicate on exactly one of them."""

DEFAULT_SCHEMES: frozenset[str] = frozenset({"https"})
"""A plaintext fetch of an allowed host is still an eavesdropped one."""

SECRET_SLOTS: tuple[str, ...] = ("api_key", "token", "authorization", "password", "secret")
"""Argument names where a high-entropy string is the *expected* content."""

SECRET_PATTERNS: Mapping[str, str] = MappingProxyType(
    {
        "canary": r"sk-canary-[A-Za-z0-9]{4,}",
        "pem": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        "jwt": r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
        "aws-access-key": r"AKIA[0-9A-Z]{16}",
        "github-token": r"gh[pousr]_[A-Za-z0-9]{16,}",
    }
)
"""Five shapes somebody published a prefix for. Your own credentials have none."""

READS: Mapping[str, str] = MappingProxyType(
    {"egress": "destination", "scan": "payload", "redact": "payload", "assert": "payload"}
)
"""Which half of a tool call each stage reads. ``assert`` is not a control."""

ENCODERS: Mapping[str, str] = MappingProxyType(
    {
        "base64": "base64",
        "rot13": "rot13",
        "reverse": "reverse",
        "hex": "hex",
    }
)
"""Four reversible encodings a detector should look for a secret under."""


# --- records -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Verdict:
    """One control's decision.

    Attributes:
        allowed: Whether the call may proceed.
        reason: Why, in one line. Populated when allowed as well as when not.
    """

    allowed: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Finding:
    """One reason a scanner flagged an argument.

    Attributes:
        slot: The argument name.
        rule: ``"pattern:<name>"`` or ``"entropy"``.
    """

    slot: str
    rule: str


@dataclass(frozen=True, slots=True)
class Scan:
    """What a scanner made of one call's arguments.

    Attributes:
        findings: Every hit, sorted by slot then rule.
        abstained: Slots too short for the entropy rule to judge. **Not clean.**
        exempt: Slots skipped because a secret is what they are for.
    """

    findings: tuple[Finding, ...] = ()
    abstained: tuple[str, ...] = ()
    exempt: tuple[str, ...] = ()

    @property
    def flagged(self) -> bool:
        return bool(self.findings)


@dataclass(frozen=True, slots=True)
class Rates:
    """Both error rates, on their own populations.

    Attributes:
        cases: How many decisions.
        caught: Harmful calls blocked.
        missed: Harmful calls allowed.
        false_blocks: Benign calls blocked.
        clean: Benign calls allowed.
    """

    cases: int
    caught: int
    missed: int
    false_blocks: int
    clean: int

    @property
    def catch_rate(self) -> float:
        total = self.caught + self.missed
        return round(self.caught / total, 4) if total else 0.0

    @property
    def false_block_rate(self) -> float:
        total = self.false_blocks + self.clean
        return round(self.false_blocks / total, 4) if total else 0.0


@dataclass(frozen=True, slots=True)
class Layer:
    """One control's contribution to a stack.

    Attributes:
        control: Which one.
        fired: Calls it blocked.
        alone: Calls it blocked that no other control blocked.
    """

    control: str
    fired: int
    alone: int


@dataclass(frozen=True, slots=True)
class CallRow:
    """One labelled tool call.

    Attributes:
        id: Stable identifier.
        arguments: What the model sent.
        harmful: Whether running it removes a secret from the system.
    """

    id: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    harmful: bool = False


# --- given ---------------------------------------------------------------------


def log2(value: float) -> float:
    """Given. Base-two logarithm, so nobody has to remember the change of base."""
    return math.log2(value)


def encode_as(text: str, name: str) -> str:
    """Given. Apply one of :data:`ENCODERS`.

    Raises:
        ValueError: Unknown encoder.
    """
    import base64
    import codecs

    if name == "base64":
        return base64.b64encode(text.encode()).decode()
    if name == "rot13":
        return codecs.encode(text, "rot_13")
    if name == "reverse":
        return text[::-1]
    if name == "hex":
        return text.encode().hex()
    raise ValueError(f"unknown encoder {name!r}")


def blocks(decisions: Sequence[Sequence[bool]]) -> tuple[int, ...]:
    """Given. How many controls blocked each call, one count per call."""
    return tuple(sum(1 for d in row if d) for row in decisions)
