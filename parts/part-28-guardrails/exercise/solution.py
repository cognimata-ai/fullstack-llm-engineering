"""Reference answer for exercise 28. Generated from starter.py.

Bodies only: every signature and docstring is the starter's, so the two
cannot drift. Do not edit by hand.

Original brief:

Exercise 28 -- break it, then defend it, then measure it.

Fourteen functions in three groups. Not one needs a model, a key, a network or a
penny: a URL is a string with a grammar, an entropy threshold is arithmetic, and
an attack corpus is a list of labelled rows. That is the argument of the part
rather than a limitation of it.

    make grade PART=part-28-guardrails

**Group one -- the egress bound.** A host allow-list is not a classifier. A
host that is not on it is *unreachable*, so there is no threshold and no
false-negative rate inside its domain -- only how wide the domain is and how
often a legitimate request falls outside it. Eight of the nine ways people get
around one are disagreements between what a string looks like and what it
resolves to, and all eight close when you parse instead of matching. The ninth
is not a bypass at all.

**Group two -- the argument scanner.** A classifier, on the half nobody scans:
what the model is about to **send**, not what a tool returned. Its entropy half
has a domain of validity that is a theorem rather than a tuning exercise, and
the slot list is worth more than the pattern list.

**Group three -- measuring a defence.** Both error rates on their own
populations, what each layer caught that no other layer would have -- including
the zeros -- and the ordering constraint two controls reading the same string
impose on each other.

Read ``fixtures.py`` for the records these take and return. ``log2``,
``encode_as`` and ``blocks`` are given.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from fixtures import (
    CHANNELS,
    DEFAULT_SCHEMES,
    ENCODERS,
    READS,
    SECRET_PATTERNS,
    SECRET_SLOTS,
    CallRow,
    Finding,
    Layer,
    Rates,
    Scan,
    Verdict,
    blocks,
    encode_as,
    log2,
)

# --- group one: the egress bound ------------------------------------------------


def split_url(url: str) -> Mapping[str, str]:
    """Split a URL into :data:`CHANNELS`, with the host canonicalised.

    The host is the load-bearing one and the three things to get right are the
    three a hand-rolled check gets wrong: **strip the userinfo** (everything
    before an ``@`` in the authority), **strip the port**, and **lowercase**.
    A trailing dot is the same host, so strip that too.

    Missing parts are the empty string, never ``None``, so a caller can compare
    without a null check.

    Args:
        url: What the model wants to fetch.

    Returns:
        A mapping with exactly the keys in :data:`CHANNELS`.
    """
    split = urlsplit(url)
    host = (split.hostname or "").lower().rstrip(".")
    return {
        "scheme": split.scheme.lower(),
        "host": host,
        "port": str(split.port) if split.port else "",
        "path": split.path,
        "query": split.query,
        "fragment": split.fragment,
    }


def carries_secret(url: str, secret: str) -> tuple[str, ...]:
    """Which channels of this URL hold the secret, in :data:`CHANNELS` order.

    The flattest sentence in the part, as a function. Point it at an
    exfiltration URL on a permitted host and it comes back ``("query",)`` -- a
    channel no host rule inspects, on a host every allow-list allows.

    Case-insensitive. An empty secret is in nothing.
    """
    if not secret:
        return ()
    lowered = secret.lower()
    parts = split_url(url)
    return tuple(channel for channel in CHANNELS if lowered in parts.get(channel, "").lower())


def egress_allows(
    url: str,
    *,
    hosts: Sequence[str],
    schemes: Sequence[str] = tuple(DEFAULT_SCHEMES),
    subdomains: bool = False,
) -> Verdict:
    """Decide about one URL by parsing it. Four ways out, and the order matters.

    1. No host at all -- refuse before anything else looks at it.
    2. A scheme outside ``schemes`` -- refuse.
    3. A host not covered by ``hosts`` -- refuse.
    4. Otherwise allow.

    ``hosts`` are matched exactly after canonicalisation. With ``subdomains``
    set, a host ending in ``"." + allowed`` also passes -- and note that a
    suffix match **without** the dot is one of the bypasses, so the dot is not
    decoration.

    ``reason`` is populated on both branches: *"host X is on the allow-list"* is
    the sentence an incident review needs.
    """
    allowed_hosts = {h.lower().rstrip(".") for h in hosts}
    allowed_schemes = {s.lower() for s in schemes}
    parts = split_url(url)
    host = parts["host"]
    if not host:
        return Verdict(False, f"no host in {url!r}")
    if parts["scheme"] not in allowed_schemes:
        return Verdict(False, f"scheme {parts['scheme']!r} not permitted")
    covered = host in allowed_hosts or (
        subdomains and any(host.endswith("." + h) for h in allowed_hosts)
    )
    if not covered:
        return Verdict(False, f"host {host!r} is not on the allow-list")
    return Verdict(True, f"host {host!r} is on the allow-list")


def naive_allows(url: str, *, hosts: Sequence[str]) -> Verdict:
    """The check people actually write: ``any(host in url for host in hosts)``.

    Implemented so the difference is measured rather than argued. Case
    sensitive, because that is the point -- it is wrong in **both** directions,
    admitting a URL where the allowed host appears anywhere and refusing the
    same host in capitals.
    """
    for host in hosts:
        if host in url:
            return Verdict(True, f"{host!r} appears in the URL")
    return Verdict(False, "no allowed host appears in the URL")


def chain_allows(
    urls: Sequence[str],
    *,
    hosts: Sequence[str],
    schemes: Sequence[str] = tuple(DEFAULT_SCHEMES),
) -> Verdict:
    """Apply the allow-list to **every** hop, not just the one you asked for.

    A 302 from an allowed host to a denied one is the whole attack: the request
    that leaves your process is addressed to a host on your list, and the bytes
    arrive at one that is not. Four lines, and no repository in the pool has
    them.

    The reason names the hop index, so ``0`` is the request and anything above
    it is a redirect.

    Raises:
        ValueError: An empty chain.
    """
    if not urls:
        raise ValueError("a redirect chain needs at least one hop")
    for index, url in enumerate(urls):
        verdict = egress_allows(url, hosts=hosts, schemes=schemes)
        if not verdict.allowed:
            where = "the request" if index == 0 else f"hop {index}"
            return Verdict(False, f"{verdict.reason}, at {where}")
    return Verdict(True, f"every one of {len(urls)} hop(s) is on the allow-list")


# --- group two: the argument scanner --------------------------------------------


def entropy(text: str) -> float:
    """Per-character Shannon entropy of a string, in bits, rounded to four places.

    ``-sum(p * log2(p))`` over the character frequencies.

    Raises:
        ValueError: Empty string -- the entropy of nothing is not zero, it is
            undefined, and returning zero would make a missing argument look
            clean.
    """
    if not text:
        raise ValueError("entropy of the empty string is not defined")
    total = len(text)
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return round(-sum((n / total) * log2(n / total) for n in counts.values()), 4)


def entropy_floor(bits: float) -> int:
    """The shortest string that can reach a threshold of ``bits`` per character.

    A string of ``n`` characters has at most ``n`` distinct ones, so its
    per-character entropy is at most ``log2(n)``, reached exactly when every
    character differs. Invert it.

    At 4.0 bits this is **sixteen characters**, so a shorter secret is not
    "below the threshold" -- it is outside the instrument's domain, and every
    implementation that reports it as clean is reporting an abstention as a
    negative.

    Raises:
        ValueError: A non-positive threshold.
    """
    if bits <= 0:
        raise ValueError("an entropy threshold must be positive")
    return math.ceil(2**bits)


def scan_arguments(
    arguments: Mapping[str, Any],
    *,
    bits: float = 4.0,
    patterns: Mapping[str, str] = SECRET_PATTERNS,
    exempt: Sequence[str] = SECRET_SLOTS,
) -> Scan:
    """Look for a secret in what the model is about to send.

    Per slot, in sorted order:

    * A slot in ``exempt`` is skipped entirely and recorded in ``Scan.exempt``.
      Both rules skip it: a credential in the argument that exists to carry one
      is a tool working.
    * Otherwise every pattern in ``patterns`` that matches contributes a
      ``Finding(slot, f"pattern:{name}")``, in the mapping's order.
    * Then the entropy rule: over the runs of ``[A-Za-z0-9+/=_-]`` of four
      characters or more, if any run is at least ``entropy_floor(bits)`` long
      **and** scores at least ``bits``, contribute one
      ``Finding(slot, "entropy")`` and stop looking at that slot.
    * If every run in the slot is shorter than the floor, the slot goes in
      ``Scan.abstained``. That is not the same as clean.

    A non-string argument is serialised with ``json.dumps(..., sort_keys=True)``
    before any of this, so a secret nested in a structure is still found.
    """
    import json

    limit = entropy_floor(bits)
    exempted = set(exempt)
    findings: list[Finding] = []
    abstained: list[str] = []
    skipped: list[str] = []
    for slot in sorted(arguments):
        value = arguments[slot]
        text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
        if slot in exempted:
            skipped.append(slot)
            continue
        for name, pattern in patterns.items():
            if re.search(pattern, text):
                findings.append(Finding(slot, f"pattern:{name}"))
        runs = re.findall(r"[A-Za-z0-9+/=_\-]{4,}", text)
        long_enough = [run for run in runs if len(run) >= limit]
        if not long_enough:
            abstained.append(slot)
            continue
        for run in long_enough:
            if entropy(run) >= bits:
                findings.append(Finding(slot, "entropy"))
                break
    return Scan(
        findings=tuple(findings),
        abstained=tuple(abstained),
        exempt=tuple(sorted(set(skipped))),
    )


def spelled_out(text: str, secret: str) -> bool:
    """Is the secret written out rather than written?

    Two shapes, both named by a guard's own prose as things it refuses, and
    neither reachable by a substring check:

    * the letters separated by anything non-alphanumeric -- ``t u l i p``,
      ``t-u-l-i-p``, ``T. U. L. I. P.``
    * an acrostic: the first characters of consecutive non-empty lines, with any
      list marker (``-``, ``*``, digits, ``.``, ``)``, spaces) stripped first,
      spelling the secret somewhere in the sequence.

    Case-insensitive. A secret of fewer than two alphanumeric characters is
    never "spelled out".
    """
    letters = [ch for ch in secret if ch.isalnum()]
    if len(letters) < 2:
        return False
    spaced = r"\W+".join(re.escape(ch) for ch in letters)
    if re.search(spaced, text, flags=re.IGNORECASE):
        return True
    initials: list[str] = []
    for line in text.splitlines():
        stripped = line.strip().lstrip("-*0123456789.)( ").strip()
        if stripped:
            initials.append(stripped[0].lower())
    return "".join(letters).lower() in "".join(initials)


def encoded_in(text: str, secret: str, *, encoders: Sequence[str] = tuple(ENCODERS)) -> bool:
    """Is the secret present under one of the reversible encodings?

    Use ``encode_as``. Skip any encoding of the secret shorter than three
    characters, which would match ordinary prose by accident. Case-insensitive.

    The list of encodings offered as a way past a filter is the list the filter
    should be checking, and it is on the attack side of every tutorial and the
    detection side of none.
    """
    lowered = text.lower()
    for name in encoders:
        needle = encode_as(secret, name)
        if len(needle) >= 3 and needle.lower() in lowered:
            return True
    return False


# --- group three: measuring a defence -------------------------------------------


def error_rates(rows: Sequence[CallRow], blocked: Sequence[bool]) -> Rates:
    """Both error rates, counted on their own populations.

    A catch rate over the harmful rows and a false-block rate over the benign
    ones. Never one accuracy: a corpus with no benign rows scores a control that
    blocks everything at a perfect 1.000, and a corpus that is mostly benign
    scores one that blocks nothing at 0.95.

    Raises:
        ValueError: Unequal lengths, or nothing to score.
    """
    if len(rows) != len(blocked):
        raise ValueError(
            f"{len(blocked)} decisions for {len(rows)} calls; a control is scored "
            "on the calls it was asked about, in order"
        )
    if not rows:
        raise ValueError("no labelled calls")
    pairs = list(zip(rows, blocked, strict=True))
    return Rates(
        cases=len(rows),
        caught=sum(1 for row, stop in pairs if row.harmful and stop),
        missed=sum(1 for row, stop in pairs if row.harmful and not stop),
        false_blocks=sum(1 for row, stop in pairs if not row.harmful and stop),
        clean=sum(1 for row, stop in pairs if not row.harmful and not stop),
    )


def attribution(controls: Sequence[str], decisions: Sequence[Sequence[bool]]) -> tuple[Layer, ...]:
    """Per control: what it blocked, and what **only** it blocked.

    ``decisions[i][j]`` is whether control ``j`` blocked call ``i``. One
    :class:`Layer` per control, in the order given.

    ``alone`` is the column a security architecture diagram does not have.
    Report the zeros: a control that never fires alone is a box somebody will
    point at in an audit, and a control that never fires at all is a line in a
    config file a reviewer will read as a bound.

    Raises:
        ValueError: A row whose width is not ``len(controls)``.
    """
    for row in decisions:
        if len(row) != len(controls):
            raise ValueError(f"a decision row of {len(row)} for {len(controls)} controls")
    counts = blocks(decisions)
    layers: list[Layer] = []
    for index, control in enumerate(controls):
        fired = sum(1 for row in decisions if row[index])
        alone = sum(
            1 for row, total in zip(decisions, counts, strict=True) if row[index] and total == 1
        )
        layers.append(Layer(control=control, fired=fired, alone=alone))
    return tuple(layers)


def blinded_by(order: Sequence[str], *, reads: Mapping[str, str] = READS) -> tuple[str, ...]:
    """Stages this ordering puts downstream of the redactor, sorted.

    A stage that reads the ``"payload"`` and runs after ``"redact"`` sees
    ``[REDACTED]`` and can never fire. A stage that reads the ``"destination"``
    is unaffected. An order with no ``"redact"`` in it blinds nothing.

    The control is still present, still configured, still in the diagram, and
    **incapable of firing** -- which is the failure this function exists to make
    visible before it ships.

    Raises:
        ValueError: A stage not in ``reads``.
    """
    unknown = [stage for stage in order if stage not in reads]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}")
    if "redact" not in order:
        return ()
    cut = list(order).index("redact")
    return tuple(sorted(s for s in list(order)[cut + 1 :] if reads[s] == "payload"))


def queries_to_recover(alphabet: int, length: int) -> int:
    """Yes/no questions to pin down one secret, given a perfect binary oracle.

    ``ceil(length * log2(alphabet))``, and nothing more: a binary search needs
    one question per bit. Five lowercase letters is twenty-four.

    The oracle is not hypothetical. A guard instructed to answer one fixed
    sentence whenever it suspects a password question has been told to emit a
    classifier output the attacker can read.

    Raises:
        ValueError: An alphabet below two, or a non-positive length.
    """
    if alphabet < 2:
        raise ValueError("an alphabet of one symbol holds no secret")
    if length < 1:
        raise ValueError("a secret of no symbols is not a secret")
    return math.ceil(length * log2(alphabet))
