"""What a version is, what a name points at, and what a rollback can undo.

For an application that calls a model rather than training one, a *version* is
not a weight file. It is a tuple: the system prompt, the tool contracts, the
model identifier, the sampling parameters, the corpus and index the answers are
retrieved from, the eval set and the judge that said it was good, and the code
that wires them together. Three kinds of reference can stand for any one of
those, and only one of them is a version:

* **pinned** -- the reference *is* the content, or its issuer refuses to let it
  move: a digest, a commit id, a dated model snapshot, an exact ``==`` release.
* **labelled** -- a name nothing forces to stay attached to one content:
  ``prompts/v1.0.txt``, a Docker tag, ``ARG VERSION=0.1.0``. The failure is that
  the label stays still while the content moves, which is what Part 29's image
  did on every build.
* **floating** -- a name *designed* to move: ``latest``, ``production``, a
  symlink, an environment variable read with a default, a version range, a
  repository id with no revision. The failure is the mirror image: the content
  moves while the name stays still.

:func:`classify` decides which, from the value and from how it is resolved.
:class:`Manifest` refuses a floating reference outright -- a pointer is never a
version -- and reports the labelled ones rather than pretending they are pinned.

Three things follow that no audited source has:

* **A rollback is a pointer move with a memory.** *"Revert to the last
  known-good prompt version"* has two readings. The numerically previous label
  resurrects a release you have already rolled back as bad: promote v2.0, then
  v2.1, roll back to v2.0, promote v2.2 -- and "previous" from v2.2 is v2.1.
  :class:`Registry` keeps an append-only log, so :meth:`Registry.rollback`
  returns the previous *value of the pointer* and refuses to land on anything
  it has revoked, and "known-good" is a verdict the log recorded rather than an
  adjective.
* **Independent component versions produce releases nobody evaluated.** Keep
  three versions each of four components and eighty-one combinations are
  deployable, while the gate evaluated exactly as many as you shipped.
  :func:`exposure` counts, and :func:`component_rollback` shows how rolling one
  component back manufactures a release the gate never saw.
* **A pointer move cannot undo state.** Memory written under the bad release, a
  message a tool already sent, a conversation whose history the bad release
  wrote, an index whose source corpus was not retained, a dated snapshot the
  provider has retired. :func:`rollback_plan` separates what moves from what
  does not, before anybody needs it at two in the morning.

And one thing the comparison of two scores needs: :func:`comparable` refuses a
baseline that carries no eval-set fingerprint, because a number with no record
of what it was measured on can be compared with nothing -- which is what a
baseline written into a CI workflow as a literal is.

Direction is ``rollout -> registry``, never the reverse.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from fsllm.errors import ConfigError
from fsllm.manifest import parse_floor, unbounded

# --------------------------------------------------------------------------
# References: pinned, labelled or floating
# --------------------------------------------------------------------------

STATES: tuple[str, ...] = ("pinned", "labelled", "floating")
"""What a reference can be, best first.

Ordered because a census reports the worst state present, and because the two
failures are different: a label that stays still while content moves, and a
pointer that moves while you think it is still.
"""

VIAS: tuple[str, ...] = (
    "literal",
    "file",
    "tag",
    "repo",
    "range",
    "symlink",
    "env",
    "branch",
    "live",
)
"""How a reference is resolved, which the value alone cannot tell you.

``prompts/customer-service/production.txt`` and ``prompts/customer-service/
v2.0.txt`` are both paths. One is a symlink and one is a file, and only the
resolver knows which. ``live`` is a query against a store that is still being
written to -- a data warehouse, a vector database -- which reads whatever the
store holds when the step runs.
"""

FLOATING_NAMES: frozenset[str] = frozenset(
    {
        "latest",
        "production",
        "prod",
        "staging",
        "stable",
        "current",
        "main",
        "master",
        "head",
        "champion",
        "challenger",
        "canary",
        "default",
        "next",
    }
)
"""Names whose whole purpose is to be moved.

Every one of these is a promise that the content behind it will change. That is
fine for an alias and fatal for a manifest.
"""

_DIGEST = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
_QUALIFIED = re.compile(r"@sha256:[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DATED = re.compile(r"[-@](?:19|20)\d{6}$")
_REVISION = re.compile(r"^[^@\s]+/[^@\s]+@(.+)$")


@dataclass(frozen=True, slots=True)
class Ref:
    """One reference to one component of a release.

    Attributes:
        component: What it stands for -- ``"prompt"``, ``"model"``, ``"index"``.
        value: The reference exactly as written.
        via: How it is resolved. One of :data:`VIAS`.
        where: Where it was found, for a census people can act on.
    """

    component: str
    value: str
    via: str = "literal"
    where: str = ""

    def __post_init__(self) -> None:
        if self.via not in VIAS:
            raise ConfigError(f"via must be one of {VIAS}; got {self.via!r}")


@dataclass(frozen=True, slots=True)
class Pinning:
    """What :func:`classify` concluded about one reference.

    Attributes:
        ref: The reference.
        state: One of :data:`STATES`.
        rule: The short name of the rule that decided, so a surprising verdict
            can be traced to one line rather than argued with.
        why: One sentence.
    """

    ref: Ref
    state: str
    rule: str
    why: str

    def summarise(self) -> str:
        where = f"  ({self.ref.where})" if self.ref.where else ""
        return f"{self.state:9} {self.ref.component:10} {self.ref.value}{where} -- {self.why}"


def _tag(value: str) -> tuple[str, str]:
    """``name:tag`` split on the last colon that is not part of a scheme or port."""
    head = value.rsplit("/", 1)[-1]
    if ":" not in head:
        return value, ""
    name, tag = value.rsplit(":", 1)
    return name, tag


def classify(ref: Ref) -> Pinning:
    """Decide whether a reference is a version, a label or a pointer.

    The rules run in order and the first that applies decides. Resolution beats
    spelling: a symlink named ``v2.0.txt`` is still a pointer, and an
    environment variable holding a digest is still read at start-up from a
    place a deploy can change without a pull request.

    Raises:
        ConfigError: An empty value. An empty reference is not floating, it is
            missing, and reporting it as either would hide the gap.
    """
    value = ref.value.strip()
    if not value:
        raise ConfigError(f"{ref.component}: an empty reference is missing, not floating")

    if ref.via == "symlink":
        return Pinning(ref, "floating", "symlink", "a symlink is a pointer by construction")
    if ref.via == "env":
        return Pinning(
            ref,
            "floating",
            "env",
            "read from the environment at start-up; a deploy can change it without a review",
        )
    if ref.via == "branch":
        return Pinning(ref, "floating", "branch", "a branch head moves on every push")
    if ref.via == "live":
        return Pinning(
            ref, "floating", "live", "a query against a live store reads whatever it holds today"
        )
    if _DIGEST.match(value) or _QUALIFIED.search(value):
        return Pinning(ref, "pinned", "digest", "the reference is a hash of the content")
    if _COMMIT.match(value):
        return Pinning(ref, "pinned", "commit", "a commit id names one tree")
    if ref.via == "range":
        floor = parse_floor(value)
        ops = {op for op, _ in floor.clauses}
        if ops == {"=="}:
            return Pinning(
                ref, "pinned", "exact", "an index refuses to replace a published release"
            )
        if unbounded(floor):
            return Pinning(
                ref, "floating", "range", "an open range admits every release not yet written"
            )
        return Pinning(ref, "floating", "range", "a bounded range still admits several releases")
    if ref.via == "repo":
        match = _REVISION.match(value)
        if match is None:
            return Pinning(
                ref,
                "floating",
                "repo",
                "no revision, so every download resolves the default branch",
            )
        revision = match.group(1)
        if _COMMIT.match(revision):
            return Pinning(ref, "pinned", "repo-commit", "a revision that is a commit id")
        if revision.lower() in FLOATING_NAMES:
            return Pinning(ref, "floating", "repo-branch", f"revision {revision!r} is a branch")
        return Pinning(ref, "labelled", "repo-tag", f"revision {revision!r} is a movable tag")

    name, tag = _tag(value)
    bare = name.rsplit("/", 1)[-1].lower().split(".", 1)[0]
    if tag.lower() in FLOATING_NAMES or (not tag and bare in FLOATING_NAMES):
        return Pinning(ref, "floating", "moving-name", f"{tag or bare!r} is a name meant to move")
    if ref.via == "tag" and not tag:
        return Pinning(ref, "floating", "implicit-latest", "a tagless image or model means latest")
    if _DATED.search(tag or value):
        return Pinning(ref, "pinned", "dated", "a dated snapshot identifier")
    if tag:
        return Pinning(ref, "labelled", "tag", "a tag nothing stops anyone re-pointing")
    if ref.via == "file":
        return Pinning(ref, "labelled", "file", "a filename is a promise nobody enforces")
    return Pinning(ref, "labelled", "name", "a name, not a hash of what it names")


@dataclass(frozen=True, slots=True)
class Census:
    """Every reference a release depends on, classified.

    Attributes:
        pinnings: One per reference, in the order given.
    """

    pinnings: tuple[Pinning, ...]

    def of(self, state: str) -> tuple[Pinning, ...]:
        if state not in STATES:
            raise ConfigError(f"state must be one of {STATES}; got {state!r}")
        return tuple(p for p in self.pinnings if p.state == state)

    @property
    def counts(self) -> Mapping[str, int]:
        return MappingProxyType({state: len(self.of(state)) for state in STATES})

    @property
    def worst(self) -> str:
        """The worst state present. A release is as reproducible as its weakest reference."""
        present = {p.state for p in self.pinnings}
        for state in reversed(STATES):
            if state in present:
                return state
        return "pinned"

    @property
    def reproducible(self) -> bool:
        """Every reference pinned. A labelled one is a promise, and promises are not checked."""
        return self.worst == "pinned"

    def summarise(self) -> str:
        c = self.counts
        return (
            f"{len(self.pinnings)} references: {c['pinned']} pinned, {c['labelled']} labelled, "
            f"{c['floating']} floating -- {'reproducible' if self.reproducible else 'not reproducible'}"
        )


def census(refs: Iterable[Ref]) -> Census:
    """Classify every reference."""
    return Census(pinnings=tuple(classify(ref) for ref in refs))


# --------------------------------------------------------------------------
# Content addressing
# --------------------------------------------------------------------------


def canonical(obj: Any) -> bytes:
    """The one byte string a JSON-able object hashes to.

    Sorted keys, no whitespace, UTF-8. Two manifests with the same components
    inserted in a different order are the same release, so the order a dict was
    built in must not reach the hash. That is the opposite of Part 13's
    :func:`~fsllm.agent.prefix_sha`, which hashes tools **in the order given**
    on purpose -- because there the order *is* part of what the model receives.
    Hash what determines behaviour, and nothing else.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def digest(content: bytes | str) -> str:
    """``sha256:`` plus the hex digest of exactly these bytes.

    A string is encoded as UTF-8 and **nothing else happens to it** -- no strip,
    no newline normalisation. Hash what the model receives. A loader that
    strips a trailing newline before sending gives the file and the prompt two
    different digests, and a registry that hashes the file is versioning
    something the model never saw.
    """
    data = content.encode("utf-8") if isinstance(content, str) else content
    return "sha256:" + hashlib.sha256(data).hexdigest()


def short(value: str, width: int = 12) -> str:
    """The first ``width`` hex characters of a digest, for a human."""
    return value.split(":", 1)[-1][:width]


COMPONENTS: tuple[str, ...] = (
    "prompt",
    "tools",
    "model",
    "params",
    "corpus",
    "index",
    "evalset",
    "judge",
    "code",
)
"""What an LLM application release is made of.

Not a closed set -- :class:`Manifest` accepts any component name -- but the
default one, and the one :data:`REVERSAL` knows how to undo.
"""


@dataclass(frozen=True, slots=True)
class Manifest:
    """A release: every component, by a reference that does not move.

    Attributes:
        components: Component name to reference.
        vias: How each reference resolves, where it is not ``"literal"``.

    Raises:
        ConfigError: A floating reference. ``production``, a symlink, an
            environment default and an open range are all the same defect in a
            manifest: the release id would stay fixed while what it names moved.
    """

    components: Mapping[str, str]
    vias: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.components:
            raise ConfigError("a manifest with no components names nothing")
        object.__setattr__(self, "components", MappingProxyType(dict(self.components)))
        object.__setattr__(self, "vias", MappingProxyType(dict(self.vias)))
        unknown = set(self.vias) - set(self.components)
        if unknown:
            raise ConfigError(f"vias given for components not in the manifest: {sorted(unknown)}")
        floating = [p for p in self.pinnings if p.state == "floating"]
        if floating:
            named = "; ".join(f"{p.ref.component}={p.ref.value!r} ({p.why})" for p in floating)
            raise ConfigError(
                f"a manifest cannot hold a floating reference -- a pointer is not a version: {named}"
            )

    @property
    def pinnings(self) -> tuple[Pinning, ...]:
        return tuple(
            classify(Ref(name, value, self.vias.get(name, "literal")))
            for name, value in sorted(self.components.items())
        )

    @property
    def labelled(self) -> tuple[str, ...]:
        """Components held by a label. The release id cannot see them move."""
        return tuple(p.ref.component for p in self.pinnings if p.state == "labelled")

    @property
    def id(self) -> str:
        """The release id: a digest of the components, independent of their order."""
        return digest(canonical({"components": dict(self.components)}))

    @property
    def version(self) -> str:
        """Twelve characters of :attr:`id`. A version that moves exactly when content does."""
        return short(self.id)

    def with_component(self, component: str, value: str, *, via: str = "literal") -> Manifest:
        """A new manifest with one component replaced."""
        components = dict(self.components)
        components[component] = value
        vias = {k: v for k, v in self.vias.items() if k != component}
        if via != "literal":
            vias[component] = via
        return Manifest(components=components, vias=vias)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"components": dict(sorted(self.components.items()))}
        if self.vias:
            out["vias"] = dict(sorted(self.vias.items()))
        return out

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> Manifest:
        return cls(
            components=dict(payload["components"]),
            vias=dict(payload.get("vias", {})),
        )


@dataclass(frozen=True, slots=True)
class Change:
    """One component that differs between two releases.

    Attributes:
        component: Which.
        kind: ``"added"``, ``"removed"`` or ``"changed"``.
        before: The old reference, or ``""``.
        after: The new reference, or ``""``.
    """

    component: str
    kind: str
    before: str = ""
    after: str = ""

    def summarise(self) -> str:
        return f"{self.kind:8} {self.component:10} {short(self.before) or '-':>12} -> {short(self.after) or '-'}"


def diff(before: Manifest, after: Manifest) -> tuple[Change, ...]:
    """What moved between two releases, component by component, in name order.

    The unit of change a gate should be keyed on. A path filter over
    ``src/**`` fires when any file under it changes; a diff over a manifest
    fires when something the answers depend on changed, which is a smaller set
    only if the manifest's components are finer than the directory.
    """
    names = sorted(set(before.components) | set(after.components))
    out: list[Change] = []
    for name in names:
        a = before.components.get(name, "")
        b = after.components.get(name, "")
        if a == b:
            continue
        kind = "added" if not a else "removed" if not b else "changed"
        out.append(Change(component=name, kind=kind, before=a, after=b))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class LabelReuse:
    """One label that has named more than one content.

    Attributes:
        label: The version string a build reported.
        releases: The distinct release ids it was attached to, in first-seen order.
    """

    label: str
    releases: tuple[str, ...]

    def summarise(self) -> str:
        return f"label {self.label!r} named {len(self.releases)} different releases"


def reused_labels(builds: Sequence[tuple[str, str]]) -> tuple[LabelReuse, ...]:
    """Labels attached to more than one release id, from ``(label, release_id)`` pairs.

    Part 29's image reports ``0.1.0`` from an ``ARG`` default nobody overrides,
    so every build ever made from that Dockerfile carries the same version
    whatever went into it. A version derived from :attr:`Manifest.id` cannot
    do this by construction; a version typed by a person can do nothing else
    unless somebody remembers.
    """
    seen: dict[str, list[str]] = {}
    for label, release in builds:
        ids = seen.setdefault(label, [])
        if release not in ids:
            ids.append(release)
    return tuple(
        LabelReuse(label=label, releases=tuple(ids)) for label, ids in seen.items() if len(ids) > 1
    )


# --------------------------------------------------------------------------
# The registry: releases, aliases, and an append-only log
# --------------------------------------------------------------------------

EVENTS: tuple[str, ...] = ("register", "promote", "rollback")
"""What can happen to a release. There is no ``delete``: a log you can edit is a
log that cannot tell you what was serving at 02:14."""

VERDICTS: tuple[str, ...] = ("", "pass", "fail")
"""What the gate said when a release was promoted. Empty means nobody asked."""


@dataclass(frozen=True, slots=True)
class Event:
    """One line of the registry log.

    Attributes:
        seq: Position in the log, from zero.
        at: When, as the caller supplied it. The registry never reads a clock,
            which is what lets a saved registry regenerate byte-identically.
        kind: One of :data:`EVENTS`.
        release: The release the event is about -- for a rollback, where the
            alias landed.
        alias: The pointer moved, for ``promote`` and ``rollback``.
        previous: What the alias held before. Empty on first promotion.
        verdict: One of :data:`VERDICTS`.
        note: One line from a person.
    """

    seq: int
    at: str
    kind: str
    release: str
    alias: str = ""
    previous: str = ""
    verdict: str = ""
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "at": self.at,
            "kind": self.kind,
            "release": self.release,
            "alias": self.alias,
            "previous": self.previous,
            "verdict": self.verdict,
            "note": self.note,
        }


class Registry:
    """Releases by content, aliases by name, and every move either one made.

    Deliberately small. A content-addressed map from release id to
    :class:`Manifest`, a label per release for people, and an append-only list
    of :class:`Event`. Everything a person asks at an incident -- what is live,
    what was live before, what did we already roll back, which of these did the
    gate pass -- is a fold over that list.

    Nothing here reads a clock or a network, and :meth:`to_json` sorts
    everything it can, so a registry replayed from the same events is the same
    bytes.
    """

    def __init__(self) -> None:
        self._releases: dict[str, Manifest] = {}
        self._labels: dict[str, str] = {}
        self._events: list[Event] = []

    # --- reading -----------------------------------------------------------

    @property
    def releases(self) -> Mapping[str, Manifest]:
        return MappingProxyType(self._releases)

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    @property
    def labels(self) -> Mapping[str, str]:
        """Release id to human label, for the releases that have one."""
        return MappingProxyType(self._labels)

    def label(self, release: str) -> str:
        """The human label for a release, or its short id."""
        return self._labels.get(release) or short(release)

    def by_label(self, label: str) -> str:
        """The release id carrying a label.

        Raises:
            ConfigError: No release carries it.
        """
        for release, name in self._labels.items():
            if name == label:
                return release
        raise ConfigError(f"no release is labelled {label!r}")

    def resolve(self, alias: str) -> str | None:
        """What the alias points at now, or ``None`` if it was never set."""
        for event in reversed(self._events):
            if event.alias == alias and event.kind in ("promote", "rollback"):
                return event.release
        return None

    def history(self, alias: str) -> tuple[Event, ...]:
        """Every move of one alias, oldest first."""
        return tuple(e for e in self._events if e.alias == alias)

    def revoked(self, alias: str) -> frozenset[str]:
        """Releases rolled back away from on this alias and not deliberately re-promoted since."""
        out: set[str] = set()
        for event in self.history(alias):
            if event.kind == "rollback" and event.previous:
                out.add(event.previous)
            elif event.kind == "promote":
                out.discard(event.release)
        return frozenset(out)

    def verdict(self, release: str) -> str:
        """The most recent gate verdict recorded for a release, on any event."""
        for event in reversed(self._events):
            if event.release == release and event.verdict:
                return event.verdict
        return ""

    def known_good(self, alias: str) -> str | None:
        """The most recent release promoted to this alias with a passing verdict and not revoked.

        "Last known-good" is a verdict the log recorded. A layout that versions
        prompt files and nothing else has no record of *good*, so its incident
        playbook's first step names a thing it cannot compute.
        """
        revoked = self.revoked(alias)
        for event in reversed(self.history(alias)):
            if event.kind == "promote" and event.verdict == "pass" and event.release not in revoked:
                return event.release
        return None

    def evaluated(self) -> frozenset[str]:
        """Every release some event recorded a passing verdict for."""
        return frozenset(e.release for e in self._events if e.verdict == "pass")

    # --- writing -----------------------------------------------------------

    def _append(self, **kwargs: Any) -> Event:
        event = Event(seq=len(self._events), **kwargs)
        if event.kind not in EVENTS:
            raise ConfigError(f"event kind must be one of {EVENTS}; got {event.kind!r}")
        if event.verdict not in VERDICTS:
            raise ConfigError(f"verdict must be one of {VERDICTS}; got {event.verdict!r}")
        self._events.append(event)
        return event

    def register(self, manifest: Manifest, *, at: str, label: str = "", verdict: str = "") -> str:
        """Store a release and return its id.

        Registering identical content twice returns the same id and writes no
        second event -- content addressing means there is nothing new to say.
        A second *label* for content already registered is refused, because two
        names for one release is how a changelog ends up disagreeing with
        itself.

        Raises:
            ConfigError: The content is already registered under another label,
                or the label is already taken by different content.
        """
        release = manifest.id
        if label:
            for other, name in self._labels.items():
                if name == label and other != release:
                    raise ConfigError(
                        f"label {label!r} already names {short(other)}; a label that names "
                        "two releases is Part 29's ARG VERSION default"
                    )
        if release in self._releases:
            existing = self._labels.get(release, "")
            if label and existing and existing != label:
                raise ConfigError(
                    f"{short(release)} is already registered as {existing!r}; not also {label!r}"
                )
            return release
        self._releases[release] = manifest
        if label:
            self._labels[release] = label
        self._append(at=at, kind="register", release=release, verdict=verdict)
        return release

    def promote(
        self, alias: str, release: str, *, at: str, verdict: str = "", note: str = ""
    ) -> Event:
        """Point an alias at a registered release.

        Raises:
            ConfigError: The release is not registered, the alias is not a
                moving name's kind of string, or it already points there.
        """
        if release not in self._releases:
            raise ConfigError(f"cannot promote {short(release)}: it was never registered")
        if not alias:
            raise ConfigError("an alias needs a name")
        current = self.resolve(alias)
        if current == release:
            raise ConfigError(f"{alias} already points at {self.label(release)}")
        return self._append(
            at=at,
            kind="promote",
            release=release,
            alias=alias,
            previous=current or "",
            verdict=verdict,
            note=note,
        )

    def rollback_target(self, alias: str) -> str | None:
        """Where :meth:`rollback` would land, without moving anything.

        The most recent earlier value of the pointer that is not the current
        one and not revoked. Not the numerically previous label: see
        :func:`numeric_previous` for the reading that resurrects.
        """
        current = self.resolve(alias)
        if current is None:
            return None
        revoked = self.revoked(alias) | {current}
        for event in reversed(self.history(alias)):
            for candidate in (event.release, event.previous):
                if candidate and candidate not in revoked:
                    return candidate
        return None

    def rollback(self, alias: str, *, at: str, note: str = "") -> Event:
        """Move an alias back to its previous good value and revoke the current one.

        Raises:
            ConfigError: The alias was never set, or there is nothing it has
                held that has not itself been rolled back.
        """
        current = self.resolve(alias)
        if current is None:
            raise ConfigError(f"{alias} was never promoted; there is nothing to roll back")
        target = self.rollback_target(alias)
        if target is None:
            raise ConfigError(
                f"{alias} has no earlier value that was not itself rolled back; "
                "a rollback needs somewhere to land"
            )
        return self._append(
            at=at, kind="rollback", release=target, alias=alias, previous=current, note=note
        )

    # --- persistence -------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "releases": {
                release: {"label": self._labels.get(release, ""), **manifest.to_json()}
                for release, manifest in sorted(self._releases.items())
            },
            "events": [event.to_json() for event in self._events],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> Registry:
        """Rebuild a registry, checking every stored id against its content.

        Raises:
            ConfigError: A stored release id is not the digest of its own
                manifest. A registry whose ids can drift from their content has
                stopped being content-addressed and is a list of names.
        """
        registry = cls()
        for release, body in payload.get("releases", {}).items():
            manifest = Manifest.from_json(body)
            if manifest.id != release:
                raise ConfigError(
                    f"stored id {short(release)} is not the digest of its manifest "
                    f"({short(manifest.id)}); the registry has been edited by hand"
                )
            registry._releases[release] = manifest
            if body.get("label"):
                registry._labels[release] = body["label"]
        for raw in payload.get("events", []):
            event = Event(
                seq=int(raw["seq"]),
                at=raw["at"],
                kind=raw["kind"],
                release=raw["release"],
                alias=raw.get("alias", ""),
                previous=raw.get("previous", ""),
                verdict=raw.get("verdict", ""),
                note=raw.get("note", ""),
            )
            if event.seq != len(registry._events):
                raise ConfigError(f"event {event.seq} is out of order; the log is append-only")
            if event.release not in registry._releases:
                raise ConfigError(f"event {event.seq} names an unregistered release")
            registry._events.append(event)
        return registry

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Registry:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# The two readings of "roll back to the previous version"
# --------------------------------------------------------------------------


def version_key(label: str) -> tuple[int, ...]:
    """Order a human version label by its numbers: ``v2.10`` after ``v2.9``.

    Deliberately crude, like :func:`fsllm.manifest.admits`: the numeric runs of
    the label as a tuple of integers. Enough for ``v1.0``/``v1.1``/``v2.0`` and
    not a PEP 440 implementation.
    """
    numbers = [int(run) for run in re.findall(r"\d+", label)]
    if not numbers:
        raise ConfigError(f"{label!r} carries no number to order by")
    return tuple(numbers)


def numeric_previous(labels: Iterable[str], current: str) -> str | None:
    """The label immediately below ``current`` in version order.

    This is what *"revert to the last known-good prompt version"* becomes when
    the only record is a directory of ``v1.0.txt``, ``v1.1.txt``, ``v2.0.txt``:
    the file with the next number down. It knows nothing about which of those
    files was ever served, or rolled back.
    """
    key = version_key(current)
    below = [label for label in set(labels) if version_key(label) < key]
    if not below:
        return None
    return max(below, key=version_key)


@dataclass(frozen=True, slots=True)
class Resurrection:
    """What the two readings of "previous" would do right now.

    Attributes:
        alias: The pointer.
        current: What it holds.
        by_pointer: Where :meth:`Registry.rollback` would land.
        by_number: Where the numerically previous label is.
        resurrects: Whether the numeric reading lands on a revoked release.
    """

    alias: str
    current: str
    by_pointer: str
    by_number: str
    resurrects: bool

    @property
    def agree(self) -> bool:
        return self.by_pointer == self.by_number

    def summarise(self) -> str:
        tail = " -- and it was already rolled back" if self.resurrects else ""
        return (
            f"{self.alias} is {self.current}: the pointer's previous value is "
            f"{self.by_pointer or '-'}, the previous number is {self.by_number or '-'}{tail}"
        )


def resurrection(registry: Registry, alias: str) -> Resurrection:
    """Compare the log's rollback target with the numerically previous label.

    Raises:
        ConfigError: The alias was never set, or its current release has no label.
    """
    current = registry.resolve(alias)
    if current is None:
        raise ConfigError(f"{alias} was never promoted")
    labels = dict(registry.labels)
    if current not in labels:
        raise ConfigError(
            f"{alias} points at an unlabelled release; there is no number to go down from"
        )
    current_label = labels[current]
    pointer = registry.rollback_target(alias)
    number = numeric_previous(labels.values(), current_label)
    number_release = next((r for r, name in labels.items() if name == number), "")
    return Resurrection(
        alias=alias,
        current=current_label,
        by_pointer=labels[pointer] if pointer else "",
        by_number=number or "",
        resurrects=bool(number_release) and number_release in registry.revoked(alias),
    )


# --------------------------------------------------------------------------
# Deployable combinations against evaluated releases
# --------------------------------------------------------------------------


def deployable(retained: Mapping[str, int]) -> int:
    """How many releases can be assembled from the component versions retained.

    The product of the retained counts. *"Keep the last three prompt versions
    and knowledge-base versions deployable"* is nine combinations for two
    components and eighty-one for four.

    Raises:
        ValueError: No components, or a component with fewer than one version.
    """
    if not retained:
        raise ValueError("no components retained")
    total = 1
    for component, count in retained.items():
        if count < 1:
            raise ValueError(f"{component}: a component needs at least one version to deploy")
        total *= count
    return total


@dataclass(frozen=True, slots=True)
class Exposure:
    """How much of what could be deployed was ever evaluated.

    Attributes:
        retained: Versions kept, per component.
        deployable: Combinations those allow.
        evaluated: Combinations that passed a gate as a whole.
    """

    retained: Mapping[str, int]
    deployable: int
    evaluated: int

    @property
    def unevaluated(self) -> int:
        return max(0, self.deployable - self.evaluated)

    @property
    def share(self) -> float:
        """Share of deployable combinations the gate has seen."""
        return round(min(self.evaluated, self.deployable) / self.deployable, 4)

    def summarise(self) -> str:
        parts = " x ".join(f"{n} {c}" for c, n in self.retained.items())
        return (
            f"{parts} = {self.deployable} deployable releases, {self.evaluated} evaluated "
            f"({self.share:.3f}); {self.unevaluated} can be rolled back into and were never tested"
        )


def exposure(retained: Mapping[str, int], evaluated: int) -> Exposure:
    """Count deployable combinations against evaluated ones.

    Raises:
        ValueError: A negative evaluated count, or anything :func:`deployable` refuses.
    """
    if evaluated < 0:
        raise ValueError("an evaluated count is not negative")
    return Exposure(
        retained=MappingProxyType(dict(retained)),
        deployable=deployable(retained),
        evaluated=evaluated,
    )


def component_rollback(
    current: Manifest, component: str, value: str, registry: Registry
) -> tuple[Manifest, bool]:
    """Roll one component back and report whether the result was ever evaluated.

    Returns ``(manifest, evaluated)``. The manifest is a new release whenever
    the other components have moved since ``value`` was last served, which is
    almost always -- and ``evaluated`` is then ``False``, because no gate has
    ever run on that combination.

    Raises:
        ConfigError: The component is not in the manifest.
    """
    if component not in current.components:
        raise ConfigError(f"{component!r} is not a component of this release")
    rolled = current.with_component(component, value, via=current.vias.get(component, "literal"))
    return rolled, rolled.id in registry.evaluated()


# --------------------------------------------------------------------------
# What a pointer move cannot undo
# --------------------------------------------------------------------------

REVERSALS: tuple[str, ...] = ("pointer", "retirable", "rebuild", "state", "in-flight")
"""How a component comes back, from cheapest to impossible.

``pointer`` -- move a reference, and the old content is there.
``retirable`` -- a pointer until the issuer retires what it points at.
``rebuild`` -- derived from something else; possible only if that was kept.
``state`` -- writes made under the release; moving a pointer does not unwrite them.
``in-flight`` -- work started under the release and still going.
"""

REVERSAL: Mapping[str, str] = MappingProxyType(
    {
        "prompt": "pointer",
        "tools": "pointer",
        "params": "pointer",
        "code": "pointer",
        "evalset": "pointer",
        "judge": "pointer",
        "model": "retirable",
        "corpus": "rebuild",
        "index": "rebuild",
        "memory": "state",
        "side-effects": "state",
        "sessions": "in-flight",
    }
)
"""The default reversal class per component. Pass your own for anything else."""


@dataclass(frozen=True, slots=True)
class Step:
    """One component in a rollback plan.

    Attributes:
        component: Which.
        reversal: One of :data:`REVERSALS`.
        before: What is live.
        after: What the rollback wants.
        possible: Whether this step can actually be taken.
        why: One line.
    """

    component: str
    reversal: str
    before: str
    after: str
    possible: bool
    why: str

    def summarise(self) -> str:
        mark = "ok     " if self.possible else "BLOCKED"
        return f"[{mark}] {self.component:12} {self.reversal:9} {self.why}"


@dataclass(frozen=True, slots=True)
class Plan:
    """A rollback, component by component, with the parts that cannot move.

    Attributes:
        steps: One per component that differs, plus one per stateful residue.
    """

    steps: tuple[Step, ...]

    @property
    def blocked(self) -> tuple[Step, ...]:
        return tuple(step for step in self.steps if not step.possible)

    @property
    def revertible(self) -> bool:
        """Whether moving pointers restores the previous release exactly."""
        return not self.blocked

    @property
    def residue(self) -> tuple[str, ...]:
        """Components whose effects outlive any pointer move."""
        return tuple(
            step.component for step in self.steps if step.reversal in ("state", "in-flight")
        )

    def summarise(self) -> str:
        head = "revertible by pointer moves" if self.revertible else f"{len(self.blocked)} blocked"
        return "\n".join([f"rollback plan: {head}", *(f"  {s.summarise()}" for s in self.steps)])


def rollback_plan(
    current: Manifest,
    target: Manifest,
    *,
    retained: Iterable[str] = (),
    retired: Iterable[str] = (),
    state: Mapping[str, int] | None = None,
    reversal: Mapping[str, str] = REVERSAL,
) -> Plan:
    """What rolling ``current`` back to ``target`` actually involves.

    Args:
        current: The live release.
        target: Where the rollback wants to land.
        retained: References whose content is still stored. A ``rebuild``
            component is possible only if the target's reference is here.
        retired: References the issuer no longer serves. A ``retirable``
            component pointing at one is blocked.
        state: Writes made under ``current``, per stateful component --
            ``{"memory": 212, "side-effects": 3, "sessions": 40}``. A non-zero
            count is a step no pointer move can take.
        reversal: Component to reversal class.

    Raises:
        ConfigError: A differing component with no reversal class. Guessing how
            something undoes is how a runbook promises five minutes and delivers
            an afternoon.
    """
    kept = set(retained)
    gone = set(retired)
    steps: list[Step] = []
    for change in diff(current, target):
        kind = reversal.get(change.component)
        if kind is None:
            raise ConfigError(
                f"no reversal class for {change.component!r}; declare how it comes back"
            )
        if kind not in REVERSALS:
            raise ConfigError(f"{change.component}: reversal must be one of {REVERSALS}")
        if change.kind == "added":
            possible, why = True, "added by the target; nothing to restore"
        elif change.kind == "removed":
            possible, why = True, "absent from the target; stop serving it"
        elif kind == "pointer":
            possible, why = True, "move the reference; the old content is registered"
        elif kind == "retirable":
            possible = change.after not in gone
            why = (
                "move the reference; the target is still served"
                if possible
                else f"the issuer has retired {change.after!r}; there is no older release to serve"
            )
        elif kind == "rebuild":
            possible = change.after in kept
            why = (
                "the target artifact was retained; swap it in"
                if possible
                else "the target artifact was not retained; rebuild it from source first"
            )
        else:
            possible, why = False, "a pointer move does not undo this"
        steps.append(
            Step(
                component=change.component,
                reversal=kind,
                before=change.before,
                after=change.after,
                possible=possible,
                why=why,
            )
        )
    for component, count in sorted((state or {}).items()):
        if count <= 0:
            continue
        kind = reversal.get(component, "state")
        if kind not in ("state", "in-flight"):
            raise ConfigError(
                f"{component!r} is a {kind} component; writes are only counted for state or in-flight"
            )
        noun = "conversation(s) continue" if kind == "in-flight" else "write(s) remain"
        steps.append(
            Step(
                component=component,
                reversal=kind,
                before=str(count),
                after="",
                possible=False,
                why=f"{count} {noun} from the release being rolled back",
            )
        )
    return Plan(steps=tuple(steps))


# --------------------------------------------------------------------------
# Scores that can be compared
# --------------------------------------------------------------------------

FINGERPRINTS: tuple[str, ...] = ("evalset", "judge", "rubric", "corpus")
"""What a score has to carry before it can be compared with another one."""


@dataclass(frozen=True, slots=True)
class Score:
    """One number from one evaluation, and what it was measured on.

    Attributes:
        value: The score.
        cases: How many cases produced it.
        release: What was evaluated.
        evalset: Fingerprint of the cases -- :func:`fsllm.evalset.fingerprint_cases`.
        judge: Which judge, pinned: a model id and its version, or a function name.
        rubric: Fingerprint of the rubric text the judge was given.
        corpus: Fingerprint of the corpus the cases' gold answers point into.
    """

    value: float
    cases: int = 0
    release: str = ""
    evalset: str = ""
    judge: str = ""
    rubric: str = ""
    corpus: str = ""


def comparable(baseline: Score, candidate: Score) -> str:
    """Why these two scores cannot be subtracted, or ``""`` if they can.

    A baseline written into a CI workflow as ``--baseline-score 0.847`` carries
    no fingerprint at all, so it is incomparable with every run -- including the
    ones it is compared with every day. And growing a golden set from forty
    cases to seventy changes what the score is an average *of*: the baseline
    has to be re-measured on the new set with the release that is live, not
    carried forward.

    Returned as a sentence rather than raised, as every ledger here does, so the
    caller can print it beside the number it disqualifies.
    """
    reasons: list[str] = []
    for name in FINGERPRINTS:
        a, b = getattr(baseline, name), getattr(candidate, name)
        if not a and not b:
            reasons.append(f"neither score records its {name}")
        elif not a:
            reasons.append(f"the baseline records no {name}")
        elif not b:
            reasons.append(f"the candidate records no {name}")
        elif a != b:
            reasons.append(f"{name} differs ({short(a, 8)} against {short(b, 8)})")
    if baseline.cases and candidate.cases and baseline.cases != candidate.cases:
        reasons.append(f"{baseline.cases} cases against {candidate.cases}")
    return "; ".join(reasons)


def delta(baseline: Score, candidate: Score) -> float:
    """``candidate - baseline``, refusing when the two were measured on different things.

    Raises:
        ConfigError: :func:`comparable` found a reason.
    """
    reason = comparable(baseline, candidate)
    if reason:
        raise ConfigError(f"these scores cannot be subtracted: {reason}")
    return round(candidate.value - baseline.value, 4)


# --------------------------------------------------------------------------
# Pipeline steps: what a cache key needs, and what lineage cannot recover
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PipelineStep:
    """One step of a pipeline, as a registry sees it.

    Attributes:
        name: The step.
        code: Digest of the code that runs.
        inputs: Input name to reference. A reference that is not pinned makes
            the step a function of something nobody recorded.
        vias: How each input resolves, where it is not ``"literal"``.
        params: Parameters, JSON-able.
    """

    name: str
    code: str
    inputs: Mapping[str, str] = field(default_factory=dict)
    vias: Mapping[str, str] = field(default_factory=dict)
    params: Mapping[str, Any] = field(default_factory=dict)


def cache_key(step: PipelineStep) -> str:
    """The digest two runs must share for the second to reuse the first's output.

    Code, inputs and parameters -- and nothing about *when* the step ran. That is
    the whole content of step caching, and it is only sound when every input is
    pinned: a step whose input is ``live`` hashes the query rather than what the
    query returned, so the key stays fixed while the answer moves.
    """
    return digest(
        canonical(
            {
                "name": step.name,
                "code": step.code,
                "inputs": dict(step.inputs),
                "params": dict(step.params),
            }
        )
    )


def unpinned_inputs(steps: Sequence[PipelineStep]) -> tuple[Pinning, ...]:
    """Every input across a pipeline that is not pinned, in step order.

    An empty result is the precondition for :func:`cache_key` meaning anything
    and for a run being reproducible from its record.
    """
    out: list[Pinning] = []
    for step in steps:
        for name, value in step.inputs.items():
            pinning = classify(
                Ref(
                    component=name, value=value, via=step.vias.get(name, "literal"), where=step.name
                )
            )
            if pinning.state != "pinned":
                out.append(pinning)
    return tuple(out)
