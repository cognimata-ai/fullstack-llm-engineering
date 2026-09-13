"""The records, constants and given helpers this exercise shares.

Written down once so the starter, the solution and the grader cannot drift.
Nothing here reaches a network, a model, a clock or the real environment: a
release is a mapping of component names to references, a registry is a list of
events, a deployment is two pointers and a path filter, and a canary is five
numbers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# --- vocabulary -----------------------------------------------------------------------

STATES = ("pinned", "labelled", "floating")
"""What a reference can be, best first.

``pinned`` -- the reference is the content, or its issuer refuses to let it move.
``labelled`` -- a name nothing forces to stay attached to one content.
``floating`` -- a name designed to move.
"""

VIAS = ("literal", "file", "tag", "repo", "range", "symlink", "env", "branch", "live")
"""How a reference is resolved. The value alone cannot tell a symlink from a file."""

FLOATING_NAMES = frozenset(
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
"""Names whose whole purpose is to be moved."""

REVERSAL: Mapping[str, str] = {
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
"""How each component comes back when a release is rolled back."""

FINGERPRINTS = ("evalset", "judge", "rubric", "corpus")
"""What a score has to carry before it can be compared with another one."""

KINDS = ("pr", "deploy")
"""A pull request can trigger CI. A deploy-time change has no paths to match."""


# --- records --------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """One line of a registry log.

    Attributes:
        kind: ``"register"``, ``"promote"`` or ``"rollback"``.
        release: The release the event is about. For a rollback, where it landed.
        alias: The pointer moved, for promote and rollback.
        previous: What the alias held before. Empty on the first promotion.
        verdict: ``""``, ``"pass"`` or ``"fail"``.
    """

    kind: str
    release: str
    alias: str = ""
    previous: str = ""
    verdict: str = ""


@dataclass(frozen=True)
class Score:
    """One evaluation's number, and what it was measured on."""

    value: float
    cases: int = 0
    evalset: str = ""
    judge: str = ""
    rubric: str = ""
    corpus: str = ""


@dataclass(frozen=True)
class Change:
    """One change to what could be served.

    Attributes:
        id: Stable identifier.
        kind: One of :data:`KINDS`.
        paths: Files touched. Empty for a deploy-time change.
        writes: Version label to the release its file now holds.
        points: Pointer name to the version label it now holds.
    """

    id: str
    kind: str
    paths: tuple[str, ...] = ()
    writes: Mapping[str, str] = field(default_factory=dict)
    points: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class State:
    """Version files and the pointers into them."""

    files: Mapping[str, str]
    pointers: Mapping[str, str]

    def apply(self, change: Change) -> State:
        """Given: the state after a change lands."""
        files = dict(self.files)
        files.update(change.writes)
        pointers = dict(self.pointers)
        pointers.update(change.points)
        return State(files=files, pointers=pointers)

    def release_at(self, pointer: str) -> str:
        """Given: the release a pointer resolves to."""
        return self.files[self.pointers[pointer]]


@dataclass(frozen=True)
class Design:
    """Where a gate looks, where traffic looks, and what starts the gate.

    Attributes:
        name: For a table.
        router: The pointer the serving path reads.
        gate: ``"pointer"``, ``"touched"`` or ``"served"``.
        gate_pointer: The pointer a ``"pointer"`` gate resolves.
        filters: CI path filters, ignored by a ``"served"`` gate.
        gates_deploys: Whether a deploy-time change passes through the gate.
    """

    name: str
    router: str
    gate: str
    gate_pointer: str = ""
    filters: tuple[str, ...] = ()
    gates_deploys: bool = False


PUBLISHED = Design(
    "published",
    router="PROMPT_VERSION",
    gate="pointer",
    gate_pointer="production.txt",
    filters=("prompts/**", "src/**"),
)
TOUCHED = Design(
    "touched", router="PROMPT_VERSION", gate="touched", filters=("prompts/**", "src/**")
)
REGISTRY = Design("registry", router="PROMPT_VERSION", gate="served", gates_deploys=True)


# --- given helpers ----------------------------------------------------------------------


def canonical(obj: Any) -> bytes:
    """Given: the one byte string a JSON-able object hashes to.

    Sorted keys, no whitespace, UTF-8, so insertion order never reaches a hash.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def version_key(label: str) -> tuple[int, ...]:
    """Given: order a human version label by its numbers -- ``v2.10`` after ``v2.9``."""
    return tuple(int(run) for run in re.findall(r"\d+", label))


def exact_range(value: str) -> bool | None:
    """Given: for a ``range`` reference, ``True`` if it is one exact ``==`` release.

    ``False`` for any other specifier, ``None`` if there is no specifier at all.
    """
    ops = re.findall(r"(>=|<=|==|~=|!=|<|>)", value)
    if not ops:
        return None
    return set(ops) == {"=="}
