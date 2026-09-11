"""Records, constants and the committed manifests Exercise 21 works from.

Given to you. Nothing here is the exercise -- these are the shapes the three
groups pass between them, plus enough real published data that every check runs
with no network, no subprocess and nothing installed.

The three groups are the three questions a consumer asks about something they
have not installed yet:

* **what does it say** -- which of the ten things they need it has room for,
  what it claims, and whether two files that both describe it agree;
* **can they trust it** -- whether the version range it publishes keeps its
  promise, and whether its provenance would survive the repository changing
  hands;
* **will they ever find it** -- selection scored the way every other classifier
  in this curriculum is scored, against a ceiling the catalogue computes for
  itself.

Tokenising is given. The exercise is the boundary, not stemming.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "data"


# --------------------------------------------------------------------------
# What a consumer needs in order to decide
# --------------------------------------------------------------------------

DECISION_FIELDS: tuple[str, ...] = (
    "identity",
    "capability",
    "interface",
    "version",
    "provenance",
    "launch",
    "credentials",
    "reach",
    "cost",
    "licence",
)
"""The ten, in the order a table should print them.

``identity`` what it is called; ``capability`` what it is for; ``interface`` the
tools it exposes; ``version`` which build; ``provenance`` whose code it is;
``launch`` how it starts; ``credentials`` which secrets it wants; ``reach`` what
it can touch; ``cost`` what installing it drags in; ``licence`` what you may do
with it.
"""

DIALECTS: tuple[str, ...] = ("server.json", "plugin.json", "marketplace.json", "SKILL.md")

SLOTS: dict[str, tuple[str, ...]] = {
    "server.json": ("identity", "capability", "version", "provenance", "launch", "credentials"),
    "plugin.json": ("identity", "capability", "version", "provenance", "licence"),
    "marketplace.json": ("identity", "capability", "version", "launch"),
    "SKILL.md": ("identity", "capability", "reach", "licence"),
}
"""Which decision fields each dialect has a slot for.

Read from the published ``server.json`` schema and from the specs plus real
files for the other three. Open extension points -- ``_meta``, ``metadata:`` --
are deliberately not counted: an extension point means a field is
*unstandardised*, which is the opposite of a slot a consumer can rely on.
"""

DESCRIPTION_CAP: dict[str, int | None] = {
    "server.json": 100,
    "plugin.json": None,
    "marketplace.json": None,
    "SKILL.md": 1024,
}
"""How much room each dialect gives the one field that carries capability."""


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Listing:
    """One published thing as its catalogue shows it, flattened across dialects."""

    dialect: str
    name: str
    description: str = ""
    version: str = ""
    repository: str = ""
    repository_id: str = ""
    licence: str = ""
    reach: tuple[str, ...] = ()
    launchable: bool = False
    credentials: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Statement:
    """One file saying one thing.

    ``source`` is the file, ``key`` is the fact, ``value`` is what that file
    says it is.
    """

    source: str
    key: str
    value: str


@dataclass(frozen=True, slots=True)
class Breakage:
    """A release of a dependency that a package does not survive."""

    package: str
    version: str
    symptom: str = ""


@dataclass(frozen=True, slots=True)
class Need:
    """One labelled thing a consumer came to the catalogue for.

    ``expect`` is the listing name that answers it, or ``""`` for a need this
    catalogue genuinely does not serve -- in which case naming nobody is the
    right answer.
    """

    id: str
    prompt: str
    expect: str = ""
    layer: str = "authored"


@dataclass(frozen=True, slots=True)
class Cost:
    """What one distribution channel cost, over the packages measured on it."""

    channel: str
    median_units: float
    median_megabytes: float


@dataclass(frozen=True, slots=True)
class Divergence:
    """One fact, as stated by every file that states it.

    ``agree`` is whether every statement of it carries the same value once
    stripped; ``thinnest`` is the source with the least to say about it, which
    is the interesting column because it is usually the one a consumer is shown.
    """

    key: str
    statements: tuple[Statement, ...] = ()
    agree: bool = True
    thinnest: str = ""


@dataclass(frozen=True, slots=True)
class Rates:
    """Three error rates, each over the population it belongs to.

    ``miss`` is served needs where nothing was named; ``wrong`` is served needs
    sent to the wrong listing; ``spurious`` is unserved needs where something
    was named anyway. The denominators are **not** the same, which is the whole
    reason this is three numbers rather than one.
    """

    miss: float = 0.0
    wrong: float = 0.0
    spurious: float = 0.0
    outcomes: tuple[str, ...] = field(default_factory=tuple)


OUTCOMES: tuple[str, ...] = ("correct", "abstained", "missed", "wrong", "spurious")
"""The five things that can happen when a selector meets a labelled need."""


# --------------------------------------------------------------------------
# Given helpers
# --------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")

_STOP_LINES = (
    "a an the and or of to in on for with is are be it its this that you your",
    "from as at by into out over under more most other own same so too not no",
    "use uses using server mcp tool tools skill plugin agent",
)

_STOP = frozenset(word for line in _STOP_LINES for word in line.split())


def words(text: str) -> frozenset[str]:
    """Content words of a string, stemmed and deduplicated. Given to you.

    The stemmer collapses a plural onto its singular and a doubled consonant
    left by ``-ing``/``-ed``, so ``files`` reaches ``file`` and ``pinned``
    reaches ``pin``. Getting that wrong is a real bug with a real cost, and it
    is not what this exercise is about.
    """
    out: set[str] = set()
    for raw in _WORD.findall(text.lower()):
        if raw in _STOP or len(raw) < 3:
            continue
        out.add(_stem(raw))
    return frozenset(out)


def _stem(word: str) -> str:
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            cut = word[: -len(suffix)]
            if len(cut) >= 4 and cut[-1] == cut[-2] and cut[-1] in "bdfglmnprt":
                cut = cut[:-1]
            return cut
    if (
        word.endswith("es")
        and len(word) - 2 >= 3
        and word[:-2].endswith(("s", "x", "z", "ch", "sh"))
    ):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) - 1 >= 3:
        return word[:-1]
    return word


def normalise(text: str) -> str:
    """Case and whitespace folded, so two ways of writing one sentence are one."""
    return " ".join(text.lower().split())


def clauses(specifier: str) -> tuple[tuple[str, str], ...]:
    """Split a version specifier into ``(operator, version)`` pairs. Given to you.

    ``">=1.26.0"`` becomes ``(( ">=", "1.26.0" ),)``; ``">=1.26.0,<2"`` becomes
    two pairs; ``""`` becomes none at all, which is its own answer.
    """
    return tuple(
        (op, ver)
        for op, ver in re.findall(r"(>=|<=|==|~=|!=|<|>)\s*([0-9][0-9A-Za-z.*+!-]*)", specifier)
    )


def version_key(version: str) -> tuple[int, ...]:
    """A comparable key for a release number. Given to you.

    Tuple of the numeric prefix of each dot-separated component, which is enough
    for the numbers a manifest actually carries and is not a PEP 440
    implementation.
    """
    parts: list[int] = []
    for chunk in re.split(r"[.\-+]", version):
        digits = re.match(r"\d+", chunk)
        parts.append(int(digits.group(0)) if digits else 0)
    return tuple(parts)


# --------------------------------------------------------------------------
# Committed data
# --------------------------------------------------------------------------


def _load(name: str) -> Any:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def registry_catalogue() -> tuple[Listing, ...]:
    """Nineteen real entries from the official MCP registry, plus ours."""
    rows = _load("listings.json")["catalogues"]["registry"]
    return tuple(
        Listing(
            dialect=row["dialect"],
            name=row["name"],
            description=row["description"],
            version=row["version"],
            repository=row["repository"],
            repository_id=row["repository_id"],
            licence=row["licence"],
            reach=tuple(row["reach"]),
            launchable=bool(row["packages"] or row["remotes"]),
            credentials=tuple(env["name"] for pkg in row["packages"] for env in pkg["env"]),
        )
        for row in rows
    )


def needs(catalogue: str = "registry") -> tuple[Need, ...]:
    """The labelled requests for one catalogue."""
    return tuple(
        Need(row["id"], row["prompt"], row["expect"], row["layer"])
        for row in _load("needs.json")["needs"]
        if row["catalogue"] == catalogue
    )


def hugging_face_statements() -> tuple[Statement, ...]:
    """Nine plugins, described once by the marketplace and once by the skill."""
    recorded = _load("recorded.json")
    by_name = {row["name"]: row for row in recorded["hf_skills"]}
    out: list[Statement] = []
    for entry in recorded["marketplace"]["plugins"]:
        out.append(
            Statement("marketplace.json", f"{entry['name']}:description", entry["description"])
        )
        out.append(
            Statement(
                "SKILL.md", f"{entry['name']}:description", by_name[entry["name"]]["description"]
            )
        )
    return tuple(out)


WEATHER_FLOOR = "mcp>=1.26.0"
"""What ``microsoft/mcp-for-beginners``' weather server publishes as its range."""

WEATHER_BREAKAGE = Breakage(
    "mcp",
    "2.0.0",
    "ModuleNotFoundError: No module named 'mcp.server.fastmcp' -- renamed to MCPServer",
)
"""The release that breaks it, verified on mcp 2.2.0 by running the file."""

MEASURED_COSTS: tuple[Cost, ...] = (
    Cost("npm", 123.0, 30.0),
    Cost("pypi", 32.5, 34.0),
)
"""Median install cost per channel, measured on 2026-09-11 in empty environments."""

REPO_NOTES_TOOLS: tuple[str, ...] = (
    "notes_search Search notes by text, file path or line range.",
    "notes_add Pin a note to a file and an inclusive line range.",
    "notes_list List notes for one file, newest first.",
    "notes_remove Delete a note by its identifier.",
)
"""The four tools the part's own server serves. The only interface in the file."""
