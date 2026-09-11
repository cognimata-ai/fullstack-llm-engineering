"""What a published thing declares about itself, and who checks it.

Part 20 measured three boundaries -- derive, transport, adapt -- and found the
middle one lossless. Every one of them happens **after** the server is
installed. This module is about the boundary before that: the one a consumer
crosses when they decide to install it at all.

A published MCP server, a Claude Code plugin and an agent skill are the same
shape: a folder, plus a manifest that a catalogue reads. The manifest is the
**discovery surface**, and it is the only thing about a published artifact that
a consumer sees before committing to run it with their own credentials. Four
dialects of it are modelled here -- ``server.json``, ``plugin.json``,
``marketplace.json`` and ``SKILL.md`` frontmatter -- as one :class:`Listing`.

Three things fall out, and none of them needs a model.

**Not one of the four has a slot for the interface.** :func:`structural` is Part
18's instrument at a third boundary: of the ten things a consumer needs in order
to decide, the best dialect carries six, and the one every dialect omits is what
the thing can actually *do*. ``server.json`` has ``packages``, ``remotes``,
``transport``, ``runtimeArguments`` and ``environmentVariables`` -- five ways to
say how to *start* it -- and a single free-text ``description``, capped by its
own schema at **100 characters**, to say what it is for. The tool schemas Part
20 spent a part measuring are not on this surface at all.

**Part 17's ``losses`` does not transfer, and one instrument had to be added.**
Part 20 checked eight instruments and found one that did not carry; here the
headline one does not. :func:`fsllm.contract.losses` subtracts a derived
contract from an authored one, parameter by parameter, and a ``server.json``
has no parameters -- there is nothing to subtract. What a manifest can do that
a derivation never could is **assert**: it can claim a capability the runtime
does not have. :func:`coverage` counts both directions on one denominator,
because over-claiming and under-claiming are not the same defect and a
presence-only check sees neither.

**A field is filled when a tool fills it.** Measured over the whole official
registry: ``fileSha256`` is present on **1,147 of 1,147** bundle packages and on
**none** of the other 13,173, because the bundler writes it and a human would
have to. ``repository.id`` -- the field whose own schema description says it
exists so that a deleted-and-recreated repository can be detected -- is on
**3.4%**. Part 17 found the same shape in ``@tool(parse_docstring=False)``: the
default is the branch nobody chose.

:func:`drift` is the fourth: the same fact stated in more than one file, with
nothing that compares them. On this part's fixture, **8 of 9** marketplace
entries disagree with the skill's own frontmatter, and in 8 of 9 the copy the
catalogue shows is the *shorter* one.

Sources read and adapted are recorded in
``parts/part-21-shipping/REFERENCES.md``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "CHANNELS",
    "DECISION_FIELDS",
    "DESCRIPTION_CAP",
    "DIALECTS",
    "SLOTS",
    "Breakage",
    "Census",
    "ChannelRow",
    "Coverage",
    "Divergence",
    "EnvVar",
    "Floor",
    "Install",
    "Listing",
    "Package",
    "Provenance",
    "Rate",
    "Statement",
    "admits",
    "cheapest",
    "claims",
    "compare_channels",
    "coverage",
    "drift",
    "keeps_promise",
    "load_census",
    "load_installs",
    "load_listings",
    "parse_floor",
    "provenance",
    "rate",
    "resurrectable",
    "slots",
    "stem",
    "structural",
    "tool_filled",
    "unbounded",
    "universal_gap",
]


DIALECTS: tuple[str, ...] = ("server.json", "plugin.json", "marketplace.json", "SKILL.md")
"""The four manifest dialects this part models, as their file names.

Two of them describe an MCP server, two describe something an agent loads. They
are grouped because the *decision* they support is the same one -- should I
install this and let it run with my credentials -- and because the answer to
"what does this dialect not have room for" is more interesting when four
independent designs are asked it at once.
"""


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
"""What a consumer needs in order to decide whether to install something.

Authored, and the list is the argument, so it is worth defending one at a time:

* ``identity`` -- what it is called, unambiguously enough to ask about it again
* ``capability`` -- what it is for, in prose
* ``interface`` -- the tools or commands it exposes, by name and shape
* ``version`` -- which build this is
* ``provenance`` -- where the source is, and that it is the author's
* ``launch`` -- how it is started
* ``credentials`` -- which secrets it will ask for
* ``reach`` -- what it can talk to once it is running
* ``cost`` -- what installing it costs, in bytes or dependencies
* ``licence`` -- what you may do with it

``interface`` is the one worth watching. It is the field Part 20 spent a whole
part on and the field no dialect has.
"""


SLOTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        # server.json, schema revision 2025-12-11. `name`, `title`, `description`,
        # `version`, `repository`, `packages[].transport` / `runtimeArguments`,
        # `packages[].environmentVariables[].isSecret`.
        "server.json": ("identity", "capability", "version", "provenance", "launch", "credentials"),
        # plugin.json as published: name, description, version, author, homepage,
        # repository, license, keywords. A plugin is loaded rather than launched.
        "plugin.json": ("identity", "capability", "version", "provenance", "licence"),
        # marketplace.json: name, owner, metadata.description/version, and per entry
        # a name, a `source` path and a description of its own. No repository.
        "marketplace.json": ("identity", "capability", "version", "launch"),
        # SKILL.md frontmatter per the agentskills.io spec: name, description,
        # license, compatibility, metadata, allowed-tools. `allowed-tools` is the
        # only slot for `reach` in any of the four.
        "SKILL.md": ("identity", "capability", "reach", "licence"),
    }
)
"""Which decision fields each dialect has a slot for.

Read from the published schema where one exists (``server.json``) and from the
spec plus real files where one does not. ``metadata:`` in ``SKILL.md`` and
``_meta`` in ``server.json`` are open extension points and are deliberately not
counted: an extension point means a field is *unstandardised*, which is the
opposite of a slot a consumer can rely on. Part 20 made the same call about
``_meta`` and it cuts the same way -- there, an unknown key being legal is what
lets a 2026 client talk to a lax 2025 server and never learn the version was
ignored.
"""


DESCRIPTION_CAP: Mapping[str, int | None] = MappingProxyType(
    {
        "server.json": 100,
        "plugin.json": None,
        "marketplace.json": None,
        "SKILL.md": 1024,
    }
)
"""How much room each dialect gives the one field that carries capability.

A tenfold spread for the same job, and ``None`` means the spec sets no limit at
all. The cap is not a style guide: it is a **prompt budget**, because a
catalogue is something a router reads in full. The official registry holds
30,576 active servers at a mean of 81 characters, which is 2.5 MB of
description -- so at registry scale the catalogue was never going into a prompt
and discovery is retrieval, over documents of about ten content words. Parts 07
to 11 already say what recall looks like at that length.
"""


CHANNELS: tuple[str, ...] = ("npm", "pypi", "mcpb", "oci", "nuget", "cargo")
"""Package registries ``server.json`` can point at, in published-volume order.

Measured over the registry on the date in :class:`Census`: npm 8,457, PyPI
3,665, mcpb 1,147, OCI 893, NuGet 110, Cargo 48. npm is 2.3x PyPI, which is a
fact about the *distribution channel* and not about what the server is written
in -- a point this part takes some trouble over, because the two get conflated.
"""


def slots(dialect: str) -> tuple[str, ...]:
    """The decision fields this dialect has a slot for. Sorted by decision order."""
    if dialect not in SLOTS:
        raise ValueError(f"unknown dialect {dialect!r}; expected one of {DIALECTS}")
    have = set(SLOTS[dialect])
    return tuple(name for name in DECISION_FIELDS if name in have)


def structural(dialect: str) -> tuple[str, ...]:
    """The decision fields this dialect has **no slot for**. Sorted by decision order.

    Part 18's :func:`fsllm.handoff.structural` at a third boundary, and it
    transfers unchanged because the question is the same one: a format's missing
    slot is not a style complaint, and no amount of careful writing recovers a
    field the format has nowhere to put.

    The difference from a prose handoff is that these four are *designed*
    formats with published schemas, so the omissions are decisions rather than
    accidents. That makes :func:`universal_gap` the interesting call: a field
    four independent designs all leave out is either genuinely not needed at
    discovery time, or is the field everyone assumed somebody else carried.
    """
    have = set(SLOTS[dialect]) if dialect in SLOTS else set()
    if dialect not in SLOTS:
        raise ValueError(f"unknown dialect {dialect!r}; expected one of {DIALECTS}")
    return tuple(name for name in DECISION_FIELDS if name not in have)


def universal_gap() -> tuple[str, ...]:
    """Decision fields **no** dialect has a slot for. Sorted by decision order.

    Computed from :data:`SLOTS` rather than asserted, so adding a dialect
    updates the answer -- the rule :func:`fsllm.pregel.accounting` set and
    Part 17's :func:`fsllm.contract.accounting` kept.
    """
    covered: set[str] = set()
    for names in SLOTS.values():
        covered |= set(names)
    return tuple(name for name in DECISION_FIELDS if name not in covered)


# --------------------------------------------------------------------------
# One published thing, in any dialect
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EnvVar:
    """One environment variable a package says it wants.

    Attributes:
        name: The variable.
        secret: Whether the manifest marks it as a secret.
        required: Whether the manifest marks it as required.
    """

    name: str
    secret: bool = False
    required: bool = False

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "secret": self.secret, "required": self.required}

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> EnvVar:
        return cls(
            name=str(raw["name"]),
            secret=bool(raw.get("secret", raw.get("isSecret", False))),
            required=bool(raw.get("required", raw.get("isRequired", False))),
        )


@dataclass(frozen=True, slots=True)
class Package:
    """One way to obtain and start a published server.

    Attributes:
        channel: One of :data:`CHANNELS`.
        identifier: The name in that registry.
        version: The version published there.
        transport: ``stdio``, ``streamable-http`` or ``sse``.
        sha256: Whether the manifest pins the artifact's digest.
        env: The environment variables it declares.
        entrypoint: The console script or ``bin`` name, where one is known.
    """

    channel: str
    identifier: str
    version: str = ""
    transport: str = "stdio"
    sha256: bool = False
    env: tuple[EnvVar, ...] = ()
    entrypoint: str = ""

    @property
    def secrets(self) -> tuple[str, ...]:
        return tuple(v.name for v in self.env if v.secret)

    def to_json(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "identifier": self.identifier,
            "version": self.version,
            "transport": self.transport,
            "sha256": self.sha256,
            "env": [v.to_json() for v in self.env],
            "entrypoint": self.entrypoint,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Package:
        return cls(
            channel=str(raw.get("channel", raw.get("registryType", ""))),
            identifier=str(raw.get("identifier", "")),
            version=str(raw.get("version", "")),
            transport=str(raw.get("transport", "stdio")),
            sha256=bool(raw.get("sha256", raw.get("fileSha256", False))),
            env=tuple(EnvVar.from_json(v) for v in raw.get("env", ())),
            entrypoint=str(raw.get("entrypoint", "")),
        )


@dataclass(frozen=True, slots=True)
class Listing:
    """One published thing as its catalogue shows it.

    Dialect-neutral on purpose. The four manifests disagree about field names
    and about which fields exist at all, and flattening them is what makes
    "which of these does a consumer actually get" a question with a table for an
    answer rather than four incomparable readmes.

    Attributes:
        dialect: Which of :data:`DIALECTS` this came from.
        name: Its identity in that catalogue.
        description: The capability field -- the whole of it.
        version: The published version, or ``""``.
        title: A human display name, where the dialect has one.
        repository: Source URL, or ``""``.
        repository_id: The forge's own immutable id, or ``""``.
        licence: The declared licence, or ``""``.
        reach: What the manifest says it may touch. Only ``SKILL.md`` has a
            slot for this, via ``allowed-tools``.
        packages: How to obtain and start it.
        remotes: Transport types for hosted endpoints, where it is hosted.
        source: ``derived`` if read off a published file, ``authored`` if
            written for this part. Declared, never inferred.
    """

    dialect: str
    name: str
    description: str = ""
    version: str = ""
    title: str = ""
    repository: str = ""
    repository_id: str = ""
    licence: str = ""
    reach: tuple[str, ...] = ()
    packages: tuple[Package, ...] = ()
    remotes: tuple[str, ...] = ()
    source: str = "derived"

    @property
    def populated(self) -> tuple[str, ...]:
        """The decision fields this listing actually fills. Sorted by decision order.

        The denominator, and Part 18's rule about why: an unpopulated field is
        never a loss, because scoring against what the *type* has room for makes
        an under-specified listing look like a thorough one.
        """
        filled: set[str] = set()
        if self.name:
            filled.add("identity")
        if self.description:
            filled.add("capability")
        if self.version:
            filled.add("version")
        if self.repository:
            filled.add("provenance")
        if self.packages or self.remotes:
            filled.add("launch")
        if any(pkg.env for pkg in self.packages):
            filled.add("credentials")
        if self.reach:
            filled.add("reach")
        if self.licence:
            filled.add("licence")
        allowed = set(SLOTS.get(self.dialect, ()))
        return tuple(n for n in DECISION_FIELDS if n in filled and n in allowed)

    @property
    def over_cap(self) -> bool:
        """Whether the description exceeds its dialect's own cap."""
        cap = DESCRIPTION_CAP.get(self.dialect)
        return cap is not None and len(self.description) > cap

    def to_json(self) -> dict[str, Any]:
        return {
            "dialect": self.dialect,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "title": self.title,
            "repository": self.repository,
            "repository_id": self.repository_id,
            "licence": self.licence,
            "reach": list(self.reach),
            "packages": [p.to_json() for p in self.packages],
            "remotes": list(self.remotes),
            "source": self.source,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Listing:
        return cls(
            dialect=str(raw["dialect"]),
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
            version=str(raw.get("version", "")),
            title=str(raw.get("title", "")),
            repository=str(raw.get("repository", "")),
            repository_id=str(raw.get("repository_id", "")),
            licence=str(raw.get("licence", "")),
            reach=tuple(str(x) for x in raw.get("reach", ())),
            packages=tuple(Package.from_json(p) for p in raw.get("packages", ())),
            remotes=tuple(str(x) for x in raw.get("remotes", ())),
            source=str(raw.get("source", "derived")),
        )


def load_listings(path: str | Path, *, catalogue: str | None = None) -> tuple[Listing, ...]:
    """Read a listings file, refusing one that does not declare where it came from.

    Same rule as :func:`fsllm.rewrite.load_rewrites` and
    :func:`fsllm.judge.load_judgments`: a fixture that mixes what was read off a
    published file with what this part wrote, and does not say which is which,
    cannot be reported honestly. Every row carries ``source``.

    A file may hold several named catalogues, in which case ``catalogue`` says
    which to read. Two catalogues can describe the *same* nine things -- as the
    marketplace copy and the skills' own frontmatter do here -- so the name
    identifies the surface a consumer is looking at rather than the thing
    behind it. Ask for one that is not there and the error names the ones that
    are, because a path that resolves to nothing fails by producing less output,
    and less output does not look like a failure.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "catalogues" in raw:
        book = raw["catalogues"]
        if catalogue is None:
            raise ValueError(f"{path} holds catalogues {sorted(book)}; name one")
        if catalogue not in book:
            raise ValueError(f"no catalogue {catalogue!r} in {path}; have {sorted(book)}")
        rows = book[catalogue]
    else:
        rows = raw["listings"] if isinstance(raw, dict) else raw
    out: list[Listing] = []
    for row in rows:
        if not str(row.get("source", "")).strip():
            raise ValueError(f"listing {row.get('name')!r} does not declare a source")
        if row["source"] not in ("derived", "authored"):
            raise ValueError(f"listing {row.get('name')!r} declares source {row['source']!r}")
        out.append(Listing.from_json(row))
    return tuple(out)


# --------------------------------------------------------------------------
# Declared against served: the instrument Part 17 had no need of
# --------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")

_DOUBLE = "bdfglmnprt"

_SIBILANT = ("s", "x", "z", "ch", "sh")


def stem(word: str, *, naive: bool = False) -> str:
    """Reduce a word to a form a plural and its singular both reach.

    ``naive=True`` reproduces the source harness's four-suffix loop exactly --
    try ``ing``, ``ed``, ``es``, ``s`` in that order, strip the first that fits
    and leaves three characters. It is kept because it is the instrument being
    characterised, and characterising an instrument means running the one people
    actually run.

    It is also wrong in a way worth being precise about, because the repo has
    now recorded this failure three times in three costumes. ``es`` is tried
    before ``s``, so ``files`` becomes ``fil`` while ``file`` stays ``file`` --
    **a plural does not reach its own singular**, which is the entire job. And
    ``ed`` leaves an English doubled consonant behind, so ``pinned`` becomes
    ``pinn`` and never meets ``pin``. Part 11 put the general form as *extract a
    claim in the shape it will be looked for*: a normaliser that maps two
    spellings of one word to two different strings has performed the
    normalisation and kept the thing it was normalising away.

    The default fixes both: ``es`` is only stripped after a sibilant, where it
    is a real plural marker (``boxes``, ``matches``), and a doubled final
    consonant left by ``ing``/``ed`` is collapsed. Found by running a
    measurement and reading its output -- ``claims`` on this part's own server
    reported six of its nine capability words unserved, every one of them a
    plural -- and not by the suite.
    """
    if naive:
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
        return word
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            cut = word[: -len(suffix)]
            if len(cut) >= 4 and cut[-1] == cut[-2] and cut[-1] in _DOUBLE:
                cut = cut[:-1]
            return cut
    if word.endswith("es") and len(word) - 2 >= 3:
        root = word[:-2]
        if root.endswith(_SIBILANT):
            return root
    if word.endswith("s") and not word.endswith("ss") and len(word) - 1 >= 3:
        return word[:-1]
    return word


_STOP_WORDS = (
    "a an the and or of to in on for with is are was were be been it its this that",
    "those these you your i me my we our they their he she his her do does did done",
    "can could should would will just very really some any all not no yes if then",
    "than as at by from into out up down over under again more most other own same",
    "so too use uses using server mcp tool tools skill plugin agent support supports",
    "provide provides via plus also",
)

_STOP = frozenset(word for line in _STOP_WORDS for word in line.split())
"""Words that separate nothing in a catalogue of MCP servers.

Every listing says "MCP server", so those carry no signal -- the same reason
BM25 discounts a term that appears in every document, arrived at by hand
because a ten-word description is too short for a corpus statistic to be
stable."""


def claims(listing: Listing) -> tuple[str, ...]:
    """The capability words a listing's description asserts. Sorted, deduplicated.

    A lexical read of a free-text field, and its domain of validity is the same
    one Part 11 recorded for :func:`fsllm.rag.supported`: it is a property of
    how the prose was written as much as of what it says. On the official
    registry the median description carries **ten** content words, which is
    both why this is tractable and why it is thin.

    ``mcp``, ``server``, ``tool`` and their friends are stopped. Every listing
    in an MCP registry says "MCP server"; a word every document contains
    separates nothing, which is the same reason BM25 discounts it.
    """
    out: set[str] = set()
    for word in _WORD.findall(listing.description.lower()):
        if len(word) < 3 or word in _STOP:
            continue
        out.add(stem(word))
    return tuple(sorted(out))


def _served_words(tools: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for text in tools:
        for word in _WORD.findall(text.lower()):
            if len(word) < 3 or word in _STOP:
                continue
            out.add(stem(word))
    return out


@dataclass(frozen=True, slots=True)
class Coverage:
    """What a listing claimed, against what its server actually serves.

    Attributes:
        name: The listing.
        claimed: Capability words in the description.
        matched: Those a served tool also carries.
        overclaimed: Those no served tool carries.
        understated: Words the tools carry that the description never mentions.
    """

    name: str
    claimed: tuple[str, ...] = ()
    matched: tuple[str, ...] = ()
    overclaimed: tuple[str, ...] = ()
    understated: tuple[str, ...] = ()

    @property
    def rate(self) -> float:
        """Share of the claim the tools back up. ``1.0`` when nothing was claimed."""
        return 1.0 if not self.claimed else len(self.matched) / len(self.claimed)

    def describe(self) -> str:
        return (
            f"{self.name}: {len(self.matched)}/{len(self.claimed)} claims served, "
            f"{len(self.overclaimed)} over, {len(self.understated)} unmentioned"
        )


def coverage(listing: Listing, tools: Sequence[str]) -> Coverage:
    """Compare what a listing claims against the tools its server serves.

    **This is the instrument that had to be added**, and the reason is worth
    stating rather than assuming. Part 17's :func:`fsllm.contract.losses`
    subtracts a derived contract from an authored one: every kind of loss it
    knows about -- a dropped parameter, a widened type, an opened schema -- is a
    thing the deriving runtime *had* and did not pass on. A runtime cannot
    invent a capability, only mislay one, so subtraction is the whole story
    there. Part 20 found that five of its eight instruments carried across to
    the wire unchanged.

    A manifest is not a derivation. It is a sentence somebody typed, and it can
    say anything -- including things the code does not do. So the answer has two
    sides, both counted on the claim as denominator: ``overclaimed`` is what the
    description promised and no tool delivers, and ``understated`` is what the
    tools do and the description never mentions. The first is the one that
    wastes an install; the second is the one that means nobody installs it.

    ``tools`` is any sequence of strings -- tool names, their descriptions, or
    both joined. Matching is on stemmed content words, which makes this a
    lexical check with a lexical check's limits: it cannot tell a capability
    from a mention of one, and on prose that spells its nouns differently from
    its tool names it will under-count. Part 11 recorded the general form -- a
    lexical check's domain of validity is partly a property of the prose -- and
    it applies here with the extra squeeze that the prose is at most 100
    characters long.
    """
    want = set(claims(listing))
    have = _served_words(tools)
    matched = want & have
    return Coverage(
        name=listing.name,
        claimed=tuple(sorted(want)),
        matched=tuple(sorted(matched)),
        overclaimed=tuple(sorted(want - have)),
        understated=tuple(sorted(have - want)),
    )


# --------------------------------------------------------------------------
# The same fact, in more than one file
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Statement:
    """One file saying one thing.

    Attributes:
        source: The file that says it.
        key: The fact. ``name``, ``version``, ``description``.
        value: What that file says it is.
    """

    source: str
    key: str
    value: str


@dataclass(frozen=True, slots=True)
class Divergence:
    """One fact, as stated by every file that states it.

    Attributes:
        key: The fact.
        statements: Every statement of it, in the order given.
    """

    key: str
    statements: tuple[Statement, ...]

    @property
    def agree(self) -> bool:
        return len({s.value.strip() for s in self.statements}) <= 1

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(s.source for s in self.statements)

    @property
    def shortest(self) -> Statement:
        """The file with the least to say about this fact.

        Worth naming because on this part's fixture it is nearly always the
        *catalogue* copy -- the one a consumer is shown.
        """
        return min(self.statements, key=lambda s: (len(s.value.strip()), s.source))

    def describe(self) -> str:
        verdict = "agree" if self.agree else "DIVERGE"
        return f"{self.key}: {verdict} across {', '.join(self.sources)}"


def drift(statements: Sequence[Statement]) -> tuple[Divergence, ...]:
    """Group statements by fact and report which facts more than one file states.

    Only facts stated **more than once** are returned: a fact one file owns
    cannot drift. That makes the return value a list of the places a publisher
    has committed to keeping two files in step by hand, whether or not they have
    managed it today -- which is the useful reading, because a pair that agrees
    now is a pair with no check on it either.

    Ordering is by first appearance, so two runs over the same input produce the
    same list.
    """
    order: list[str] = []
    groups: dict[str, list[Statement]] = {}
    for item in statements:
        if item.key not in groups:
            groups[item.key] = []
            order.append(item.key)
        groups[item.key].append(item)
    return tuple(Divergence(key, tuple(groups[key])) for key in order if len(groups[key]) > 1)


# --------------------------------------------------------------------------
# Dependency floors: a promise about somebody else's release schedule
# --------------------------------------------------------------------------

_SPEC = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*(.*)$")
_CLAUSE = re.compile(r"(>=|<=|==|~=|!=|<|>)\s*([0-9][0-9A-Za-z.*+!-]*)")


@dataclass(frozen=True, slots=True)
class Floor:
    """A dependency as a manifest declares it.

    Attributes:
        package: The distribution name.
        specifier: The raw version specifier, exactly as written.
    """

    package: str
    specifier: str = ""

    @property
    def clauses(self) -> tuple[tuple[str, str], ...]:
        return tuple((op, ver) for op, ver in _CLAUSE.findall(self.specifier))


def parse_floor(text: str) -> Floor:
    """Read one dependency line -- ``"mcp>=1.26.0"`` -- into a :class:`Floor`."""
    match = _SPEC.match(text.split(";", 1)[0])
    if match is None:
        raise ValueError(f"cannot parse dependency {text!r}")
    name, rest = match.group(1), match.group(2).strip()
    return Floor(package=name, specifier=rest)


def _version_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in re.split(r"[.\-+]", version):
        digits = re.match(r"\d+", chunk)
        parts.append(int(digits.group(0)) if digits else 0)
    return tuple(parts)


def unbounded(floor: Floor) -> bool:
    """Whether this floor admits every future release.

    True when there is a lower bound and no upper one, which is the default
    shape of a dependency line and the shape that turns somebody else's major
    release into your bug report. ``~=`` and ``==`` bound above; ``>=`` alone
    does not.
    """
    ops = {op for op, _ in floor.clauses}
    if not ops:
        return True
    if ops & {"<", "<=", "==", "~="}:
        return False
    return bool(ops & {">=", ">", "!="})


def admits(floor: Floor, version: str) -> bool:
    """Whether this floor's specifier accepts that version.

    A small, deliberately incomplete comparison: tuple-of-integers ordering over
    the numeric prefix of each component, enough for the release numbers a
    manifest actually carries and not a PEP 440 implementation. Pre-release
    ordering, local versions and epochs are out of scope and the docstring says
    so rather than the code pretending otherwise.
    """
    got = _version_key(version)
    for op, want_raw in floor.clauses:
        want = _version_key(want_raw)
        if op == ">=" and not got >= want:
            return False
        if op == ">" and not got > want:
            return False
        if op == "<=" and not got <= want:
            return False
        if op == "<" and not got < want:
            return False
        if op == "==" and got != want:
            return False
        if op == "!=" and got == want:
            return False
        if op == "~=":
            if not got >= want:
                return False
            if got[: max(len(want) - 1, 1)] != want[: max(len(want) - 1, 1)]:
                return False
    return True


@dataclass(frozen=True, slots=True)
class Breakage:
    """A version of a dependency that a package does not survive.

    Attributes:
        package: The dependency.
        version: The first version at which it breaks.
        symptom: What happens, recorded from running it.
    """

    package: str
    version: str
    symptom: str = ""


def keeps_promise(floor: Floor, breakages: Sequence[Breakage]) -> bool:
    """Whether a declared floor excludes every version known to break the package.

    The check nobody runs. ``mcp>=1.26.0`` reads like care -- it names a
    minimum, it is not bare -- and it admits ``2.2.0``, in which
    ``mcp.server.fastmcp`` no longer exists. A manifest that admits a version
    its own code cannot import is not under-specified; it is **wrong**, and the
    failure lands on whoever installs it next, not on the author, because the
    author's environment resolved to something older months ago.

    A lock file does not save you here: a library publishes a range, and the
    range is what the consumer resolves against.
    """
    return not any(b.package == floor.package and admits(floor, b.version) for b in breakages)


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Provenance:
    """What a listing offers towards the question "is this the author's code".

    Attributes:
        name: The listing.
        repository: Whether it links its source at all.
        repository_id: Whether it carries the forge's immutable id.
        pinned: Whether every package pins an artifact digest.
        namespaced: Whether its identity is a namespace it had to prove.
    """

    name: str
    repository: bool = False
    repository_id: bool = False
    pinned: bool = False
    namespaced: bool = False

    @property
    def score(self) -> int:
        return sum((self.repository, self.repository_id, self.pinned, self.namespaced))


_NAMESPACE = re.compile(r"^[A-Za-z0-9.-]+/[A-Za-z0-9._-]+$")


def provenance(listing: Listing) -> Provenance:
    """What this listing offers towards proving it is what it says it is."""
    packages = listing.packages
    return Provenance(
        name=listing.name,
        repository=bool(listing.repository),
        repository_id=bool(listing.repository_id),
        pinned=bool(packages) and all(p.sha256 for p in packages),
        namespaced=bool(_NAMESPACE.match(listing.name)),
    )


def resurrectable(listing: Listing) -> bool:
    """Whether a deleted-and-recreated repository would go unnoticed for this listing.

    ``repository.id`` is in the registry schema for exactly one reason, and the
    schema says so in its own field description: the forge's id changes when a
    repository is deleted and recreated, so a consumer holding the old id can
    tell that the namespace it trusted has changed hands. A listing that links a
    repository and does not carry its id has published the trust anchor's
    *address* and not the anchor.

    Measured over the whole registry: **3.4%** carry it. This is not a
    theoretical gap; it is the normal case, and a check that has never fired on
    your catalogue is not a check you can skip.
    """
    return bool(listing.repository) and not listing.repository_id


# --------------------------------------------------------------------------
# What installing it costs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Install:
    """One package installed into a throwaway environment, and what it cost.

    Attributes:
        channel: ``npm`` or ``pypi``.
        identifier: What was installed.
        version: The version that resolved.
        units: Distributions on disk afterwards -- wheels, or node packages.
        megabytes: Bytes on disk afterwards, in MB.
        entrypoint: The console script or ``bin`` a consumer runs.
        recorded: When it was measured. A size is a claim about a date.
    """

    channel: str
    identifier: str
    version: str = ""
    units: int = 0
    megabytes: int = 0
    entrypoint: str = ""
    recorded: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "identifier": self.identifier,
            "version": self.version,
            "units": self.units,
            "megabytes": self.megabytes,
            "entrypoint": self.entrypoint,
            "recorded": self.recorded,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Install:
        return cls(
            channel=str(raw["channel"]),
            identifier=str(raw["identifier"]),
            version=str(raw.get("version", "")),
            units=int(raw.get("units", 0)),
            megabytes=int(raw.get("megabytes", 0)),
            entrypoint=str(raw.get("entrypoint", "")),
            recorded=str(raw.get("recorded", "")),
        )


def load_installs(path: str | Path) -> tuple[Install, ...]:
    """Read recorded install measurements."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw["installs"] if isinstance(raw, dict) else raw
    return tuple(Install.from_json(row) for row in rows)


@dataclass(frozen=True, slots=True)
class ChannelRow:
    """What one distribution channel costs, over the packages measured on it.

    Attributes:
        channel: The channel.
        packages: How many were measured.
        median_units: Median distributions installed.
        median_megabytes: Median megabytes installed.
    """

    channel: str
    packages: int
    median_units: float
    median_megabytes: float


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2


def compare_channels(installs: Sequence[Install]) -> tuple[ChannelRow, ...]:
    """One row per channel, in :data:`CHANNELS` order, from measured installs."""
    rows: list[ChannelRow] = []
    for channel in CHANNELS:
        mine = [i for i in installs if i.channel == channel]
        if not mine:
            continue
        rows.append(
            ChannelRow(
                channel=channel,
                packages=len(mine),
                median_units=_median([float(i.units) for i in mine]),
                median_megabytes=_median([float(i.megabytes) for i in mine]),
            )
        )
    return tuple(rows)


def cheapest(rows: Sequence[ChannelRow]) -> tuple[str, str]:
    """The cheapest channel by units, and by megabytes. They need not agree.

    Returns ``(by_units, by_megabytes)``. On this part's measurements they do
    not: npm ships roughly three and a half times the distributions for fewer
    bytes, so "which channel is lighter" has two answers and the one you quote
    is the one your cost model happened to count. Part 08 recorded the general
    form when an index's cost left out its centroid pass -- a decision rule that
    sorts on one column is a decision about that column.
    """
    if not rows:
        return ("", "")
    by_units = min(rows, key=lambda r: (r.median_units, r.channel)).channel
    by_bytes = min(rows, key=lambda r: (r.median_megabytes, r.channel)).channel
    return (by_units, by_bytes)


# --------------------------------------------------------------------------
# The registry itself
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rate:
    """A share of a population, with an interval.

    Attributes:
        field: What was counted.
        count: How many had it.
        total: Out of how many.
        low: Lower bound of a 95% Wilson interval.
        high: Upper bound.
    """

    field: str
    count: int
    total: int
    low: float = 0.0
    high: float = 0.0

    @property
    def rate(self) -> float:
        return self.count / self.total if self.total else 0.0

    def describe(self) -> str:
        return (
            f"{self.field}: {self.count}/{self.total} = {self.rate:.3f} "
            f"[{self.low:.3f}, {self.high:.3f}]"
        )


def _wilson(count: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = count / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True, slots=True)
class Census:
    """A dated recording of a live catalogue.

    The registry is a service, not a file, so this cannot regenerate
    byte-identically and does not claim to: ``recorded`` is part of the data,
    the way :class:`fsllm.contract.Surface` carries the version it was
    introspected at. ``totals`` are counted over the whole active population;
    ``rows`` is a deterministic stride sample of it, committed so that every
    rate reported from ``totals`` can be recomputed rather than trusted.

    Attributes:
        recorded: The date the registry was read.
        total_active: Active servers at that moment.
        totals: Counts over the whole population, by field.
        rows: The committed sample, as reduced listings.
    """

    recorded: str
    total_active: int
    totals: Mapping[str, int] = field(default_factory=dict)
    rows: tuple[Listing, ...] = ()

    def rate(self, name: str) -> Rate:
        return rate(self.totals.get(name, 0), self.total_active, name)


def rate(count: int, total: int, name: str = "") -> Rate:
    """A proportion with a 95% Wilson interval.

    A share without an interval is the same mistake as a difference without
    one, and the repo has held that line since Part 07. Wilson rather than the
    normal approximation because several of the interesting rates here are near
    zero -- ``repository.id`` at 3.4%, ``fileSha256`` at 8.0% -- where the
    normal interval runs below zero and stops meaning anything.
    """
    low, high = _wilson(count, total)
    return Rate(field=name, count=count, total=total, low=low, high=high)


def load_census(path: str | Path) -> Census:
    """Read a committed registry census."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Census(
        recorded=str(raw["recorded"]),
        total_active=int(raw["total_active"]),
        totals=dict(raw.get("totals", {})),
        rows=tuple(Listing.from_json(r) for r in raw.get("rows", ())),
    )


def tool_filled(census: Census) -> tuple[Rate, ...]:
    """Fields whose presence tracks the tooling rather than the author.

    Computed from the committed sample, one :class:`Rate` per field, in a fixed
    order. The pattern to look for is a rate that is either near 1 within one
    package ecosystem and 0 outside it, or uniformly tiny: both mean the field
    is filled when something fills it and left alone otherwise.

    On this part's recording, ``sha256`` is carried by every bundle package and
    by none of the 13,173 others, because the bundler writes it; and
    ``repository_id`` sits at a few percent everywhere, because nothing writes
    it. Part 17 put it as *the default is the lossy branch*; this is the same
    observation from the other end, which is that a field with no default at
    all is a field that stays empty.

    Only fields the rows' own dialect has a slot for are counted. A census of
    ``server.json`` would otherwise report ``reach`` at exactly 0.000 -- a
    clean-looking null produced entirely by the dialect having nowhere to put
    it, which is Part 11's globally-pooled bias all over again. The
    ``allowed-tools`` question belongs where the slot exists, and there the
    answer is that **none of the seven real skills fills it either**.
    """
    rows = census.rows
    total = len(rows)
    counts = {
        "repository": sum(1 for r in rows if r.repository),
        "repository_id": sum(1 for r in rows if r.repository_id),
        "title": sum(1 for r in rows if r.title),
        "credentials": sum(1 for r in rows if any(p.env for p in r.packages)),
        "sha256": sum(1 for r in rows if r.packages and all(p.sha256 for p in r.packages)),
        "reach": sum(1 for r in rows if r.reach),
    }
    dialects = {r.dialect for r in rows} or {"server.json"}
    everywhere = set.intersection(*(set(SLOTS.get(d, ())) for d in dialects))
    keep = {
        "repository": "provenance",
        "repository_id": "provenance",
        "title": "identity",
        "credentials": "credentials",
        "sha256": "provenance",
        "reach": "reach",
    }
    return tuple(
        rate(counts[name], total, name) for name in sorted(counts) if keep[name] in everywhere
    )
