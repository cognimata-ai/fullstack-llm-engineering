"""A knowledge graph over the corpus, and the two searches it makes possible.

Everything in Parts 07 to 11 retrieves *passages*. A passage is the unit because
a passage is what a reader can answer from, and for a question whose answer sits
in one sentence that is exactly right. It stops being right the moment the answer
is a **join**: two facts, in two documents, connected by a third thing the
question never names.

Ask "what is the replacement lead time on SKU-0907". One document says which
supplier ships that SKU. A different document says what that supplier's lead time
is, and -- this is the whole difficulty -- never mentions the SKU. No chunk
contains the answer, so no chunker produces one, so no retriever ranks one, and
every metric in Part 11 scores the failure as a retrieval miss it cannot fix.
Widening ``top_k`` does not help: the second document is not *slightly* below the
cut, it is not similar to the question at all.

A graph makes the join because the join is an edge. That is the honest case for
this part, and it is narrower than the case the ecosystem usually makes:

**A graph is a second arm, not a replacement.** On this curriculum's fifty frozen
questions -- ordinary single-passage lookups -- entity-linked graph search scores
far *below* the hybrid retriever it is offered as an upgrade to, because most
questions name no entity at all and a graph search that links nothing returns
nothing. The measurement is in this part's chapter. It is the reason
:mod:`fsllm.route` exists: the product is not "the graph", it is the decision
about which arm a question goes to, and that decision is a classifier with two
error rates like every other gate in this curriculum.

Four things this module insists on, each of which the audited pool skips:

**An entity is a set of spans, never a string.** Part 07's rule was *gold is a
span in a document, never a chunk id*; the same reasoning applies to a node. A
node whose identity is its surface form silently splits when a second document
spells it differently, and silently merges when two different things spell the
same. :class:`Mention` carries the offsets, :func:`resolve` decides which
mentions are the same thing, and both directions of that decision are scored by
:func:`score_resolution`.

**Every edge carries the sentence it came from.** An edge you cannot trace to a
sentence is an assertion, and an answer assembled from untraceable edges cannot
be checked by :func:`fsllm.cite.verify`. :class:`Edge` therefore holds
``doc_id``, ``start`` and ``end``, which is enough to recover the chunk -- so
graph search returns :class:`fsllm.embed.Hit` objects like any other retriever
and everything downstream is unchanged.

**Extraction quality is the ceiling, and it enters as a power.** A two-hop
answer needs *both* edges. An extractor with 0.7 edge recall answers roughly
0.49 of the two-hop questions, not 0.7 of them, and 0.34 of the three-hop ones.
:func:`score_extraction` measures the recall; the chapter measures the exponent.

**Community detection is checkable, and worth checking.** Louvain is greedy
modularity maximisation and it has a known defect: a community it produces can be
internally *disconnected*, which is nonsense on the face of it -- Leiden's whole
contribution is fixing that. :func:`internally_split` is the property check and
:func:`refine` is the repair. Both run on the real graph in this part's worked
example, because a defect nobody looks for is a defect that ships.

Nothing here is imported by ``import fsllm``. Like :mod:`fsllm.index` and
:mod:`fsllm.hybrid`, a graph is retrieval-side and the facade stays thin.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError

from fsllm.chunk import Chunk
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.harness import llm_call
from fsllm.structured import SchemaViolation, call_structured

__all__ = [
    "PREDICATES",
    "AggregateQuery",
    "AggregateResult",
    "Communities",
    "CommunitySummary",
    "Edge",
    "EdgeReader",
    "Entity",
    "ExtractionScore",
    "ExtractiveSummariser",
    "Extractor",
    "GlobalAnswer",
    "GraphRetriever",
    "KnowledgeGraph",
    "Mention",
    "Merge",
    "ModelExtractor",
    "ModelPlanner",
    "ModelSummariser",
    "Partial",
    "PatternExtractor",
    "RecordedExtractor",
    "Resolution",
    "ResolutionScore",
    "Summariser",
    "Triple",
    "Walk",
    "adjusted_rand",
    "aggregate",
    "build_graph",
    "chunk_for",
    "chunk_index",
    "global_search",
    "internally_split",
    "link",
    "load_pairs",
    "load_triples",
    "local_search",
    "louvain",
    "modularity",
    "normalise_entity",
    "plan_aggregate",
    "predicate_of",
    "refine",
    "resolve",
    "score_extraction",
    "score_resolution",
    "sentence_at",
    "summarise_communities",
]

DEFAULT_HOPS = 2
"""How far graph search walks from a linked entity.

Two, because two is what a join needs and three is where the neighbourhood stops
being about the question. The number is swept in the worked example rather than
assumed: on this corpus one hop answers none of the bridge questions and three
adds nothing but context.
"""

DEFAULT_K = 5
"""Passages a graph search returns, matching :data:`fsllm.rag.DEFAULT_TOP_K`.

The same depth as the vector arm, so a comparison between them is about the arm
rather than about how much text each was allowed to return.
"""

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.'-]*")
_SPACE = re.compile(r"\s+")
_VARIANT = re.compile(
    r"\s+(?:\d+(?:\.\d+)?(?:mm|cm|m|k|p|gb|w)?|single|dual|heavy|quad|wired|wireless)$",
    re.IGNORECASE,
)
"""A trailing size or variant token. See :func:`normalise_entity` -- stripping
this is the *wrong* thing to do on this corpus and the part measures what it
costs."""

_SUFFIX = re.compile(r",?\s+(?:ltd|ltd\.|limited|plc|inc|inc\.|llc|group|co|co\.)$", re.IGNORECASE)
"""A company-form suffix. Stripping this **is** the right thing to do: two
documents writing "Meridian Components Ltd" and "Meridian Components" mean one
company, and a graph that keeps them apart never makes the join."""


def normalise_entity(text: str, *, strip_variant: bool = False) -> str:
    """The key two surface forms share when they are the same thing.

    Lowercased, whitespace collapsed, a trailing company-form suffix removed. A
    definite article at the front goes too, because this corpus writes "The
    Northgate HDMI Cable 2m carries..." in one place and "Northgate HDMI Cable
    2m" in another.

    Args:
        text: A surface form as it appears in a document.
        strip_variant: Also drop a trailing size or variant token, so "Northgate
            HDMI Cable 2m" and "Northgate HDMI Cable 5m" collapse to one key.
            **Off by default and it should stay off.** It raises recall on the
            company names and it merges twenty-four products into fourteen,
            which is how a graph comes to hold two prices for one SKU and answer
            a question about a two-metre cable with a five-metre cable's figure.
            The flag exists so :func:`score_resolution` can price the mistake
            instead of the chapter asserting it.

    Returns:
        The key. Empty input gives an empty key, which never matches anything.
    """
    value = _SPACE.sub(" ", text.strip()).lower()
    if value.startswith("the "):
        value = value[4:]
    value = _SUFFIX.sub("", value).strip()
    if strip_variant:
        value = _VARIANT.sub("", value).strip()
    return value


@dataclass(frozen=True, slots=True)
class Mention:
    """One surface form, where it was written.

    Attributes:
        text: The surface form exactly as the document spells it.
        doc_id: Which document.
        start: Character offset into the document text, inclusive.
        end: Character offset, exclusive.
    """

    text: str
    doc_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Entity:
    """A node: one thing, and every way the corpus spells it.

    Attributes:
        key: The resolved identity. Stable across surface forms.
        label: The form to show a human -- the longest surface seen, which is
            usually the most complete one.
        aliases: Every distinct surface form that resolved to this key.
        mentions: Every span, so a node can be traced back to text.
    """

    key: str
    label: str
    aliases: tuple[str, ...] = ()
    mentions: tuple[Mention, ...] = ()

    @property
    def documents(self) -> tuple[str, ...]:
        """Documents this entity is mentioned in, in first-seen order."""
        seen: dict[str, None] = {}
        for mention in self.mentions:
            seen.setdefault(mention.doc_id, None)
        return tuple(seen)


@dataclass(frozen=True, slots=True)
class Merge:
    """Two surface forms judged to be the same thing, and why.

    Kept because a merge is a *decision*, and a decision with no recorded reason
    cannot be audited when the answer it produced turns out to be wrong.
    """

    kept: str
    absorbed: str
    reason: str


@dataclass(frozen=True, slots=True)
class Resolution:
    """Which surface forms are the same thing.

    Attributes:
        canonical: Every surface form seen, mapped to its entity key.
        entities: Key to :class:`Entity`.
        merges: Every non-trivial merge, with its reason.
    """

    canonical: Mapping[str, str]
    entities: Mapping[str, Entity]
    merges: tuple[Merge, ...] = ()

    def key_for(self, surface: str) -> str | None:
        """The entity key for a surface form, or ``None`` if it was never seen."""
        direct = self.canonical.get(surface)
        if direct is not None:
            return direct
        return self.canonical.get(normalise_entity(surface))

    def same(self, left: str, right: str) -> bool:
        """Whether two surface forms resolved to one entity."""
        a, b = self.key_for(left), self.key_for(right)
        return a is not None and a == b

    def __len__(self) -> int:
        return len(self.entities)


def resolve(
    mentions: Sequence[Mention],
    *,
    aliases: Mapping[str, str] | None = None,
    strip_variant: bool = False,
) -> Resolution:
    """Group surface forms into entities.

    Three rules, in order, and the order is the design:

    1. **A declared alias wins.** ``aliases`` maps a surface form to the key it
       belongs to. This is where knowledge that cannot be derived goes -- that
       "Fleetline" is "Fleetline Logistics" is a fact about the world, not a
       fact about the strings.
    2. **Otherwise the normalised form is the key.** :func:`normalise_entity`
       decides, and its ``strip_variant`` flag is the knob this part measures.
    3. **Nothing else merges.** No edit distance, no embedding similarity. Both
       are available and both trade a missed merge for a false one at a
       threshold nobody can set without labels -- which is what
       :func:`score_resolution` is for.

    Args:
        mentions: Every surface form found, with its span.
        aliases: Surface form to entity key, applied before normalisation.
        strip_variant: Passed to :func:`normalise_entity`.

    Returns:
        A :class:`Resolution`. Its ``merges`` records every case where two
        distinct surface forms ended up as one entity, which is the list to read
        when an answer joins two things that are not the same.
    """
    declared = {normalise_entity(k): v for k, v in (aliases or {}).items()}
    grouped: dict[str, list[Mention]] = defaultdict(list)
    surfaces: dict[str, dict[str, None]] = defaultdict(dict)
    canonical: dict[str, str] = {}
    reasons: dict[str, str] = {}
    for mention in mentions:
        plain = normalise_entity(mention.text)
        if plain in declared:
            key, reason = declared[plain], "declared alias"
        else:
            key = normalise_entity(mention.text, strip_variant=strip_variant)
            reason = "variant stripped" if strip_variant and key != plain else "normalised form"
        if not key:
            continue
        grouped[key].append(mention)
        surfaces[key][mention.text] = None
        canonical[mention.text] = key
        canonical[plain] = key
        reasons.setdefault(mention.text, reason)
    entities: dict[str, Entity] = {}
    merges: list[Merge] = []
    for key, group in grouped.items():
        forms = tuple(surfaces[key])
        label = max(forms, key=len)
        entities[key] = Entity(key=key, label=label, aliases=forms, mentions=tuple(group))
        for other in forms:
            if other != label:
                merges.append(Merge(kept=label, absorbed=other, reason=reasons.get(other, "")))
    return Resolution(canonical=canonical, entities=entities, merges=tuple(merges))


@dataclass(frozen=True, slots=True)
class ResolutionScore:
    """Entity resolution as a classifier, with both error rates.

    The two mistakes are not interchangeable and adding them together loses the
    only thing that distinguishes them.

    A **missed merge** costs a join: the question retrieves nothing and the
    system says it does not know, which is the failure mode a user forgives.

    A **false merge** costs the truth: the graph now holds one node where the
    world holds two, the walk crosses between them, and the answer comes back
    fluent, cited, and about a different product. That is worse than silence and
    it is invisible to every retrieval metric in Part 11, because the retrieval
    succeeded.

    Attributes:
        true_merge: Pairs that are the same thing and resolved together.
        false_merge: Pairs that are different things and resolved together.
        missed_merge: Pairs that are the same thing and did not.
        true_split: Pairs that are different things and stayed apart.
    """

    true_merge: int
    false_merge: int
    missed_merge: int
    true_split: int

    @property
    def pairs(self) -> int:
        return self.true_merge + self.false_merge + self.missed_merge + self.true_split

    @property
    def precision(self) -> float:
        """Of the merges made, how many were right."""
        made = self.true_merge + self.false_merge
        return self.true_merge / made if made else 0.0

    @property
    def recall(self) -> float:
        """Of the merges that should have been made, how many were."""
        should = self.true_merge + self.missed_merge
        return self.true_merge / should if should else 0.0

    @property
    def false_merge_rate(self) -> float:
        """Of the pairs that are genuinely different, how many were merged anyway."""
        different = self.false_merge + self.true_split
        return self.false_merge / different if different else 0.0

    def summarise(self) -> str:
        return (
            f"resolution: precision {self.precision:.3f} recall {self.recall:.3f} "
            f"false-merge rate {self.false_merge_rate:.3f} "
            f"({self.false_merge} false, {self.missed_merge} missed, {self.pairs} pairs)"
        )


def score_resolution(
    pairs: Sequence[tuple[str, str, bool]],
    resolution: Resolution,
) -> ResolutionScore:
    """Score a resolution against labelled pairs.

    Args:
        pairs: ``(left, right, same)`` -- two surface forms and whether they
            name the same thing in the world. Labelled by a person; the point
            of the exercise is that no rule produces this column.
        resolution: What the resolver decided.

    Returns:
        A :class:`ResolutionScore`. A pair naming a surface form the resolution
        never saw counts as *not merged*, which is the correct reading: an
        entity that was never extracted cannot be joined to anything.
    """
    counts = {"tm": 0, "fm": 0, "mm": 0, "ts": 0}
    for left, right, same in pairs:
        merged = resolution.same(left, right)
        if same and merged:
            counts["tm"] += 1
        elif same:
            counts["mm"] += 1
        elif merged:
            counts["fm"] += 1
        else:
            counts["ts"] += 1
    return ResolutionScore(
        true_merge=counts["tm"],
        false_merge=counts["fm"],
        missed_merge=counts["mm"],
        true_split=counts["ts"],
    )


# --- extraction ---------------------------------------------------------------

PREDICATES: tuple[str, ...] = (
    "in_category",
    "stocked_as",
    "priced_at",
    "warranty_term",
    "transit_time",
    "supplies",
    "lead_time",
    "certified_as",
    "serves",
    "claim_window",
)
"""The relation vocabulary this part works in.

Closed, and deliberately so. An open vocabulary is what an LLM extractor
produces and it is the reason two runs of the same extractor over the same
corpus give you ``supplied_by``, ``supplier`` and ``is supplied by`` as three
predicates -- after which no query matches and no aggregate is computable. Fixing
the vocabulary moves the cost from query time to schema time, which is where a
cost you pay once belongs.
"""


@dataclass(frozen=True, slots=True)
class Triple:
    """One extracted relation, and the text it was read from.

    Attributes:
        subject: Surface form of the head, as written.
        predicate: One of :data:`PREDICATES`.
        obj: Surface form of the tail, as written. Often a literal -- a price, a
            warranty term, a lead time -- because a literal is a perfectly good
            node and pretending otherwise means the aggregate cannot be asked.
        doc_id: Which document.
        start: Character offset of the evidence, inclusive.
        end: Character offset, exclusive.
        sentence: The enclosing sentence, kept so a person can check the edge
            without opening the file.
    """

    subject: str
    predicate: str
    obj: str
    doc_id: str
    start: int
    end: int
    sentence: str = ""

    @property
    def signature(self) -> tuple[str, str, str]:
        """Identity for scoring: the triple, normalised, without its provenance."""
        return (
            normalise_entity(self.subject),
            self.predicate,
            normalise_entity(self.obj),
        )


@runtime_checkable
class Extractor(Protocol):
    """Turn one document's text into relations."""

    name: str

    def extract(self, doc_id: str, text: str) -> list[Triple]: ...


_TITLE = re.compile(r"\A(?P<title>[^\n(]+?)(?:\s*\((?P<sku>SKU-\d+)\))?\s*$", re.MULTILINE)
_SENTENCE_BOUNDS = re.compile(r"(?<=[.!?])\s+(?=[A-Z(|])")

_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("in_category", re.compile(r"\*Category:\s*(?P<obj>[A-Za-z ]+?)\s*\*"), True),
    (
        "stocked_as",
        re.compile(r"(?P<subj>[A-Z][\w' -]{3,60}?)?\s*is stocked as (?P<obj>SKU-\d+)"),
        False,
    ),
    ("priced_at", re.compile(r"sells for (?P<obj>\d+\.\d{2}) pounds"), False),
    (
        "warranty_term",
        re.compile(r"(?P<subj>[A-Z][\w' -]{3,60}?) carries a (?P<obj>\d+-year) warranty"),
        False,
    ),
    (
        "transit_time",
        re.compile(
            r"[Dd]elivery to (?P<subj>(?:the )?[A-Z][\w' -]+?) takes (?P<obj>[a-z]+ working days?)"
        ),
        False,
    ),
    (
        "supplies",
        re.compile(
            r"(?P<subj>[A-Z][\w' -]{3,60}?) supplies (?P<obj>SKU-\d+(?:[,]? (?:and )?SKU-\d+)*)"
        ),
        False,
    ),
    (
        "lead_time",
        re.compile(
            r"(?P<subj>[A-Z][\w' -]{3,60}?) quotes a replacement lead time of (?P<obj>[a-z]+ working days)"
        ),
        False,
    ),
    (
        "certified_as",
        re.compile(r"(?P<subj>[A-Z][\w' -]{3,60}?) holds certification (?P<obj>[A-Z]{2}-\d{4})"),
        False,
    ),
    (
        "serves",
        re.compile(
            r"(?P<subj>[A-Z][\w' -]{3,60}?) serves (?P<obj>[A-Za-z][\w' -]+(?:,? and [\w' -]+)*)"
        ),
        False,
    ),
    (
        "claim_window",
        re.compile(
            r"(?P<subj>[A-Z][\w' -]{3,60}?) accepts a loss claim within (?P<obj>[a-z-]+(?: [a-z-]+)? days)"
        ),
        False,
    ),
)

_LIST = re.compile(r",\s*|\s+and\s+")


def sentence_at(text: str, start: int, end: int) -> tuple[int, int, str]:
    """The sentence containing ``[start, end)``, as ``(start, end, text)``.

    An edge's evidence is a sentence, not a match. A triple located by a short
    fragment -- which is how the authored gold in this part is written, so that a
    corpus change breaks the fixture loudly -- would otherwise carry that
    fragment as its evidence, and a reader answering from the edge would return
    half a clause. That was a real bug: the first run of this part's worked
    example had the hand-read graph answering *fewer* joins than the extracted
    one, because its evidence had been truncated at the locator.
    """
    left = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
    right = text.find(". ", end)
    if right == -1:
        right = text.find("\n", end)
    lo = 0 if left == -1 else left + 1
    hi = len(text) if right == -1 else right + 1
    return lo, hi, _SPACE.sub(" ", text[lo:hi]).strip()


@dataclass(slots=True)
class PatternExtractor:
    """A lexical extractor: ten relations, ten regular expressions.

    Deterministic, offline, free, and **it only sees relations somebody wrote a
    pattern for**. That last clause is the honest reason the audited pool reaches
    for a model here, and this part measures the gap rather than repeating the
    claim: :func:`score_extraction` runs this over documents nobody wrote it for
    and reports what it missed.

    One deliberate hack is worth naming because it is the kind of thing that
    works on a templated corpus and silently fails on a real one. This corpus
    writes "It is stocked as SKU-0907", so the subject of a great many sentences
    is a pronoun. Rather than pretend, the extractor carries a **document-level
    default subject** taken from the ``# Title`` line and uses it when a pattern
    finds no explicit head. That is coreference resolution the way a stopped
    clock is a clock: right on this corpus, wrong the first time a document talks
    about two things.

    Attributes:
        name: Appears in reports.
        subject_from_title: Use the title as the head when the sentence has no
            explicit one. Turn it off to see what the hack was worth.
    """

    name: str = "pattern"
    subject_from_title: bool = True

    def extract(self, doc_id: str, text: str) -> list[Triple]:
        title = ""
        match = _TITLE.search(text)
        if match is not None:
            title = match.group("title").strip()
        found: list[Triple] = []
        seen: set[tuple[str, str, str]] = set()
        for predicate, pattern, subject_is_document in _PATTERNS:
            for hit in pattern.finditer(text):
                groups = hit.groupdict()
                if subject_is_document:
                    subject = doc_id
                else:
                    explicit = (groups.get("subj") or "").strip()
                    if not explicit and not self.subject_from_title:
                        continue
                    subject = explicit or title
                if not subject:
                    continue
                raw = groups["obj"].strip()
                objects = _LIST.split(raw) if predicate in {"supplies", "serves"} else [raw]
                for obj in objects:
                    value = obj.strip().rstrip(".")
                    if not value:
                        continue
                    key = (normalise_entity(subject), predicate, normalise_entity(value))
                    if key in seen:
                        continue
                    seen.add(key)
                    found.append(
                        Triple(
                            subject=subject,
                            predicate=predicate,
                            obj=value,
                            doc_id=doc_id,
                            start=hit.start(),
                            end=hit.end(),
                            sentence=sentence_at(text, hit.start(), hit.end())[2],
                        )
                    )
        return found


@dataclass(slots=True)
class RecordedExtractor:
    """Replays a committed extraction, so the graph is the same every run.

    Attributes:
        triples: By ``doc_id``.
        source: How the file was produced -- ``authored`` when a person read the
            documents and wrote the relations down, ``derived`` when a committed
            generator wrote both the document and its relations. The distinction
            is load-bearing: a derived gold measures a pattern against the
            pattern that produced it, which is not a measurement at all.
        name: Appears in reports.
    """

    triples: Mapping[str, tuple[Triple, ...]]
    source: str
    name: str = "recorded"

    def extract(self, doc_id: str, text: str) -> list[Triple]:
        return list(self.triples.get(doc_id, ()))

    def documents(self) -> tuple[str, ...]:
        return tuple(sorted(self.triples))

    def all(self) -> list[Triple]:
        return [t for doc in sorted(self.triples) for t in self.triples[doc]]


def load_triples(path: Path | str) -> RecordedExtractor:
    """Read a committed triple file.

    Raises:
        ConfigError: The file does not declare a ``source``. Same rule as
            :func:`fsllm.rewrite.load_rewrites`: a fixture that does not say
            whether a person or a generator wrote it cannot be read honestly six
            months later, and this one is a *gold standard* -- the number every
            extraction claim in the part is measured against.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    source = str(payload.get("source", ""))
    if not source:
        raise ConfigError(f"{path} does not declare a `source`; see fsllm.graph.load_triples")
    grouped: dict[str, list[Triple]] = defaultdict(list)
    for item in payload["triples"]:
        triple = Triple(
            subject=str(item["subject"]),
            predicate=str(item["predicate"]),
            obj=str(item["object"]),
            doc_id=str(item["doc_id"]),
            start=int(item["start"]),
            end=int(item["end"]),
            sentence=str(item.get("sentence", "")),
        )
        if triple.predicate not in PREDICATES:
            raise ConfigError(
                f"{path} uses predicate {triple.predicate!r}, which is not in "
                f"fsllm.graph.PREDICATES. An open vocabulary is how a graph ends up "
                "with three names for one relation and no query that matches."
            )
        grouped[triple.doc_id].append(triple)
    return RecordedExtractor(
        triples={doc: tuple(items) for doc, items in grouped.items()},
        source=source,
        name=f"recorded({source})",
    )


def load_pairs(path: Path | str) -> tuple[tuple[str, str, bool], ...]:
    """Read the labelled entity pairs from the same authored file.

    ``(left, right, same)``, where ``same`` is a person's judgement about the
    world and not a property of the strings. It has to be: "Meridian Components
    Ltd" and "Meridian Components" are one company and "Meridian Components" and
    "Meridian Logistics" are two, and no normalisation rule knows the difference
    without being told.

    Raises:
        ConfigError: The file declares no ``source``, or carries no pairs. A
            resolver scored against an empty set reports perfect precision.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(payload.get("source", "")):
        raise ConfigError(f"{path} does not declare a `source`; see fsllm.graph.load_pairs")
    pairs = payload.get("pairs") or []
    if not pairs:
        raise ConfigError(f"{path} carries no labelled pairs; see fsllm.graph.score_resolution")
    return tuple((str(item["left"]), str(item["right"]), bool(item["same"])) for item in pairs)


class _ExtractedTriple(BaseModel):
    """One relation, as a model is asked to return it."""

    subject: str = Field(description="The head, copied from the text exactly as written.")
    predicate: str = Field(description="One of the allowed relation names, exactly.")
    object: str = Field(description="The tail, copied from the text exactly as written.")
    sentence: str = Field(description="The sentence this was read from, copied verbatim.")


class _Extraction(BaseModel):
    """What an extracting model returns for one document."""

    triples: list[_ExtractedTriple] = Field(default_factory=list)


EXTRACT_SYSTEM = (
    "Read the document and list the relations it states, using only the relation names "
    "given. Copy every subject, object and sentence verbatim from the document. Do not "
    "infer a relation the text does not state, do not add facts you know from elsewhere, "
    "and return nothing rather than guessing."
)


@dataclass(slots=True)
class ModelExtractor:
    """The real extractor, on whichever path is configured.

    It **raises** rather than degrading. That is the opposite of
    :class:`fsllm.rewrite.ModelRewriter` and the same rule as
    :class:`fsllm.judge.ModelJudge`: a failed rewrite costs a worse ranking,
    while an extraction that quietly returns nothing produces a graph with a
    hole in it, and a hole in a graph is a question that gets answered "I don't
    know" for a reason nobody will find.

    The verbatim requirement is not politeness. An edge whose sentence the model
    paraphrased cannot be located in the document, so the offsets are wrong, so
    the citation is wrong, so :func:`fsllm.cite.verify` reports a claim as
    unsupported against its own source. Every span this class produces is found
    by searching the document for the returned sentence; a sentence that is not
    in the document is dropped and counted.
    """

    name: str = "model"
    predicates: tuple[str, ...] = PREDICATES
    max_repairs: int = 1
    dropped: int = 0

    def extract(self, doc_id: str, text: str) -> list[Triple]:
        prompt = f"Relation names: {', '.join(self.predicates)}\n\nDocument `{doc_id}`:\n\n{text}"
        reply = call_structured(
            prompt,
            _Extraction,
            system=EXTRACT_SYSTEM,
            max_repairs=self.max_repairs,
            tag="graph.extract",
        )
        found: list[Triple] = []
        for item in reply.value.triples:
            if item.predicate not in self.predicates:
                self.dropped += 1
                continue
            start = text.find(item.sentence.strip()) if item.sentence.strip() else -1
            if start < 0:
                self.dropped += 1
                continue
            found.append(
                Triple(
                    subject=item.subject.strip(),
                    predicate=item.predicate,
                    obj=item.object.strip(),
                    doc_id=doc_id,
                    start=start,
                    end=start + len(item.sentence.strip()),
                    sentence=item.sentence.strip(),
                )
            )
        return found


@dataclass(frozen=True, slots=True)
class ExtractionScore:
    """How much of the graph an extractor actually found.

    Attributes:
        found: Triples the extractor produced that the gold also has.
        spurious: Triples it produced that the gold does not have.
        missing: Gold triples it did not produce.
        by_predicate: Recall per relation, because a single number hides that an
            extractor can be perfect on the templated relations and blind to the
            one the join needs.
    """

    found: int
    spurious: int
    missing: int
    by_predicate: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    missed: tuple[tuple[str, str, str], ...] = ()

    @property
    def gold(self) -> int:
        return self.found + self.missing

    @property
    def precision(self) -> float:
        produced = self.found + self.spurious
        return self.found / produced if produced else 0.0

    @property
    def recall(self) -> float:
        return self.found / self.gold if self.gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def two_hop_ceiling(self, hops: int = 2) -> float:
        """Recall raised to the path length: the share of joins still available.

        A two-hop answer needs both edges, so an extractor at 0.7 answers about
        0.49 of them. The number is an upper bound and an approximation -- edge
        failures are not independent, and on this corpus they are correlated by
        relation -- but the *shape* is the point. Extraction recall does not
        enter a graph pipeline linearly.
        """
        return self.recall**hops

    def summarise(self) -> str:
        return (
            f"extraction: precision {self.precision:.3f} recall {self.recall:.3f} "
            f"f1 {self.f1:.3f} ({self.found} found, {self.missing} missed, "
            f"{self.spurious} spurious)"
        )


def score_extraction(gold: Sequence[Triple], got: Sequence[Triple]) -> ExtractionScore:
    """Score an extractor against a hand-read gold standard.

    Matching is on the normalised ``(subject, predicate, object)`` signature and
    ignores the span, because two extractors can read the same relation from two
    different sentences and both be right. The span still has to exist -- it is
    what makes the edge citable -- but it is not part of the identity.
    """
    want = {t.signature: t for t in gold}
    have = {t.signature: t for t in got}
    found = sorted(want.keys() & have.keys())
    missing = sorted(want.keys() - have.keys())
    spurious = sorted(have.keys() - want.keys())
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for signature in want:
        per[signature[1]][1] += 1
    for signature in found:
        per[signature[1]][0] += 1
    return ExtractionScore(
        found=len(found),
        spurious=len(spurious),
        missing=len(missing),
        by_predicate={k: (v[0], v[1]) for k, v in sorted(per.items())},
        missed=tuple(missing),
    )


# --- the graph ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Edge:
    """One relation between two resolved entities, with its evidence.

    Attributes:
        subject: Entity key of the head.
        obj: Entity key of the tail.
        predicate: One of :data:`PREDICATES`.
        doc_id: Document the relation was read from.
        start: Character offset of the evidence, inclusive.
        end: Character offset, exclusive.
        sentence: The enclosing sentence.
        subject_label: Display form of the head.
        object_label: Display form of the tail.
    """

    subject: str
    predicate: str
    obj: str
    doc_id: str
    start: int
    end: int
    sentence: str = ""
    subject_label: str = ""
    object_label: str = ""

    def other(self, key: str) -> str:
        """The end that is not ``key``. Traversal is undirected; reporting is not."""
        return self.obj if key == self.subject else self.subject

    def describe(self) -> str:
        return (
            f"{self.subject_label or self.subject} --{self.predicate}--> "
            f"{self.object_label or self.obj}"
        )


@dataclass(frozen=True, slots=True)
class Walk:
    """What a graph search actually did, kept so the answer can be explained.

    Attributes:
        seeds: Entity keys the question linked to.
        reached: Every key reached, mapped to its hop distance from a seed.
        edges: The edges traversed, in the order they were crossed.
    """

    seeds: tuple[str, ...]
    reached: Mapping[str, int]
    edges: tuple[Edge, ...]

    @property
    def hops(self) -> int:
        return max(self.reached.values()) if self.reached else 0

    def path_text(self, limit: int = 6) -> str:
        return "\n".join(f"  {edge.describe()}" for edge in self.edges[:limit])


@dataclass(frozen=True, slots=True)
class KnowledgeGraph:
    """Entities, the relations between them, and where each relation was written.

    Traversal is **undirected** and reporting is **directed**. A join does not
    care which way the sentence was phrased -- "Meridian supplies SKU-0907" is
    the same bridge whether you arrive from the supplier or the SKU -- but an
    explanation that reverses the relation is wrong, so :class:`Edge` keeps its
    direction and :meth:`Edge.other` is the only thing that ignores it.

    Attributes:
        entities: Key to :class:`Entity`.
        edges: Every relation, in extraction order.
        adjacency: Entity key to the indices of the edges touching it.
    """

    entities: Mapping[str, Entity]
    edges: tuple[Edge, ...]
    adjacency: Mapping[str, tuple[int, ...]]

    def __len__(self) -> int:
        return len(self.entities)

    @property
    def order(self) -> int:
        """Nodes."""
        return len(self.entities)

    @property
    def size(self) -> int:
        """Edges."""
        return len(self.edges)

    def label(self, key: str) -> str:
        entity = self.entities.get(key)
        return entity.label if entity is not None else key

    def degree(self, key: str) -> int:
        return len(self.adjacency.get(key, ()))

    def edges_at(self, key: str) -> list[Edge]:
        return [self.edges[i] for i in self.adjacency.get(key, ())]

    def neighbours(self, key: str, hops: int = 1) -> dict[str, int]:
        """Every key within ``hops`` of ``key``, mapped to its distance.

        Breadth-first, so the distance is the shortest one. ``key`` itself is in
        the result at distance zero, which is what makes a one-hop walk from a
        linked entity include the entity's own sentences.
        """
        return dict(self.walk((key,), hops).reached)

    def walk(self, seeds: Sequence[str], hops: int = DEFAULT_HOPS) -> Walk:
        """Breadth-first from every seed at once, recording what was crossed."""
        known = [s for s in seeds if s in self.entities]
        reached: dict[str, int] = {s: 0 for s in known}
        crossed: list[Edge] = []
        seen_edges: set[int] = set()
        queue: deque[str] = deque(known)
        while queue:
            key = queue.popleft()
            depth = reached[key]
            if depth >= hops:
                continue
            for index in self.adjacency.get(key, ()):
                edge = self.edges[index]
                if index not in seen_edges:
                    seen_edges.add(index)
                    crossed.append(edge)
                other = edge.other(key)
                if other not in reached:
                    reached[other] = depth + 1
                    queue.append(other)
        return Walk(seeds=tuple(known), reached=reached, edges=tuple(crossed))

    def without(self, predicates: Iterable[str]) -> KnowledgeGraph:
        """The same graph with some relations removed.

        Used to answer a question the community half of this part turns on: how
        much of the structure is content, and how much is a metadata field that
        was already in the documents?
        """
        drop = set(predicates)
        kept = tuple(edge for edge in self.edges if edge.predicate not in drop)
        return _assemble(self.entities, kept)

    def components(self) -> list[tuple[str, ...]]:
        """Connected components, largest first. A graph in pieces cannot join."""
        seen: set[str] = set()
        out: list[tuple[str, ...]] = []
        for key in sorted(self.entities):
            if key in seen:
                continue
            group = self.walk((key,), hops=len(self.entities)).reached
            seen |= set(group)
            out.append(tuple(sorted(group)))
        return sorted(out, key=len, reverse=True)


def _assemble(entities: Mapping[str, Entity], edges: Sequence[Edge]) -> KnowledgeGraph:
    adjacency: dict[str, list[int]] = defaultdict(list)
    for index, edge in enumerate(edges):
        adjacency[edge.subject].append(index)
        if edge.obj != edge.subject:
            adjacency[edge.obj].append(index)
    keys = set(adjacency)
    kept = {k: v for k, v in entities.items() if k in keys}
    for key in keys - set(kept):
        kept[key] = Entity(key=key, label=key)
    return KnowledgeGraph(
        entities=kept,
        edges=tuple(edges),
        adjacency={k: tuple(v) for k, v in adjacency.items()},
    )


def build_graph(
    triples: Sequence[Triple],
    *,
    aliases: Mapping[str, str] | None = None,
    strip_variant: bool = False,
    resolution: Resolution | None = None,
) -> tuple[KnowledgeGraph, Resolution]:
    """Resolve the mentions in a triple set, then wire them together.

    The two steps are returned together on purpose. A graph without the
    resolution that produced it cannot be debugged: the interesting failures are
    all of the form "these two nodes should have been one" or "these two nodes
    should not have been", and neither is visible in the graph alone.

    A mention's span is the *evidence* span of the relation it appeared in
    rather than the offsets of the surface form itself. That is a real
    approximation and it is stated rather than hidden: it is enough to recover
    the chunk and the sentence, which is what provenance is for here, and it is
    not enough to highlight the words.
    """
    mentions: list[Mention] = []
    for triple in triples:
        for surface in (triple.subject, triple.obj):
            mentions.append(
                Mention(text=surface, doc_id=triple.doc_id, start=triple.start, end=triple.end)
            )
    settled = resolution or resolve(mentions, aliases=aliases, strip_variant=strip_variant)
    edges: list[Edge] = []
    for triple in triples:
        subject = settled.key_for(triple.subject)
        obj = settled.key_for(triple.obj)
        if subject is None or obj is None or subject == obj:
            continue
        edges.append(
            Edge(
                subject=subject,
                predicate=triple.predicate,
                obj=obj,
                doc_id=triple.doc_id,
                start=triple.start,
                end=triple.end,
                sentence=triple.sentence,
                subject_label=settled.entities[subject].label,
                object_label=settled.entities[obj].label,
            )
        )
    return _assemble(settled.entities, edges), settled


# --- communities --------------------------------------------------------------

Weights = dict[str, dict[str, float]]


def _weights(graph: KnowledgeGraph) -> Weights:
    """Collapse parallel edges into weights. Two documents stating one relation
    twice is stronger evidence for that link, and modularity is defined on
    weights, so throwing the multiplicity away loses information for free."""
    out: Weights = defaultdict(lambda: defaultdict(float))
    for edge in graph.edges:
        if edge.subject == edge.obj:
            continue
        out[edge.subject][edge.obj] += 1.0
        out[edge.obj][edge.subject] += 1.0
    for key in graph.entities:
        out.setdefault(key, defaultdict(float))
    return {u: dict(v) for u, v in out.items()}


def modularity(
    graph: KnowledgeGraph,
    assignment: Mapping[str, int],
    *,
    resolution: float = 1.0,
) -> float:
    """Newman-Girvan modularity of a partition.

    The fraction of edge weight inside communities, minus what a random graph
    with the same degrees would have had. Positive means the partition found
    more structure than degree alone explains; around zero means it found none.

    It is worth knowing what modularity cannot tell you, because this part runs
    into both limits. It has a **resolution limit** -- below a size that depends
    on the whole graph, real communities get merged and the score goes up -- and
    it is happy to score a partition highly when that partition is
    :func:`internally_split`, which is nonsense on its face.
    """
    w = _weights(graph)
    degree = {u: sum(v.values()) for u, v in w.items()}
    m2 = sum(degree.values())
    if m2 == 0:
        return 0.0
    inside: dict[int, float] = defaultdict(float)
    total: dict[int, float] = defaultdict(float)
    for u, links in w.items():
        cu = assignment.get(u)
        if cu is None:
            continue
        total[cu] += degree[u]
        for v, weight in links.items():
            if assignment.get(v) == cu:
                inside[cu] += weight
    return sum(inside[c] / m2 - resolution * (total[c] / m2) ** 2 for c in total)


@dataclass(frozen=True, slots=True)
class Communities:
    """A partition of the graph's nodes, and what it scored.

    Attributes:
        assignment: Entity key to community id. Ids are renumbered by size, so
            community 0 is always the largest and two runs are comparable.
        modularity: What :func:`modularity` scored this partition.
        levels: How many aggregation passes Louvain needed.
        split: Community ids whose induced subgraph is **disconnected** -- the
            defect Leiden exists to fix. Empty after :func:`refine`.
    """

    assignment: Mapping[str, int]
    modularity: float
    levels: int = 1
    split: tuple[int, ...] = ()
    resolution: float = 1.0
    """The resolution parameter the score was computed at.

    Carried rather than assumed, because two modularities at two resolutions are
    two numbers. The first version of :func:`refine` recomputed at the default
    and reported a gain of +0.086 over a run made at 2.0 -- two scales, one
    subtraction. At the run's own resolution the gain is +0.0012, and the sign
    is the interesting part: see :func:`refine`.
    """

    def __len__(self) -> int:
        return len(set(self.assignment.values()))

    def groups(self) -> dict[int, tuple[str, ...]]:
        out: dict[int, list[str]] = defaultdict(list)
        for key, cid in self.assignment.items():
            out[cid].append(key)
        return {cid: tuple(sorted(keys)) for cid, keys in sorted(out.items())}

    def sizes(self) -> list[int]:
        return [len(keys) for _, keys in sorted(self.groups().items())]

    def summarise(self) -> str:
        tail = f", {len(self.split)} internally split" if self.split else ""
        gamma = "" if self.resolution == 1.0 else f" at gamma={self.resolution:g}"
        return (
            f"{len(self)} communities, modularity {self.modularity:+.3f}{gamma}, "
            f"{self.levels} level(s){tail}"
        )


def _renumber(assignment: Mapping[str, object]) -> dict[str, int]:
    """Community ids by size, largest first, so two runs can be compared."""
    counts = Counter(assignment.values())
    order = sorted(counts, key=lambda c: (-counts[c], str(c)))
    index = {c: i for i, c in enumerate(order)}
    return {key: index[value] for key, value in assignment.items()}


def _local_moving(
    w: Weights,
    assignment: dict[str, str],
    order: Sequence[str],
    resolution: float,
) -> bool:
    degree = {u: sum(v.values()) for u, v in w.items()}
    m2 = sum(degree.values())
    if m2 == 0:
        return False
    total: dict[str, float] = defaultdict(float)
    for node, community in assignment.items():
        total[community] += degree[node]
    moved = False
    for node in order:
        current = assignment[node]
        total[current] -= degree[node]
        links: dict[str, float] = defaultdict(float)
        for other, weight in w[node].items():
            if other != node:
                links[assignment[other]] += weight
        best, gain = (
            current,
            links.get(current, 0.0) - resolution * total[current] * degree[node] / m2,
        )
        for community, shared in links.items():
            candidate = shared - resolution * total[community] * degree[node] / m2
            if candidate > gain + 1e-12:
                best, gain = community, candidate
        total[best] += degree[node]
        if best != current:
            assignment[node] = best
            moved = True
    return moved


def _aggregate_weights(w: Weights, assignment: Mapping[str, str]) -> Weights:
    out: Weights = defaultdict(lambda: defaultdict(float))
    for node, links in w.items():
        cu = assignment[node]
        for other, weight in links.items():
            out[cu][assignment[other]] += weight
    return {u: dict(v) for u, v in out.items()}


def louvain(
    graph: KnowledgeGraph,
    *,
    seed: int = 0,
    resolution: float = 1.0,
    max_levels: int = 10,
) -> Communities:
    """Greedy modularity maximisation, the Blondel et al. way.

    Two phases, repeated: move every node to whichever neighbouring community
    raises modularity most, then collapse each community to a single node and do
    it again. It is fast, it is what almost every "GraphRAG" implementation
    means by community detection, and it has a defect that matters here.

    **Louvain can return a community that is internally disconnected.** A node
    can be moved out from between the two halves it was holding together, and
    nothing in the algorithm ever checks. Leiden's contribution is a refinement
    phase that makes that impossible. This module does not vendor Leiden -- it
    ships the *check*, :func:`internally_split`, and the *repair*,
    :func:`refine`, so the defect is measured on your own graph rather than
    taken on trust.

    Node order changes the result, so it is seeded and the seed is reported. Two
    Louvain runs at different seeds are two partitions, and a chapter quoting a
    modularity without a seed is quoting one draw from a distribution.
    """
    import random

    w = _weights(graph)
    if not w:
        return Communities(assignment={}, modularity=0.0, levels=0)
    mapping: dict[str, str] = {node: node for node in w}
    current = w
    levels = 0
    for level in range(max_levels):
        assignment = {node: node for node in current}
        order = sorted(current)
        random.Random(seed + level).shuffle(order)
        moved = False
        for _ in range(20):
            if not _local_moving(current, assignment, order, resolution):
                break
            moved = True
        if not moved:
            break
        levels += 1
        mapping = {node: assignment[mapping[node]] for node in mapping}
        collapsed = _aggregate_weights(current, assignment)
        if len(collapsed) == len(current):
            break
        current = collapsed
    final = _renumber(mapping)
    return Communities(
        assignment=final,
        modularity=modularity(graph, final, resolution=resolution),
        levels=max(levels, 1),
        split=internally_split(graph, final),
        resolution=resolution,
    )


def internally_split(graph: KnowledgeGraph, assignment: Mapping[str, int]) -> tuple[int, ...]:
    """Community ids whose members are **not connected to each other**.

    The property check, and it is six lines. A community is a claim that these
    nodes belong together; a community whose induced subgraph is in two pieces
    is a claim with no evidence for half of it. Louvain produces them, every
    unit test on a modularity function passes anyway, and the only way to find
    out is to look.
    """
    members: dict[int, set[str]] = defaultdict(set)
    for key, cid in assignment.items():
        members[cid].add(key)
    broken: list[int] = []
    for cid, group in members.items():
        if len(group) < 2:
            continue
        start = min(group)
        seen = {start}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for edge in graph.edges_at(node):
                other = edge.other(node)
                if other in group and other not in seen:
                    seen.add(other)
                    queue.append(other)
        if seen != group:
            broken.append(cid)
    return tuple(sorted(broken))


def refine(graph: KnowledgeGraph, communities: Communities) -> Communities:
    """Split every internally disconnected community into its components.

    Leiden's guarantee, arrived at from the other end: rather than preventing the
    defect during optimisation, find it afterwards and repair it.

    The repair is not a trade. Splitting an internally disconnected community
    **raises** modularity, always, and the algebra is three lines: no internal
    edge is lost, because none joined the two pieces, so the numerator does not
    move; and the degree penalty falls from ``((t1 + t2) / 2m)**2`` to
    ``(t1 / 2m)**2 + (t2 / 2m)**2``, which is smaller by ``2 * t1 * t2 /
    (2m)**2``.

    That has a consequence worth stating plainly, because it is the whole of
    Leiden's case: a Louvain partition containing a split community is **not
    even a local optimum of the objective Louvain was maximising**. A trivial
    move improves it and the algorithm cannot find that move, because local
    moving relocates single nodes between existing communities and the
    aggregation phase then collapses each community to one node -- after which
    the two pieces can never be separated again. On this part's graph the repair
    is worth +0.0012 at ``gamma=2``, which is small, and the sign is not.
    """
    assignment = dict(communities.assignment)
    members: dict[int, set[str]] = defaultdict(set)
    for key, cid in assignment.items():
        members[cid].add(key)
    next_id = max(members) + 1 if members else 0
    for cid in internally_split(graph, assignment):
        group = members[cid]
        seen: set[str] = set()
        first = True
        for start in sorted(group):
            if start in seen:
                continue
            piece = {start}
            queue = deque([start])
            while queue:
                node = queue.popleft()
                for edge in graph.edges_at(node):
                    other = edge.other(node)
                    if other in group and other not in piece:
                        piece.add(other)
                        queue.append(other)
            seen |= piece
            if first:
                first = False
                continue
            for node in piece:
                assignment[node] = next_id
            next_id += 1
    final = _renumber(assignment)
    return Communities(
        assignment=final,
        modularity=modularity(graph, final, resolution=communities.resolution),
        levels=communities.levels,
        split=internally_split(graph, final),
        resolution=communities.resolution,
    )


def adjusted_rand(left: Mapping[str, object], right: Mapping[str, object]) -> float:
    """Agreement between two clusterings, corrected for chance.

    The clustering equivalent of Cohen's kappa, and needed for the same reason:
    two partitions of the same nodes have no shared label space, so accuracy is
    undefined and raw pair agreement is inflated by the number of clusters. 1.0
    is identical, 0.0 is what random partitions of the same shape would score,
    and negative is worse than that.

    Computed over the keys the two share; a key in one and not the other is
    dropped rather than guessed at.
    """
    keys = sorted(set(left) & set(right))
    n = len(keys)
    if n < 2:
        return 0.0
    pairs = Counter((left[k], right[k]) for k in keys)
    rows = Counter(left[k] for k in keys)
    cols = Counter(right[k] for k in keys)

    def choose2(x: int) -> float:
        return x * (x - 1) / 2

    index = sum(choose2(v) for v in pairs.values())
    a = sum(choose2(v) for v in rows.values())
    b = sum(choose2(v) for v in cols.values())
    expected = a * b / choose2(n)
    maximum = (a + b) / 2
    if maximum == expected:
        return 0.0
    return (index - expected) / (maximum - expected)


# --- search -------------------------------------------------------------------


def chunk_index(chunks: Sequence[Chunk]) -> dict[str, tuple[Chunk, ...]]:
    """Chunks by document, in document order, so an edge can find its passage."""
    out: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        out[chunk.doc_id].append(chunk)
    return {doc: tuple(sorted(items, key=lambda c: c.start)) for doc, items in out.items()}


def chunk_for(
    index: Mapping[str, Sequence[Chunk]], doc_id: str, start: int, end: int
) -> Chunk | None:
    """The chunk that holds a span, by greatest overlap.

    This is the step that lets a graph arm return :class:`fsllm.embed.Hit`
    objects like every other retriever, so :func:`fsllm.rag.assemble`,
    :func:`fsllm.cite.verify` and every metric in Part 11 work on graph results
    with no changes at all. An arm that returns its own bespoke record is an arm
    nothing downstream can score.
    """
    best: Chunk | None = None
    best_overlap = 0
    for chunk in index.get(doc_id, ()):
        overlap = chunk.overlaps(start, end)
        if overlap > best_overlap:
            best, best_overlap = chunk, overlap
    return best


def _boundary(surface: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", re.IGNORECASE)


def link(question: str, graph: KnowledgeGraph, *, min_chars: int = 4) -> list[str]:
    """Entity keys the question actually names, longest surface form first.

    Matching is on token boundaries, never on substrings -- the same rule as
    :func:`fsllm.rag.fact_in` and for the same reason. A plain ``in`` links
    ``SKU-0907`` from the string ``SKU-09077`` and links the entity ``4K`` from
    the word ``4Kb``, and a graph search that starts from the wrong seed returns
    a confident answer about something else.

    Once a surface form matches, the span it occupies is consumed, so "Northgate
    HDMI Cable 2m" does not also link the shorter "Northgate HDMI Cable". Longest
    first is the whole of the disambiguation and it is not clever; it is simply
    better than the alternative of linking both and walking from each.

    Args:
        question: What was asked.
        graph: Where the entities live.
        min_chars: Ignore surface forms shorter than this. Two-character nodes
            match everywhere and link nothing useful.

    Returns:
        Entity keys, in the order their surface forms appear in the question.
    """
    candidates: list[tuple[str, str]] = []
    for key, entity in graph.entities.items():
        for surface in {entity.label, *entity.aliases, key}:
            if len(surface) >= min_chars:
                candidates.append((surface, key))
    candidates.sort(key=lambda pair: (-len(pair[0]), pair[0]))
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for surface, key in candidates:
        for match in _boundary(surface).finditer(question):
            lo, hi = match.span()
            if any(lo < b and a < hi for a, b in taken):
                continue
            taken.append((lo, hi))
            if key not in seen:
                seen.add(key)
                found.append((lo, key))
            break
    return [key for _, key in sorted(found)]


def local_search(
    graph: KnowledgeGraph,
    question: str,
    chunks: Sequence[Chunk],
    *,
    hops: int = DEFAULT_HOPS,
    k: int = DEFAULT_K,
    index: Mapping[str, Sequence[Chunk]] | None = None,
) -> tuple[list[Hit], Walk]:
    """Entity-centric search: link, walk, and return the passages you crossed.

    Three steps and none of them is a similarity computation, which is the whole
    difference. :func:`link` finds the entities the question names,
    :meth:`KnowledgeGraph.walk` reaches everything within ``hops`` of them, and
    every edge crossed contributes its own sentence's chunk.

    A chunk's score is the sum over the edges it holds of ``1 / (1 + distance)``,
    where distance is how far from a seed that edge was crossed. Near edges
    outrank far ones, a chunk holding two relevant relations outranks one holding
    one, and the numbers are **not comparable to a cosine similarity** -- which
    is why Part 08's rule applies here too: anything thresholded across queries
    has to be on a scale that does not move, and this one does.

    Returns:
        The hits and the :class:`Walk` that produced them. The walk is not
        debugging output. It is the explanation, and an answer from a graph
        without one is less auditable than the vector search it replaced.
    """
    where = index if index is not None else chunk_index(chunks)
    walk = graph.walk(link(question, graph), hops=hops)
    scores: dict[tuple[str, int, int], tuple[Chunk, float]] = {}
    for edge in walk.edges:
        distance = min(
            walk.reached.get(edge.subject, hops + 1),
            walk.reached.get(edge.obj, hops + 1),
        )
        chunk = chunk_for(where, edge.doc_id, edge.start, edge.end)
        if chunk is None:
            continue
        key = (chunk.doc_id, chunk.start, chunk.end)
        _, running = scores.get(key, (chunk, 0.0))
        scores[key] = (chunk, running + 1.0 / (1.0 + distance))
    ranked = sorted(scores.values(), key=lambda pair: (-pair[1], pair[0].doc_id, pair[0].start))
    hits = [
        Hit(chunk=chunk, score=round(score, 6), rank=rank)
        for rank, (chunk, score) in enumerate(ranked[:k])
    ]
    return hits, walk


@dataclass(slots=True)
class GraphRetriever:
    """The graph as a retrieval arm, wearing the same shape as every other one.

    It satisfies :class:`fsllm.embed.Retriever`, so it drops into
    :class:`fsllm.hybrid.HybridRetriever`, into :func:`fsllm.rerank.fuse`, into
    :class:`fsllm.rag.NaiveRag` and into every metric in Part 11 unchanged. That
    is the point of making it look ordinary: the interesting question is not
    whether a graph can answer, it is whether a graph beats what you already
    have, and a bespoke interface makes that comparison expensive enough that
    nobody runs it.

    Attributes:
        graph: What to walk.
        hops: How far.
        last_walk: The walk the most recent search performed, for ``/hop`` and
            anything else that has to explain an answer.
    """

    graph: KnowledgeGraph
    hops: int = DEFAULT_HOPS
    name: str = "graph"
    chunks: tuple[Chunk, ...] = ()
    _index: dict[str, tuple[Chunk, ...]] = field(default_factory=dict)
    last_walk: Walk | None = None

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = tuple(chunks)
        self._index = chunk_index(self.chunks)

    def search(self, query: str, k: int) -> list[Hit]:
        hits, walk = local_search(
            self.graph, query, self.chunks, hops=self.hops, k=k, index=self._index
        )
        self.last_walk = walk
        return hits


@dataclass(slots=True)
class EdgeReader:
    """Answer from the **edge**, not from the passage that holds it.

    This class exists because of a measurement, and the measurement is one of
    the more useful things in this part.

    :class:`fsllm.rag.ExtractiveReader` returns the context sentence sharing the
    most content words with the question. That is a perfectly good rule for a
    single-passage lookup and it is **structurally unable to answer a join**. Ask
    "which certification covers SKU-3383" and the retrieved context contains both
    "It is stocked as SKU-3383 and sells for 19.50 pounds" and "Halloway
    Precision holds certification BS-6218". The first shares two tokens with the
    question and the second shares one, so the reader returns the price.

    The failure is not the reader being weak. A join's answer sentence is, by
    construction, the sentence in the context *least* like the question -- it is
    about the far end of an edge, and the question names the near end. **Any**
    component that ranks passages by similarity to the query inherits this,
    including a cross-encoder reranker, which is why Part 10's upgrades cannot
    rescue a multi-hop question however deep they rerank.

    What the graph knows and the passage does not is which edge was crossed. So
    this reader re-walks, finds the edge carrying the relation the question asks
    about, and returns that edge's own sentence. It answers a join because it
    never had to guess which row applied: it arrived along one.

    Its limits are the vocabulary's. A question whose relation is not in
    :data:`PREDICATES`, or that names no entity, falls through to ``fallback``.

    Attributes:
        graph: What to walk.
        hops: How far. Must match the retriever's, or the reader answers from an
            edge the context does not contain.
        fallback: What to do with everything else. Normally
            :class:`fsllm.rag.ExtractiveReader`, so the arm degrades to the
            behaviour Parts 09 to 11 measured rather than to silence.
    """

    graph: KnowledgeGraph
    hops: int = DEFAULT_HOPS
    fallback: object | None = None
    name: str = "edge"

    def read(self, question: str, context: str) -> str:
        predicate = predicate_of(question)
        seeds = link(question, self.graph)
        if predicate is not None and seeds:
            walk = self.graph.walk(seeds, hops=self.hops)
            best: Edge | None = None
            best_distance = -1
            for edge in walk.edges:
                if edge.predicate != predicate:
                    continue
                distance = max(walk.reached.get(edge.subject, 0), walk.reached.get(edge.obj, 0))
                if distance > best_distance:
                    best, best_distance = edge, distance
            if best is not None and best.sentence:
                return best.sentence
        if self.fallback is not None:
            read = getattr(self.fallback, "read", None)
            if callable(read):
                return str(read(question, context))
        return "I don't know."


# --- community summaries and global search ------------------------------------


@dataclass(frozen=True, slots=True)
class CommunitySummary:
    """One community, described well enough to answer a question about the whole.

    Attributes:
        cid: Community id, as :class:`Communities` numbers them.
        title: The highest-degree entity's label, which is a serviceable name
            and is not a claim about what the community *is*.
        text: The summary itself.
        entities: Member keys, highest degree first.
        edges: How many relations are inside this community.
        documents: Which documents the community's evidence came from.
    """

    cid: int
    title: str
    text: str
    entities: tuple[str, ...]
    edges: int
    documents: tuple[str, ...]


@runtime_checkable
class Summariser(Protocol):
    """Turn a community's edges into prose."""

    name: str

    def summarise(self, title: str, edges: Sequence[Edge]) -> str: ...


@dataclass(slots=True)
class ExtractiveSummariser:
    """Deterministic, offline, and deliberately stupid.

    Part 09's rule applied one stage up: **hold the summariser fixed when
    measuring the pipeline.** A community summary written by a frontier model
    measures the model and the community detection at once, and the numbers move
    when a vendor ships a checkpoint. This one groups the community's relations
    by predicate and writes one clause per group, so every global-search failure
    it produces is a failure of the graph.

    Its two limits are real and stated: it cannot generalise -- "these are all
    cables" is beyond it -- and it cannot drop a relation as uninteresting, so a
    large community gets a long, flat summary. Both are exactly what the map
    step of global search is being asked to compress, which is why the honest
    comparison in this part is against :class:`ModelSummariser` on a real path,
    and why the offline number is a floor.
    """

    name: str = "extractive"
    max_items: int = 6

    def summarise(self, title: str, edges: Sequence[Edge]) -> str:
        grouped: dict[str, list[str]] = defaultdict(list)
        for edge in edges:
            grouped[edge.predicate].append(
                f"{edge.subject_label or edge.subject} -> {edge.object_label or edge.obj}"
            )
        parts = [f"{title}:"]
        for predicate in sorted(grouped):
            items = sorted(set(grouped[predicate]))
            shown = "; ".join(items[: self.max_items])
            more = f" (+{len(items) - self.max_items} more)" if len(items) > self.max_items else ""
            # Predicate names are written with spaces rather than underscores.
            # A summary is prose that something later has to *match against*, and
            # `claim_window` is one token to every tokenizer in this repository
            # while `claim window` is two -- so the underscore silently halves
            # what a lexical map step can see.
            parts.append(f"{predicate.replace('_', ' ')}: {shown}{more}.")
        return " ".join(parts)


SUMMARY_SYSTEM = (
    "Summarise the relations you are given as a short paragraph a reader could answer "
    "questions from. State only what the relations state. Name the entities exactly as "
    "they are written. Do not speculate about what the group has in common."
)


@dataclass(slots=True)
class ModelSummariser:
    """The real summariser. One call per community, paid once at index time.

    That last clause is the reason community summarisation is affordable at all:
    it is an indexing cost, not a query cost. What is *not* affordable, and what
    this part measures rather than assumes, is the map step of global search --
    one call per community per **question**.
    """

    name: str = "model"
    max_tokens: int = 400
    calls: int = 0

    def summarise(self, title: str, edges: Sequence[Edge]) -> str:
        lines = "\n".join(f"- {edge.describe()} ({edge.sentence})" for edge in edges[:60])
        self.calls += 1
        reply = llm_call(
            f"Group `{title}` holds these relations:\n{lines}",
            system=SUMMARY_SYSTEM,
            max_tokens=self.max_tokens,
            tag="graph.summarise",
        )
        return reply.text.strip()


def summarise_communities(
    graph: KnowledgeGraph,
    communities: Communities,
    summariser: Summariser,
    *,
    min_size: int = 2,
    limit: int = 0,
) -> list[CommunitySummary]:
    """One summary per community, largest first.

    Communities below ``min_size`` are skipped rather than summarised. A
    community of one node has no internal structure to compress and its summary
    is the node, which costs a call and adds a row to every later map step.
    """
    groups = communities.groups()
    inside: dict[int, list[Edge]] = defaultdict(list)
    for edge in graph.edges:
        cid = communities.assignment.get(edge.subject)
        if cid is not None and communities.assignment.get(edge.obj) == cid:
            inside[cid].append(edge)
    out: list[CommunitySummary] = []
    for cid, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(members) < min_size:
            continue
        edges = inside.get(cid, [])
        ranked = sorted(members, key=lambda key: (-graph.degree(key), key))
        title = graph.label(ranked[0]) if ranked else f"community {cid}"
        documents = tuple(sorted({edge.doc_id for edge in edges}))
        out.append(
            CommunitySummary(
                cid=cid,
                title=title,
                text=summariser.summarise(title, edges),
                entities=tuple(ranked),
                edges=len(edges),
                documents=documents,
            )
        )
        if limit and len(out) >= limit:
            break
    return out


@dataclass(frozen=True, slots=True)
class Partial:
    """One community's contribution to a global answer.

    Attributes:
        cid: Which community.
        score: How relevant the map step judged it.
        text: What it contributed.
    """

    cid: int
    score: float
    text: str


@dataclass(frozen=True, slots=True)
class GlobalAnswer:
    """The result of a map-reduce over community summaries, and what it cost.

    Attributes:
        partials: The communities that survived the reduce, best first.
        context: The assembled text a reader answers from.
        considered: How many summaries the map step looked at.
        calls: How many model calls the map step made. **Zero on the offline
            scorer and equal to ``considered`` on a real one** -- which is the
            number that decides whether global search is affordable, and the
            number every tutorial in the audited pool leaves out.
    """

    partials: tuple[Partial, ...]
    context: str
    considered: int
    calls: int


def _lexical_relevance(question: str, summary: CommunitySummary) -> float:
    words = {w.lower() for w in _WORD.findall(question) if len(w) > 2}
    if not words:
        return 0.0
    text = {w.lower() for w in _WORD.findall(summary.text)}
    return len(words & text) / len(words)


def global_search(
    question: str,
    summaries: Sequence[CommunitySummary],
    *,
    scorer: object | None = None,
    k: int = 3,
    floor: float = 0.0,
) -> GlobalAnswer:
    """Map over every community summary, keep the best few, reduce.

    This is the query mode a graph adds that has nothing to do with joins: "what
    does this corpus cover", "which suppliers are involved at all". No chunk
    answers it because the answer is a property of the whole collection, so
    retrieval-of-passages is the wrong shape however good the retriever is.

    The cost is the thing to look at. The map step touches **every** community,
    once, per question. On a real scorer that is one model call each, and a
    corpus with forty communities has bought a forty-call question. The offline
    scorer is lexical overlap, which is free, deterministic and much worse -- it
    is here so the *structure* can be measured without the price tag confusing
    the result.

    Args:
        question: What was asked.
        summaries: Every community summary, from :func:`summarise_communities`.
        scorer: A callable ``(question, summary) -> float``. Defaults to lexical
            overlap.
        k: How many communities survive into the reduce.
        floor: Communities scoring at or below this are dropped before ``k``
            applies, so an irrelevant corpus produces a short context rather
            than three irrelevant ones.
    """
    rate = scorer if callable(scorer) else _lexical_relevance
    calls = getattr(rate, "calls", None)
    before = int(calls) if isinstance(calls, int) else 0
    scored = [Partial(cid=s.cid, score=float(rate(question, s)), text=s.text) for s in summaries]
    kept = sorted((p for p in scored if p.score > floor), key=lambda p: (-p.score, p.cid))[:k]
    after = getattr(rate, "calls", before)
    return GlobalAnswer(
        partials=tuple(kept),
        context="\n\n".join(p.text for p in kept),
        considered=len(summaries),
        calls=(int(after) - before) if isinstance(after, int) else 0,
    )


# --- structured retrieval -----------------------------------------------------


class AggregateQuery(BaseModel):
    """A question about the *shape* of the graph, in a form that can be executed.

    The second half of this part's title, and the smallest honest version of it.
    "How many SKUs does Meridian supply" has no answer in any passage: the number
    is a property of the collection, so retrieval cannot find it, a reader
    cannot count it out of five chunks, and a graph query returns it exactly.

    It is a Pydantic model rather than a string because that is what makes it
    safe to let a model write one. :func:`fsllm.call_structured` validates the
    reply against this schema and repairs it once, so an unknown predicate is a
    validation error rather than a query, and there is no execution path for
    text a model invented. **This is not text-to-SQL**, and the difference is the
    point: a closed predicate vocabulary and three operations is a surface small
    enough to check, where free-form SQL against a real schema is a surface
    nobody checks and everybody ships.

    Attributes:
        op: ``count`` (how many), ``list`` (which ones) or ``group`` (how many
            each).
        predicate: One of :data:`PREDICATES`.
        subject: Optional filter on the head, by surface form or key.
        obj: Optional filter on the tail.
    """

    op: str = Field(description="One of: count, list, group.")
    predicate: str = Field(description="One of the allowed relation names, exactly.")
    subject: str | None = Field(default=None, description="Optional filter on the head.")
    obj: str | None = Field(default=None, description="Optional filter on the tail.")

    def validated(self) -> AggregateQuery:
        """Raise unless the operation and the predicate are both in vocabulary.

        Raises:
            ConfigError: Either is not.
        """
        if self.op not in {"count", "list", "group"}:
            raise ConfigError(f"unknown aggregate operation {self.op!r}")
        if self.predicate not in PREDICATES:
            raise ConfigError(
                f"unknown predicate {self.predicate!r}; the vocabulary is {', '.join(PREDICATES)}"
            )
        return self


@dataclass(frozen=True, slots=True)
class AggregateResult:
    """What the store returned, and the sentences that back it.

    Attributes:
        query: What was asked.
        rows: ``(subject label, object label)`` for every matching relation.
        value: The count, for ``count``; otherwise the number of rows.
        groups: ``(subject label, count)`` for ``group``, largest first.
        sentences: The evidence, deduplicated. An aggregate that cannot show its
            working is a number the reader has to trust, and this curriculum has
            not asked anyone to do that since Part 09.
    """

    query: AggregateQuery
    rows: tuple[tuple[str, str], ...]
    value: int
    groups: tuple[tuple[str, int], ...] = ()
    sentences: tuple[str, ...] = ()

    def answer(self) -> str:
        if self.query.op == "count":
            return str(self.value)
        if self.query.op == "group":
            return "; ".join(f"{name}: {count}" for name, count in self.groups)
        return "; ".join(f"{subject} -> {obj}" for subject, obj in self.rows)


def aggregate(graph: KnowledgeGraph, query: AggregateQuery) -> AggregateResult:
    """Execute a validated query against the graph.

    Filters match on the resolved key, so a query naming "Meridian Components"
    reaches edges written as "Meridian Components Ltd" -- which is
    :func:`resolve` earning its keep for a second time, and which is also how a
    false merge turns into an aggregate that is confidently too large.
    """
    query.validated()

    def key_of(value: str | None) -> str | None:
        if not value:
            return None
        plain = normalise_entity(value)
        if plain in graph.entities:
            return plain
        for key, entity in graph.entities.items():
            if plain in {normalise_entity(a) for a in (entity.label, *entity.aliases)}:
                return key
        return plain

    want_subject, want_object = key_of(query.subject), key_of(query.obj)
    rows: list[tuple[str, str]] = []
    sentences: dict[str, None] = {}
    counts: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for edge in graph.edges:
        if edge.predicate != query.predicate:
            continue
        if want_subject is not None and edge.subject != want_subject:
            continue
        if want_object is not None and edge.obj != want_object:
            continue
        pair = (edge.subject, edge.obj)
        if pair in seen:
            continue
        seen.add(pair)
        rows.append((edge.subject_label or edge.subject, edge.object_label or edge.obj))
        counts[edge.subject_label or edge.subject] += 1
        if edge.sentence:
            sentences.setdefault(edge.sentence, None)
    rows.sort()
    return AggregateResult(
        query=query,
        rows=tuple(rows),
        value=len(rows),
        groups=tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        sentences=tuple(sentences),
    )


_AGGREGATE_WORDS: tuple[tuple[str, str], ...] = (
    ("lead time", "lead_time"),
    ("certif", "certified_as"),
    ("suppl", "supplies"),
    ("claim", "claim_window"),
    ("serve", "serves"),
    ("deliver", "serves"),
    ("carrier", "serves"),
    ("warrant", "warranty_term"),
    ("categor", "in_category"),
    ("price", "priced_at"),
    ("cost", "priced_at"),
    ("stocked", "stocked_as"),
    ("sku", "stocked_as"),
)

_COUNTING = ("how many", "how much", "count of", "number of")
"""Openings that ask for a number. ``what`` is deliberately absent from the
listing openings below: "what is X's lead time" is a lookup wearing a question
word, and routing it to the store answers it correctly while teaching the
router that half the corpus is an aggregate."""
_GROUPING = ("each", "per supplier", "per carrier", "breakdown", "by supplier", "by carrier")


def predicate_of(question: str) -> str | None:
    """Which relation a question is asking about, or ``None``.

    A lexical rule over a closed vocabulary, and it fails the way lexical rules
    fail: a question that talks around a relation without naming it gets
    ``None``. Both :func:`plan_aggregate` and :mod:`fsllm.route` need it, so it
    lives here once rather than in two copies that drift.
    """
    lowered = question.lower()
    return next((p for word, p in _AGGREGATE_WORDS if word in lowered), None)


def plan_aggregate(question: str, graph: KnowledgeGraph) -> AggregateQuery | None:
    """Turn a question into a query, or say it is not one.

    Deterministic, keyword-driven, and returning ``None`` is a first-class
    answer: "this is not a question about the shape of the collection" is
    exactly what :mod:`fsllm.route` needs to hear, and a planner that always
    produces a query makes the router's job impossible.

    On a real path this is a model through :func:`fsllm.call_structured`, which
    is strictly better at the language and strictly worse at abstaining -- see
    :class:`ModelPlanner`.
    """
    lowered = question.lower()
    predicate = predicate_of(question)
    if predicate is None:
        return None
    if any(word in lowered for word in _COUNTING):
        op = "count"
    elif any(word in lowered for word in _GROUPING):
        op = "group"
    elif lowered.startswith(("which", "list ", "name ")):
        op = "list"
    else:
        return None
    seeds = link(question, graph)
    subject: str | None = None
    obj: str | None = None
    for key in seeds:
        at = graph.edges_at(key)
        if any(edge.predicate == predicate and edge.subject == key for edge in at):
            subject = key
            break
        if any(edge.predicate == predicate and edge.obj == key for edge in at):
            obj = key
            break
    if seeds and subject is None and obj is None:
        # The question names something the graph knows, and that something takes
        # no part in the relation being asked about. An unfiltered aggregate here
        # answers a question nobody asked -- every certification in the corpus,
        # when the question was about one SKU -- so this is a join, not an
        # aggregate, and saying so is what lets the router send it somewhere
        # useful. Part 11's rule: a path that resolves to nothing must fail
        # loudly, not by returning less.
        return None
    return AggregateQuery(op=op, predicate=predicate, subject=subject, obj=obj)


PLAN_SYSTEM = (
    "Turn the user's question into a query over a knowledge graph. Use only the relation "
    "names listed. If the question is not about how many things there are or which things "
    "there are, say so by returning the predicate `none`."
)


@dataclass(slots=True)
class ModelPlanner:
    """The real planner, through the validate-and-repair loop from Part 04.

    It degrades rather than raising: a plan that will not validate returns
    ``None``, and ``None`` routes the question to the retriever it would have
    gone to anyway. That is the opposite of :class:`ModelExtractor`, and the rule
    is the same one Part 11 settled: **degrade where the fallback is safe, raise
    where it is not.** A failed plan costs one ordinary retrieval; a failed
    extraction costs an edge nobody will ever notice is missing.
    """

    name: str = "model"
    failures: int = 0

    def plan(self, question: str, graph: KnowledgeGraph) -> AggregateQuery | None:
        prompt = f"Relation names: {', '.join(PREDICATES)}\n\nQuestion: {question}"
        try:
            reply = call_structured(prompt, AggregateQuery, system=PLAN_SYSTEM, tag="graph.plan")
            return reply.value.validated()
        except (ConfigError, SchemaViolation, ValidationError):
            self.failures += 1
            return None
