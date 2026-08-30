"""Fixing the question before retrieving, and asking it more than one way.

Two query-side upgrades, and the honest thing about both is that they are the
only part of a retrieval pipeline that needs a language model to *run*. Fusion
is arithmetic and reranking is a small encoder; rewriting is generation, so it
costs a call per turn, on the critical path, before any retrieval has happened.

**Resolution** makes a follow-up self-contained. "and for business accounts?"
retrieves nothing useful because its subject is in the previous turn rather than
in the words. Part 09 named that limit and left it here: a retrieval gate cannot
fix it, because the turn *is* a question and should retrieve.

**Fan-out** asks the same thing several ways and fuses the results. It buys
recall on the paraphrase half of a query mix, at the cost of one retrieval per
variant. Whether it is worth it is a measurement, and Part 10 makes it.

## Why the rewrites here are authored rather than recorded

Part 07 records its encoder and Part 10 records its cross-encoder, because both
are deterministic functions this repository can run offline. A rewriter is not:
it is a generative call whose output moves when the vendor ships a checkpoint,
and this machine has neither a key nor a local model.

So :class:`RecordedRewriter` replays a **committed, hand-authored** file, and
the file says so. That is weaker than a recording and it is also more useful:
hand-written rewrites are close to the best a rewriter could plausibly do on a
fixed probe set, so the measured gain is an **upper bound** on what query
rewriting buys on this corpus. If the ceiling is small the technique is not
worth its latency, and that is a decision you can take without a key.

:class:`ModelRewriter` is the real thing, behind the same seam, on whichever
path is configured. Swap it in and the numbers become that model's numbers.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from fsllm.chunk import Chunk
from fsllm.embed import Hit, Retriever
from fsllm.errors import ConfigError
from fsllm.rerank import DEFAULT_DEPTH, RRF_K, Fused, Ranked, as_hits, fuse
from fsllm.types import Message

MAX_VARIANTS = 4
"""Queries in a fan-out, the original included.

Each one is a full retrieval, so the cost is linear and the recall gain is not.
Part 10 sweeps it; the default is where this corpus stops paying.
"""

HISTORY_TURNS = 4
"""User turns of context a resolver reads.

Enough for a pronoun and a topic shift, short enough that the rewrite prompt
stays a small, cacheable prefix plus a few lines.
"""


@dataclass(frozen=True, slots=True)
class Rewrite:
    """What the query side produced for one turn.

    Attributes:
        original: What the user typed.
        resolved: The same question made self-contained. Equal to ``original``
            when nothing needed resolving, which is the common case and should
            stay cheap.
        variants: What to retrieve for, ``resolved`` first. Always non-empty.
        source: ``"identity"``, ``"authored"`` or a model id. **Printed in every
            results table**, because a number produced by hand-written rewrites
            and a number produced by a model are not the same number.
    """

    original: str
    resolved: str
    variants: tuple[str, ...]
    source: str

    @property
    def changed(self) -> bool:
        return self.resolved.strip().casefold() != self.original.strip().casefold()

    @property
    def fanned(self) -> bool:
        return len(self.variants) > 1


@runtime_checkable
class Rewriter(Protocol):
    """Turn a question and its history into the queries to retrieve for."""

    name: str

    def rewrite(self, question: str, history: Sequence[Message] = ()) -> Rewrite: ...


@dataclass(slots=True)
class IdentityRewriter:
    """No rewriting. The baseline every other arm is measured against.

    Not a placeholder: an ablation table needs a row where the upgrade is off,
    and "off" has to be a real object or the comparison is between two different
    code paths rather than between two configurations.
    """

    name: str = "identity"

    def rewrite(self, question: str, history: Sequence[Message] = ()) -> Rewrite:
        return Rewrite(
            original=question,
            resolved=question,
            variants=(question,),
            source="identity",
        )


def history_key(question: str, history: Sequence[Message]) -> str:
    """The lookup key for a recorded rewrite: the question and what preceded it.

    Only **user** turns are keyed on. An assistant reply is generated text, so
    keying on it would make the lookup depend on which model answered the
    previous turn -- and a fixture that changes when the model changes is not a
    fixture.
    """
    asked = [m.content.strip() for m in history if m.role == "user"][-HISTORY_TURNS:]
    return " | ".join([*asked, question.strip()])


@dataclass(slots=True)
class RecordedRewriter:
    """Replays committed rewrites. **Authored, not recorded from a model.**

    A question with no entry falls through to the identity rewrite rather than
    raising, which is the opposite of :class:`~fsllm.embed.RecordedEncoder`'s
    rule and is deliberate. A missing vector makes every downstream number
    wrong; a missing rewrite makes one turn behave like the baseline, which is
    a correct answer to "what would this pipeline do without a rewriter". The
    fall-through is counted so a run can report it.

    Attributes:
        entries: Key from :func:`history_key` to ``(resolved, variants)``.
        source: What produced the file. Carried into every :class:`Rewrite`.
    """

    entries: dict[str, tuple[str, tuple[str, ...]]]
    source: str = "authored"
    name: str = "recorded"
    misses: int = 0

    def rewrite(self, question: str, history: Sequence[Message] = ()) -> Rewrite:
        found = self.entries.get(history_key(question, history))
        if found is None:
            self.misses += 1
            return Rewrite(question, question, (question,), source="identity")
        resolved, variants = found
        return Rewrite(
            original=question,
            resolved=resolved,
            variants=variants or (resolved,),
            source=self.source,
        )


def load_rewrites(path: Path) -> RecordedRewriter:
    """Read a committed rewrite file.

    Raises:
        ConfigError: The file does not declare how it was produced. A fixture
            that does not say whether a human or a model wrote it cannot be
            read honestly six months later.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    source = str(payload.get("source", ""))
    if not source:
        raise ConfigError(f"{path} does not declare a `source`; see fsllm.rewrite")
    entries = {
        str(item["key"]): (str(item["resolved"]), tuple(str(v) for v in item["variants"]))
        for item in payload["rewrites"]
    }
    return RecordedRewriter(entries=entries, source=source)


class _Rewritten(BaseModel):
    """What a rewriting model is asked to return."""

    resolved: str = Field(description="The question, made self-contained. Keep the wording.")
    variants: list[str] = Field(
        default_factory=list,
        description="Up to three further phrasings that would retrieve different documents.",
    )


REWRITE_SYSTEM = (
    "Rewrite the user's latest question so it stands alone without the conversation. "
    "Keep the user's own words wherever they still work; do not answer it, do not add "
    "facts, and do not broaden it. Then give up to three alternative phrasings that a "
    "keyword search and a semantic search would treat differently."
)


@dataclass(slots=True)
class ModelRewriter:
    """The real rewriter, on whichever path is configured.

    One structured call per turn, using Part 04's validate-and-repair loop so a
    malformed reply is repaired rather than raised. On failure it returns the
    identity rewrite: **a broken rewriter must degrade to no rewriter**, never
    to no retrieval, because the alternative is a pipeline that stops answering
    when a generation call flakes.
    """

    name: str = "model"
    max_variants: int = MAX_VARIANTS

    def rewrite(self, question: str, history: Sequence[Message] = ()) -> Rewrite:
        from fsllm import call_structured
        from fsllm.errors import FsllmError

        asked = [m.content for m in history if m.role == "user"][-HISTORY_TURNS:]
        context = "\n".join(f"earlier: {line}" for line in asked)
        prompt = f"{context}\nlatest: {question}" if context else question
        try:
            answer = call_structured(prompt, _Rewritten, system=REWRITE_SYSTEM)
        except FsllmError:
            return Rewrite(question, question, (question,), source="identity")
        value = answer.value
        resolved = value.resolved.strip() or question
        variants = [resolved]
        for variant in value.variants:
            cleaned = variant.strip()
            if cleaned and cleaned.casefold() not in {v.casefold() for v in variants}:
                variants.append(cleaned)
        return Rewrite(
            original=question,
            resolved=resolved,
            variants=tuple(variants[: self.max_variants]),
            source=self.name,
        )


# --- retrieval over the rewrites ----------------------------------------------


@dataclass(slots=True)
class MultiQueryRetriever:
    """Rewrite, retrieve for every variant on every arm, fuse the lot by rank.

    A :class:`~fsllm.embed.Retriever`, so it drops into Part 09's pipeline and
    into the capstone unchanged.

    Fusing across *variants* as well as across *arms* is the reason this is one
    object rather than two. Four variants and two arms is eight rankings into
    one :func:`~fsllm.rerank.fuse` call, and a document that any of them ranked
    highly survives. Doing it in two stages -- fuse arms, then fuse variants --
    double-damps: a document found by one variant on one arm is pushed down
    twice for the same reason.

    Attributes:
        arms: The retrievers.
        rewriter: The query side.
        depth: How deep each arm is read per variant.
        history: Set by the caller before ``search``. A ``Retriever`` takes only
            a query, and a resolver needs the turns before it; a chat session
            owns that list and assigns it here each turn.
    """

    arms: tuple[Retriever, ...]
    rewriter: Rewriter = field(default_factory=IdentityRewriter)
    depth: int = DEFAULT_DEPTH
    k_rrf: int = RRF_K
    history: list[Message] = field(default_factory=list)
    name: str = ""
    _last: Rewrite | None = field(default=None, repr=False)
    _fused: list[Fused] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.arms:
            raise ConfigError("a MultiQueryRetriever needs at least one arm")
        parts = "+".join(arm.name for arm in self.arms)
        self.name = self.name or f"multi({self.rewriter.name}, rrf({parts}))"

    def index(self, chunks: Sequence[Chunk]) -> None:
        for arm in self.arms:
            arm.index(chunks)

    def search(self, query: str, k: int) -> list[Hit]:
        rewrite = self.rewriter.rewrite(query, self.history)
        self._last = rewrite
        rankings = [
            Ranked.of(f"{arm.name}#{position}", arm.search(variant, self.depth))
            for position, variant in enumerate(rewrite.variants)
            for arm in self.arms
        ]
        self._fused = fuse(rankings, k=self.k_rrf)
        return as_hits(self._fused[:k])

    @property
    def last_rewrite(self) -> Rewrite | None:
        return self._last

    @property
    def last_fused(self) -> list[Fused]:
        return list(self._fused)


__all__ = [
    "HISTORY_TURNS",
    "MAX_VARIANTS",
    "REWRITE_SYSTEM",
    "IdentityRewriter",
    "ModelRewriter",
    "MultiQueryRetriever",
    "RecordedRewriter",
    "Rewrite",
    "Rewriter",
    "history_key",
    "load_rewrites",
]
