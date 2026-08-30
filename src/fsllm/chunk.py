"""Cutting a document into the units a retriever actually indexes.

Chunking is where most of the quality of a retrieval system is decided, and it
is decided before a single embedding is computed. It is also the step people
tune by feel, because the feedback loop runs through four later stages and
arrives as "the answers seem worse".

Three chunkers here, in the order they get adopted in practice:

* :func:`fixed_chunks` -- a word window with no overlap. What everyone writes
  first. Fast, and it cuts sentences in half.
* :func:`sliding_chunks` -- the same window with a stride, so consecutive chunks
  share text. The usual fix, and it is a real one: a sentence cut by one
  boundary is whole inside its neighbour. It costs index size in proportion to
  the overlap, which is the trade nobody prices.
* :func:`structural_chunks` -- packs whole :class:`~fsllm.ingest.types.Block`
  objects up to a target size and never splits one, so a heading, a list or a
  table stays intact. This is the one that needs Part 06: it is only possible
  because ingestion kept the structure instead of returning a string.

**Every chunk carries the span it came from.** ``start`` and ``end`` are
character offsets into the document text exactly as
:meth:`fsllm.ingest.router.Document.text` returns it. That is not bookkeeping:
it is what lets an eval set be labelled against *documents* and still score
*chunks*, which is the whole reason a single frozen eval set can survive a
change of chunker. Drop the offsets and every label has to be redone per arm --
which is why the audited pool's eval sets, whose gold is a chunk, cannot be used
to compare two chunkers at all.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from fsllm.ingest.types import Block

SEPARATOR = "\n\n"
"""What :meth:`Document.text` joins blocks with. Offsets depend on it."""

_WORD = re.compile(r"\S+")
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


@dataclass(frozen=True, slots=True)
class Chunk:
    """One unit of retrieval, and where it came from.

    Attributes:
        text: What gets embedded and, later, shown to the model. **Not always
            equal to** ``document_text[start:end]``: a structural chunk may
            carry its heading as a prefix so it reads standalone. The span
            stays the source span, because the span is the provenance and the
            text is the payload.
        doc_id: Which document. Together with the span this is the citation
            Part 09 needs.
        start: Character offset into the document text, inclusive.
        end: Character offset, exclusive.
        ordinal: Position in the document's chunk sequence, from 0.
        heading: The nearest heading above this chunk, when one is known.
        pages: Pages the chunk's blocks came from, in order.
    """

    text: str
    doc_id: str
    start: int
    end: int
    ordinal: int
    heading: str = ""
    pages: tuple[int, ...] = ()

    @property
    def words(self) -> int:
        return len(self.text.split())

    def overlaps(self, start: int, end: int) -> int:
        """Characters shared with the span ``[start, end)``."""
        return max(0, min(self.end, end) - max(self.start, start))


@dataclass(frozen=True, slots=True)
class ChunkPolicy:
    """How big a chunk should be, and what may be broken to get there.

    Attributes:
        target_words: What each chunk aims for. The single most consequential
            number in a retrieval system, and the one most often copied from a
            tutorial. Small chunks retrieve precisely and answer partially;
            large chunks answer completely and retrieve vaguely.
        overlap_words: Words each chunk repeats from its predecessor. Zero for
            a fixed window. Non-zero buys back sentences cut at a boundary and
            costs index size in direct proportion -- 40 words of overlap on a
            70-word target is more than half the index again.
        min_words: A tail shorter than this is folded into the previous chunk
            rather than indexed alone. A six-word chunk matches everything and
            answers nothing.
        prepend_heading: Put the nearest heading in front of the chunk text.
            Cheap, and it fixes the commonest retrieval failure there is -- a
            paragraph that says "it is covered for three years" without saying
            what "it" is.
    """

    target_words: int = 70
    overlap_words: int = 0
    min_words: int = 20
    prepend_heading: bool = False

    def __post_init__(self) -> None:
        if self.overlap_words >= self.target_words:
            raise ValueError(
                f"overlap_words ({self.overlap_words}) must be under target_words "
                f"({self.target_words}); an overlap at or past the target never advances"
            )


Chunker = Callable[[str, Sequence[Block], ChunkPolicy], list[Chunk]]
"""``(doc_id, blocks, policy) -> chunks``. Every arm in the bake-off is one."""


# --- the shared geometry ------------------------------------------------------


def document_text(blocks: Sequence[Block]) -> str:
    """The canonical text every offset is measured against.

    Identical to :meth:`fsllm.ingest.router.Document.text` -- non-boilerplate
    blocks joined by a blank line. It is written down twice on purpose: an
    offset scheme that lives only inside one method is an offset scheme that
    breaks silently when the method changes.
    """
    return SEPARATOR.join(b.text for b in blocks if b.kind != "boilerplate")


def block_spans(blocks: Sequence[Block]) -> list[tuple[Block, int, int]]:
    """Each content block with its span in :func:`document_text`."""
    out: list[tuple[Block, int, int]] = []
    cursor = 0
    for block in blocks:
        if block.kind == "boilerplate":
            continue
        if out:
            cursor += len(SEPARATOR)
        out.append((block, cursor, cursor + len(block.text)))
        cursor += len(block.text)
    return out


def _finish(chunks: list[Chunk], policy: ChunkPolicy) -> list[Chunk]:
    """Fold a short tail back, renumber, and apply the heading prefix."""
    if len(chunks) > 1 and chunks[-1].words < policy.min_words:
        tail = chunks.pop()
        previous = chunks[-1]
        chunks[-1] = replace(
            previous,
            text=f"{previous.text} {tail.text}".strip(),
            end=max(previous.end, tail.end),
        )
    out: list[Chunk] = []
    for ordinal, chunk in enumerate(chunks):
        text = chunk.text
        if policy.prepend_heading and chunk.heading and not text.startswith(chunk.heading):
            text = f"{chunk.heading}\n{text}"
        out.append(replace(chunk, text=text, ordinal=ordinal))
    return out


def _headings_by_offset(blocks: Sequence[Block]) -> list[tuple[int, str]]:
    """``(offset, heading)`` pairs, so any span can find the heading above it."""
    return [
        (start, block.text) for block, start, _ in block_spans(blocks) if block.kind == "heading"
    ]


def _heading_for(offset: int, headings: Sequence[tuple[int, str]]) -> str:
    found = ""
    for start, text in headings:
        if start <= offset:
            found = text
        else:
            break
    return found


def _pages_for(start: int, end: int, spans: Sequence[tuple[Block, int, int]]) -> tuple[int, ...]:
    pages: list[int] = []
    for block, block_start, block_end in spans:
        if block_start < end and block_end > start and block.page not in pages:
            pages.append(block.page)
    return tuple(pages)


# --- the three arms -----------------------------------------------------------


def _window(
    doc_id: str,
    blocks: Sequence[Block],
    policy: ChunkPolicy,
    *,
    stride: int,
) -> list[Chunk]:
    """Word windows over the whole document text, at a given stride."""
    text = document_text(blocks)
    spans = block_spans(blocks)
    headings = _headings_by_offset(blocks)
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    if not words:
        return []

    chunks: list[Chunk] = []
    index = 0
    while index < len(words):
        window = words[index : index + policy.target_words]
        start, end = window[0][0], window[-1][1]
        chunks.append(
            Chunk(
                text=text[start:end],
                doc_id=doc_id,
                start=start,
                end=end,
                ordinal=len(chunks),
                heading=_heading_for(start, headings),
                pages=_pages_for(start, end, spans),
            )
        )
        if index + policy.target_words >= len(words):
            break
        index += stride
    return _finish(chunks, policy)


def fixed_chunks(doc_id: str, blocks: Sequence[Block], policy: ChunkPolicy) -> list[Chunk]:
    """A word window with no overlap. What everyone writes first.

    Its failure is structural rather than occasional: a boundary lands wherever
    the word count runs out, so roughly one sentence per chunk is cut in half,
    and the half-sentence that carries the answer is split across two chunks
    that each retrieve badly for it.
    """
    return _window(doc_id, blocks, policy, stride=policy.target_words)


def sliding_chunks(doc_id: str, blocks: Sequence[Block], policy: ChunkPolicy) -> list[Chunk]:
    """The same window with a stride, so neighbours share text.

    The standard fix, and it works: a sentence cut by one boundary is whole
    inside the next chunk. It is not free. At ``overlap_words`` of ``o`` and a
    target of ``t`` the index grows by roughly ``t / (t - o)``, so a 40-word
    overlap on a 70-word target is 2.3x the vectors, 2.3x the storage and 2.3x
    the query-time work in an exact search.

    Raises:
        ValueError: ``policy.overlap_words`` is zero -- a sliding chunker with
            no overlap is the fixed one, and running it as a second arm makes a
            bake-off report two identical results as a tie.
    """
    if policy.overlap_words <= 0:
        raise ValueError(
            "sliding_chunks needs overlap_words > 0; with none it is fixed_chunks "
            "under a different name, and a bake-off would score the same arm twice"
        )
    return _window(doc_id, blocks, policy, stride=policy.target_words - policy.overlap_words)


def _split_long_block(text: str, start: int, target: int) -> list[tuple[str, int, int]]:
    """Break one oversized block at sentence ends, keeping offsets."""
    pieces: list[tuple[str, int, int]] = []
    cursor = 0
    current = 0
    for sentence in _SENTENCE_END.split(text):
        if not sentence:
            continue
        at = text.index(sentence, cursor)
        cursor = at + len(sentence)
        if not pieces or pieces[-1][0].count(" ") + sentence.count(" ") + 2 > target:
            pieces.append((sentence, start + at, start + cursor))
            current = len(pieces) - 1
        else:
            was = pieces[current]
            pieces[current] = (f"{was[0]} {sentence}", was[1], start + cursor)
    return pieces


def structural_chunks(doc_id: str, blocks: Sequence[Block], policy: ChunkPolicy) -> list[Chunk]:
    """Pack whole blocks up to the target, and never split one.

    A heading stays with what it introduces, a list stays a list, and a table
    stays a table. Only a single block bigger than the target is broken, and
    then at a sentence end rather than a word count.

    This arm exists because Part 06 kept the structure. A pipeline whose
    ingestion returns a string cannot run it at all, which is the concrete cost
    of treating extraction as "get the text out".
    """
    spans = block_spans(blocks)
    headings = _headings_by_offset(blocks)
    chunks: list[Chunk] = []
    buffer: list[str] = []
    buffer_kinds: list[str] = []
    buffer_start = 0
    buffer_end = 0
    count = 0

    def only_headings() -> bool:
        """A heading with nothing under it yet.

        Never flush one alone. A two-word chunk reading "Damaged items" is
        retrievable by every question about damage and answers none of them,
        and keeping the heading with what it introduces is the entire reason
        this chunker exists.
        """
        return bool(buffer_kinds) and all(kind == "heading" for kind in buffer_kinds)

    def flush() -> None:
        nonlocal buffer, buffer_kinds, count
        if not buffer:
            return
        chunks.append(
            Chunk(
                text=SEPARATOR.join(buffer),
                doc_id=doc_id,
                start=buffer_start,
                end=buffer_end,
                ordinal=len(chunks),
                heading=_heading_for(buffer_start, headings),
                pages=_pages_for(buffer_start, buffer_end, spans),
            )
        )
        buffer = []
        buffer_kinds = []
        count = 0

    for block, start, end in spans:
        size = len(block.text.split())
        if size > policy.target_words:
            pieces = _split_long_block(block.text, start, policy.target_words)
            if only_headings() and pieces:
                # The heading goes with the first piece rather than being
                # flushed as a chunk of its own.
                text, piece_start, piece_end = pieces[0]
                pieces[0] = (SEPARATOR.join([*buffer, text]), buffer_start, piece_end)
                buffer = []
                buffer_kinds = []
                count = 0
            else:
                flush()
            for text, piece_start, piece_end in pieces:
                chunks.append(
                    Chunk(
                        text=text,
                        doc_id=doc_id,
                        start=piece_start,
                        end=piece_end,
                        ordinal=len(chunks),
                        heading=_heading_for(piece_start, headings),
                        pages=_pages_for(piece_start, piece_end, spans),
                    )
                )
            continue
        if count + size > policy.target_words and not only_headings():
            flush()
        if not buffer:
            buffer_start = start
        buffer.append(block.text)
        buffer_kinds.append(block.kind)
        buffer_end = end
        count += size
    flush()
    return _finish(chunks, policy)


CHUNKERS: dict[str, Chunker] = {
    "fixed": fixed_chunks,
    "sliding": sliding_chunks,
    "structural": structural_chunks,
}
"""The three arms, by name. A bake-off iterates this."""


def chunk_corpus(
    documents: Sequence[tuple[str, Sequence[Block]]],
    chunker: Chunker,
    policy: ChunkPolicy,
) -> list[Chunk]:
    """Every document through one chunker, in document order."""
    out: list[Chunk] = []
    for doc_id, blocks in documents:
        out.extend(chunker(doc_id, blocks, policy))
    return out


__all__ = [
    "CHUNKERS",
    "Chunk",
    "ChunkPolicy",
    "Chunker",
    "block_spans",
    "chunk_corpus",
    "document_text",
    "fixed_chunks",
    "sliding_chunks",
    "structural_chunks",
]
