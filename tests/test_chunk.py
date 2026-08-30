"""Cutting documents into retrievable units without losing where they came from."""

from __future__ import annotations

import pytest

from fsllm.chunk import (
    CHUNKERS,
    ChunkPolicy,
    block_spans,
    chunk_corpus,
    document_text,
    fixed_chunks,
    sliding_chunks,
    structural_chunks,
)
from fsllm.ingest.types import Block

PROSE = (
    "The returns desk should handle a customer who asks to send an item back within "
    "thirty days of delivery, and the thirty days run from the delivery scan rather "
    "than from the order date. A refund above two hundred pounds must be approved by "
    "a supervisor before it is issued to the customer, and the approval is recorded "
    "against the order so the next agent can see what was promised."
)


def blocks() -> list[Block]:
    return [
        Block("Returns policy", kind="heading", page=1),
        Block(PROSE, kind="paragraph", page=1),
        Block("Damaged items", kind="heading", page=2),
        Block("Send the replacement first and collect the damaged one afterwards.", page=2),
        Block("Northgate Electronics -- internal", kind="boilerplate", page=2),
    ]


class TestGeometry:
    def test_document_text_excludes_boilerplate(self) -> None:
        assert "internal" not in document_text(blocks())

    def test_block_spans_index_into_the_document_text(self) -> None:
        text = document_text(blocks())
        for block, start, end in block_spans(blocks()):
            assert text[start:end] == block.text

    def test_boilerplate_takes_no_space(self) -> None:
        spans = block_spans(blocks())
        assert len(spans) == 4
        assert spans[-1][2] == len(document_text(blocks()))


class TestFixed:
    def test_offsets_reproduce_the_text(self) -> None:
        text = document_text(blocks())
        for chunk in fixed_chunks("doc", blocks(), ChunkPolicy(target_words=20)):
            assert text[chunk.start : chunk.end] == chunk.text

    def test_chunks_are_about_the_target_size(self) -> None:
        chunks = fixed_chunks("doc", blocks(), ChunkPolicy(target_words=20, min_words=5))
        assert all(c.words <= 25 for c in chunks)

    def test_it_cuts_sentences(self) -> None:
        """The failure the other two arms exist to fix."""
        chunks = fixed_chunks("doc", blocks(), ChunkPolicy(target_words=12, min_words=4))
        assert not any(c.text.strip().endswith(".") for c in chunks[:2])

    def test_a_short_tail_is_folded_back(self) -> None:
        """A six-word chunk matches everything and answers nothing."""
        chunks = fixed_chunks("doc", blocks(), ChunkPolicy(target_words=30, min_words=25))
        assert all(c.words >= 25 for c in chunks)

    def test_ordinals_are_contiguous(self) -> None:
        chunks = fixed_chunks("doc", blocks(), ChunkPolicy(target_words=20))
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))

    def test_an_empty_document_makes_no_chunks(self) -> None:
        assert fixed_chunks("doc", [], ChunkPolicy()) == []


class TestSliding:
    def test_neighbours_share_text(self) -> None:
        chunks = sliding_chunks("doc", blocks(), ChunkPolicy(target_words=20, overlap_words=8))
        assert chunks[1].start < chunks[0].end

    def test_it_makes_more_chunks_than_the_fixed_window(self) -> None:
        policy = ChunkPolicy(target_words=20, overlap_words=8)
        assert len(sliding_chunks("doc", blocks(), policy)) > len(
            fixed_chunks("doc", blocks(), ChunkPolicy(target_words=20))
        )

    def test_zero_overlap_is_refused(self) -> None:
        """It would be the fixed chunker under another name, scored twice."""
        with pytest.raises(ValueError, match="overlap_words"):
            sliding_chunks("doc", blocks(), ChunkPolicy(target_words=20))

    def test_an_overlap_at_the_target_never_advances(self) -> None:
        with pytest.raises(ValueError, match="never advances"):
            ChunkPolicy(target_words=20, overlap_words=20)


class TestStructural:
    def test_it_never_splits_a_block(self) -> None:
        text = document_text(blocks())
        spans = [(s, e) for _, s, e in block_spans(blocks())]
        for chunk in structural_chunks("doc", blocks(), ChunkPolicy(target_words=200)):
            for start, end in spans:
                inside = chunk.start <= start and end <= chunk.end
                outside = end <= chunk.start or start >= chunk.end
                assert inside or outside, f"{chunk!r} cuts a block"
        assert text  # the fixture is not empty

    def test_a_block_bigger_than_the_target_is_split_at_a_sentence(self) -> None:
        chunks = structural_chunks("doc", blocks(), ChunkPolicy(target_words=25, min_words=5))
        long = [c for c in chunks if len(c.text) > 40]
        assert any(c.text.rstrip().endswith(".") for c in long)

    def test_the_heading_is_carried(self) -> None:
        chunks = structural_chunks(
            "doc", blocks(), ChunkPolicy(target_words=30, prepend_heading=True)
        )
        assert chunks[0].text.startswith("Returns policy")

    def test_the_span_stays_the_source_span_when_a_heading_is_prepended(self) -> None:
        """The text is the payload; the span is the provenance."""
        text = document_text(blocks())
        chunks = structural_chunks(
            "doc", blocks(), ChunkPolicy(target_words=30, prepend_heading=True)
        )
        prefixed = [c for c in chunks if c.text != text[c.start : c.end]]
        assert prefixed, "no chunk carried its heading"
        for chunk in prefixed:
            assert chunk.text.startswith(chunk.heading)
            assert 0 <= chunk.start < chunk.end <= len(text)

    def test_a_heading_is_never_a_chunk_on_its_own(self) -> None:
        """Two words that retrieve for every question about the section and
        answer none of them."""
        chunks = structural_chunks("doc", blocks(), ChunkPolicy(target_words=12, min_words=4))
        assert all(c.words > 4 for c in chunks), [c.text for c in chunks if c.words <= 4]

    def test_pages_are_recorded(self) -> None:
        chunks = structural_chunks("doc", blocks(), ChunkPolicy(target_words=500))
        assert chunks[0].pages == (1, 2)


class TestOverlapArithmetic:
    def test_characters_shared_with_a_span(self) -> None:
        chunk = fixed_chunks("doc", blocks(), ChunkPolicy(target_words=1000))[0]
        assert chunk.overlaps(0, 10) == 10
        assert chunk.overlaps(-50, -10) == 0
        assert chunk.overlaps(chunk.end + 5, chunk.end + 20) == 0


class TestCorpus:
    def test_every_chunker_is_registered(self) -> None:
        assert set(CHUNKERS) == {"fixed", "sliding", "structural"}

    def test_a_corpus_keeps_document_identity(self) -> None:
        documents = [("a", blocks()), ("b", blocks())]
        chunks = chunk_corpus(documents, fixed_chunks, ChunkPolicy(target_words=25))
        assert {c.doc_id for c in chunks} == {"a", "b"}
        assert [c.ordinal for c in chunks if c.doc_id == "a"] == sorted(
            c.ordinal for c in chunks if c.doc_id == "a"
        )
