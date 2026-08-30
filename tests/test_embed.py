"""Encoders, the recorded vector store, and exact search."""

from __future__ import annotations

import pytest

from fsllm.chunk import Chunk
from fsllm.embed import (
    Bm25Retriever,
    DenseRetriever,
    HashingEncoder,
    RecordedEncoder,
    VectorStore,
    cosine,
    digest,
    fastembed_available,
    fastembed_encoder,
    normalise,
    tokenize,
)
from fsllm.errors import ConfigError


def chunk(text: str, doc: str = "d", ordinal: int = 0) -> Chunk:
    return Chunk(text=text, doc_id=doc, start=0, end=len(text), ordinal=ordinal)


CORPUS = [
    chunk("A customer may return any unused item within thirty days of delivery.", "returns", 0),
    chunk("A monitor arm that sags needs its gas spring tension increased.", "arm", 1),
    chunk("We accept Visa, Mastercard, American Express and bank transfer.", "pay", 2),
    chunk("A warranty replacement is dispatched within two working days.", "warranty", 3),
]


class TestPrimitives:
    def test_tokenize_lowercases_and_drops_punctuation(self) -> None:
        assert tokenize("Visa, Mastercard!") == ["visa", "mastercard"]

    def test_normalise_gives_unit_length(self) -> None:
        assert cosine(normalise([3.0, 4.0]), (0.6, 0.8)) == pytest.approx(1.0)

    def test_normalising_a_zero_vector_does_not_divide_by_zero(self) -> None:
        assert normalise([0.0, 0.0]) == (0.0, 0.0)

    def test_cosine_of_orthogonal_vectors_is_zero(self) -> None:
        assert cosine((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)

    def test_digest_is_stable_and_text_dependent(self) -> None:
        assert digest("a") == digest("a")
        assert digest("a") != digest("b")


class TestHashingEncoder:
    def test_it_is_deterministic(self) -> None:
        encoder = HashingEncoder()
        assert encoder.encode(["returns policy"]) == encoder.encode(["returns policy"])

    def test_shared_words_bring_texts_together(self) -> None:
        encoder = HashingEncoder()
        same, other = encoder.encode(["monitor arm sags", "monitor arm tension"]), None
        far = encoder.encode(["visa mastercard transfer"])[0]
        assert cosine(same[0], same[1]) > cosine(same[0], far)
        assert other is None

    def test_it_is_lexical_not_semantic(self) -> None:
        """The point of shipping it: dense is a data structure, not a meaning."""
        encoder = HashingEncoder()
        question = encoder.encode(["how long do I have to send something back"])[0]
        answer = encoder.encode([CORPUS[0].text])[0]
        unrelated = encoder.encode([CORPUS[2].text])[0]
        assert cosine(question, answer) < 0.35
        assert abs(cosine(question, answer) - cosine(question, unrelated)) < 0.3

    def test_vectors_are_the_declared_width(self) -> None:
        assert len(HashingEncoder(dim=64).encode(["x"])[0]) == 64


class TestVectorStore:
    def build(self) -> VectorStore:
        encoder = HashingEncoder(dim=16)
        texts = [c.text for c in CORPUS]
        vectors = dict(zip((digest(t) for t in texts), encoder.encode(texts), strict=True))
        return VectorStore.pack("test-model", 16, vectors)

    def test_round_trip_preserves_direction(self) -> None:
        store = self.build()
        original = HashingEncoder(dim=16).encode([CORPUS[0].text])[0]
        assert cosine(store.get(CORPUS[0].text), original) > 0.999

    def test_a_missing_text_raises_rather_than_inventing_a_vector(self) -> None:
        with pytest.raises(ConfigError, match="no recorded vector"):
            self.build().get("a question nobody recorded")

    def test_membership_and_length(self) -> None:
        store = self.build()
        assert CORPUS[0].text in store
        assert "absent" not in store
        assert len(store) == len(CORPUS)

    def test_a_file_written_and_read_back_is_identical(self, tmp_path) -> None:
        store = self.build()
        store.write(tmp_path / "vectors-test")
        again = VectorStore.read(tmp_path / "vectors-test")
        assert again.keys == store.keys
        assert again.get(CORPUS[1].text) == store.get(CORPUS[1].text)

    def test_a_model_id_with_a_version_number_keeps_its_extension(self, tmp_path) -> None:
        """`with_suffix` would turn bge-small-en-v1.5 into bge-small-en-v1.bin."""
        stem = tmp_path / "vectors-bge-small-en-v1.5"
        self.build().write(stem)
        assert (tmp_path / "vectors-bge-small-en-v1.5.bin").is_file()
        assert VectorStore.read(stem).model == "test-model"

    def test_a_body_that_does_not_match_its_header_is_refused(self, tmp_path) -> None:
        stem = tmp_path / "vectors-test"
        self.build().write(stem)
        (tmp_path / "vectors-test.bin").write_bytes(b"\x00" * 64)
        with pytest.raises(ConfigError, match="does not match the hash"):
            VectorStore.read(stem)

    def test_the_recorded_encoder_reports_the_model_it_replays(self) -> None:
        encoder = RecordedEncoder(self.build())
        assert encoder.name == "test-model"
        assert encoder.dim == 16


class TestBm25:
    def retriever(self) -> Bm25Retriever:
        retriever = Bm25Retriever()
        retriever.index(CORPUS)
        return retriever

    def test_it_finds_a_question_that_shares_rare_terms(self) -> None:
        hits = self.retriever().search("which cards do you accept, Visa or Mastercard", 2)
        assert hits[0].chunk.doc_id == "pay"

    def test_it_returns_nothing_for_a_pure_paraphrase(self) -> None:
        """Its whole failure mode, in one assertion. Part 08's hybrid search
        exists because of this line."""
        assert self.retriever().search("zzz qqq wwww", 3) == []

    def test_ranks_are_dense_and_start_at_zero(self) -> None:
        hits = self.retriever().search("warranty replacement dispatched", 3)
        assert [h.rank for h in hits] == list(range(len(hits)))

    def test_searching_before_indexing_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="nothing indexed"):
            Bm25Retriever().search("anything", 3)


class TestDense:
    def retriever(self) -> DenseRetriever:
        retriever = DenseRetriever(HashingEncoder())
        retriever.index(CORPUS)
        return retriever

    def test_it_returns_k_hits_in_descending_score(self) -> None:
        hits = self.retriever().search("monitor arm tension", 3)
        assert len(hits) == 3
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_it_always_returns_something(self) -> None:
        """Unlike BM25 -- every chunk has a cosine, even a bad one. That is a
        difference in *behaviour*, not only in quality."""
        assert len(self.retriever().search("zzz qqq wwww", 3)) == 3

    def test_the_name_identifies_the_encoder(self) -> None:
        assert self.retriever().name == "dense:hashing-384"

    def test_searching_before_indexing_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="nothing indexed"):
            DenseRetriever(HashingEncoder()).search("anything", 3)


class TestFastembed:
    def test_it_is_not_a_dependency_of_this_repository(self) -> None:
        """It brings an inference runtime; the recordings exist so it need not."""
        assert fastembed_available() is False

    def test_asking_for_a_live_encoder_says_what_to_do(self) -> None:
        with pytest.raises(ConfigError, match="fastembed is not installed"):
            fastembed_encoder()
