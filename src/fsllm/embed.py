"""Encoders, retrievers, and the exact search everything else is measured against.

Three retrieval arms, and the third one is the one people leave out:

* :class:`DenseRetriever` over a neural encoder -- what "embeddings" usually
  means, and what handles a question phrased in words the document never uses.
* :class:`DenseRetriever` over :class:`HashingEncoder` -- a deterministic
  stdlib encoder, kept honest about being **lexical**. It exists so this package
  has a dense path with no model and no download, not because it competes.
* :class:`Bm25Retriever` -- twenty-five-year-old sparse lexical scoring. It is
  in the bake-off because on keyword questions it frequently wins, and a
  comparison that omits it is not a comparison, it is a demonstration.

**Search here is exact.** Every query scores every chunk. That is the wrong
thing to ship past a few hundred thousand vectors and the right thing to build
first, because Part 08's approximate indexes are measured *against* it: recall
of an ANN index is only meaningful relative to the exact answer.

The neural encoder is not a dependency of this repository. It is imported
lazily by :func:`fastembed_encoder` and, for everything the repository itself
runs, replaced by :class:`RecordedEncoder` replaying vectors committed beside
the corpus. Same discipline as Part 06's OCR rung: the arithmetic is real, the
input is written down, and saying so is the point.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol, runtime_checkable

from fsllm.chunk import Chunk
from fsllm.errors import ConfigError

Vector = tuple[float, ...]

_TOKEN = re.compile(r"[a-z0-9]+")

BGE_SMALL = "BAAI/bge-small-en-v1.5"
"""fastembed's default, 384 dimensions, ONNX on CPU. Part 09 uses it too."""

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
"""The older, more widely deployed baseline. Also 384 dimensions."""


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens. Shared by BM25 and the hashing encoder."""
    return _TOKEN.findall(text.lower())


def digest(text: str) -> str:
    """The key a recorded vector is stored under."""
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity. Both arguments are assumed non-zero."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def normalise(values: Iterable[float]) -> Vector:
    """Scale to unit length, so cosine is a dot product."""
    vector = list(values)
    norm = math.sqrt(sum(v * v for v in vector))
    if not norm:
        return tuple(vector)
    return tuple(v / norm for v in vector)


# --- encoders -----------------------------------------------------------------


@runtime_checkable
class Encoder(Protocol):
    """Text in, unit vectors out.

    ``name`` appears in every result table, so it has to identify the model
    exactly. "embeddings" in a report is not a result; a model id is.
    """

    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> list[Vector]: ...


@dataclass(slots=True)
class HashingEncoder:
    """A deterministic, dependency-free encoder. **Lexical, and says so.**

    Hashes tokens into ``dim`` buckets with a sign derived from the same hash,
    then normalises -- the signed hashing trick, which is a real technique and
    predates the neural ones by a decade. Two texts are close when they share
    tokens; they are not close when they mean the same thing in different
    words. That is the whole difference this part measures.

    It is here so the package has a dense path that needs no download, and so a
    reader can see that "dense" is a data structure rather than a synonym for
    "semantic".
    """

    dim: int = 384
    name: str = "hashing-384"

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        out: list[Vector] = []
        for text in texts:
            buckets = [0.0] * self.dim
            for token in tokenize(text):
                key = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(key[:4], "big") % self.dim
                sign = 1.0 if key[4] & 1 else -1.0
                buckets[index] += sign
            out.append(normalise(buckets))
        return out


@dataclass(slots=True)
class RecordedEncoder:
    """Replays vectors recorded from a real model, so the numbers are real offline.

    A recording, not a model. The vectors in ``data/`` were produced by running
    the named model once; the file records which model, which quantisation, and
    a hash of the texts it covers. Everything the repository runs -- the
    notebook, the worked example, the grader, CI -- reads them, so every number
    in this part is reproducible with no network and no download.

    A text that is not in the recording raises rather than returning something
    plausible, because a silently wrong vector is a silently wrong result four
    stages later.

    Recordings **layer**. ``extra`` holds further stores consulted after the
    first, so a later part can record only the texts it adds rather than copying
    everything an earlier part already recorded. Two files covering the same
    texts is a drift waiting to happen; one file per part, stacked, is not.
    Every store must carry the same model and dimension -- vectors from two
    encoders in one space is a result that looks fine and means nothing.

    Attributes:
        store: The primary recording.
        extra: Further recordings, consulted in order after ``store``.
    """

    store: VectorStore
    extra: tuple[VectorStore, ...] = ()
    name: str = ""
    dim: int = 0

    def __post_init__(self) -> None:
        self.name = self.store.model
        self.dim = self.store.dim
        for other in self.extra:
            if other.model != self.store.model or other.dim != self.store.dim:
                raise ConfigError(
                    f"layered recordings disagree: {self.store.model} at {self.store.dim} "
                    f"dimensions against {other.model} at {other.dim}. Mixing two encoders' "
                    "vectors in one space produces rankings that look ordinary and are noise."
                )

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        return [self._lookup(text) for text in texts]

    def _lookup(self, text: str) -> Vector:
        for store in self.extra:
            if text in store:
                return store.get(text)
        return self.store.get(text)  # raises with the message that names the fix


def fastembed_available() -> bool:
    """Whether fastembed is importable here. It is not a dependency."""
    return find_spec("fastembed") is not None


def fastembed_encoder(model: str = BGE_SMALL) -> Encoder:
    """A live neural encoder, if somebody installed one.

    ONNX on CPU, no torch, and fast enough that a corpus this size encodes in
    seconds:

        uv run --with fastembed python …

    It is **not** in ``pyproject.toml``. CI runs ``uv sync --all-extras``, so an
    extra is not optional where it matters most, and ``import fsllm`` has to
    stay free of an inference runtime. The recording exists so that decision
    costs the reader nothing.

    Raises:
        ConfigError: fastembed is not installed.
    """
    if not fastembed_available():
        raise ConfigError(
            "fastembed is not installed. Run the recorded encoder instead, or "
            "`uv run --with fastembed python …` to encode live."
        )
    from fastembed import TextEmbedding

    embedder = TextEmbedding(model_name=model)
    dimension = next(
        int(spec["dim"]) for spec in TextEmbedding.list_supported_models() if spec["model"] == model
    )

    @dataclass(slots=True)
    class _Live:
        name: str
        dim: int

        def encode(self, texts: Sequence[str]) -> list[Vector]:
            return [normalise(v.tolist()) for v in embedder.embed(list(texts))]

    return _Live(name=model, dim=dimension)


# --- the recording ------------------------------------------------------------

HALF_BYTES = 2
"""float16 per component. A 384-dimension vector is 768 bytes on disk.

int8 with a per-vector scale was tried first, at a quarter of the size, and
**measured**: it moved the top-10 ranking on 46% of this part's questions. The
components of a normalised 384-dimension vector sit around 0.05, so an int8 step
is a large share of the gap between neighbouring chunks, and neighbouring chunks
are exactly what a ranking is made of.

Storing float16 instead costs 570KB across two models and changes nothing. The
useful part is that the check was run rather than assumed -- and it is the same
check Part 08 runs against an approximate index.
"""


def _named(stem: Path, extension: str) -> Path:
    """``<stem>.<extension>``, appending rather than substituting a suffix."""
    return stem.parent / f"{stem.name}.{extension}"


@dataclass(slots=True)
class VectorStore:
    """Vectors recorded from one model, keyed by the hash of the text.

    On disk this is a small JSON header beside a flat binary of ``float16``
    components -- 768 bytes for a 384-dimension vector against 1,536 for
    float32. The generator refuses to write the file unless the stored vectors
    reproduce the full-precision rankings, which is how the int8 layout that
    preceded this one was rejected. See :data:`HALF_BYTES`.
    """

    model: str
    dim: int
    keys: list[str]
    raw: bytes
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._index = {key: position for position, key in enumerate(self.keys)}

    @property
    def stride(self) -> int:
        return self.dim * HALF_BYTES

    def get(self, text: str) -> Vector:
        key = digest(text)
        position = self._index.get(key)
        if position is None:
            raise ConfigError(
                f"no recorded vector for a text of {len(text)} characters "
                f"(model {self.model}). The recording covers the committed chunking "
                "arms and the frozen eval set; a new chunker or a new question needs "
                "a live encoder -- `uv run --with fastembed …` -- or a regenerated "
                "recording."
            )
        components = struct.unpack_from(f"<{self.dim}e", self.raw, position * self.stride)
        return normalise(components)

    def __contains__(self, text: str) -> bool:
        return digest(text) in self._index

    def __len__(self) -> int:
        return len(self.keys)

    @classmethod
    def pack(cls, model: str, dim: int, vectors: dict[str, Vector]) -> VectorStore:
        """Lay out a set of vectors as float16. Keys are text digests."""
        keys = sorted(vectors)
        buffer = bytearray()
        for key in keys:
            buffer += struct.pack(f"<{dim}e", *vectors[key])
        return cls(model=model, dim=dim, keys=keys, raw=bytes(buffer))

    def write(self, stem: Path) -> None:
        """Write ``<stem>.bin`` and ``<stem>.json``.

        The extension is appended rather than substituted. ``with_suffix`` would
        turn ``vectors-bge-small-en-v1.5`` into ``vectors-bge-small-en-v1.bin``,
        because it reads ``.5`` as the suffix -- and a model id with a version
        number in it is the normal case, not the exotic one.
        """
        _named(stem, "bin").write_bytes(self.raw)
        header = {
            "recorded": True,
            "model": self.model,
            "dim": self.dim,
            "precision": "float16",
            "vectors": len(self.keys),
            "bin_sha256": hashlib.sha256(self.raw).hexdigest(),
            "keys": self.keys,
        }
        _named(stem, "json").write_text(json.dumps(header, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, stem: Path) -> VectorStore:
        header = json.loads(_named(stem, "json").read_text(encoding="utf-8"))
        raw = _named(stem, "bin").read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != header["bin_sha256"]:
            raise ConfigError(
                f"{stem.name}.bin does not match the hash in its header. The recording "
                "and its index have drifted apart; regenerate both."
            )
        return cls(
            model=header["model"], dim=int(header["dim"]), keys=list(header["keys"]), raw=raw
        )


# --- retrievers ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hit:
    """One retrieved chunk, its score and where it came in the ranking."""

    chunk: Chunk
    score: float
    rank: int


@runtime_checkable
class Retriever(Protocol):
    """Index some chunks, then answer a question with a ranked list."""

    name: str

    def index(self, chunks: Sequence[Chunk]) -> None: ...

    def search(self, query: str, k: int) -> list[Hit]: ...


@dataclass(slots=True)
class DenseRetriever:
    """Exact cosine search over an encoder's vectors.

    Every query is scored against every chunk. On a corpus of a few hundred
    chunks that is instant and it is also *the ground truth* -- Part 08's
    approximate indexes are only meaningful measured against what this returns.
    """

    encoder: Encoder
    name: str = ""
    _chunks: list[Chunk] = field(default_factory=list, repr=False)
    _vectors: list[Vector] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.name = self.name or f"dense:{self.encoder.name}"

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._vectors = self.encoder.encode([c.text for c in self._chunks])

    def search(self, query: str, k: int) -> list[Hit]:
        if not self._chunks:
            raise ConfigError("nothing indexed; call index() before search()")
        probe = self.encoder.encode([query])[0]
        scored = [
            (sum(a * b for a, b in zip(probe, vector, strict=True)), position)
            for position, vector in enumerate(self._vectors)
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            Hit(self._chunks[position], round(score, 6), rank)
            for rank, (score, position) in enumerate(scored[:k])
        ]


@dataclass(slots=True)
class Bm25Retriever:
    """Sparse lexical scoring, and a serious baseline rather than a foil.

    BM25 is what search engines used before dense retrieval and what many still
    use underneath it. It rewards a rare shared term heavily and cannot match a
    paraphrase at all, so on a corpus of policy documents full of exact terms --
    order numbers, SKUs, "restocking fee" -- it beats a small dense model often
    enough that leaving it out of a bake-off produces the wrong decision.

    Standard parameters: ``k1`` controls how fast term frequency saturates and
    ``b`` how hard length normalisation bites. The defaults are the ones the
    literature settled on, and they are worth *reporting* rather than tuning
    silently -- a BM25 baseline tuned on the eval set is not a baseline.
    """

    k1: float = 1.2
    b: float = 0.75
    name: str = "bm25"
    _chunks: list[Chunk] = field(default_factory=list, repr=False)
    _tokens: list[list[str]] = field(default_factory=list, repr=False)
    _freq: list[dict[str, int]] = field(default_factory=list, repr=False)
    _df: dict[str, int] = field(default_factory=dict, repr=False)
    _avg: float = 0.0

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._tokens = [tokenize(c.text) for c in self._chunks]
        self._freq = []
        self._df = {}
        for tokens in self._tokens:
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self._freq.append(counts)
            for token in counts:
                self._df[token] = self._df.get(token, 0) + 1
        self._avg = (sum(len(t) for t in self._tokens) / len(self._tokens)) if self._tokens else 0.0

    def search(self, query: str, k: int) -> list[Hit]:
        if not self._chunks:
            raise ConfigError("nothing indexed; call index() before search()")
        total = len(self._chunks)
        terms = tokenize(query)
        scored: list[tuple[float, int]] = []
        for position, counts in enumerate(self._freq):
            length = len(self._tokens[position])
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                seen = self._df.get(term, 0)
                idf = math.log(1 + (total - seen + 0.5) / (seen + 0.5))
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / (self._avg or 1)
                )
                score += idf * frequency * (self.k1 + 1) / denominator
            scored.append((score, position))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            Hit(self._chunks[position], round(score, 6), rank)
            for rank, (score, position) in enumerate(scored[:k])
            if score > 0
        ]


RetrieverFactory = Callable[[], Retriever]


__all__ = [
    "BGE_SMALL",
    "MINILM",
    "Bm25Retriever",
    "DenseRetriever",
    "Encoder",
    "HashingEncoder",
    "Hit",
    "RecordedEncoder",
    "Retriever",
    "RetrieverFactory",
    "Vector",
    "VectorStore",
    "cosine",
    "digest",
    "fastembed_available",
    "fastembed_encoder",
    "normalise",
    "tokenize",
]
