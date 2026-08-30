"""The product, v0.8. It retrieves with two arms and knows it does not need an index.

Changes from v0.7 (Part 07):

* **hybrid retrieval**. The dense arm and BM25 both run, their scores are
  normalised per query and combined. Measured on the frozen fifty: 0.980 against
  0.940 for the dense arm alone and 0.860 for BM25 alone.
* **the refusal gate moved off the ranking and onto an arm.** A combined score
  is normalised over whatever came back, so the top hit is near 1.0 for every
  question including the ones nothing answers. v0.7's floor would have stopped
  refusing. The gate now reads the dense arm's raw cosine, which is on a scale a
  threshold can live on.
* **provenance says which arm found what.** ``/arms`` shows, per retrieved
  chunk, whether the dense arm found it, BM25 found it, or both -- which is how
  you find out whether the second arm is earning its keep or re-sorting the
  first one's list.
* **``/index`` reports the decision not to build one**, with the numbers. At 131
  chunks an approximate index saves under half the comparisons and loses recall.
  Shipping the exact scan is the measured answer, not an omission.

    FSLLM_PATH=local uv run python parts/part-08-vector-stores/capstone/app.py
    FSLLM_PATH=fake  uv run python parts/part-08-vector-stores/capstone/app.py --demo

The encoder is a **recording** of BAAI/bge-small-en-v1.5, committed beside Part
07's corpus, so the whole product runs with no key, no model and no network. In
production the same seam takes the live encoder; see REFERENCES.md.

What it still does badly is Part 09's subject: it retrieves for *every* turn,
including "hello", and a similarity floor on one arm is the only thing standing
between it and an answer built from the closest article that happened to be
about something else. Telling a good chunk from a plausible one is Part 10's.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path as FilePath
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from fsllm import (
    BudgetExceeded,
    CachePolicy,
    Completion,
    ContextPolicy,
    CostMeter,
    FsllmError,
    Message,
    Path,
    ProviderError,
    RetryExhausted,
    ToolCall,
    ToolSpec,
    describe_errors,
    fit,
    get_settings,
    llm_call,
    tool_result,
    validate_tool_call,
)
from fsllm.caching import report
from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy, chunk_corpus
from fsllm.embed import (
    BGE_SMALL,
    Bm25Retriever,
    DenseRetriever,
    Encoder,
    Hit,
    RecordedEncoder,
    Retriever,
    VectorStore,
    fastembed_available,
    fastembed_encoder,
)
from fsllm.errors import ConfigError, ExtractError
from fsllm.hybrid import Contribution, HybridRetriever
from fsllm.ingest import Document, ingest, why
from fsllm.pricing import spec_for
from fsllm.tokens import count_tokens

DEFAULT_LIMIT_USD = 0.25
MAX_TOOL_HOPS = 3

TRIM_EVERY = 5
"""Turns between trims.

Not a tuning knob so much as the lesson: every trim is a cache write, so a
session that trims whenever it *could* pays the write premium on every single
turn. Trim rarely, in large steps. See the chapter's cadence table.
"""

TOP_K = 5
"""Chunks retrieved per question.

Part 07 measured this rather than guessing it: on the frozen eval set, recall
goes 0.74 at k=1, 0.94 at k=3 and 0.98 at k=10, while the prompt grows linearly.
Five is where the curve flattens, and every one of those words is re-sent every
turn -- which is Part 05's arithmetic, now applied to retrieved context.
"""

DENSE_FLOOR = 0.55
"""Below this cosine, the best chunk is not an answer.

Calibrated against the frozen eval set: the fifty answerable questions score
between 0.61 and 0.89, so a floor at 0.55 sits below every one of them.
"""

BM25_FLOOR = 6.0
"""The same idea for BM25, and **on a completely different scale**.

BM25 scores are unbounded and uncalibrated. Measured on this corpus, answerable
questions score 8 to 22 and questions the corpus cannot answer score 1 to 4.2 --
close enough that the ranges nearly touch -- and the eval set's tenth percentile
is 6.14. So a floor at 6.0 refuses roughly one answerable question in ten, and
that is the trade rather than a defect.

The two constants are not comparable with each other and neither transfers to
another corpus. A similarity score is not a probability, and treating one as a
confidence is how a system answers fluently from the wrong article. The real
relevance check is Part 10's.
"""

HYBRID_WEIGHT = 0.5
"""Share of the combined score given to the dense arm.

Swept on the frozen fifty: 0.4, 0.5 and 0.6 all score 0.980 and the two ends of
the range score 0.900 and 0.960. That is a **plateau, not a peak** -- reading a
maximum off a column of fifty questions is fitting noise -- so this is the
middle of the flat region rather than the argmax.
"""

RETRIEVAL_DEPTH = 20
"""How deep each arm is asked before combining.

A chunk only one arm found can only be rescued if the other arm's list was long
enough to reach it. Three to four times :data:`TOP_K`. Too shallow and the
second arm is an expensive re-sort.
"""

INDEX_THRESHOLD = 2_000
"""Chunks below which an approximate index is not worth building.

Measured in this part rather than assumed. On synthetic clustered vectors, IVF
at four probes buys 4.4x fewer comparisons at 500 vectors and 12x at 4,000; on
this corpus's 131 chunks the best configuration saves a bit over half the
comparisons and loses recall doing it, and probing every cell costs *more* than
the flat scan it replaced. So: exact search, and a threshold that says when to
look again. See ``/index``.
"""

CORPUS = FilePath(__file__).resolve().parents[2] / "part-07-chunking-embeddings" / "data"
"""Part 07's corpus, shared rather than copied.

Fifty-four articles, one frozen eval set and one recorded encoder. Duplicating
them here would give this part its own corpus and its own numbers, and the two
sets of numbers would stop being comparable -- which is the whole reason the
eval set was frozen with a fingerprint in the first place.
"""

CHUNKER = "structural"
"""The arm Part 07's bake-off chose: block-aligned, heading carried.

It was not the highest-scoring arm -- it tied with sliding inside the noise and
indexes 19 fewer chunks per hundred. Choosing the cheaper of two arms a
measurement cannot separate is the whole point of running the comparison.
"""

DOC_HEADER = "Reference document: {name} (read by {rung}, {pages} page(s))"
"""How a loaded document announces itself in the prompt.

After the cached prefix, never inside it. A document interpolated into the
system prompt changes the prefix the moment somebody loads a different one,
which is Part 05's rule and costs a full cache write per load.
"""

HEADROOM = 0.85
"""Trim when the prompt passes this fraction of the budget, not when it breaks it.

Waiting for the actual limit means the turn that discovers the problem is the
turn that fails. Leaving a margin means the trim happens on a turn that was
going to succeed anyway.
"""


def load_recordings() -> dict[str, list[str]]:
    """The OCR recordings shipped with this part, if they are where they should be.

    A recording, not an OCR run, and labelled as one in its own metadata. It
    stands in for the top rung so the ladder can be exercised with no key and no
    model; see the part's REFERENCES.md.
    """
    data = FilePath(__file__).resolve().parents[1] / "data"
    out: dict[str, list[str]] = {}
    for path in sorted(data.glob("*.ocr.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        out[str(payload["source"])] = list(payload["pages"])
    return out


@dataclass(frozen=True, slots=True)
class KnowledgeBase:
    """Fifty-four articles, chunked once and searchable.

    Built at startup rather than per question: ingestion, chunking and encoding
    are the expensive half of retrieval and none of them depends on what is
    asked. What a question costs is one encode and a scan.
    """

    chunks: tuple[Chunk, ...]
    retriever: Retriever
    gate: Retriever
    documents: int
    floor: float
    encoder: str
    arms: str

    @property
    def median_words(self) -> int:
        sizes = sorted(c.words for c in self.chunks)
        return sizes[len(sizes) // 2] if sizes else 0

    def search(self, question: str, k: int = TOP_K) -> list[Hit]:
        return self.retriever.search(question, k)

    def contributions(self, question: str, k: int = TOP_K) -> list[Contribution]:
        """The same ranking, with each arm's share kept separate.

        Empty on the single-arm path, where the question does not arise.
        """
        if isinstance(self.retriever, HybridRetriever):
            return self.retriever.explain(question, k)
        return []

    def best_score(self, question: str) -> float:
        """The gate: the best **raw** score from one arm, on its own scale.

        Not the combined score. Combining normalises each arm over the list it
        returned for this query, so the top hit lands near 1.0 whatever was
        asked -- including a question nothing in the corpus answers. A threshold
        on that number does not refuse anything. The threshold has to live where
        the scale does, which is on an arm.
        """
        found = self.gate.search(question, 1)
        return found[0].score if found else 0.0

    def wants_an_index(self) -> bool:
        """Whether this corpus is big enough for approximate search to pay."""
        return len(self.chunks) >= INDEX_THRESHOLD

    def summarise(self) -> str:
        return (
            f"{self.documents} articles, {len(self.chunks)} chunks "
            f"({self.median_words} words median), {self.arms}, floor {self.floor:g}"
        )


def recorded_encoder(root: FilePath | None = None) -> Encoder | None:
    """Part 07's committed vectors, replayed. **Not a production path.**

    The recording covers the corpus and the fifty frozen questions and nothing
    else, so it raises on a question nobody wrote down -- which is every real
    one. It is here so ``--demo`` can show the hybrid arm with no model and no
    network; the product itself takes the live encoder or falls back to BM25.
    """
    stem = (root or CORPUS) / f"vectors-{BGE_SMALL.split('/')[-1]}"
    if not stem.with_name(stem.name + ".json").is_file():
        return None
    return RecordedEncoder(VectorStore.read(stem))


def build_knowledge_base(
    root: FilePath | None = None, *, encoder: Encoder | None = None
) -> KnowledgeBase | None:
    """Ingest, chunk and index the corpus. ``None`` when it is not there.

    **Which retriever depends on what is installed**, and the product says which
    it used rather than hiding it:

    * with ``fastembed``, both arms: the dense encoder and BM25, combined. 0.980
      recall on the frozen fifty against 0.940 and 0.860 for the arms alone.
      This is the production path.
    * without it, BM25 alone -- 0.860 on the same eval set, no model, no
      download, and able to encode a question nobody recorded.

    The gate is the dense arm on the first path and BM25 on the second, and the
    two floors are on scales that have nothing to do with each other. Neither is
    a probability. See :data:`DENSE_FLOOR` and :data:`BM25_FLOOR`.

    That last clause is the reason the recorded vectors cannot serve this. They
    cover the corpus and the fifty frozen questions, which is everything the
    *bake-off* needs and nothing an interactive product needs: real users ask
    questions nobody wrote down. Recording makes a measurement reproducible; it
    does not make a product.

    A missing corpus is not an error either: the product still works as v0.6
    did, on documents you load by hand.
    """
    data = root or CORPUS
    corpus = data / "corpus"
    if not corpus.is_dir():
        return None
    documents: list[tuple[str, tuple[Message, ...]]] = []
    for path in sorted(corpus.glob("*.md")):
        document = ingest(path)
        documents.append((path.stem, document.blocks))  # type: ignore[arg-type]
    if not documents:
        return None
    policy = ChunkPolicy(target_words=70, prepend_heading=True)
    chunks = chunk_corpus(documents, CHUNKERS[CHUNKER], policy)  # type: ignore[arg-type]
    retriever: Retriever
    gate: Retriever
    dense = encoder or (fastembed_encoder(BGE_SMALL) if fastembed_available() else None)
    if dense is not None:
        gate = DenseRetriever(dense)
        retriever = HybridRetriever(
            gate, Bm25Retriever(), weight=HYBRID_WEIGHT, depth=RETRIEVAL_DEPTH
        )
        floor, name = DENSE_FLOOR, dense.name
        arms = f"hybrid({name} + bm25, w={HYBRID_WEIGHT:g})"
    else:
        gate = retriever = Bm25Retriever()
        floor, name = BM25_FLOOR, "bm25"
        arms = "bm25 only (install fastembed for the hybrid path)"
    retriever.index(chunks)
    return KnowledgeBase(tuple(chunks), retriever, gate, len(documents), floor, name, arms)


def _default_meter() -> CostMeter:
    configured = get_settings().budget.limit_usd
    return CostMeter(limit_usd=configured if configured is not None else DEFAULT_LIMIT_USD)


# --- the frozen prefix -------------------------------------------------------
# Everything here is a module constant on purpose. A system prompt built at
# request time from a template, a date or a user id is a prefix that changes
# every request, and no cache_control marker anywhere recovers from that.

SYSTEM = (
    "You are a support agent for an online electronics retailer. Answer in at "
    "most three sentences. Confirm the order id before promising anything. "
    "Never invent a delivery date. Use a tool when one applies; answer "
    "directly when none does."
)


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="The order identifier, e.g. ORD-4417.")


class ConvertTemperatureArgs(BaseModel):
    value: float = Field(description="The numeric temperature to convert.")
    from_unit: Literal["celsius", "fahrenheit"] = Field(
        description="The unit the value is currently in."
    )


_TOOLS: list[ToolSpec] = [
    ToolSpec.from_model(
        "lookup_order",
        "Use to read the current status of one order, given its order id. Do "
        "not use it to change an order or to contact the customer.",
        LookupOrderArgs,
    ),
    ToolSpec.from_model(
        "convert_temperature",
        "Use when the user asks to convert a temperature between Celsius and "
        "Fahrenheit. Do not use it for any other kind of unit conversion.",
        ConvertTemperatureArgs,
    ),
]

TOOLS: list[ToolSpec] = sorted(_TOOLS, key=lambda t: t.name)
"""Sorted, and that is load-bearing.

Tools render at position 0, before the system prompt. Two requests that offer
the same tools in a different order share no prefix at all, so a tool list built
from a `set` or a dict iteration silently caches nothing.
"""

ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "lookup_order": LookupOrderArgs,
    "convert_temperature": ConvertTemperatureArgs,
}


def run_tool(call: ToolCall) -> str:
    """Execute a tool call. Failures come back as data, with a hint (v0.4)."""
    model = ARGUMENT_MODELS.get(call.name)
    if model is None:
        return json.dumps(
            {"error": f"no tool named {call.name!r}", "retry_hint": "use one of the listed tools"}
        )
    try:
        args = validate_tool_call(call, model)
    except ValidationError as exc:
        return json.dumps(
            {
                "error": "arguments failed validation",
                "detail": describe_errors(exc),
                "retry_hint": "call the tool again with arguments matching its schema",
            }
        )
    if isinstance(args, LookupOrderArgs):
        return json.dumps({"order_id": args.order_id, "status": "in transit", "eta_days": 2})
    if isinstance(args, ConvertTemperatureArgs):
        if args.from_unit == "celsius":
            return json.dumps({"value": round(args.value * 9 / 5 + 32, 2), "unit": "fahrenheit"})
        return json.dumps({"value": round((args.value - 32) * 5 / 9, 2), "unit": "celsius"})
    return json.dumps({"error": "unreachable"})


# --- startup checks ----------------------------------------------------------


class UnstablePrefix(FsllmError):
    """The prefix would not cache, so saying it is cached would be a lie."""


def check_prefix(tools: list[ToolSpec], *, model: str, path: Path) -> str | None:
    """Refuse a prefix that cannot cache, or explain why caching is off.

    Returns a note to print when caching is unavailable rather than broken --
    the local path has no cache at all, and a short prefix is under the model's
    floor. Neither is an error; both are worth saying out loud, because a
    session that claims to be caching and is not is the failure this part is
    about.

    Raises:
        UnstablePrefix: The tool list is unsorted, which is a real defect.
    """
    names = [t.name for t in tools]
    if names != sorted(names):
        raise UnstablePrefix(
            "the tool list is not sorted by name.\n"
            "  Tools render at position 0, so any reordering between requests\n"
            "  invalidates the entire cache -- silently, with a 0% hit rate as\n"
            "  the only symptom. Sort them once, at import."
        )
    if path is not Path.FRONTIER:
        return f"caching: unavailable on the {path.value} path"

    prefix = count_tokens([], system=SYSTEM, tools=tools, model=model, path=path)
    minimum = spec_for(model, path=path.value).cache_min_tokens
    if prefix.tokens < minimum:
        return (
            f"caching: off -- the prefix is {prefix} against {model}'s "
            f"{minimum}-token floor, so a marker would be ignored silently"
        )
    return None


# --- the session -------------------------------------------------------------


@dataclass
class ChatSession:
    """A conversation that measures itself before it speaks."""

    system: str = SYSTEM
    tools: list[ToolSpec] = field(default_factory=lambda: list(TOOLS))
    policy: ContextPolicy = field(
        default_factory=lambda: ContextPolicy(
            limit_tokens=8192, reserve_output=1024, keep_first=4, keep_last=6
        )
    )
    cache: CachePolicy | None = field(default_factory=CachePolicy)
    max_tokens: int = 300
    meter: CostMeter = field(default_factory=_default_meter)
    history: list[Message] = field(default_factory=list)
    archived: list[Message] = field(default_factory=list)
    completions: list[Completion] = field(default_factory=list)
    last_tools: list[str] = field(default_factory=list)
    last_trim: str | None = None
    turns_since_trim: int = 0

    # Stage 2 starts here: the context stops being only the conversation.
    documents: list[Document] = field(default_factory=list)
    ingest_cost_usd: float = 0.0
    knowledge: KnowledgeBase | None = None
    last_hits: list[Hit] = field(default_factory=list)
    last_refusal: str | None = None
    recordings: dict[str, list[str]] = field(default_factory=dict)
    """Transcriptions for the OCR rung. Empty means the ladder has no top rung.

    This session's OCR rung is a **recording** shipped beside the two scanned
    fixtures, so the whole product runs offline. In production the same slot
    takes Docling with ``do_ocr=True`` or a vision model; what does not change
    is that the rung costs 2.4 cents a page and the ladder only climbs to it
    when the gate says the cheaper rungs failed.
    """

    def document_message(self) -> Message | None:
        """The loaded documents, as one turn that sits after the cached prefix.

        Rebuilt every request rather than appended to ``history``, for two
        reasons: it must not be trimmed away by a policy that knows nothing
        about it, and it must not drift out of order with the conversation.
        """
        if not self.documents:
            return None
        parts = [
            DOC_HEADER.format(name=FilePath(d.source).name, rung=d.extractor, pages=d.pages)
            + "\n"
            + d.text()
            for d in self.documents
        ]
        return Message("user", "\n\n".join(parts))

    def retrieved_message(self) -> Message | None:
        """The chunks retrieved for this turn, as one turn after the prefix.

        Rebuilt per question, and deliberately *not* appended to the history: a
        turn's evidence is not part of the conversation, and leaving it in makes
        the window grow by k chunks every turn for no benefit.
        """
        if not self.last_hits:
            return None
        parts = [
            f"[{hit.chunk.doc_id}#{hit.chunk.ordinal}] {hit.chunk.text}" for hit in self.last_hits
        ]
        return Message(
            "user",
            "Use only the following extracts from the knowledge base. Cite the "
            "bracketed id of any extract you rely on.\n\n" + "\n\n".join(parts),
        )

    def prompt(self) -> list[Message]:
        """Exactly what would go on the wire: documents, evidence, conversation."""
        head = [m for m in (self.document_message(), self.retrieved_message()) if m]
        return [*head, *self.history]

    @property
    def document_tokens(self) -> int:
        """What the loaded documents take out of the window."""
        document = self.document_message()
        if document is None:
            return 0
        return count_tokens([document], path=get_settings().path).tokens

    @property
    def tokens(self) -> int:
        """What the next request would cost in prompt tokens."""
        return count_tokens(
            self.prompt(), system=self.system, tools=self.tools, path=get_settings().path
        ).tokens

    def history_policy(self) -> ContextPolicy:
        """The trimming policy, with the documents' share of the window removed.

        A document is not free. It comes out of the same window the
        conversation lives in, so loading one makes the history smaller rather
        than making the window bigger, and the trim cadence finds out on the
        next turn.
        """
        if not self.documents:
            return self.policy
        return replace(
            self.policy, limit_tokens=max(2048, self.policy.limit_tokens - self.document_tokens)
        )

    def load(self, path: str, *, force: bool = False) -> str:
        """Ingest a file into the session. Refuses rather than degrading.

        Two refusals, and both are the point of this version:

        * a document the ladder could not resolve is **not context**. Loading it
          would let the product answer from OCR garbage, confidently, with a
          citation;
        * a document that does not fit is **not loadable**, because the only
          strategy v0.6 has is to send all of it. That is the ceiling Part 07
          removes.
        """
        try:
            document = ingest(path, recordings=self.recordings or None)
        except ExtractError as exc:
            return f"cannot read {path}: {exc}"
        self.ingest_cost_usd = round(self.ingest_cost_usd + document.cost_usd, 6)

        if not document.ok and not force:
            return (
                f"refused: {why(document)}\n"
                "    An extraction the gate could not resolve is not an exception and\n"
                "    it is not context either. Load it with /load <path> --force if you\n"
                "    mean to, and know what you are indexing."
            )

        before = self.tokens
        self.documents.append(document)
        after = self.tokens
        budget = self.policy.prompt_budget
        if after > budget:
            self.documents.pop()
            return (
                f"refused: {FilePath(document.source).name} is {after - before} tokens and "
                f"only {max(0, budget - before)} are free.\n"
                "    v0.6 sends the whole document every turn, so this is a hard\n"
                "    ceiling rather than a tuning problem. Part 07 chunks it and\n"
                "    Part 08 retrieves only the part that matters."
            )
        return (
            f"loaded {FilePath(document.source).name} [{document.format}] via "
            f"{document.extractor}: {document.pages} page(s), "
            f"{after - before} tokens, ${document.cost_usd:.4f} to read"
        )

    def _maybe_trim(self) -> None:
        """Trim on a cadence, and only when the prompt is genuinely close.

        Two conditions, both needed. The headroom check stops us trimming a
        session that does not need it; the cadence check stops us trimming every
        turn once it does, because every trim is a cache write.
        """
        self.turns_since_trim += 1
        crowded = self.tokens > self.policy.prompt_budget * HEADROOM
        if not crowded:
            return
        if self.turns_since_trim < TRIM_EVERY and self.tokens <= self.policy.prompt_budget:
            return

        try:
            fitted = fit(self.history, self.history_policy(), system=self.system, tools=self.tools)
        except ConfigError as exc:
            self.last_trim = f"cannot trim: {exc}"
            return
        if not fitted.trimmed:
            return
        # Archive rather than discard. A dropped turn is only gone if you throw
        # it away, and Part 22 turns this list into durable memory.
        self.archived.extend(fitted.dropped)
        self.history = fitted.messages
        self.turns_since_trim = 0
        self.last_trim = fitted.summarise()

    def retrieve(self, question: str) -> str | None:
        """Find evidence for a question, or say why there is none.

        Returns a refusal message when nothing clears :data:`SCORE_FLOOR`. That
        is the behaviour Part 05's capstone said it was missing: "I do not know,
        but here is where to look" is a better answer than a fluent one built
        from the closest article that happened to be about something else.
        """
        self.last_hits = []
        self.last_refusal = None
        if self.knowledge is None:
            return None
        floor = self.knowledge.floor
        best = self.knowledge.best_score(question)
        hits = self.knowledge.search(question)
        if not hits or best < floor:
            nearby = ", ".join(sorted({h.chunk.doc_id for h in hits[:3]})) or "nothing"
            self.last_refusal = (
                f"nothing scored above the {floor:g} floor for that (best was "
                f"{best:.2f}). Closest articles: {nearby}."
            )
            return self.last_refusal
        # v0.7 also dropped the tail of the list, at 80% of the same floor. That
        # cannot survive the move to a combined score: the hits are ranked on a
        # per-query normalised scale, so `score >= floor * 0.8` compares a number
        # in [0, 1] against a cosine threshold and would cut every chunk or none.
        # The gate above is the threshold; below it there is no answer, and above
        # it the k best are the k best.
        self.last_hits = list(hits)
        return None

    def ask(self, prompt: str) -> Completion:
        self.history.append(Message("user", prompt))
        self.last_tools = []
        self.last_trim = None
        self.retrieve(prompt)
        self._maybe_trim()

        for hop in range(MAX_TOOL_HOPS + 1):
            completion = llm_call(
                self.prompt(),
                system=self.system,
                tools=self.tools,
                cache=self.cache,
                max_tokens=self.max_tokens,
                meter=self.meter,
                tag=f"capstone/v0.8/{'tool' if hop else 'ask'}",
            )
            self.completions.append(completion)
            if not completion.tool_calls:
                self.history.append(Message("assistant", completion.text))
                return completion

            self.history.append(
                Message("assistant", completion.text, tool_calls=completion.tool_calls)
            )
            for call in completion.tool_calls:
                self.last_tools.append(call.name)
                self.history.append(tool_result(call, run_tool(call)))

        note = f"(stopped after {MAX_TOOL_HOPS} tool calls without an answer)"
        self.history.append(Message("assistant", note))
        return replace(completion, text=note)

    @property
    def user_turns(self) -> int:
        return sum(1 for m in self.history if m.role == "user")

    def context_line(self) -> str:
        used = self.tokens
        budget = self.policy.prompt_budget
        bar = "#" * int(20 * min(1.0, used / budget)) + "." * (
            20 - int(20 * min(1.0, used / budget))
        )
        documents = (
            f", {len(self.documents)} doc(s) using {self.document_tokens}" if self.documents else ""
        )
        if self.last_hits:
            documents += f", {len(self.last_hits)} chunk(s) retrieved"
        return (
            f"context [{bar}] {used}/{budget} tokens "
            f"({len(self.history)} live, {len(self.archived)} archived{documents})"
        )

    def cache_line(self) -> str:
        if not self.completions:
            return "cache: nothing to report yet"
        if self.completions[0].path != "frontier":
            return f"cache: not available on the {self.completions[0].path} path"
        return "cache: " + report(self.completions).summarise()


# --- the loop ----------------------------------------------------------------


def _apply_command(session: ChatSession, line: str) -> str | None:
    if not line.startswith("/"):
        return None
    parts = line.split(maxsplit=1)
    name, raw = parts[0], (parts[1].strip() if len(parts) > 1 else None)

    if name == "/context":
        lines = [session.context_line()]
        if session.archived:
            lines.append(f"    archived: {len(session.archived)} turn(s), recoverable")
        lines.append(f"    turns since last trim: {session.turns_since_trim}")
        return "\n".join(lines)
    if name == "/cache":
        return session.cache_line()
    if name == "/tools":
        return "tools (sorted, so the prefix is stable):\n" + "\n".join(
            f"    {t.name}" for t in session.tools
        )
    if name == "/archive":
        if not session.archived:
            return "nothing archived yet"
        return "archived turns:\n" + "\n".join(
            f"    {m.role:10} {m.content[:60]}" for m in session.archived[:8]
        )
    if name == "/load":
        if raw is None:
            return "usage: /load <path> [--force]"
        parts = raw.split()
        return session.load(parts[0], force="--force" in parts)
    if name == "/kb":
        if session.knowledge is None:
            return "no knowledge base found -- /load a document instead"
        return f"knowledge base: {session.knowledge.summarise()}"
    if name == "/search":
        if session.knowledge is None:
            return "no knowledge base loaded"
        if raw is None:
            return "usage: /search <question>"
        hits = session.knowledge.search(raw)
        if not hits:
            return "nothing retrieved"
        lines = [f"top {len(hits)} for {raw!r}:"]
        lines += [
            f"    {h.score:.3f}  {h.chunk.doc_id}#{h.chunk.ordinal}  "
            + " ".join(h.chunk.text.split())[:56]
            for h in hits
        ]
        best = session.knowledge.best_score(raw)
        edge = "above" if best >= session.knowledge.floor else "below"
        lines.append(
            f"    gate: {best:.3f} on the {session.knowledge.encoder} arm, "
            f"{edge} the {session.knowledge.floor:g} floor"
        )
        return "\n".join(lines)
    if name == "/arms":
        if session.knowledge is None:
            return "no knowledge base loaded"
        if raw is None:
            return "usage: /arms <question>"
        found = session.knowledge.contributions(raw)
        if not found:
            return "one arm only -- nothing to attribute"
        lines = [f"where each result came from, for {raw!r}:"]
        lines += [
            f"    {item.total:.3f}  {item.chunk.doc_id + '#' + str(item.chunk.ordinal):26} "
            f"{item.only_from or 'both':6}  dense {item.dense:.2f} / bm25 {item.sparse:.2f}"
            for item in found
        ]
        rescued = sum(1 for item in found if item.only_from)
        lines.append(
            f"    {rescued} of {len(found)} came from one arm alone; if that were "
            "zero the second arm would be an expensive re-sort"
        )
        return "\n".join(lines)
    if name == "/index":
        if session.knowledge is None:
            return "no knowledge base loaded"
        size = len(session.knowledge.chunks)
        verdict = "build one" if session.knowledge.wants_an_index() else "do not build one"
        return "\n".join(
            [
                f"{size} chunks, searched exactly: {size} comparisons per query.",
                f"    verdict: {verdict} (threshold {INDEX_THRESHOLD:,} chunks)",
                "    measured: at this size the best approximate configuration saves",
                "    a bit over half the comparisons and loses recall doing it, and",
                "    probing every cell costs more than the flat scan it replaced.",
                "    An index you have not measured is a recall loss you cannot see.",
            ]
        )
    if name == "/docs":
        if not session.documents:
            return "no documents loaded -- /load <path>"
        lines = ["loaded documents:"]
        for document in session.documents:
            lines.append(f"    {document.summarise()}")
        lines.append(f"    ingestion cost so far: ${session.ingest_cost_usd:.4f}")
        return "\n".join(lines)
    if name == "/why":
        if not session.documents:
            return "no documents loaded"
        lines = []
        for document in session.documents:
            lines.append(f"{FilePath(document.source).name}: {why(document)}")
            lines.extend(f"    {a.outcome:15} {a.reason[:70]}" for a in document.attempts)
        return "\n".join(lines)
    if name == "/trim":
        before = session.tokens
        session.turns_since_trim = TRIM_EVERY
        session._maybe_trim()
        return session.last_trim or f"nothing to trim ({before} tokens)"
    if raw is None:
        return f"unknown command {name}"
    return f"unknown command {name}"


def run(session: ChatSession) -> int:
    settings = get_settings()
    try:
        note = check_prefix(session.tools, model=settings.model, path=Path(settings.path))
    except UnstablePrefix as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    if note:
        session.cache = None
    if not session.recordings:
        session.recordings = load_recordings()
    if session.knowledge is None:
        session.knowledge = build_knowledge_base()

    print(f"path={settings.path.value}  model={settings.model}")
    limit = session.meter.limit_usd
    print(f"budget=${limit:.2f}" if limit else "budget=unlimited")
    print(f"window={session.policy.limit_tokens}  prompt budget={session.policy.prompt_budget}")
    print(note or f"caching: tools + system, {(session.cache or CachePolicy()).ttl} TTL")
    if session.recordings:
        print(
            f"ingest: text layer -> layout -> OCR "
            f"({len(session.recordings)} recorded transcription(s) available)"
        )
    print(
        f"kb: {session.knowledge.summarise()}"
        if session.knowledge
        else "kb: none found -- /load a document instead"
    )
    print("/search  /kb  /load  /docs  /why  /context  /cache  /tools  /trim   ctrl-d\n")

    code = 0
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in {"quit", "exit"}:
            break

        message = _apply_command(session, line)
        if message is not None:
            print(f"   {message}\n")
            continue

        try:
            completion = session.ask(line)
        except BudgetExceeded as exc:
            print(f"\nbudget reached: {exc}", file=sys.stderr)
            code = 1
            break
        except RetryExhausted as exc:
            print(f"\nprovider unavailable after retries: {exc.last_error}", file=sys.stderr)
            code = 1
            break
        except ProviderError as exc:
            print(f"\nrequest rejected: {exc}", file=sys.stderr)
            code = 1
            break
        except FsllmError as exc:
            print(f"\n{exc}", file=sys.stderr)
            code = 1
            break

        print(f"\n{completion.text}\n")
        if session.last_refusal:
            print(f"   no evidence: {session.last_refusal}")
        for hit in session.last_hits:
            print(f"   cited: {hit.chunk.doc_id}#{hit.chunk.ordinal} ({hit.score:.3f})")
        if session.last_trim:
            print(f"   trimmed: {session.last_trim}")
        used = f"   tools: {', '.join(session.last_tools)}" if session.last_tools else ""
        print(f"   {completion.summary()}{used}")
        print(f"   {session.context_line()}")
        print(f"   session: {session.meter.summary()}\n")

    print(f"\n{session.user_turns} turns | {session.meter.summary()}")
    print(session.context_line())
    print(session.cache_line())
    # Two budgets, reported separately. Ingestion is paid once per document and
    # model calls are paid every turn, so a single total hides which one is the
    # problem -- and on a corpus it is usually ingestion.
    print(f"ingestion: ${session.ingest_cost_usd:.4f} over {len(session.documents)} document(s)")
    if session.knowledge:
        whole = sum(len(c.text.split()) for c in session.knowledge.chunks)
        print(
            f"retrieval: free, two arms, and it put about "
            f"{TOP_K * session.knowledge.median_words} "
            f"words in each prompt instead of the corpus's {whole:,}"
        )
    return code


def demo_questions() -> dict[str, str]:
    """Questions taken from Part 07's frozen eval set, not written here.

    The demo runs on the **recorded** encoder, and the recording covers exactly
    the committed chunks and those fifty questions. Picking the questions out of
    the file rather than retyping them means a changed eval set fails loudly here
    instead of raising a missing-vector error three screens later.
    """
    cases = json.loads((CORPUS / "evalset.json").read_text(encoding="utf-8"))["cases"]
    found: dict[tuple[str, str], str] = {}
    for case in cases:
        found.setdefault((case["doc_id"], case["kind"]), case["question"])
    return {
        "answerable": found[("returns-window", "lexical")],
        "business": found[("returns-business", "lexical")],
        "paraphrase": found[("returns-window", "paraphrase")],
    }


def demo() -> None:
    """Show the machinery without a model. Run with ``--demo``."""
    session = ChatSession(knowledge=build_knowledge_base(encoder=recorded_encoder()))
    assert session.knowledge is not None, "the corpus is missing"
    base = session.knowledge
    asked = demo_questions()
    question = asked["answerable"]

    print("v0.8 retrieves with two arms, and knows it does not need an index.\n")
    print(f"1. built once at startup: {base.summarise()}\n")

    print("2. a question the knowledge base can answer")
    print(f"   {question!r}")
    session.retrieve(question)
    for hit in session.last_hits:
        print(f"     {hit.score:.3f}  {hit.chunk.doc_id}#{hit.chunk.ordinal}")
    print()

    print("3. the near-duplicate trap: the same question for a business account")
    print(f"   {asked['business']!r}")
    session.retrieve(asked["business"])
    for hit in session.last_hits[:3]:
        print(f"     {hit.score:.3f}  {hit.chunk.doc_id}#{hit.chunk.ordinal}")
    print("   Consumer and business returns say similar things with different")
    print("   numbers. Retrieving the wrong one answers fluently and wrongly.\n")

    print("4. which arm found what")
    for item in base.contributions(asked["paraphrase"]):
        print(
            f"     {item.total:.3f}  {item.chunk.doc_id + '#' + str(item.chunk.ordinal):26} "
            f"{item.only_from or 'both':6}  dense {item.dense:.2f} / bm25 {item.sparse:.2f}"
        )
    print("   On the frozen fifty, about a third of what the combined list")
    print("   returns was found by one arm and missed by the other. That is the")
    print("   measurement saying the second arm earns its keep rather than")
    print("   re-sorting the first one's results.\n")

    print("5. why the refusal gate had to move off the ranking")
    print(f"   {'combined':>9} {'gate':>7}   question")
    for name in ("answerable", "business", "paraphrase"):
        top = base.search(asked[name], 1)
        print(f"   {top[0].score:>9.3f} {base.best_score(asked[name]):>7.3f}   {asked[name][:44]}")
    print("\n   The combined column barely moves. Min-max puts each arm's best")
    print("   hit at 1.0, so the combined top is pinned between the weight and")
    print("   1.0 whatever was asked -- including a question the corpus cannot")
    print("   answer. A number that does not move is not a threshold. The gate")
    print("   column is a raw cosine, it moves with the question, and that is")
    print("   where the floor can live.\n")

    print("6. and a question nothing in the corpus answers")
    # On the lexical arm, because the recording holds no vector for a question
    # nobody wrote down -- which is exactly why a recording is not a product.
    lexical = ChatSession(knowledge=build_knowledge_base())
    unknown = "what is the airspeed velocity of an unladen swallow?"
    refusal = lexical.retrieve(unknown)
    print(f"   {unknown!r}  (on the {lexical.knowledge.encoder if lexical.knowledge else '?'} arm)")
    for line in (refusal or "").splitlines():
        print(f"   {line}")
    print("   Still the sentence Part 05's capstone said it could not say -- and")
    print("   still said on a scale that means something.\n")

    print("7. what retrieval put in the prompt")
    session.retrieve(question)
    retrieved = session.retrieved_message()
    corpus_words = sum(len(c.text.split()) for c in base.chunks)
    window_words = session.policy.prompt_budget * 4 // 6
    used = len((retrieved.content if retrieved else "").split())
    print(f"   the whole corpus            {corpus_words:>6,} words")
    print(f"   what the window holds       {window_words:>6,} words")
    print(f"   what v0.8 sends per turn    {used:>6,} words")
    print("\n   Unchanged from v0.7: retrieval is what makes the corpus fit. What")
    print("   changed is what gets retrieved.\n")

    print("8. and whether to put an index under it")
    for line in (_apply_command(session, "/index") or "").splitlines():
        print(f"   {line}")
    print()

    print("9. and it still refuses a document it could not read")
    data = FilePath(__file__).resolve().parents[2] / "part-06-ingestion" / "data"
    if (data / "receipt-01.pdf").is_file():
        for line in session.load(str(data / "receipt-01.pdf")).splitlines():
            print(f"   {line}")
    else:
        print("   (Part 06's fixtures are not here; that check lives there)")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if "--demo" in args:
        demo()
        return 0
    return run(ChatSession())


if __name__ == "__main__":
    raise SystemExit(main())
