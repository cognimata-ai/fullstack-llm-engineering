"""The product, v0.6. It can read a document -- one, and not a large one.

Changes from v0.5 (Part 05):

* ``/load <path>`` **ingests a file** through the format router and the fallback
  ladder, and reports which rung read it, what that cost, and whether the result
  is trustworthy.
* a document the gate could not resolve is **refused**, not loaded. An
  extraction nothing could read is not an exception and it is not context
  either; letting it in is how a product answers confidently from OCR garbage.
* a document that would not **fit** is refused too, with the number. This is the
  honest ceiling of v0.6: the only strategy it has for a document is *all of it,
  in the prompt*, and that stops working at the second one.
* documents come out of the same window as the conversation, so loading one
  shrinks the room the history has and the trim cadence notices immediately.
* ``/docs`` lists what is loaded, ``/why`` prints a document's ladder log, and
  the closing line separates **ingestion cost** from **model cost** -- they are
  different budgets and conflating them hides both.

What it still does badly is the whole of Parts 07 to 11: it cannot pick the
*relevant* part of a document, so it must send all of it, so it can hold exactly
one small one. Chunking, embeddings and retrieval are the answer, and v1 is the
version that can prove the answer is better.

    FSLLM_PATH=local uv run python parts/part-06-ingestion/capstone/app.py
    FSLLM_PATH=fake  uv run python parts/part-06-ingestion/capstone/app.py --demo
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
from fsllm.errors import ConfigError, ExtractError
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

    def prompt(self) -> list[Message]:
        """Exactly what would go on the wire, documents included."""
        document = self.document_message()
        return [document, *self.history] if document else list(self.history)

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

    def ask(self, prompt: str) -> Completion:
        self.history.append(Message("user", prompt))
        self.last_tools = []
        self.last_trim = None
        self._maybe_trim()

        for hop in range(MAX_TOOL_HOPS + 1):
            completion = llm_call(
                self.prompt(),
                system=self.system,
                tools=self.tools,
                cache=self.cache,
                max_tokens=self.max_tokens,
                meter=self.meter,
                tag=f"capstone/v0.6/{'tool' if hop else 'ask'}",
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

    print(f"path={settings.path.value}  model={settings.model}")
    limit = session.meter.limit_usd
    print(f"budget=${limit:.2f}" if limit else "budget=unlimited")
    print(f"window={session.policy.limit_tokens}  prompt budget={session.policy.prompt_budget}")
    print(note or f"caching: tools + system, {(session.cache or CachePolicy()).ttl} TTL")
    print(
        f"ingest: text layer -> layout -> OCR "
        f"({len(session.recordings)} recorded transcription(s) available)"
    )
    print("/load <path>  /docs  /why  /context  /cache  /tools  /archive  /trim   ctrl-d\n")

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
    return code


def demo() -> None:
    """Show the machinery without a model. Run with ``--demo``."""
    data = FilePath(__file__).resolve().parents[1] / "data"

    session = ChatSession()
    print("v0.6 can read a document. Watch what it refuses.\n")

    print("1. a clean document loads, and says which rung read it")
    print(f"   {session.load(str(data / 'handbook.docx'))}")
    print(f"   {session.context_line()}\n")

    print("2. with no OCR rung configured, a photograph is refused, not degraded")
    for line in session.load(str(data / "receipt-01.pdf")).splitlines():
        print(f"   {line}")
    print()

    print("3. give the ladder its top rung and the same file loads, for 2.4 cents")
    session.recordings = load_recordings()
    print(f"   {session.load(str(data / 'receipt-01.pdf'))}")
    print()

    print("4. the ladder log, rung by rung")
    for document in session.documents:
        print(f"   {FilePath(document.source).name}: {why(document)}")
        for attempt in document.attempts:
            print(f"       {attempt.outcome:15} {attempt.reason[:64]}")
    print()

    print("5. documents come out of the same window as the conversation")
    print(f"   {session.load(str(data / 'report.pdf'))}")
    print(f"   {session.context_line()}")
    print(f"   the history now has {session.history_policy().prompt_budget} tokens")
    print(f"   of room rather than {session.policy.prompt_budget}\n")

    print("6. and the ceiling is real")
    session.history = [Message("user", "x" * 23_800)]
    print(f"   with a long conversation loaded ({session.tokens} tokens):")
    for line in session.load(str(data / "memo.pdf")).splitlines():
        print(f"   {line}")
    print(f"\n   ingestion cost so far: ${session.ingest_cost_usd:.4f}")
    print("   That refusal is v0.6's honest boundary. Part 07 chunks the")
    print("   document and Part 08 retrieves only the part that matters.")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if "--demo" in args:
        demo()
        return 0
    return run(ChatSession())


if __name__ == "__main__":
    raise SystemExit(main())
