"""The product's HTTP API: one streaming endpoint, and the page that reads it.

Run it::

    FSLLM_PATH=fake uv run python parts/part-31-user-facing/capstone/app.py --serve

and open http://127.0.0.1:8031. It needs the ``serve`` extra, which ``make setup``
installs; nothing else in the product does.

**One API, three front ends.** ``POST /chat/stream`` takes the conversation so far
and a question, and answers in Server-Sent Events: a ``metadata`` frame naming the
release, the arm, the run and the numbered sources; ``chunk`` frames as the model
writes; and a ``done`` frame carrying the answer, its citation labels, the time to
first text and the history signed for the next turn. ``terminal.py``, the page in
``web/`` and ``gradio_ui.py`` are three readers of the same bytes.

**Everything failable happens before the response object exists.** Part 29
measured that a streamed response's status is fixed when the handler returns it,
not when the body finishes. So the question is validated, the conversation id
checked, the history's signatures verified and retrieval run first, and each of
those can still answer 400, 422 or 503. After the response exists the only way to
report a failure is an ``error`` frame, and it carries what was already delivered.

**The history comes from the client and is signed by the server.** Any worker can
answer any turn and a refresh loses nothing -- the ``this-product`` row of
:func:`fsllm.frontend.survival` -- and the price is that the client is the author of
what it sends. :func:`fsllm.frontend.verify_history` refuses an assistant turn this
server did not sign. The key comes from ``FSLLM_HISTORY_KEY``; without it a key is
generated per process, and a restart then ends every conversation, which the
server says when it starts.
"""

from __future__ import annotations

import json
import os
import queue
import re
import secrets
import sys
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from fsllm import frontend as fe
from fsllm.config import Path as FsllmPath
from fsllm.config import get_settings
from fsllm.errors import FsllmError, StreamInterrupted
from fsllm.rollout import SaltedDigest, in_canary
from fsllm.types import Message

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import app as product  # noqa: E402

WEB = HERE / "web"
DIST_NAME = re.compile(r"[a-z]+\.js")
MAX_QUESTION = 2000
KEY_ENV = "FSLLM_HISTORY_KEY"
CONVERSATION_SALT = "part-31-conversation"
_END = object()


class TurnBody(BaseModel):
    """One turn as a client sends it back."""

    role: str
    content: str
    sig: str = ""


class ChatBody(BaseModel):
    """What ``POST /chat/stream`` accepts."""

    question: str
    conversation_id: str | None = None
    history: list[TurnBody] = Field(default_factory=list)


class ClientGone(Exception):
    """The reader disconnected, so the generation it was paying for can stop."""


def frame(payload: dict[str, Any]) -> str:
    """One Server-Sent Event, written the way ``conformance.json`` expects."""
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def history_key() -> tuple[bytes, bool]:
    """The signing key, and whether it had to be generated for this process."""
    raw = os.environ.get(KEY_ENV, "").strip()
    if not raw:
        return secrets.token_bytes(32), True
    try:
        return bytes.fromhex(raw), False
    except ValueError:
        return raw.encode("utf-8"), False


def model_name() -> str:
    settings = get_settings()
    path = FsllmPath(settings.path)
    if path is FsllmPath.FRONTIER:
        return settings.frontier.model
    if path is FsllmPath.LOCAL:
        return settings.local.model
    return "fake-echo"


@dataclass
class Turn:
    """Everything decided before the response exists."""

    session: Any
    question: str
    conversation_id: str
    turn: int
    history: list[tuple[str, str]]
    sources: list[dict[str, Any]]
    arm: str
    run_id: str
    refusal: str | None = None
    delivered: list[str] = field(default_factory=list)


class Product:
    """The parts every request shares, built once at startup."""

    def __init__(self, *, key: bytes, share: float = 0.0) -> None:
        self.key = key
        self.share = share
        self.bucketer = SaltedDigest(CONVERSATION_SALT)
        self.template = product.ChatSession()
        # The product's knowledge base, built the way the REPL builds it -- not the
        # demo's rebuild(), whose recorded encoder covers only the corpus and the
        # frozen fifty. The first version used rebuild(), and the first question
        # nobody had recorded came back as a bare 500. A recording makes a
        # measurement reproducible; it does not make a product.
        self.template.knowledge = product.build_knowledge_base()
        self.lock = threading.Lock()
        self.release = "unknown"
        self.release_id = ""
        self.labelled: list[str] = []
        try:
            manifest, _ = product.release_manifest()
        except (FsllmError, OSError) as exc:
            self.release_error = str(exc)
        else:
            self.release = manifest.version
            self.release_id = manifest.id
            self.labelled = list(manifest.labelled)
            self.release_error = ""

    def session(self, history: list[Message]) -> Any:
        session = product.ChatSession()
        session.knowledge = self.template.knowledge
        session.flags = dict(self.template.flags)
        session.history = history
        return session

    def prepare(self, body: ChatBody) -> Turn | JSONResponse:
        """Validate, verify and retrieve -- the part that can still answer with a status."""
        question = body.question.strip()
        if not question or len(question) > MAX_QUESTION:
            return JSONResponse(
                {"error": f"a question is between 1 and {MAX_QUESTION} characters"},
                status_code=422,
            )
        conversation_id = body.conversation_id or secrets.token_hex(16)
        if not fe.valid_id(conversation_id):
            return JSONResponse(
                {"error": "a conversation id is 32 lowercase hex characters this server issued"},
                status_code=400,
            )
        turns = [fe.HistoryTurn(t.role, t.content, t.sig) for t in body.history]
        verdict = fe.verify_history(self.key, conversation_id, turns)
        if not verdict.ok:
            return JSONResponse(
                {
                    "error": "the history contains turns this server did not write",
                    "forged": list(verdict.forged),
                    "foreign": list(verdict.foreign),
                },
                status_code=400,
            )
        if self.template.knowledge is None:
            return JSONResponse({"error": "the knowledge base is not built"}, status_code=503)
        session = self.session([Message(t.role, t.content) for t in turns])  # type: ignore[arg-type]
        try:
            with self.lock:
                session.prepare(question)
        except FsllmError as exc:
            return JSONResponse(
                {"error": f"retrieval failed before any answer was started: {exc}"},
                status_code=503,
            )
        sources = [
            {
                "n": index + 1,
                "doc_id": hit.chunk.doc_id,
                "start": hit.chunk.start,
                "end": hit.chunk.end,
                "title": hit.chunk.heading or hit.chunk.doc_id,
            }
            for index, hit in enumerate(session.last_hits)
        ]
        arm = "canary" if in_canary(self.bucketer, conversation_id, self.share) else "control"
        return Turn(
            session=session,
            question=question,
            conversation_id=conversation_id,
            turn=sum(1 for t in turns if t.role == "user") + 1,
            history=[(t.role, t.content) for t in turns],
            sources=sources,
            arm=arm,
            run_id=uuid.uuid4().hex,
            refusal=session.last_refusal,
        )

    def stream(self, turn: Turn) -> Iterator[str]:
        """The body. From here on a failure is a frame, never a status."""
        metadata: dict[str, Any] = {
            "conversation_id": turn.conversation_id,
            "turn": turn.turn,
            "release": self.release,
            "arm": turn.arm,
            "run_id": turn.run_id,
            "model": model_name(),
            "sources": turn.sources,
        }
        if turn.refusal:
            metadata["refusal"] = turn.refusal
        yield frame(metadata)

        pieces: queue.Queue[object] = queue.Queue()
        gone = threading.Event()
        outcome: dict[str, Any] = {}

        def emit(piece: str) -> None:
            if gone.is_set():
                raise ClientGone
            pieces.put(piece)

        def work() -> None:
            try:
                outcome["completion"] = turn.session.answer(on_text=emit)
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                pieces.put(_END)

        threading.Thread(target=work, name=f"answer-{turn.run_id[:8]}", daemon=True).start()
        try:
            while (item := pieces.get()) is not _END:
                turn.delivered.append(str(item))
                yield frame({"chunk": item})
            if "error" in outcome:
                error = outcome["error"]
                detail = (
                    f"{error} (not retried: {error.deltas} piece(s) were already on screen)"
                    if isinstance(error, StreamInterrupted)
                    else str(error)
                )
                yield frame({"error": detail, "delivered": "".join(turn.delivered)})
                return
            completion = outcome["completion"]
            sealed = fe.seal(
                self.key,
                turn.conversation_id,
                [*turn.history, ("user", turn.question), ("assistant", completion.text)],
            )
            report = turn.session.last_citations
            citations = (
                [
                    {"text": a.text, "markers": list(a.markers), "label": a.label}
                    for a in fe.annotate(report)
                ]
                if report is not None
                else []
            )
            yield frame(
                {
                    "done": True,
                    "answer": completion.text,
                    "first_text_s": completion.first_text_s,
                    "cost_usd": completion.cost_usd,
                    "citations": citations,
                    "history": [
                        {"role": t.role, "content": t.content, "sig": t.sig} for t in sealed
                    ],
                }
            )
        finally:
            gone.set()


def create_app(*, key: bytes | None = None, share: float = 0.0) -> FastAPI:
    """Build the app. ``key`` defaults to :func:`history_key`."""
    state = Product(key=key if key is not None else history_key()[0], share=share)
    api = FastAPI(title="fsllm v0.31")

    @api.get("/livez")
    def livez() -> dict[str, str]:
        """Answered from the process, as Part 29 split it."""
        return {"status": "ok"}

    @api.get("/readyz")
    def readyz(response: Response) -> dict[str, Any]:
        """Can this process answer a question? A probe that can say no."""
        ready = state.template.knowledge is not None
        response.status_code = 200 if ready else 503
        return {"status": "ok" if ready else "down"}

    @api.get("/version")
    def version() -> dict[str, Any]:
        """Part 30's derived release, as the first thing a front end reads."""
        return {
            "version": state.release,
            "id": state.release_id,
            "labelled": state.labelled,
            "error": state.release_error,
        }

    @api.post("/chat/stream", response_model=None)
    def chat_stream(body: ChatBody) -> Response:
        prepared = state.prepare(body)
        if isinstance(prepared, JSONResponse):
            return prepared
        return StreamingResponse(
            state.stream(prepared),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    @api.get("/", response_model=None)
    def index() -> Response:
        return FileResponse(WEB / "index.html", media_type="text/html")

    @api.get("/style.css", response_model=None)
    def style() -> Response:
        return FileResponse(WEB / "style.css", media_type="text/css")

    @api.get("/dist/{name}", response_model=None)
    def bundle(name: str) -> Response:
        path = WEB / "dist" / name
        if not DIST_NAME.fullmatch(name) or not path.is_file():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(path, media_type="text/javascript")

    return api


def serve(*, host: str = "127.0.0.1", port: int = 8031, share: float = 0.0) -> int:
    """Run the API with uvicorn. One worker: the history travels, so one is enough to begin."""
    import uvicorn

    key, generated = history_key()
    if generated:
        print(
            f"{KEY_ENV} is not set: histories are signed with a key that dies with this "
            "process, so restarting it ends every conversation in progress",
            file=sys.stderr,
        )
    print(f"serving on http://{host}:{port}  (FSLLM_PATH={get_settings().path.value})")
    uvicorn.run(create_app(key=key, share=share), host=host, port=port, log_level="warning")
    return 0
