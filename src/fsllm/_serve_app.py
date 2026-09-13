"""The ASGI app :func:`fsllm.serve.observe` points a real stack at.

Private, imported only from inside :func:`fsllm.serve.observe`, and the only
file in ``src/fsllm`` that imports a web framework. It exists so the twelve
scenarios in :data:`fsllm.serve.SCENARIOS` are answered by FastAPI, Starlette
and uvicorn rather than by a description of them.

Requests go over a **raw socket** rather than through a test client, because
the two disagree about a stream that died: a test client hands back an empty
body where the wire delivers every frame that was produced before the failure.
A framing question answered through a test client is a question about the test
client.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fsllm.serve import Observation


DOWN: set[str] = set()
DEPENDENCIES = ("store", "model")


def _build_app() -> Any:
    """Build the app.

    ``FastAPI`` and ``Response`` are imported at **module** level rather than
    here, and that is load-bearing: this file carries
    ``from __future__ import annotations``, so every handler annotation is a
    string that FastAPI resolves with ``get_type_hints`` against the function's
    module globals. Import ``Response`` inside this function and the name is a
    local, unresolvable from those globals -- whereupon FastAPI decides
    ``response: Response`` is a required *query parameter* and every request to
    that endpoint is a **422** the handler never sees. Nothing raises at import
    and nothing warns. It cost this module two conformance scenarios before
    :func:`fsllm.serve.conformance` named the field.
    """
    app = FastAPI(title="fsllm-serve-conformance")

    def services() -> dict[str, bool]:
        return {name: name not in DOWN for name in DEPENDENCIES}

    @app.get("/published-readiness")
    def published_readiness() -> dict[str, Any]:
        """The published shape: starts ``ok``, only ever becomes ``degraded``."""
        report, overall = {}, "ok"
        for name, up in services().items():
            report[name] = "healthy" if up else "unhealthy"
            if not up:
                overall = "degraded"
        return {"status": overall, "services": report}

    @app.get("/strict-readiness")
    def strict_readiness(response: Response) -> dict[str, Any]:
        """One branch more, and the probe becomes a probe."""
        ok = all(services().values())
        response.status_code = 200 if ok else 503
        return {"status": "ok" if ok else "down"}

    @app.get("/liveness")
    def liveness() -> dict[str, Any]:
        """Answered from the process. Reads nothing downstream, on purpose."""
        return {"status": "ok"}

    @app.get("/down/{names}")
    def set_down(names: str) -> dict[str, Any]:
        DOWN.clear()
        DOWN.update(name for name in names.split(",") if name and name != "none")
        return {"down": sorted(DOWN)}

    def frames(count: int, fail_at: int | None = None) -> Any:
        async def generate() -> Any:
            for index in range(count):
                if fail_at is not None and index == fail_at:
                    raise RuntimeError("stream died")
                yield "data: " + json.dumps({"chunk": f"c{index}"}) + "\n\n"
            yield "data: " + json.dumps({"done": True}) + "\n\n"

        return generate

    @app.post("/stream/sse")
    async def stream_sse() -> Any:
        return StreamingResponse(frames(2)(), media_type="text/event-stream")

    @app.post("/stream/plain")
    async def stream_plain() -> Any:
        return StreamingResponse(frames(2)(), media_type="text/plain")

    @app.post("/stream/late-error")
    async def stream_late() -> Any:
        return StreamingResponse(frames(3, fail_at=2)(), media_type="text/event-stream")

    @app.post("/stream/early-error")
    async def stream_early() -> Any:
        return StreamingResponse(frames(3, fail_at=0)(), media_type="text/event-stream")

    @app.post("/stream/before-response")
    async def stream_before_response() -> Any:
        raise RuntimeError("failed before the response object existed")

    return app


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _complete(buf: bytes) -> bool:
    """Whether a full HTTP response is in the buffer yet.

    Chunked bodies end with a zero-length chunk; everything else has a
    ``Content-Length``. Without this the reader waits out its own socket
    timeout on every non-chunked response, which turns thirteen requests into
    a minute of nothing happening.
    """
    head, sep, body = buf.partition(b"\r\n\r\n")
    if not sep:
        return False
    lowered = head.lower()
    if b"transfer-encoding: chunked" in lowered:
        return body.endswith(b"0\r\n\r\n")
    for line in lowered.split(b"\r\n"):
        if line.startswith(b"content-length:"):
            return len(body) >= int(line.split(b":", 1)[1].strip())
    return False


def _raw(port: int, method: str, path: str) -> dict[str, Any]:
    """One request, read off the wire, with the chunked framing left intact."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.sendall(
        f"{method} {path} HTTP/1.1\r\nHost: fsllm\r\n"
        "Content-Length: 0\r\nConnection: close\r\n\r\n".encode()
    )
    sock.settimeout(4)
    buf = b""
    try:
        while True:
            part = sock.recv(8192)
            if not part:
                break
            buf += part
            if _complete(buf):
                break
    except (TimeoutError, OSError):  # pragma: no cover - timing dependent
        pass
    sock.close()
    head, _, body = buf.partition(b"\r\n\r\n")
    lines = head.decode("utf-8", "replace").split("\r\n")
    status = int(lines[0].split(" ")[1]) if lines and " " in lines[0] else 0
    headers: dict[str, str] = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        if key:
            headers[key.strip().lower()] = value.strip()
    chunked = headers.get("transfer-encoding", "") == "chunked"
    return {
        "status": status,
        "media_type": headers.get("content-type", "").split(";")[0],
        "chunked": chunked,
        "terminated": body.endswith(b"0\r\n\r\n") if chunked else True,
        "body": body.decode("utf-8", "replace"),
    }


def run_scenarios(*, port: int = 0) -> tuple[Observation, ...]:
    """Serve the app on loopback and answer every scenario over a socket."""
    import uvicorn

    from fsllm.serve import SCENARIOS, Observation, _count_frames

    chosen = port or _free_port()
    config = uvicorn.Config(_build_app(), host="127.0.0.1", port=chosen, log_level="critical")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            probe = socket.create_connection(("127.0.0.1", chosen), timeout=0.5)
            probe.close()
            break
        except OSError:
            time.sleep(0.02)
    else:  # pragma: no cover - only on a machine that cannot bind loopback
        raise RuntimeError("the conformance app never accepted a connection")

    raw: dict[str, dict[str, Any]] = {}
    try:
        for _ in range(200):
            answer = _raw(chosen, "GET", "/liveness")
            if answer["status"] == 200:
                break
            time.sleep(0.02)

        def down(names: str) -> None:
            _raw(chosen, "GET", f"/down/{names}")

        down("none")
        raw["readiness-published-all-up"] = _raw(chosen, "GET", "/published-readiness")
        raw["readiness-strict-all-up"] = _raw(chosen, "GET", "/strict-readiness")
        raw["liveness-all-up"] = _raw(chosen, "GET", "/liveness")

        down("model")
        raw["readiness-published-one-down"] = _raw(chosen, "GET", "/published-readiness")
        raw["readiness-strict-one-down"] = _raw(chosen, "GET", "/strict-readiness")

        down("store,model")
        raw["readiness-published-all-down"] = _raw(chosen, "GET", "/published-readiness")
        raw["liveness-all-down"] = _raw(chosen, "GET", "/liveness")

        down("none")
        raw["stream-sse"] = _raw(chosen, "POST", "/stream/sse")
        raw["stream-plain"] = _raw(chosen, "POST", "/stream/plain")
        raw["stream-late-error"] = _raw(chosen, "POST", "/stream/late-error")
        raw["stream-early-error"] = _raw(chosen, "POST", "/stream/early-error")
        raw["stream-before-response"] = _raw(chosen, "POST", "/stream/before-response")
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    out: list[Observation] = []
    for scenario in SCENARIOS:
        row = raw[scenario]
        out.append(
            Observation(
                scenario=scenario,
                status=int(row["status"]),
                media_type=str(row["media_type"]),
                chunked=bool(row["chunked"]),
                terminated=bool(row["terminated"]),
                frames=_count_frames(str(row["body"]), chunked=bool(row["chunked"])),
            )
        )
    return tuple(out)
