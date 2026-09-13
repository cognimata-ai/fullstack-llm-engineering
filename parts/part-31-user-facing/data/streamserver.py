"""Serve the conformance corpus byte for byte, the way a real server would.

Every recording this part takes -- a browser's ``EventSource``, Node's, a
``fetch`` reader, a framework, a proxy -- reads its bytes from here, so that what
they are compared against is exactly what ``conformance.json`` says was sent.

A web framework would be the wrong tool. Each question this server answers is
about framing a framework decides for you: where one ``write`` ends and the next
begins, whether the chunked body gets its terminating zero-length chunk, what
``Content-Type`` is declared. So it is the standard library's
``BaseHTTPRequestHandler`` writing the chunked encoding by hand.

Routes::

    GET  /blank                     an empty page to run scripts in
    GET  /dist/<name>.js            the browser front end's compiled modules
    GET  /stream/<name>             a conformance stream
         ?type=<media type>         default text/event-stream
         &delay=<seconds>           pause after each write, default 0.02
         &split=<byte offset>       two writes cut at this byte, not one per yield
         &cut=1                     close without the terminating chunk
         &accel=no                  send X-Accel-Buffering: no
    POST /stream/<name>             the same, for a client that must POST
    POST /jam/stream                the audited service's stream, chosen by the query
    GET  /tick?n=&interval=&size=   synthetic frames, for timing a proxy
    GET  /counts                    how many requests each path has had

Run it on its own::

    uv run python parts/part-31-user-facing/data/streamserver.py 8131
"""

from __future__ import annotations

import contextlib
import http.server
import json
import pathlib
import socket
import sys
import threading
import time
import urllib.parse
from collections import Counter
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WEB = HERE.parent / "capstone" / "web"
CORPUS: dict[str, Any] = json.loads((HERE / "conformance.json").read_text(encoding="utf-8"))
STREAMS: dict[str, dict[str, Any]] = {s["name"]: s for s in CORPUS["streams"]}

JAM_ROUTES = {"nothing": "no-results", "error": "error-after-chunks"}
"""The audited Gradio client posts ``{"query": ...}``; the query picks the stream."""


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int]) -> None:
        super().__init__(address, Handler)
        self.lock = threading.Lock()
        self.counts: Counter[str] = Counter()

    def count(self, path: str) -> None:
        with self.lock:
            self.counts[path] += 1


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Server

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        self._route()

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        self.body = self.rfile.read(length) if length else b""
        self._route()

    def _route(self) -> None:
        url = urllib.parse.urlsplit(self.path)
        query = dict(urllib.parse.parse_qsl(url.query))
        self.server.count(url.path)
        if url.path == "/blank":
            self._send(200, "text/html", b"<!doctype html><title>blank</title><body></body>")
        elif url.path == "/counts":
            with self.server.lock:
                payload = json.dumps(dict(self.server.counts)).encode()
            self._send(200, "application/json", payload)
        elif url.path.startswith("/dist/"):
            path = WEB / "dist" / url.path.removeprefix("/dist/")
            if path.is_file() and path.suffix == ".js":
                self._send(200, "text/javascript", path.read_bytes())
            else:
                self._send(404, "text/plain", b"not found")
        elif url.path.startswith("/stream/"):
            name = url.path.removeprefix("/stream/")
            if name not in STREAMS:
                self._send(404, "text/plain", b"no such stream")
                return
            self._stream(STREAMS[name], query)
        elif url.path == "/jam/stream" and self.command == "POST":
            try:
                asked = str(json.loads(self.body or b"{}").get("query", ""))
            except json.JSONDecodeError:
                asked = ""
            name = JAM_ROUTES.get(asked.strip().lower(), "cached-replay")
            self._stream(STREAMS[name], {"type": "text/plain", "delay": "0.05"})
        elif url.path == "/tick":
            self._tick(query)
        else:
            self._send(404, "text/plain", b"not found")

    def _send(self, status: int, media: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("content-type", media)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def _start(self, media: str, query: dict[str, str]) -> None:
        self.send_response(200)
        self.send_header("content-type", media)
        self.send_header("cache-control", "no-cache")
        self.send_header("transfer-encoding", "chunked")
        if query.get("accel") == "no":
            self.send_header("x-accel-buffering", "no")
        self.end_headers()
        self.wfile.flush()

    def _finish(self, *, clean: bool) -> None:
        if clean:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        # A broken body: no terminating chunk, then the connection goes away.
        self.close_connection = True
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    def _stream(self, stream: dict[str, Any], query: dict[str, str]) -> None:
        body = "".join(stream["yields"]).encode("utf-8")
        if "split" in query:
            cut = int(query["split"])
            pieces = [body[:cut], body[cut:]]
        else:
            pieces = [piece.encode("utf-8") for piece in stream["yields"]]
        delay = float(query.get("delay", "0.02"))
        self._start(query.get("type", "text/event-stream"), query)
        try:
            for piece in pieces:
                if piece:
                    self._chunk(piece)
                time.sleep(delay)
            self._finish(clean=bool(stream["clean_eof"]) and query.get("cut") != "1")
        except (BrokenPipeError, ConnectionResetError):
            # The reader left first -- an EventSource closing on its first error does.
            self.close_connection = True

    def _tick(self, query: dict[str, str]) -> None:
        count = int(query.get("n", "40"))
        interval = float(query.get("interval", "0.05"))
        size = int(query.get("size", "60"))
        self._start(query.get("type", "text/event-stream"), query)
        for index in range(count):
            payload = json.dumps({"chunk": f"{index:04d}" + "x" * max(0, size - 30)})
            self._chunk(f"data: {payload}\n\n".encode())
            time.sleep(interval)
        self._finish(clean=True)


def start(port: int = 0) -> tuple[Server, str]:
    """Start a server on a free port in a background thread. Returns it and its base URL."""
    server = Server(("127.0.0.1", port))
    threading.Thread(target=server.serve_forever, name="streamserver", daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


if __name__ == "__main__":
    running, base = start(int(sys.argv[1]) if len(sys.argv) > 1 else 8131)
    print(f"serving {len(STREAMS)} streams on {base}")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        running.shutdown()
