"""Record what this part measures: images, a clock, and a real ASGI stack.

Three recordings, three different things that cannot be re-derived from the
repository alone:

``builds.json``
    What ``docker build`` produced for each of the three Dockerfiles in
    ``dockerfiles/`` -- bytes, layers, the user the process runs as, whether a
    health check was declared, and which build steps a source edit invalidates.

``serving.json``
    A real clock around real work: the same handler called in process, over
    loopback, and through a second hop, plus container cold starts.

``scenarios.json``
    What FastAPI, Starlette and uvicorn did with nine requests, read off a raw
    socket so the chunked framing is visible.

None of the three regenerates byte-identically -- a clock and a daemon see to
that -- so each carries a ``recorded`` block naming the machine, the versions
and the date, exactly as Part 21's registry census and Part 27's latency
samples do. ``make_fixtures.py`` derives everything else from them and *does*
regenerate byte-identically, which is the property that matters.

Run it::

    uv run python parts/part-29-serving/data/measure.py --all

It needs a Docker daemon and the ``serve`` extra. Neither is needed to use the
recordings, and nothing in ``make check`` runs this file.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
DOCKERFILES = HERE / "dockerfiles"

VARIANTS = ("single", "published", "hardened")
TAG = "fsllm-p29"


# --------------------------------------------------------------------------
# shelling out


def _run(*args: str, cwd: pathlib.Path | None = None, check: bool = True) -> str:
    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} -> {proc.returncode}\n{proc.stderr[-2000:]}")
    return proc.stdout


def _recorded(**extra: Any) -> dict[str, Any]:
    return {
        "recorded": time.strftime("%Y-%m-%d"),
        "machine": f"{platform.system()} {platform.machine()}, python {platform.python_version()}",
        **extra,
    }


# --------------------------------------------------------------------------
# images


def _image_facts(tag: str) -> dict[str, Any]:
    fmt = "{{.Size}}|{{len .RootFS.Layers}}|{{.Config.User}}|{{if .Config.Healthcheck}}yes{{else}}no{{end}}"
    size, layers, user, health = (
        _run("docker", "image", "inspect", tag, "--format", fmt).strip().split("|")
    )
    history = _run("docker", "history", tag, "--no-trunc", "--format", "{{.Size}}\t{{.CreatedBy}}")
    steps = []
    for line in history.splitlines():
        raw_size, _, created = line.partition("\t")
        steps.append({"size": raw_size.strip(), "instruction": created.strip()[:160]})
    return {
        "bytes": int(size),
        "layers": int(layers),
        "user": user or "root",
        "healthcheck": health == "yes",
        "history": steps,
    }


def _cached_steps(variant: str) -> dict[str, Any]:
    """Which build steps BuildKit reused, from a plain-progress rebuild."""
    out = subprocess.run(
        [
            "docker",
            "build",
            "--progress=plain",
            "-f",
            f"Dockerfile.{variant}",
            "-t",
            f"{TAG}-{variant}:probe",
            ".",
        ],
        cwd=str(DOCKERFILES),
        capture_output=True,
        text=True,
        check=False,
    )
    text = out.stdout + out.stderr
    cached, ran = [], []
    current = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and "[" in stripped and "]" in stripped:
            current = stripped.split("]", 1)[1].strip()
        if stripped.endswith("CACHED"):
            if current:
                cached.append(current)
        elif (
            current and stripped.startswith("#") and " DONE " in stripped and current not in cached
        ):
            ran.append(current)
    return {"cached": sorted(set(cached)), "ran": sorted(set(ran) - set(cached))}


def _build(variant: str, tag: str, *, build_args: dict[str, str] | None = None) -> None:
    args = ["docker", "build", "-q", "-f", f"Dockerfile.{variant}", "-t", tag]
    for key, value in (build_args or {}).items():
        args += ["--build-arg", f"{key}={value}"]
    args.append(".")
    _run(*args, cwd=DOCKERFILES)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(port: int, *, deadline_s: float = 60.0, path: str = "/livez") -> float | None:
    """Seconds until the endpoint answers, or None if it never did."""
    started = time.perf_counter()
    url = f"http://127.0.0.1:{port}{path}"
    while time.perf_counter() - started < deadline_s:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return time.perf_counter() - started
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(0.005)
    return None


def _cold_starts(tag: str, n: int) -> list[float]:
    """`docker run` to first 200, n times."""
    out: list[float] = []
    for _ in range(n):
        port = _free_port()
        started = time.perf_counter()
        cid = _run("docker", "run", "-d", "--rm", "-p", f"{port}:8000", tag).strip()
        try:
            url = f"http://127.0.0.1:{port}/livez"
            elapsed: float | None = None
            while time.perf_counter() - started < 60.0:
                try:
                    with urllib.request.urlopen(url, timeout=1.0) as resp:
                        if resp.status == 200:
                            elapsed = time.perf_counter() - started
                            break
                except (urllib.error.URLError, OSError, TimeoutError):
                    time.sleep(0.004)
            if elapsed is not None:
                out.append(round(elapsed * 1000.0, 4))
        finally:
            _run("docker", "rm", "-f", cid, check=False)
    return out


def record_images(*, cold_n: int) -> dict[str, Any]:
    variants: dict[str, Any] = {}
    for variant in VARIANTS:
        tag = f"{TAG}-{variant}:v1"
        _build(variant, tag)
        variants[variant] = _image_facts(tag)
        variants[variant]["dockerfile"] = f"dockerfiles/Dockerfile.{variant}"

    # The version an image reports is an ARG default until somebody overrides it.
    _build("published", f"{TAG}-published:tagged", build_args={"VERSION": "1.2.3"})
    default_version = _run(
        "docker", "run", "--rm", "--entrypoint", "printenv", f"{TAG}-published:v1", "APP_VERSION"
    ).strip()
    overridden = _run(
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "printenv",
        f"{TAG}-published:tagged",
        "APP_VERSION",
    ).strip()

    # The venv records the interpreter that built it, and nothing checks it.
    pyvenv = _run(
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "cat",
        f"{TAG}-published:v1",
        "/app/.venv/pyvenv.cfg",
    )
    built_with = ""
    for line in pyvenv.splitlines():
        if line.startswith("version_info"):
            built_with = line.split("=", 1)[1].strip()
    runtime = _run(
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "python3",
        f"{TAG}-published:v1",
        "-c",
        "import platform;print(platform.python_version())",
    ).strip()

    # Cache invalidation: a source edit, then a lockfile edit.
    src = DOCKERFILES / "src" / "app.py"
    original = src.read_text()
    _cached_steps("hardened")  # warm the cache
    src.write_text(original + "\n# edited by measure.py\n")
    after_src = _cached_steps("hardened")
    src.write_text(original)

    proj = DOCKERFILES / "pyproject.toml"
    proj_original = proj.read_text()
    proj.write_text(proj_original.replace('version = "0.1.0"', 'version = "0.1.1"'))
    _run("uv", "lock", "-q", cwd=DOCKERFILES, check=False)
    after_lock = _cached_steps("hardened")
    proj.write_text(proj_original)
    _run("uv", "lock", "-q", cwd=DOCKERFILES, check=False)

    cold = {name: _cold_starts(f"{TAG}-{name}:v1", cold_n) for name in ("published", "hardened")}

    return _recorded(
        docker=_run("docker", "version", "--format", "{{.Server.Version}}").strip(),
        note=(
            "Three Dockerfiles for one service, built on one machine. The sizes are exact; "
            "the cold starts are a local daemon with every layer already present, so they are "
            "a floor on what a registry pull would cost and not an estimate of it."
        ),
        variants=variants,
        version_arg={"default": default_version, "overridden": overridden},
        interpreter={"venv_records": built_with, "image_runs": runtime},
        invalidation={"edit_source": after_src, "edit_lockfile": after_lock},
        cold_start_ms=cold,
    )


# --------------------------------------------------------------------------
# serving latency


_PROXY_SRC = """
import http.server, socketserver, sys, urllib.request
UP = int(sys.argv[1]); PORT = int(sys.argv[2])
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def do_GET(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{UP}{self.path}", timeout=5) as r:
                body = r.read(); code = r.status; ctype = r.headers.get("content-type", "application/json")
        except Exception as exc:
            body = str(exc).encode(); code = 502; ctype = "text/plain"
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
socketserver.ThreadingTCPServer.allow_reuse_address = True
with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), H) as srv:
    srv.serve_forever()
"""


def _time_http(url: str, n: int, *, warmup: int = 20) -> list[float]:
    for _ in range(warmup):
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                resp.read()
        except OSError:
            pass
    out: list[float] = []
    for _ in range(n):
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                resp.read()
            out.append(round((time.perf_counter() - started) * 1000.0, 4))
        except OSError:
            pass
    return out


def _one(url: str) -> float | None:
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            resp.read()
    except OSError:
        return None
    return round((time.perf_counter() - started) * 1000.0, 4)


def _interleaved(urls: dict[str, str], n: int) -> dict[str, list[float]]:
    """Alternate between the arms so any drift lands on all of them equally.

    A sample taken arm by arm measures the order the arms were run in. This one
    takes a round of every arm, n times, which is the only arrangement in which
    two arms on one machine are comparable.
    """
    out: dict[str, list[float]] = {name: [] for name in urls}
    for _ in range(n):
        for name, url in urls.items():
            value = _one(url)
            if value is not None:
                out[name].append(value)
    return out


def record_serving(*, n: int) -> dict[str, Any]:
    sys.path.insert(0, str(DOCKERFILES))
    from src.app import answer as handler

    query = "what is the lead time on the Northgate monitor arm"

    for _ in range(500):
        handler(q=query)
    in_process: list[float] = []
    for _ in range(n):
        started = time.perf_counter()
        handler(q=query)
        in_process.append(round((time.perf_counter() - started) * 1000.0, 4))

    tag = f"{TAG}-hardened:v1"
    port = _free_port()
    cid = _run("docker", "run", "-d", "--rm", "-p", f"{port}:8000", tag).strip()
    try:
        if _wait_ready(port) is None:
            raise RuntimeError("container never became ready")
        path = f"/answer?q={urllib.parse.quote(query)}"
        direct = f"http://127.0.0.1:{port}{path}"

        proxy_port = _free_port()
        proxy = subprocess.Popen(
            [sys.executable, "-c", _PROXY_SRC, str(port), str(proxy_port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if _wait_ready(proxy_port) is None:
                raise RuntimeError("proxy never became ready")
            proxied = f"http://127.0.0.1:{proxy_port}{path}"

            # The same arm, from the instant readiness flipped. A benchmark
            # written the obvious way starts measuring right here.
            unwarmed = _time_http(direct, n, warmup=0)
            # Arm by arm, warmed.
            _time_http(direct, 200, warmup=0)
            sequential = {
                "loopback": _time_http(direct, n, warmup=0),
                "two-hop": _time_http(proxied, n, warmup=20),
            }
            # Then the same two arms, alternating.
            _time_http(direct, 200, warmup=0)
            _time_http(proxied, 200, warmup=0)
            interleaved = _interleaved({"loopback": direct, "two-hop": proxied}, n)
        finally:
            proxy.terminate()
            proxy.wait(timeout=10)
    finally:
        _run("docker", "rm", "-f", cid, check=False)

    samples = {
        "in-process": in_process,
        "loopback": interleaved["loopback"],
        "two-hop": interleaved["two-hop"],
    }
    return _recorded(
        note=(
            "One deterministic handler, three ways of reaching it, on an idle machine. "
            "The handler does no I/O, so what separates the rows is the serving path and "
            "nothing else. `samples` is the interleaved run and is the one to read. "
            "`unwarmed` is the loopback arm measured from the instant the readiness "
            "endpoint first answered 200 -- the same container, the same handler, no "
            "warm-up -- and it is a different number. `sequential` is the two arms "
            "measured one after the other rather than alternating."
        ),
        unit="ms",
        n=n,
        samples=samples,
        unwarmed=unwarmed,
        sequential=sequential,
        medians={k: round(statistics.median(v), 4) for k, v in samples.items() if v},
        unwarmed_median=round(statistics.median(unwarmed), 4) if unwarmed else None,
        sequential_medians={k: round(statistics.median(v), 4) for k, v in sequential.items() if v},
    )


# --------------------------------------------------------------------------
# ASGI scenarios


_ASGI_SRC = r'''
import json, sys
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
import uvicorn

app = FastAPI()
DOWN = set()


def _services():
    return {n: (n not in DOWN) for n in ("store", "model")}


@app.get("/published-readiness")
def published_readiness():
    """The published shape: overall starts ok, only ever becomes degraded."""
    services, overall = {}, "ok"
    for name, up in _services().items():
        services[name] = "healthy" if up else "unhealthy"
        if not up:
            overall = "degraded"
    return {"status": overall, "services": services}


@app.get("/strict-readiness")
def strict_readiness(response: Response):
    services = _services()
    ok = all(services.values())
    response.status_code = 200 if ok else 503
    return {"status": "ok" if ok else "down"}


@app.get("/liveness")
def liveness():
    return {"status": "ok"}


@app.get("/down/{names}")
def set_down(names: str):
    DOWN.clear()
    DOWN.update(n for n in names.split(",") if n and n != "none")
    return {"down": sorted(DOWN)}


def _frames(n, fail_at=None):
    async def gen():
        for i in range(n):
            if fail_at is not None and i == fail_at:
                raise RuntimeError("stream died")
            yield "data: " + json.dumps({"chunk": f"c{i}"}) + "\n\n"
        yield "data: " + json.dumps({"done": True}) + "\n\n"
    return gen


@app.post("/stream/sse")
async def stream_sse():
    return StreamingResponse(_frames(2)(), media_type="text/event-stream")


@app.post("/stream/plain")
async def stream_plain():
    return StreamingResponse(_frames(2)(), media_type="text/plain")


@app.post("/stream/late-error")
async def stream_late():
    return StreamingResponse(_frames(3, fail_at=2)(), media_type="text/event-stream")


@app.post("/stream/early-error")
async def stream_early():
    return StreamingResponse(_frames(3, fail_at=0)(), media_type="text/event-stream")


@app.post("/stream/before-response")
async def stream_before_response():
    raise RuntimeError("failed before the response object existed")


# The same strict probe, with `Response` imported where FastAPI cannot resolve
# the annotation. Recorded as a pitfall rather than a scenario: it is a fact
# about the framework, not about serving.
def _shadowed():
    from fastapi import Response as LocalResponse

    async def strict_shadowed(response: "LocalResponse"):
        services = _services()
        ok = all(services.values())
        response.status_code = 200 if ok else 503
        return {"status": "ok" if ok else "down"}

    return strict_shadowed


app.add_api_route("/strict-unresolvable", _shadowed(), methods=["GET"])


uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="critical")
'''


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
    """One request over a raw socket, so chunked framing is visible."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.sendall(
        f"{method} {path} HTTP/1.1\r\nHost: p29\r\n"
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
    except (TimeoutError, OSError):
        pass
    sock.close()
    head, _, body = buf.partition(b"\r\n\r\n")
    lines = head.decode("utf-8", "replace").split("\r\n")
    status = int(lines[0].split(" ")[1]) if lines and " " in lines[0] else 0
    headers = {}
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


def record_scenarios() -> dict[str, Any]:
    import fastapi
    import starlette
    import uvicorn

    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-c", _ASGI_SRC, str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    observations: dict[str, Any] = {}
    try:
        if _wait_ready(port, path="/liveness") is None:
            raise RuntimeError("ASGI app never became ready")

        def down(names: str) -> None:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/down/{names}", timeout=5) as resp:
                resp.read()

        down("none")
        observations["readiness-published-all-up"] = _raw(port, "GET", "/published-readiness")
        observations["liveness-all-up"] = _raw(port, "GET", "/liveness")
        observations["readiness-strict-all-up"] = _raw(port, "GET", "/strict-readiness")

        down("model")
        observations["readiness-published-one-down"] = _raw(port, "GET", "/published-readiness")
        observations["readiness-strict-one-down"] = _raw(port, "GET", "/strict-readiness")

        down("store,model")
        observations["readiness-published-all-down"] = _raw(port, "GET", "/published-readiness")
        observations["liveness-all-down"] = _raw(port, "GET", "/liveness")

        down("none")
        observations["stream-sse"] = _raw(port, "POST", "/stream/sse")
        observations["stream-plain"] = _raw(port, "POST", "/stream/plain")
        observations["stream-late-error"] = _raw(port, "POST", "/stream/late-error")
        observations["stream-early-error"] = _raw(port, "POST", "/stream/early-error")
        observations["stream-before-response"] = _raw(port, "POST", "/stream/before-response")
        observations["readiness-strict-unresolvable"] = _raw(port, "GET", "/strict-unresolvable")
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    return _recorded(
        note=(
            "Thirteen requests against one ASGI app, read off a raw socket so the chunked "
            "framing is part of the record. The health handlers are the two shapes this "
            "part compares; the stream handlers are the four framing questions."
        ),
        versions={
            "fastapi": fastapi.__version__,
            "starlette": starlette.__version__,
            "uvicorn": uvicorn.__version__,
        },
        observations=observations,
    )


# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--serving", action="store_true")
    parser.add_argument("--scenarios", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--cold-n", type=int, default=100)
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()

    if args.all:
        args.images = args.serving = args.scenarios = True
    if not (args.images or args.serving or args.scenarios):
        parser.error("pick at least one of --images --serving --scenarios --all")

    if args.images:
        payload = record_images(cold_n=args.cold_n)
        (HERE / "builds.json").write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n")
        print(
            f"builds.json: {len(payload['variants'])} images, {len(payload['cold_start_ms'])} cold-start samples"
        )
    if args.serving:
        payload = record_serving(n=args.n)
        (HERE / "serving.json").write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n")
        print(f"serving.json: {payload['medians']}")
    if args.scenarios:
        payload = record_scenarios()
        (HERE / "scenarios.json").write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n")
        print(f"scenarios.json: {len(payload['observations'])} observations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
