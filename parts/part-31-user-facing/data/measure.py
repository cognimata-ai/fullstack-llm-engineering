"""Record what this part cannot derive from the repository.

Seven recordings, and none regenerates byte-identically -- a browser build, a
kernel's choice of worker and a package index see to that -- so each carries the
machine, the versions and the date, as Part 21's registry census and Part 29's
image builds do. ``make_fixtures.py`` holds the two that can be checked against
the conformance corpus to it.

``browser.json``
    Chromium's own ``EventSource`` and ``fetch`` reader over the fifteen streams
    ``streamserver.py`` serves byte for byte (``browser.mjs``): what each handler
    heard, what a clean end does when nobody closes it, what the audited media type
    does, where reads end, what a split character decodes to, whether a broken body
    rejects, and whether the front end's compiled receiver agrees inside the browser.
``node.json``
    Node's ``EventSource`` over the same streams (``eventsource.mjs``).
``hashorder.json``
    Which three of five source links a set-ordered list shows, in eight processes.
``workers.json``
    A history held in one process under four uvicorn workers, over conversations
    whose pauses are shorter and longer than the keep-alive.
``gradio.json``
    The audited Gradio client (``gradio_published.py``) in Chromium: an answer, then
    its own server's no-results reply, then an error after two chunks.
``footprints.json``
    What each front end's tooling costs to install.
``product.json``
    This product's three front ends against its own API, on the fake path.

Run it::

    uv run python parts/part-31-user-facing/data/measure.py --all
    uv run python parts/part-31-user-facing/data/measure.py --browser --node

It needs Node 24, Playwright and its Chromium (``PLAYWRIGHT_MODULES`` names the
directory holding ``node_modules/playwright``; the npx cache is searched if unset),
``uv`` and the ``serve`` extra. None of it is needed to use the recordings, and
nothing in ``make check`` runs this file.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import pathlib
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CAPSTONE = HERE.parent / "capstone"
sys.path.insert(0, str(HERE))

import streamserver  # noqa: E402

GRADIO_PIN = "gradio==6.27.0"


def _recorded(**extra: Any) -> dict[str, Any]:
    return {
        "recorded": time.strftime("%Y-%m-%d"),
        "machine": f"{platform.system()} {platform.machine()}, python {platform.python_version()}",
        **extra,
    }


def _write(name: str, payload: dict[str, Any]) -> None:
    (HERE / name).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {name}")


def _run(args: list[str], *, env: dict[str, str] | None = None, timeout: float = 900) -> str:
    proc = subprocess.run(
        args, capture_output=True, text=True, env=env, timeout=timeout, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} -> {proc.returncode}\n{proc.stderr[-3000:]}")
    return proc.stdout


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait(url: str, *, deadline_s: float = 180) -> None:
    until = time.monotonic() + deadline_s
    while time.monotonic() < until:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{url} never answered 200")


def _background(args: list[str], *, env: dict[str, str] | None = None) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )


def _stop(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


def playwright_modules() -> str:
    """The directory holding ``node_modules/playwright``."""
    named = os.environ.get("PLAYWRIGHT_MODULES")
    if named:
        return named
    for candidate in sorted(
        (pathlib.Path.home() / ".npm" / "_npx").glob("*/node_modules/playwright")
    ):
        return str(candidate.parent)
    raise RuntimeError(
        "no Playwright found; set PLAYWRIGHT_MODULES or run `npx playwright install`"
    )


def _node_env() -> dict[str, str]:
    return {**os.environ, "PLAYWRIGHT_MODULES": playwright_modules()}


# ---------------------------------------------------------------------------
# browser and node
# ---------------------------------------------------------------------------


def record_browser() -> None:
    server, base = streamserver.start()
    try:
        out = json.loads(_run(["node", str(HERE / "browser.mjs"), base], env=_node_env()))
    finally:
        server.shutdown()
    _write(
        "browser.json",
        _recorded(
            note=(
                "Chromium via Playwright, reading streamserver.py's byte-for-byte copy of "
                "conformance.json. eventsource: each stream read with the handler closing on "
                "the first error, as the audited Next.js lesson does."
            ),
            **out,
        ),
    )


def record_node() -> None:
    server, base = streamserver.start()
    try:
        out = json.loads(
            _run(["node", "--experimental-eventsource", str(HERE / "eventsource.mjs"), base])
        )
    finally:
        server.shutdown()
    _write("node.json", _recorded(note="Node's own EventSource, the same streams.", **out))


# ---------------------------------------------------------------------------
# set order
# ---------------------------------------------------------------------------

ARXIV = ("1706.03762", "1810.04805", "2005.14165", "2203.02155", "2305.18290")


def record_hashorder(processes: int = 8) -> None:
    """``list(set(urls))`` in fresh interpreters, each with its own string-hash seed."""
    urls = [f"https://arxiv.org/pdf/{arxiv_id}.pdf" for arxiv_id in ARXIV]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    program = "import json, sys; print(json.dumps(list(set(json.loads(sys.argv[1])))))"
    orders = [
        json.loads(_run([sys.executable, "-c", program, json.dumps(urls)], env=env))
        for _ in range(processes)
    ]
    shown = [sorted(order[:3]) for order in orders]
    _write(
        "hashorder.json",
        _recorded(
            note=(
                "The audited service builds its source list as list(set(urls)) and its Gradio "
                "client shows the first three. Each row is one fresh interpreter."
            ),
            sources=len(urls),
            processes=processes,
            orders=orders,
            distinct_orders=len({json.dumps(order) for order in orders}),
            distinct_shown=len({json.dumps(s) for s in shown}),
        ),
    )


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------

WORKER_APP = """
import os

from fastapi import FastAPI

app = FastAPI()
HISTORY = {}


@app.post("/turn/{conversation}/{index}")
def turn(conversation: str, index: int):
    held = HISTORY.setdefault(conversation, [])
    seen = len(held)
    held.append(index)
    return {"pid": os.getpid(), "seen": seen}
"""


def _conversation(port: int, name: str, gaps: list[float], rows: list[dict[str, Any]]) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    for index, gap in enumerate([0.0, *gaps]):
        time.sleep(gap)
        reconnected = False
        for attempt in range(2):
            try:
                connection.request(
                    "POST", f"/turn/{name}/{index}", body=b"", headers={"content-length": "0"}
                )
                body = json.loads(connection.getresponse().read())
                break
            except (
                http.client.RemoteDisconnected,
                BrokenPipeError,
                ConnectionResetError,
                http.client.CannotSendRequest,
            ):
                connection.close()
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                reconnected = True
                if attempt:
                    raise
        rows.append(
            {
                "conversation": name,
                "turn": index,
                "gap_s": gap,
                "pid": body["pid"],
                "seen": body["seen"],
                "expected": index,
                "reconnected": reconnected,
            }
        )
    connection.close()


def record_workers(*, workers: int = 4, turns: int = 6) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp) / "workerapp.py").write_text(WORKER_APP, encoding="utf-8")
        port = _free_port()
        proc = _background(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "workerapp:app",
                "--app-dir",
                tmp,
                "--workers",
                str(workers),
                "--port",
                str(port),
                "--log-level",
                "warning",
            ]
        )
        try:
            _wait(f"http://127.0.0.1:{port}/docs")
            time.sleep(3)
            rows: list[dict[str, Any]] = []
            plans = {
                **{f"quick-{i}": [0.5] * (turns - 1) for i in range(3)},
                **{f"paused-{i}": [6.5] * (turns - 1) for i in range(3)},
            }
            threads = [
                threading.Thread(target=_conversation, args=(port, name, gaps, rows))
                for name, gaps in plans.items()
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            _stop(proc)
    import uvicorn

    summary: list[str] = []
    for kind in ("quick", "paused"):
        mine = [r for r in rows if r["conversation"].startswith(kind)]
        forgot = sum(1 for r in mine if r["turn"] and r["seen"] < r["expected"])
        moved = sum(
            len({r["pid"] for r in mine if r["conversation"] == c}) > 1
            for c in {r["conversation"] for r in mine}
        )
        reconnects = sum(1 for r in mine if r["reconnected"])
        summary.append(
            f"{kind} conversations ({max(r['gap_s'] for r in mine)}s pauses): {forgot} of "
            f"{sum(1 for r in mine if r['turn'])} later turns reached a process missing earlier "
            f"turns; {moved} of 3 conversations changed process; {reconnects} reconnect(s)"
        )
    _write(
        "workers.json",
        _recorded(
            note=(
                f"A dict of histories in each of {workers} uvicorn workers, default keep-alive. "
                "Each conversation reuses one HTTP/1.1 connection until the server closes it."
            ),
            uvicorn=uvicorn.__version__,
            workers=workers,
            keepalive_s=5,
            rows=sorted(rows, key=lambda r: (r["conversation"], r["turn"])),
            summary=summary,
        ),
    )


# ---------------------------------------------------------------------------
# footprints, and a throwaway environment with gradio in it
# ---------------------------------------------------------------------------


def _site_packages_mb(venv: pathlib.Path) -> float:
    total = sum(
        p.stat().st_size for p in venv.rglob("*") if p.is_file() and "site-packages" in p.parts
    )
    return round(total / 1_000_000, 1)


def _venv_with(spec: str, root: pathlib.Path) -> tuple[pathlib.Path, int, float]:
    venv = root / spec.split("==")[0]
    _run(["uv", "venv", "-q", str(venv), "--python", "3.12"])
    _run(
        ["uv", "pip", "install", "-q", "--python", str(venv / "bin" / "python"), spec], timeout=1800
    )
    listed = json.loads(
        _run(["uv", "pip", "list", "--format", "json", "--python", str(venv / "bin" / "python")])
    )
    return venv, len(listed), _site_packages_mb(venv)


def _npm_footprint(spec: str, root: pathlib.Path) -> tuple[int, float]:
    directory = root / ("npm-" + spec.replace("@", "_").replace("/", "_"))
    directory.mkdir()
    (directory / "package.json").write_text('{"name": "probe", "private": true}', encoding="utf-8")
    subprocess.run(
        ["npm", "install", "--no-audit", "--no-fund", "--save-exact", spec],
        cwd=directory,
        capture_output=True,
        check=True,
        timeout=1800,
    )
    return _npm_counted(directory / "node_modules")


def _npm_counted(modules: pathlib.Path) -> tuple[int, float]:
    """Packages installed under ``node_modules`` (per its lockfile), and megabytes on disk."""
    lock = modules / ".package-lock.json"
    if lock.is_file():
        entries = json.loads(lock.read_text(encoding="utf-8")).get("packages", {})
        packages = sum(1 for key in entries if key.startswith("node_modules/"))
    else:
        packages = sum(1 for entry in modules.iterdir() if not entry.name.startswith("."))
    size = sum(p.stat().st_size for p in modules.rglob("*") if p.is_file())
    return packages, round(size / 1_000_000, 1)


def record_footprints(root: pathlib.Path) -> dict[str, pathlib.Path]:
    venvs: dict[str, pathlib.Path] = {}
    rows: list[dict[str, Any]] = []
    for spec, verdict in (
        (GRADIO_PIN, "declined as an extra; run with uv run --with gradio"),
        ("chainlit", "not used; the audited multi-turn chat's framework, priced for comparison"),
    ):
        venv, units, megabytes = _venv_with(spec, root)
        venvs[spec.split("==")[0]] = venv
        version = json.loads(
            _run(
                ["uv", "pip", "list", "--format", "json", "--python", str(venv / "bin" / "python")]
            )
        )
        pinned = next((p["version"] for p in version if p["name"] == spec.split("==")[0]), "?")
        rows.append(
            {
                "name": f"{spec.split('==')[0]} {pinned}",
                "units": units,
                "unit": "distributions",
                "megabytes": megabytes,
                "verdict": verdict,
            }
        )
    packages, megabytes = _npm_footprint("typescript@7.0.2", root)
    rows.append(
        {
            "name": "typescript 7.0.2",
            "units": packages,
            "unit": "npm packages",
            "megabytes": megabytes,
            "verdict": "the web front end's one devDependency",
        }
    )
    playwright_packages, playwright_megabytes = _npm_counted(pathlib.Path(playwright_modules()))
    browsers = pathlib.Path.home() / ".cache" / "ms-playwright"
    browser_size = (
        sum(p.stat().st_size for p in browsers.rglob("*") if p.is_file())
        if browsers.is_dir()
        else 0
    )
    rows.append(
        {
            "name": "playwright (npx cache)",
            "units": playwright_packages,
            "unit": "npm packages",
            "megabytes": playwright_megabytes,
            "verdict": "recording only; never a dependency",
        }
    )
    rows.append(
        {
            "name": "playwright browsers",
            "units": sum(1 for _ in browsers.iterdir()) if browsers.is_dir() else 0,
            "unit": "downloads",
            "megabytes": round(browser_size / 1_000_000, 1),
            "verdict": "recording only",
        }
    )
    _write(
        "footprints.json",
        _recorded(note="Installed into throwaway directories, then measured.", rows=rows),
    )
    return venvs


# ---------------------------------------------------------------------------
# gradio, the audited client and this product's
# ---------------------------------------------------------------------------


def record_gradio(venv: pathlib.Path) -> None:
    server, base = streamserver.start()
    port = _free_port()
    proc = _background(
        [
            str(venv / "bin" / "python"),
            str(HERE / "gradio_published.py"),
            "--api",
            f"{base}/jam",
            "--port",
            str(port),
        ]
    )
    try:
        _wait(f"http://127.0.0.1:{port}/")
        out = json.loads(
            _run(
                ["node", str(HERE / "gradio.mjs"), "published", f"http://127.0.0.1:{port}/"],
                env=_node_env(),
            )
        )
    finally:
        _stop(proc)
        server.shutdown()
    version = _run(
        [str(venv / "bin" / "python"), "-c", "import gradio; print(gradio.__version__)"]
    ).strip()
    _write(
        "gradio.json",
        _recorded(
            note=(
                "The audited client's dispatch, adapted only to point at streamserver.py. "
                "'answer' streams the audited cached path, 'nothing' the audited no-results "
                "reply, 'error' an error frame after two chunks."
            ),
            gradio=version,
            **out,
        ),
    )


# ---------------------------------------------------------------------------
# the product
# ---------------------------------------------------------------------------


def record_product(framework: bool) -> None:
    port = _free_port()
    env = {**os.environ, "FSLLM_PATH": "fake", "FSLLM_HISTORY_KEY": "31" * 32}
    api = _background(
        [sys.executable, str(CAPSTONE / "app.py"), "--serve", "--port", str(port)], env=env
    )
    url = f"http://127.0.0.1:{port}"
    summary: list[str] = []
    out: dict[str, Any] = {}
    try:
        _wait(f"{url}/readyz", deadline_s=600)
        terminal = json.loads(
            _run(
                [
                    sys.executable,
                    str(CAPSTONE / "terminal.py"),
                    "--url",
                    url,
                    "--once",
                    "How long is the warranty on the Northgate HDMI Cable 5m?",
                    "--once",
                    "How much is it?",
                ],
                env=env,
            )
        )
        out["terminal"] = [{k: v for k, v in turn.items() if k != "history"} for turn in terminal]
        summary.append(
            "terminal: "
            + ", ".join(
                f"turn {i + 1} {t['state']} ({t['ending']})" for i, t in enumerate(terminal)
            )
            + f"; the second turn carried {len(terminal[1]['history']) - 2} signed turn(s) back"
        )
        browser = json.loads(_run(["node", str(HERE / "product.mjs"), url], env=_node_env()))
        out["browser"] = browser
        summary.append(
            f"browser: turns {browser['first']['classes']}, {browser['second']['classes']}; "
            f"{browser['restored_turns']} turn(s) back after a reload; an edited assistant turn "
            f"-> {browser['tampered']['note'][:60]!r}"
        )
        if framework:
            ui_port = _free_port()
            ui = _background(
                [
                    "uv",
                    "run",
                    "--with",
                    GRADIO_PIN,
                    "python",
                    str(CAPSTONE / "gradio_ui.py"),
                    "--api",
                    url,
                    "--port",
                    str(ui_port),
                ],
                env=env,
            )
            try:
                _wait(f"http://127.0.0.1:{ui_port}/", deadline_s=600)
                framework = json.loads(
                    _run(
                        [
                            "node",
                            str(HERE / "gradio.mjs"),
                            "product",
                            f"http://127.0.0.1:{ui_port}/",
                        ],
                        env=_node_env(),
                    )
                )
            finally:
                _stop(ui)
            out["gradio"] = framework
            summary.append(
                f"gradio: {len(framework['before_reload'])} message(s) before a reload, "
                f"{len(framework['after_reload'])} after; restored={framework['restored']}"
            )
    finally:
        _stop(api)
    _write(
        "product.json",
        _recorded(
            note="This product's three front ends against its own API, FSLLM_PATH=fake.",
            summary=summary,
            **out,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in (
        "all",
        "browser",
        "node",
        "hashorder",
        "workers",
        "footprints",
        "gradio",
        "product",
    ):
        parser.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args(argv)
    chosen = {name for name, on in vars(args).items() if on}
    if "all" in chosen or not chosen:
        chosen = {"browser", "node", "hashorder", "workers", "footprints", "gradio", "product"}
    if "browser" in chosen:
        record_browser()
    if "node" in chosen:
        record_node()
    if "hashorder" in chosen:
        record_hashorder()
    if "workers" in chosen:
        record_workers()
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="p31-measure-"))
    try:
        venvs: dict[str, pathlib.Path] = {}
        if chosen & {"footprints", "gradio"}:
            venvs = (
                record_footprints(scratch)
                if "footprints" in chosen
                else {"gradio": _venv_with(GRADIO_PIN, scratch)[0]}
            )
        if "gradio" in chosen:
            record_gradio(venvs["gradio"])
        if "product" in chosen:
            record_product(framework=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
