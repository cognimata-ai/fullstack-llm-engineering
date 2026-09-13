"""Record Part 30's three measurements. None of them regenerates byte-identically.

``buckets.json``
    What ``hash(unit) % 100`` returned for the same thousand request ids in six
    interpreter processes -- four with a fixed ``PYTHONHASHSEED`` and two with
    none -- and in every worker of one ``uvicorn --workers 4`` server, which
    starts its workers with ``multiprocessing``'s ``spawn`` context. Needs the
    ``serve`` extra for the second half.

``footprints.json``
    What installing the tools the table of contents names costs: ``mlflow``,
    ``mlflow-skinny``, ``wandb`` and ``zenml`` into throwaway virtual
    environments, and ``promptfoo`` from npm into a throwaway directory. Needs
    ``uv`` and ``npm`` and the network. Skip with ``--skip-footprints``.

``pool.json``
    How often ``mlflow``, ``wandb`` and ``promptfoo`` appear in the forty-one
    audited repositories, split into prose and code and first-party and
    community, with the commit each repository was read at. Needs a directory of
    clones: ``--pool DIR``. Counts are facts about published artifacts; no text
    from any of them is recorded.

Run it::

    uv run --extra serve python parts/part-30-llmops/data/measure.py --pool /path/to/clones
"""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import os
import pathlib
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
UNITS = [f"req-{i:04d}" for i in range(1000)]
SEEDS = ("0", "1", "2", "3")


def _recorded() -> dict[str, Any]:
    return {
        "date": datetime.date.today().isoformat(),
        "machine": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


# ---------------------------------------------------------------------------
# buckets
# ---------------------------------------------------------------------------

_TABLE = "import json, sys; print(json.dumps([hash(u) % 100 for u in json.loads(sys.argv[1])]))"

_APP = """
import json, os
UNITS = [f"req-{i:04d}" for i in range(1000)]
BODY = json.dumps({"pid": os.getpid(), "buckets": [hash(u) % 100 for u in UNITS]}).encode()

async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(BODY)).encode()),
                            (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": BODY})
"""


def _process_table(seed: str | None) -> list[int]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    if seed is not None:
        env["PYTHONHASHSEED"] = seed
    out = subprocess.run(
        [sys.executable, "-c", _TABLE, json.dumps(UNITS)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    table: list[int] = json.loads(out)
    return table


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def _workers(workers: int = 4, attempts: int = 400) -> dict[str, Any]:
    import uvicorn  # the serve extra; imported here so the rest runs without it

    directory = pathlib.Path(tempfile.mkdtemp(prefix="fsllm-buckets-"))
    (directory / "bucketapp.py").write_text(_APP, encoding="utf-8")
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "bucketapp:app",
            "--app-dir",
            str(directory),
            "--port",
            str(port),
            "--workers",
            str(workers),
            "--log-level",
            "warning",
        ],
        env=env,
    )
    tables: dict[int, list[int]] = {}
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.2)
        for _ in range(attempts):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET", "/")
                body = json.loads(conn.getresponse().read())
            except OSError:
                time.sleep(0.05)
                continue
            finally:
                conn.close()
            tables.setdefault(int(body["pid"]), body["buckets"])
            if len(tables) >= workers:
                break
    finally:
        server.terminate()
        server.wait(timeout=20)
        shutil.rmtree(directory, ignore_errors=True)
    source = pathlib.Path(uvicorn.__file__).parent / "_subprocess.py"
    start_method = (
        "spawn" if 'get_context("spawn")' in source.read_text(encoding="utf-8") else "unknown"
    )
    return {
        "uvicorn": uvicorn.__version__,
        "start_method": start_method,
        "workers_requested": workers,
        "workers_seen": len(tables),
        "tables": {f"worker-{n}": table for n, table in enumerate(tables.values())},
    }


def buckets() -> dict[str, Any]:
    processes = {f"seed-{seed}": _process_table(seed) for seed in SEEDS}
    processes["unseeded-a"] = _process_table(None)
    processes["unseeded-b"] = _process_table(None)
    repeat = _process_table("0")
    return {
        "recorded": _recorded(),
        "source": "measured: python -c 'hash(u) % 100' per process, and one uvicorn server's workers",
        "units": UNITS,
        "modulus": 100,
        "processes": processes,
        "seed_is_deterministic": repeat == processes["seed-0"],
        "workers": _workers(),
    }


# ---------------------------------------------------------------------------
# footprints
# ---------------------------------------------------------------------------

PACKAGES = ("mlflow-skinny", "mlflow", "wandb", "zenml")


def _mb(path: pathlib.Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())
    return round(total / 1_000_000, 1)


def footprints() -> dict[str, Any]:
    rows: dict[str, Any] = {}
    work = pathlib.Path(tempfile.mkdtemp(prefix="fsllm-footprints-"))
    try:
        for package in PACKAGES:
            venv = work / package
            subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(venv)], check=True)
            env = {**os.environ, "VIRTUAL_ENV": str(venv)}
            subprocess.run(["uv", "pip", "install", "-q", package], check=True, env=env)
            listed = subprocess.run(
                ["uv", "pip", "list", "--format", "json"],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            ).stdout
            dists = json.loads(listed)
            version = next(d["version"] for d in dists if d["name"].lower() == package)
            site = next(venv.glob("lib/python3.*/site-packages"))
            rows[package] = {
                "version": version,
                "distributions": len(dists),
                "megabytes": _mb(site),
            }
        if shutil.which("npm"):
            npm_dir = work / "npm-promptfoo"
            npm_dir.mkdir()
            subprocess.run(["npm", "init", "-y"], cwd=npm_dir, capture_output=True, check=True)
            subprocess.run(
                ["npm", "install", "promptfoo", "--no-audit", "--no-fund"],
                cwd=npm_dir,
                capture_output=True,
                check=True,
            )
            modules = npm_dir / "node_modules"
            manifest = json.loads(
                (modules / "promptfoo" / "package.json").read_text(encoding="utf-8")
            )
            packages = sum(
                1
                for _ in modules.rglob("package.json")
                if _.parent.parent.name in ("node_modules",) or _.parent.parent.name.startswith("@")
            )
            rows["promptfoo"] = {
                "version": manifest["version"],
                "channel": "npm",
                "packages": packages,
                "megabytes": _mb(modules),
            }
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {
        "recorded": _recorded(),
        "source": "measured: uv pip install into a throwaway venv per package, npm install into a throwaway directory",
        "uv": subprocess.run(["uv", "--version"], capture_output=True, text=True).stdout.strip(),
        "packages": rows,
    }


# ---------------------------------------------------------------------------
# pool
# ---------------------------------------------------------------------------

TERMS = {
    "mlflow": re.compile(r"mlflow", re.IGNORECASE),
    "wandb": re.compile(r"\bwandb\b|weights ?& ?biases|weights and biases", re.IGNORECASE),
    "promptfoo": re.compile(r"promptfoo", re.IGNORECASE),
}
CODE_SUFFIXES = {".py", ".ts", ".js", ".yaml", ".yml", ".toml", ".sh", ".txt", ".cfg"}
REGISTRY_OPS = re.compile(
    r"\.use_artifact\(|wandb\.Api\(\)\.artifact\(|mlflow\.register_model\("
    r"|\.set_registered_model_alias\(|\.get_artifact_version\("
)
"""Calls that read or write a registry. Named by their receivers, because a bare
``.artifact(`` also matches an evaluator object's method in one audited repository."""


def pool(directory: pathlib.Path) -> dict[str, Any]:
    repos: dict[str, Any] = {}
    operations: list[dict[str, str]] = []
    for repo in sorted(p for p in directory.iterdir() if (p / ".git").exists()):
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
        ).stdout.strip()
        counts: dict[str, int] = {}
        for path in repo.rglob("*"):
            if not path.is_file() or ".git" in path.parts or "translations" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            community = any(
                "community" in part.lower() or "contrib" in part.lower()
                for part in path.relative_to(repo).parts
            )
            code_text = text
            kind = "code" if path.suffix in CODE_SUFFIXES else "prose"
            if path.suffix == ".ipynb":
                try:
                    cells = json.loads(text).get("cells", [])
                    code_text = "".join(
                        "".join(c.get("source", "")) for c in cells if c.get("cell_type") == "code"
                    )
                    kind = "code"
                except ValueError:
                    kind = "prose"
            for term, rx in TERMS.items():
                if not rx.search(text):
                    continue
                label = kind if (kind == "prose" or rx.search(code_text)) else "prose"
                key = f"{term}:{label}:{'community' if community else 'first-party'}"
                counts[key] = counts.get(key, 0) + 1
            if path.suffix in (".py", ".ipynb") and REGISTRY_OPS.search(code_text):
                operations.append(
                    {
                        "repo": repo.name.replace("_", "/", 1),
                        "path": str(path.relative_to(repo)),
                        "community": str(community).lower(),
                    }
                )
        repos[repo.name.replace("_", "/", 1)] = {
            "commit": commit,
            "files": dict(sorted(counts.items())),
        }
    by_term = {
        term: sorted(
            name
            for name, row in repos.items()
            if any(k.startswith(f"{term}:") for k in row["files"])
        )
        for term in TERMS
    }
    return {
        "recorded": _recorded(),
        "source": "measured: a shallow clone of each audited repository, text files only, translations excluded",
        "method": {
            "terms": {k: v.pattern for k, v in TERMS.items()},
            "code_suffixes": sorted(CODE_SUFFIXES),
            "notebooks": "code when the term appears in a code cell",
            "community": "any path segment containing 'community' or 'contrib'",
            "registry_operations": REGISTRY_OPS.pattern,
        },
        "repositories": len(repos),
        "mentioned_in": {term: len(names) for term, names in by_term.items()},
        "repos": repos,
        "registry_operations": operations,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pool", type=pathlib.Path, help="directory of cloned audited repositories"
    )
    parser.add_argument("--skip-footprints", action="store_true")
    parser.add_argument("--skip-buckets", action="store_true")
    args = parser.parse_args()

    if not args.skip_buckets:
        data = buckets()
        (HERE / "buckets.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        print(
            f"buckets.json: {len(data['processes'])} processes, {data['workers']['workers_seen']} workers"
        )
    if not args.skip_footprints:
        data = footprints()
        (HERE / "footprints.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        print(f"footprints.json: {', '.join(data['packages'])}")
    if args.pool:
        data = pool(args.pool)
        (HERE / "pool.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        print(
            f"pool.json: {data['repositories']} repositories, mentioned in {data['mentioned_in']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
