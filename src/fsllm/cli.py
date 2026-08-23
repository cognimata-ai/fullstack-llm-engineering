"""``fsllm`` command line: health, config, ask.

Deliberately thin. ``make health`` curls Ollama; this gives the same answer plus
the resolved configuration, which is what people actually need when a notebook
will not run.

Note that ``fsllm health`` reports on the path you have *configured*, not on
every path -- a green line for a service you are not using is noise.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from fsllm import __version__
from fsllm.config import Path, get_settings
from fsllm.errors import FsllmError


def _probe_ollama(base_url: str, timeout: float = 3.0) -> tuple[bool, str]:
    """Ask the local server for its version. Returns ``(ok, detail)``."""
    import urllib.error
    import urllib.request

    root = base_url.removesuffix("/v1").rstrip("/")
    try:
        with urllib.request.urlopen(f"{root}/api/version", timeout=timeout) as resp:
            payload: dict[str, Any] = json.loads(resp.read())
        return True, f"ollama {payload.get('version', '?')} at {root}"
    except urllib.error.URLError as exc:
        return False, f"no ollama at {root} ({exc.reason})"
    except Exception as exc:  # a health check must not itself crash
        return False, f"no ollama at {root} ({exc})"


def _cmd_health(_: argparse.Namespace) -> int:
    settings = get_settings()
    print(f"fsllm {__version__}   path={settings.path.value}   model={settings.model}")

    if settings.path is Path.LOCAL:
        ok, detail = _probe_ollama(settings.local.base_url)
        print(f"  [{'ok' if ok else 'FAIL'}] {detail}")
        if not ok:
            print("  hint: `make up` starts Ollama, or `FSLLM_PATH=fake` needs no server")
        return 0 if ok else 1

    if settings.path is Path.FRONTIER:
        import os

        keyed = settings.frontier.api_key is not None or bool(os.environ.get("ANTHROPIC_API_KEY"))
        print(
            f"  [{'ok' if keyed else 'FAIL'}] anthropic credentials {'found' if keyed else 'missing'}"
        )
        print(f"  [--] model {settings.frontier.model}, effort {settings.frontier.effort}")
        if not keyed:
            print("  hint: set ANTHROPIC_API_KEY in .env, or run `ant auth login`")
        return 0 if keyed else 1

    print("  [ok] fake path: offline, deterministic, no credentials needed")
    return 0


def _cmd_config(_: argparse.Namespace) -> int:
    settings = get_settings()
    print(settings.model_dump_json(indent=2))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from fsllm import llm_call, session_meter

    completion = llm_call(args.prompt, max_tokens=args.max_tokens)
    print(completion.text)
    print(f"\n-- {completion.summary()}", file=sys.stderr)
    print(f"-- session: {session_meter().summary()}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fsllm", description=__doc__)
    parser.add_argument("--version", action="version", version=f"fsllm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="probe the configured path").set_defaults(func=_cmd_health)
    sub.add_parser("config", help="print resolved settings as JSON").set_defaults(func=_cmd_config)

    ask = sub.add_parser("ask", help="one-shot prompt on the configured path")
    ask.add_argument("prompt")
    ask.add_argument("--max-tokens", type=int, default=512)
    ask.set_defaults(func=_cmd_ask)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FsllmError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
