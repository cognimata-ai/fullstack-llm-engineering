"""Exercise 01 — preflight checks. Edit this file.

Everything here is injectable on purpose: the grader runs with no network, no
subprocesses and no access to your real environment, so every check takes its
facts as arguments rather than reaching for them.

Run `make grade PART=part-01-foundations` to see how you are doing.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# --- provided ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Check:
    """One preflight result.

    Attributes:
        name: Short label, shown in the report.
        ok: Whether the check passed.
        detail: One line explaining the result -- and, when it failed, what to
            do about it. A check that says "FAIL" and nothing else has told the
            reader only that they have a problem.
        required: A failed required check stops the run. A failed advisory check
            prints a warning and lets it continue.
    """

    name: str
    ok: bool
    detail: str
    required: bool = True


def format_report(checks: list[Check]) -> str:
    """Render checks as aligned lines. Provided -- you do not need to change it."""
    width = max((len(c.name) for c in checks), default=0)
    lines = []
    for check in checks:
        if check.ok:
            mark = "ok  "
        elif check.required:
            mark = "FAIL"
        else:
            mark = "warn"
        lines.append(f"[{mark}] {check.name.ljust(width)}  {check.detail}")
    return "\n".join(lines)


# --- your work --------------------------------------------------------------


def check_python(
    minimum: tuple[int, int] = (3, 12), actual: tuple[int, int] | None = None
) -> Check:
    """Is the interpreter new enough?

    Args:
        minimum: The lowest acceptable ``(major, minor)``.
        actual: The version to test. Defaults to the running interpreter.

    Returns:
        A required :class:`Check` named ``"python"``. The detail should name the
        version found and, on failure, the version needed.
    """
    raise NotImplementedError


def check_tool(name: str, which: Callable[[str], str | None] = shutil.which) -> Check:
    """Is an executable on the PATH?

    Args:
        name: Executable to look for, e.g. ``"uv"`` or ``"git"``.
        which: Injected lookup. Defaults to :func:`shutil.which`.

    Returns:
        A required :class:`Check` named after the tool. On success the detail
        should include where it was found.
    """
    raise NotImplementedError


def check_env_present(repo_root: Path) -> Check:
    """Does ``.env`` exist?

    Advisory, not required: the ``fake`` path needs no configuration at all, and
    a preflight that refuses to pass without a ``.env`` would block the one path
    that always works.

    Returns:
        An advisory :class:`Check` named ``"env-file"``.
    """
    raise NotImplementedError


def check_env_ignored(repo_root: Path) -> Check:
    """Is ``.env`` safe from being committed?

    The only check here whose failure cannot be undone. See the README for the
    four cases and for the ``.env.example`` trap.

    Returns:
        A required :class:`Check` named ``"env-ignored"``.
    """
    raise NotImplementedError


def check_path_reachable(path: str, probe: Callable[[], tuple[bool, str]]) -> Check:
    """Does the configured path answer?

    Args:
        path: ``"local"``, ``"frontier"`` or ``"fake"`` -- used in the name and
            detail so the report says which path was tested.
        probe: Injected callable returning ``(ok, detail)``. It is the probe's
            job to reach the network, not this function's.

    Returns:
        A required :class:`Check` named ``"path"``.
    """
    raise NotImplementedError


def run_preflight(
    repo_root: Path,
    *,
    path: str,
    probe: Callable[[], tuple[bool, str]],
    which: Callable[[str], str | None] = shutil.which,
    python_version: tuple[int, int] | None = None,
) -> list[Check]:
    """Run every check, in a stable order.

    Order is part of the contract: interpreter, then tools (``uv``, then
    ``git``), then ``.env`` presence, then ``.env`` safety, then the path probe.
    A report whose lines move around between runs is hard to scan.
    """
    raise NotImplementedError


def exit_code(checks: list[Check]) -> int:
    """``1`` if any required check failed, otherwise ``0``.

    An advisory failure must not change the exit code.
    """
    raise NotImplementedError


# --- provided ---------------------------------------------------------------


def main() -> int:  # pragma: no cover - exercised by hand, not by the grader
    from fsllm.config import Path as FsllmPath
    from fsllm.config import get_settings

    settings = get_settings()
    repo_root = Path(__file__).resolve().parents[3]

    def probe() -> tuple[bool, str]:
        if settings.path is FsllmPath.FAKE:
            return True, "offline provider needs nothing"
        if settings.path is FsllmPath.FRONTIER:
            import os

            keyed = settings.frontier.api_key is not None or bool(
                os.environ.get("ANTHROPIC_API_KEY")
            )
            return keyed, "credentials found" if keyed else "no ANTHROPIC_API_KEY"
        import urllib.error
        import urllib.request

        root = settings.local.base_url.removesuffix("/v1").rstrip("/")
        try:
            with urllib.request.urlopen(f"{root}/api/version", timeout=3):
                return True, f"answered at {root}"
        except (urllib.error.URLError, OSError) as exc:
            return False, f"no answer at {root} ({exc}) -- try `make up`"

    checks = run_preflight(repo_root, path=settings.path.value, probe=probe)
    print(format_report(checks))
    code = exit_code(checks)
    print("\npreflight passed" if code == 0 else "\npreflight failed", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
