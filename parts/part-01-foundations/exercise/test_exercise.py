"""Grader for Exercise 01.

Offline and deterministic: no network, no subprocesses, no reading of the real
environment. Every fact a check needs is injected, which is why the check
signatures take ``which``, ``probe`` and ``actual`` rather than reaching for
them.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _which(found: dict[str, str]):
    """A stand-in for shutil.which backed by a dict."""
    return lambda name: found.get(name)


def _probe(ok: bool, detail: str = "detail"):
    return lambda: (ok, detail)


# --- check_python -----------------------------------------------------------


class TestCheckPython:
    def test_passes_on_the_minimum(self, pf) -> None:
        assert pf.check_python((3, 12), (3, 12)).ok

    def test_passes_above_the_minimum(self, pf) -> None:
        assert pf.check_python((3, 12), (3, 13)).ok
        assert pf.check_python((3, 12), (4, 0)).ok

    def test_fails_below_the_minimum(self, pf) -> None:
        assert not pf.check_python((3, 12), (3, 11)).ok

    def test_is_required(self, pf) -> None:
        assert pf.check_python((3, 12), (3, 11)).required

    def test_names_itself_python(self, pf) -> None:
        assert pf.check_python((3, 12), (3, 12)).name == "python"

    def test_failure_detail_names_what_is_needed(self, pf) -> None:
        """A check that says only FAIL has told the reader nothing actionable."""
        detail = pf.check_python((3, 12), (3, 9)).detail
        assert "3.12" in detail and "3.9" in detail

    def test_defaults_to_the_running_interpreter(self, pf) -> None:
        assert pf.check_python((3, 12)).ok


# --- check_tool -------------------------------------------------------------


class TestCheckTool:
    def test_passes_when_found(self, pf) -> None:
        check = pf.check_tool("uv", which=_which({"uv": "/usr/local/bin/uv"}))
        assert check.ok
        assert "/usr/local/bin/uv" in check.detail

    def test_fails_when_absent(self, pf) -> None:
        assert not pf.check_tool("git", which=_which({})).ok

    def test_is_named_after_the_tool(self, pf) -> None:
        assert pf.check_tool("git", which=_which({})).name == "git"

    def test_is_required(self, pf) -> None:
        assert pf.check_tool("git", which=_which({})).required


# --- check_env_present ------------------------------------------------------


class TestCheckEnvPresent:
    def test_passes_when_env_exists(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("FSLLM_PATH=fake\n")
        assert pf.check_env_present(repo).ok

    def test_fails_when_env_is_missing(self, pf, repo: Path) -> None:
        assert not pf.check_env_present(repo).ok

    def test_is_advisory_not_required(self, pf, repo: Path) -> None:
        """The fake path needs no .env; preflight must not block it."""
        assert pf.check_env_present(repo).required is False

    def test_is_named_env_file(self, pf, repo: Path) -> None:
        assert pf.check_env_present(repo).name == "env-file"


# --- check_env_ignored: the one that matters --------------------------------


class TestCheckEnvIgnored:
    def test_passes_when_there_is_no_env_to_protect(self, pf, repo: Path) -> None:
        (repo / ".gitignore").write_text("__pycache__/\n")
        assert pf.check_env_ignored(repo).ok

    def test_passes_when_env_is_listed(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        (repo / ".gitignore").write_text("__pycache__/\n.env\n")
        assert pf.check_env_ignored(repo).ok

    def test_fails_when_env_is_not_listed(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        (repo / ".gitignore").write_text("__pycache__/\n*.log\n")
        assert not pf.check_env_ignored(repo).ok

    def test_fails_when_there_is_no_gitignore_at_all(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        assert not pf.check_env_ignored(repo).ok

    def test_env_example_alone_does_not_protect_env(self, pf, repo: Path) -> None:
        """The substring trap: `".env" in text` is True here, and protects nothing."""
        (repo / ".env").write_text("k=v\n")
        (repo / ".gitignore").write_text("# config\n.env.example\n")
        assert not pf.check_env_ignored(repo).ok

    def test_tolerates_a_leading_slash(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        (repo / ".gitignore").write_text("/.env\n")
        assert pf.check_env_ignored(repo).ok

    def test_tolerates_whitespace_and_trailing_comments(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        (repo / ".gitignore").write_text("  .env   # secrets\n")
        assert pf.check_env_ignored(repo).ok

    def test_a_negation_does_not_count_as_protection(self, pf, repo: Path) -> None:
        """`!.env` un-ignores it. Reading it as a match would be exactly backwards."""
        (repo / ".env").write_text("k=v\n")
        (repo / ".gitignore").write_text("!.env\n")
        assert not pf.check_env_ignored(repo).ok

    def test_is_required(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        assert pf.check_env_ignored(repo).required

    def test_failure_says_rotation_is_the_fix(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        detail = pf.check_env_ignored(repo).detail.lower()
        assert "rotat" in detail or "gitignore" in detail

    def test_is_named_env_ignored(self, pf, repo: Path) -> None:
        assert pf.check_env_ignored(repo).name == "env-ignored"


# --- check_path_reachable ---------------------------------------------------


class TestCheckPathReachable:
    def test_follows_the_probe(self, pf) -> None:
        assert pf.check_path_reachable("local", _probe(True)).ok
        assert not pf.check_path_reachable("local", _probe(False)).ok

    def test_detail_names_the_path_and_the_probe_result(self, pf) -> None:
        detail = pf.check_path_reachable("frontier", _probe(False, "no key")).detail
        assert "frontier" in detail and "no key" in detail

    def test_is_required(self, pf) -> None:
        assert pf.check_path_reachable("local", _probe(False)).required

    def test_is_named_path(self, pf) -> None:
        assert pf.check_path_reachable("local", _probe(True)).name == "path"


# --- assembly ---------------------------------------------------------------


class TestRunPreflight:
    def _run(self, pf, repo: Path, *, ok_probe: bool = True):
        return pf.run_preflight(
            repo,
            path="fake",
            probe=_probe(ok_probe),
            which=_which({"uv": "/bin/uv", "git": "/bin/git"}),
            python_version=(3, 12),
        )

    def test_returns_every_check_in_a_stable_order(self, pf, repo: Path) -> None:
        names = [c.name for c in self._run(pf, repo)]
        assert names == ["python", "uv", "git", "env-file", "env-ignored", "path"]

    def test_order_does_not_move_between_runs(self, pf, repo: Path) -> None:
        assert [c.name for c in self._run(pf, repo)] == [c.name for c in self._run(pf, repo)]

    def test_passes_a_healthy_repository(self, pf, repo: Path) -> None:
        (repo / ".env").write_text("k=v\n")
        (repo / ".gitignore").write_text(".env\n")
        assert pf.exit_code(self._run(pf, repo)) == 0


class TestExitCode:
    def test_zero_when_everything_passes(self, pf) -> None:
        checks = [pf.Check("a", True, ""), pf.Check("b", True, "", required=False)]
        assert pf.exit_code(checks) == 0

    def test_one_when_a_required_check_fails(self, pf) -> None:
        assert pf.exit_code([pf.Check("a", False, "")]) == 1

    def test_advisory_failure_does_not_change_the_exit_code(self, pf) -> None:
        """A missing .env must not block someone working on the fake path."""
        checks = [pf.Check("a", True, ""), pf.Check("env-file", False, "", required=False)]
        assert pf.exit_code(checks) == 0

    def test_one_failed_required_check_is_enough(self, pf) -> None:
        checks = [
            pf.Check("a", True, ""),
            pf.Check("b", False, ""),
            pf.Check("c", True, ""),
        ]
        assert pf.exit_code(checks) == 1


# --- end to end -------------------------------------------------------------


def test_an_unignored_env_file_fails_the_whole_run(pf, repo: Path) -> None:
    """The scenario the exercise exists for."""
    (repo / ".env").write_text("ANTHROPIC_API_KEY=real-looking-value\n")
    (repo / ".gitignore").write_text(".env.example\n")
    checks = pf.run_preflight(
        repo,
        path="fake",
        probe=_probe(True),
        which=_which({"uv": "/bin/uv", "git": "/bin/git"}),
        python_version=(3, 12),
    )
    assert pf.exit_code(checks) == 1
    failed = [c.name for c in checks if not c.ok and c.required]
    assert failed == ["env-ignored"]


def test_report_marks_advisory_failures_differently(pf) -> None:
    report = pf.format_report(
        [pf.Check("hard", False, "x"), pf.Check("soft", False, "y", required=False)]
    )
    assert "FAIL" in report and "warn" in report


@pytest.mark.parametrize("name", ["check_python", "check_tool", "check_env_ignored", "exit_code"])
def test_nothing_is_left_unimplemented(pf, name: str) -> None:
    """A friendlier failure than NotImplementedError surfacing from ten tests."""
    import inspect

    source = inspect.getsource(getattr(pf, name))
    assert "NotImplementedError" not in source, f"{name} is still a stub"
