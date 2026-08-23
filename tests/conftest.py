from __future__ import annotations

import os
import pathlib

import pytest

from fsllm.config import Path, Settings, reload_settings


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """No test may read the developer's real .env, environment or API keys.

    Two separate leaks to close. Deleting the ``FSLLM_*`` variables handles the
    environment; ``chdir`` handles the file, because ``env_file=".env"`` resolves
    against the working directory and a developer with ``FSLLM_PATH=frontier``
    in their own ``.env`` would otherwise fail tests that are not theirs -- and
    would fail them differently in CI, which is the worst kind of flake.

    Tests that need a repository path should use ``pathlib.Path(__file__).parent``
    rather than a relative one.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for key in [k for k in os.environ if k.startswith("FSLLM_")]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    reload_settings()


@pytest.fixture
def fake_settings() -> Settings:
    """Settings pinned to the offline path with a fast, deterministic ladder."""
    return Settings(
        path=Path.FAKE,
        retry={"max_attempts": 3, "base_delay_s": 0.01, "jitter": "none"},
    )


class FakeClock:
    """Records sleeps instead of taking them."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)

    @property
    def total(self) -> float:
        return sum(self.slept)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
