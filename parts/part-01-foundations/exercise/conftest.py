"""Selects which implementation the grader tests.

Defaults to ``starter`` -- the file you edit -- so `make grade` reports on your
work. CI sets ``FSLLM_EXERCISE_MODULE=solution`` to prove the reference answer
still passes its own grader, which is the only thing that stops an exercise
rotting into unsolvable.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

HERE = Path(__file__).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


@pytest.fixture(scope="session")
def pf() -> ModuleType:
    """The module under test."""
    return importlib.import_module(os.environ.get("FSLLM_EXERCISE_MODULE", "starter"))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """An empty stand-in repository. Tests add .env / .gitignore as they need."""
    return tmp_path
