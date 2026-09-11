"""A tiny SQLite todo board: the shared substrate every worker in this part uses.

A worker is handed one goal. To reach it, it writes its own step todos under
that goal, ticks each one off as it finishes, and closes the goal once the steps
are done. One file, one table, no server -- so the same board backs the worker
written against our own loop and the five written against frameworks, and any
difference between two runs is a difference between two runtimes.

Adapted from ``ed-donner/agents`` ``5_agent_frameworks/2_strands_pydantic/board.py``
(MIT). Three changes, all recorded in ``REFERENCES.md``:

* **No ``rich``.** :func:`show_board` prints plain text, because nothing in this
  repository may require a dependency to display a result.
* **The path is a parameter with a default, not module state read at import.**
  The original picks its file from ``BOARD_PATH`` when ``board`` is first
  imported, which is why both of its workers have to set the environment
  variable *above* their import block, with a comment explaining why. That is a
  real constraint of a shared-process design and it is the kind of thing a port
  has to reproduce; here each worker is handed its own board, so it does not
  arise.
* **``reset_board`` creates the parent directory**, so a temporary path works.

The tool functions themselves live in :mod:`fsllm.ports` as ``PROBE_TOOLS``,
because they are the *stimulus* for this part's measurements and have to be
identical everywhere they appear.
"""

from __future__ import annotations

import pathlib
import sqlite3
import tempfile
from typing import Any

DEFAULT_BOARD = pathlib.Path(tempfile.gettempdir()) / "fsllm-part17" / "board.sqlite"


def _connect(path: pathlib.Path = DEFAULT_BOARD) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def reset_board(path: pathlib.Path = DEFAULT_BOARD) -> None:
    """Create a fresh, empty board, dropping anything already there."""
    with _connect(path) as conn:
        conn.execute("DROP TABLE IF EXISTS todos")
        conn.execute(
            """CREATE TABLE todos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                parent_id INTEGER,
                task TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                result TEXT NOT NULL DEFAULT ''
            )"""
        )


def add_goal(task: str, path: pathlib.Path = DEFAULT_BOARD) -> int:
    """Add a top-level goal to the board and return its id."""
    with _connect(path) as conn:
        cursor = conn.execute("INSERT INTO todos (task) VALUES (?)", (task,))
        return int(cursor.lastrowid or 0)


def add_step(goal_id: int, task: str, path: pathlib.Path = DEFAULT_BOARD) -> int:
    """Add a step under a goal and return its id."""
    with _connect(path) as conn:
        cursor = conn.execute("INSERT INTO todos (parent_id, task) VALUES (?, ?)", (goal_id, task))
        return int(cursor.lastrowid or 0)


def list_todos(path: pathlib.Path = DEFAULT_BOARD) -> list[dict[str, Any]]:
    """Return every todo on the board, goals and steps, oldest first."""
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT id, parent_id, task, status, result FROM todos ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]


def claim_todo(task_id: int, path: pathlib.Path = DEFAULT_BOARD) -> None:
    """Mark a todo in progress, so a worker can show it has picked it up."""
    with _connect(path) as conn:
        conn.execute("UPDATE todos SET status = 'in_progress' WHERE id = ?", (task_id,))


def complete_todo(task_id: int, result: str, path: pathlib.Path = DEFAULT_BOARD) -> None:
    """Mark a todo done and record its result."""
    with _connect(path) as conn:
        conn.execute("UPDATE todos SET status = 'done', result = ? WHERE id = ?", (result, task_id))


def show_board(path: pathlib.Path = DEFAULT_BOARD) -> str:
    """The board as plain text: each goal with its steps indented beneath."""
    todos = list_todos(path)
    lines: list[str] = []
    for goal in [t for t in todos if t["parent_id"] is None]:
        lines.append(_format(goal, "Goal", ""))
        lines.extend(
            _format(step, "Step", "  ") for step in todos if step["parent_id"] == goal["id"]
        )
    return "\n".join(lines)


def _format(todo: dict[str, Any], kind: str, indent: str) -> str:
    mark = {"done": "x", "in_progress": ">"}.get(str(todo["status"]), " ")
    line = f"{indent}[{mark}] {kind} #{todo['id']}: {todo['task']}"
    return f"{line}  -- {todo['result']}" if todo["result"] else line
