"""The parts of the worker that must be identical in every port.

One goal string, one instruction string, one board, three tool bodies. If any of
these differed between two workers, a difference between two runs would be a
difference between two prompts and the comparison would be worthless -- the
mistake Part 07 avoided by freezing an eval set and Part 14 avoided by rendering
one authored behaviour per pattern.

What is deliberately **not** here is the tool *declaration*. Each port declares
its own, because how a runtime is told about a tool is the thing this part
measures. The bodies below are what they all call.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import board

BOARD = pathlib.Path(__file__).resolve().parent / "board.sqlite"

GOAL = "Plan this goal on the board, then carry the steps out and close it."

INSTRUCTIONS = """
You are a careful worker with a shared todo board.

Take the pending goal and see it through. Begin by laying out a short plan: the
handful of concrete steps the work itself breaks down into, added to the board
under the goal. Then carry them out, marking each step done as you finish it.
Once the steps are all done, close the goal.
"""


def show_todos_body() -> list[dict[str, Any]]:
    return board.list_todos(BOARD)


def plan_steps_body(goal_id: int, steps: list[str]) -> dict[str, Any]:
    return {
        "goal_id": goal_id,
        "step_ids": [board.add_step(goal_id, step, BOARD) for step in steps],
    }


def complete_task_body(task_id: int, result: str) -> dict[str, Any]:
    board.complete_todo(task_id, result, BOARD)
    return {"task_id": task_id, "status": "done"}


def seed() -> int:
    """Reset the board and add the one goal, claimed."""
    board.reset_board(BOARD)
    goal_id = board.add_goal(GOAL, BOARD)
    board.claim_todo(goal_id, BOARD)
    return goal_id


def report(goal_id: int) -> None:
    print(f"\nSeeded goal {goal_id}\n")
    print(board.show_board(BOARD))
