"""The board worker on smolagents.

    uv run --with smolagents==1.26.0 python worker_smolagents.py

**Authored here.** The ToC records why: there is no current, runnable smolagents
code anywhere in the audited pool. `huggingface/smol-course`
`v1/8_agents/notebooks/agents.ipynb` is legacy and still on the deprecated
`HfApiModel`, `huggingface/agents-course` is prose with Colab links, and the one
CodeAct example in the pool is in a repository this repository may not adapt
from.

Two things to notice, both measured in ``../data/contracts.json``:

* ``@tool`` **refuses** a function whose docstring has no ``Args:`` section.
  Delete two lines below and this file stops at import with a
  ``DocstringParsingException``. That is the friendliest failure in the part.
* And then it does **not validate** what the model sends. The derived schema
  says ``goal_id`` is an integer; a string reaches the body unchanged. Guard
  inside the tool, or the first wrong argument becomes a Python exception
  somewhere in your own code.

Free path: ``InferenceClientModel`` against any Hugging Face endpoint, or
``OpenAIServerModel(api_base="http://localhost:11434/v1")`` for Ollama.
"""

from __future__ import annotations

import os
from typing import Any

from _shared import GOAL, INSTRUCTIONS, complete_task_body, plan_steps_body, report, seed
from _shared import show_todos_body as _show
from smolagents import OpenAIServerModel, ToolCallingAgent, tool


@tool
def show_todos() -> list[dict[str, Any]]:
    """List every todo on the board, goals and steps, oldest first.

    Returns:
        One dict per todo.
    """
    return _show()


@tool
def plan_steps(goal_id: int, steps: list[str]) -> dict[str, Any]:
    """Break a goal into an ordered checklist of steps on the board.

    Args:
        goal_id: The id of the goal to break down.
        steps: Short descriptions of the steps to take, in order.

    Returns:
        The goal id and the ids of the steps created.
    """
    if not isinstance(goal_id, int):  # smolagents publishes the type and does not enforce it
        raise TypeError(f"goal_id must be an integer, got {goal_id!r}")
    return plan_steps_body(goal_id, steps)


@tool
def complete_task(task_id: int, result: str) -> dict[str, Any]:
    """Mark a todo done and record a short summary of what was accomplished.

    Args:
        task_id: The id of the todo to mark done.
        result: A short summary of what was accomplished.

    Returns:
        The task id and its new status.
    """
    if not isinstance(task_id, int):
        raise TypeError(f"task_id must be an integer, got {task_id!r}")
    return complete_task_body(task_id, result)


def main() -> None:
    goal_id = seed()
    model = OpenAIServerModel(
        model_id=os.environ.get("WORKER_MODEL", "gpt-5.4-mini"),
        api_base=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.environ.get("OPENAI_API_KEY", "not-needed-for-a-local-server"),
    )
    agent = ToolCallingAgent(
        tools=[show_todos, plan_steps, complete_task],
        model=model,
        instructions=INSTRUCTIONS,
    )
    # The bound is on `run`, not on the constructor, and it counts steps.
    result = agent.run(f"{GOAL} The goal id is {goal_id}.", max_steps=8, return_full_result=True)
    report(goal_id)
    print(f"\nsteps={len(result.steps)} tokens={result.token_usage} stop=<not reported>")


if __name__ == "__main__":
    main()
