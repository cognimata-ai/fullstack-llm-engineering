"""The board worker on Strands.

    uv run --with 'strands-agents[openai]==1.55.1' python worker_strands.py

Adapted from `ed-donner/agents`
`5_agent_frameworks/2_strands_pydantic/strands_worker.py` (MIT). The source is
where the Google-style `Args:` block in this part's shared docstrings comes
from: Strands parses it, and the same author's Pydantic AI worker one file over
does not bother, which is the observation the whole part starts from.

Three measured facts:

* It keeps every parameter description **and** appends the raw `Returns:` block
  to the tool description. Leaking and dropping are independent; this is the
  row that proves it.
* Remove the `Args:` block and it does not complain -- it writes
  `"Parameter goal_id"` for you. A description that is present, useless, and
  passes every check for presence.
* It is one of two runtimes here that returns both a failed tool and a rejected
  argument as data the model can read, naming the argument. And its bound
  carries a `stop_reason` and leaves `agent.messages` reinvokable, so a breach
  returns the run rather than throwing the transcript away.

Free path: `OpenAIModel(client_args={"base_url": ..., "api_key": ...})`. With no
`base_url` it calls OpenAI directly; point it at `http://localhost:11434/v1`
for Ollama. Nothing else in this file changes.

**The extra is load-bearing.** Base `strands-agents` does not install `openai`,
so `strands.models.openai` raises `ModuleNotFoundError` at import and this file
does not run. It is the only one of the five ports that needs an extra, and it
was found by importing each port's module list against its own documented
install line rather than assuming. The footprint in `../data/footprint.json` is
measured with the extra, because measuring the base package and shipping a port
that needs more than the base package would make that column quietly wrong.
"""

from __future__ import annotations

import os
from typing import Any

from _shared import GOAL, INSTRUCTIONS, complete_task_body, plan_steps_body, report, seed
from _shared import show_todos_body as _show
from strands import Agent, tool
from strands.models.openai import OpenAIModel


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
    return complete_task_body(task_id, result)


def main() -> None:
    goal_id = seed()
    model = OpenAIModel(
        client_args={
            "api_key": os.environ.get("OPENAI_API_KEY", "not-needed-for-a-local-server"),
            "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        },
        model_id=os.environ.get("WORKER_MODEL", "gpt-5.4-mini"),
    )
    worker = Agent(
        model=model,
        system_prompt=INSTRUCTIONS,
        tools=[show_todos, plan_steps, complete_task],
    )
    # Caps are checked at the top of each loop iteration, so the request that
    # breached one has already been paid for. Counts turns and tokens.
    result: Any = worker(
        f"{GOAL} The goal id is {goal_id}.",
        limits={"turns": 8, "total_tokens": 40_000},
    )
    report(goal_id)
    print(f"\nstop={result.stop_reason} metrics={result.metrics.accumulated_usage}")


if __name__ == "__main__":
    main()
