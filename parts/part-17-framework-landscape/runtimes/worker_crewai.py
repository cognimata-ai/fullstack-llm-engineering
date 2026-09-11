"""The board worker on CrewAI.

    uv run --with crewai==1.15.21 python worker_crewai.py

Named by `rohitg00/ai-engineering-from-scratch`
`phases/11-llm-engineering/17-agent-framework-tradeoffs/` (MIT) as one of the
four frameworks its matrix compares. The matrix is a picture of four hand-placed
bubbles on two unlabelled axes; this file is what happens when you actually run
the thing it describes.

Three measured facts:

* It **drops every parameter description** and pastes the whole raw docstring --
  summary, `Args:` block, source indentation, `Returns:` -- into the tool
  description. The information is not lost, it is relocated out of the field the
  provider renders beside each argument. Net effect on the prefix: 1,108
  characters against our 974, so relocating costs more than dropping saves.
* The schema is open: no `additionalProperties: false`, no strict mode.
* 134 wheels and **654 MB**, including an ONNX inference runtime, a vector
  database and a tokenizer, to express roles and tasks. That is thirteen times
  Part 16's LangGraph and it is the single biggest number in this part.

CrewAI wants a `Task` and a `Crew` rather than a bare agent, which is its
abstraction and the reason it is in the comparison: the same worker has to be
expressed as a role with a goal and a backstory.

Free path: `LLM(model="ollama/llama3.2", base_url="http://localhost:11434")`.
CrewAI reaches every provider through LiteLLM, so the model string carries the
provider prefix.
"""

from __future__ import annotations

import os
from typing import Any

from _shared import GOAL, INSTRUCTIONS, complete_task_body, plan_steps_body, report, seed
from _shared import show_todos_body as _show
from crewai import Agent, Crew, Process, Task
from crewai.llm import LLM
from crewai.tools import tool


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
    llm = LLM(
        model=os.environ.get("WORKER_MODEL", "gpt-5.4-mini"),
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    worker = Agent(
        role="Board Worker",
        goal="See the pending goal on the board through to done.",
        backstory=INSTRUCTIONS.strip(),
        tools=[show_todos, plan_steps, complete_task],
        llm=llm,
        # Iterations and wall clock. A stopwatch bounds how long you wait, not
        # what you spend.
        max_iter=8,
        max_execution_time=120,
        verbose=False,
    )
    job = Task(
        description=f"{GOAL} The goal id is {goal_id}.",
        expected_output="A one-line confirmation that the goal is closed.",
        agent=worker,
    )
    result = Crew(agents=[worker], tasks=[job], process=Process.sequential).kickoff()
    report(goal_id)
    print(f"\ntokens={result.token_usage}")
    print(f"answer: {result.raw}")


if __name__ == "__main__":
    main()
