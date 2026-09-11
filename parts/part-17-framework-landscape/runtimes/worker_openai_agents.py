"""The board worker on the OpenAI Agents SDK.

    uv run --with openai-agents==0.22.2 python worker_openai_agents.py

Adapted from `Shubhamsaboo/awesome-llm-apps`
`ai_agent_framework_crash_course/openai_sdk_crash_course/` (MIT). What we took
is the shape -- `Agent(name=, instructions=, tools=)` then `Runner.run` -- and
what we changed is that the source's agents have **no tools at all**: its
handoffs lesson builds three agents whose only capability is to speak, so
nothing there exercises the tool path this part measures.

Two measured facts:

* `@function_tool` is one of three derivations here that loses nothing: it keeps
  every parameter description, closes the schema and asks for strict mode.
* A tool failure comes back as data the model can read, which is right. But a
  **validation** failure comes back as `"Invalid JSON input for tool
  plan_steps"` and does not name the argument, so the model is told that
  something was wrong and not what. Pass your own `failure_error_function` if
  you want the model to be able to fix the call.

Free path: `AsyncOpenAI(base_url=...)` plus `set_default_openai_client`, or
`OpenAIChatCompletionsModel` per agent. Any OpenAI-compatible server works.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from _shared import GOAL, INSTRUCTIONS, complete_task_body, plan_steps_body, report, seed
from _shared import show_todos_body as _show
from agents import Agent, Runner, function_tool, set_default_openai_client
from openai import AsyncOpenAI


@function_tool
def show_todos() -> list[dict[str, Any]]:
    """List every todo on the board, goals and steps, oldest first.

    Returns:
        One dict per todo.
    """
    return _show()


@function_tool
def plan_steps(goal_id: int, steps: list[str]) -> dict[str, Any]:
    """Break a goal into an ordered checklist of steps on the board.

    Args:
        goal_id: The id of the goal to break down.
        steps: Short descriptions of the steps to take, in order.

    Returns:
        The goal id and the ids of the steps created.
    """
    return plan_steps_body(goal_id, steps)


@function_tool
def complete_task(task_id: int, result: str) -> dict[str, Any]:
    """Mark a todo done and record a short summary of what was accomplished.

    Args:
        task_id: The id of the todo to mark done.
        result: A short summary of what was accomplished.

    Returns:
        The task id and its new status.
    """
    return complete_task_body(task_id, result)


async def main() -> None:
    goal_id = seed()
    set_default_openai_client(
        AsyncOpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ.get("OPENAI_API_KEY", "not-needed-for-a-local-server"),
        )
    )
    worker = Agent(
        name="Board Worker",
        instructions=INSTRUCTIONS,
        model=os.environ.get("WORKER_MODEL", "gpt-5.4-mini"),
        tools=[show_todos, plan_steps, complete_task],
    )
    # The bound is on the runner and it counts turns.
    result = await Runner.run(worker, f"{GOAL} The goal id is {goal_id}.", max_turns=8)
    report(goal_id)
    usage = result.context_wrapper.usage
    print(f"\nturns=<not reported> tokens={usage.total_tokens} requests={usage.requests}")
    print(f"answer: {result.final_output}")


if __name__ == "__main__":
    asyncio.run(main())
