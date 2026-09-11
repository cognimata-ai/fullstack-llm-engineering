"""The board worker on Pydantic AI.

    uv run --with pydantic-ai==2.42.0 python worker_pydantic_ai.py

Adapted from `ed-donner/agents`
`5_agent_frameworks/2_strands_pydantic/pydantic_worker.py` (MIT). The source
hands bare functions to `Agent(tools=[...])`, which is exactly right, and folds
each argument's meaning into a single summary line -- the same author writes the
same three tools with a full `Args:` block for Strands one file over. This port
gives both runtimes the *same* Google-style docstring, which is the whole
experiment.

Two measured facts:

* It loses nothing. Every parameter description survives, the schema is closed,
  and the summary is rewrapped into `<summary>`/`<returns>` XML rather than
  pasted -- deliberate structure for the model, not a leaked docstring. It is
  also the **dearest** prefix in the part: 1,281 characters for these three
  tools against 887 for the cheapest, paid on every step.
* It is the only third-party runtime here whose bound is a **budget**, and the
  only one that can check it *before* the request goes out. That is this
  repository's first invariant, arrived at independently.

Free path: `OpenAIChatModel` around an `OpenAIProvider(base_url=...)`, or keep
the `openai-chat:` prefix and set `OPENAI_BASE_URL` in the environment.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from _shared import GOAL, INSTRUCTIONS, complete_task_body, plan_steps_body, report, seed
from _shared import show_todos_body as _show
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits


def show_todos() -> list[dict[str, Any]]:
    """List every todo on the board, goals and steps, oldest first.

    Returns:
        One dict per todo.
    """
    return _show()


def plan_steps(goal_id: int, steps: list[str]) -> dict[str, Any]:
    """Break a goal into an ordered checklist of steps on the board.

    Args:
        goal_id: The id of the goal to break down.
        steps: Short descriptions of the steps to take, in order.

    Returns:
        The goal id and the ids of the steps created.
    """
    return plan_steps_body(goal_id, steps)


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
    model = OpenAIChatModel(
        os.environ.get("WORKER_MODEL", "gpt-5.4-mini"),
        provider=OpenAIProvider(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ.get("OPENAI_API_KEY", "not-needed-for-a-local-server"),
        ),
    )
    worker = Agent(model, instructions=INSTRUCTIONS, tools=[show_todos, plan_steps, complete_task])
    # A budget rather than a ceiling: requests, tokens and dollars, checked
    # before the request is sent when count_tokens_before_request is on.
    result = await worker.run(
        f"{GOAL} The goal id is {goal_id}.",
        usage_limits=UsageLimits(request_limit=8, total_tokens_limit=40_000),
    )
    report(goal_id)
    usage = result.usage()
    print(f"\nrequests={usage.requests} tokens={usage.total_tokens} tool_calls={usage.tool_calls}")
    print(f"answer: {result.output}")


if __name__ == "__main__":
    asyncio.run(main())
