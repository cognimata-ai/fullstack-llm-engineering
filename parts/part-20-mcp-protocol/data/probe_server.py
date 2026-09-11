"""The three Part 17 probe tools, served by the reference MCP SDK.

Run by ``make_fixtures.py`` as a subprocess over real stdio, so what gets
recorded is what the SDK put on the wire rather than what introspecting its
objects suggests it would. Part 17's rule: a field list is not a surface.

The functions are :data:`fsllm.ports.PROBE_TOOLS` verbatim, docstrings and all,
because the stimulus has to be identical for a difference between two rows to
be a difference between two implementations.
"""

from typing import Any

try:  # mcp 2.x renamed FastMCP to MCPServer; 1.x has only the old name.
    from mcp.server.mcpserver import MCPServer as _Server
except ModuleNotFoundError:  # pragma: no cover - older SDK
    from mcp.server.fastmcp import FastMCP as _Server

mcp = _Server("probe")


@mcp.tool()
def show_todos() -> list[dict[str, Any]]:
    """List every todo on the board, goals and steps, oldest first.

    Returns:
        One dict per todo.
    """
    return []


@mcp.tool()
def plan_steps(goal_id: int, steps: list[str]) -> dict[str, Any]:
    """Break a goal into an ordered checklist of steps on the board.

    Args:
        goal_id: The id of the goal to break down.
        steps: Short descriptions of the steps to take, in order.

    Returns:
        The goal id and the ids of the steps created.
    """
    return {"goal_id": goal_id, "step_ids": list(range(len(steps)))}


@mcp.tool()
def complete_task(task_id: int, result: str) -> dict[str, Any]:
    """Mark a todo done and record a short summary of what was accomplished.

    Args:
        task_id: The id of the todo to mark done.
        result: A short summary of what was accomplished.

    Returns:
        The task id and its new status.
    """
    return {"task_id": task_id, "status": "done"}


if __name__ == "__main__":
    mcp.run()
