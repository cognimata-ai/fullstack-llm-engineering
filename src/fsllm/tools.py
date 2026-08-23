"""Tool definitions, in one shape, encoded per provider.

A tool is a name, a sentence explaining when to reach for it, and a JSON Schema
for its arguments. Both providers agree on that much and on nothing else:

* **OpenAI-compatible** (Ollama, llama.cpp, vLLM) nests it as
  ``{"type": "function", "function": {"name", "description", "parameters"}}``
  and returns the chosen arguments as a **JSON string**.
* **Anthropic** takes ``{"name", "description", "input_schema"}`` at the top
  level, accepts ``strict`` alongside them, and returns the arguments already
  decoded.

Authoring against either one directly means rewriting every tool when the path
changes, which is the substitution tax Part 01 refused to pay. So tools are
written once as :class:`ToolSpec` and encoded on the way out.

    >>> weather = ToolSpec(
    ...     name="get_forecast",
    ...     description="Use for a weather forecast in a named city.",
    ...     parameters={
    ...         "type": "object",
    ...         "properties": {"city": {"type": "string"}},
    ...         "required": ["city"],
    ...     },
    ... )
    >>> weather.to_anthropic()["input_schema"]["additionalProperties"]
    False
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from fsllm.errors import ConfigError

ToolChoice = str
"""``"auto"``, ``"none"``, ``"required"``/``"any"``, or a tool name."""


def harden(schema: dict[str, Any]) -> dict[str, Any]:
    """Return ``schema`` with the two properties strict mode requires.

    ``additionalProperties: false`` and an explicit ``required`` list are what
    let a provider *guarantee* the arguments validate rather than merely hope.
    Pydantic's ``model_json_schema()`` emits neither by default, and a schema
    without them is silently downgraded from a contract to a suggestion.

    Applied recursively to nested objects, because a nested object with open
    properties reopens the hole the top level just closed.
    """
    if schema.get("type") != "object":
        return schema
    out = dict(schema)
    properties: dict[str, Any] = {
        key: harden(value) if isinstance(value, dict) else value
        for key, value in out.get("properties", {}).items()
    }
    out["properties"] = properties
    out.setdefault("required", sorted(properties))
    out["additionalProperties"] = False
    for key in ("$defs", "definitions"):
        if key in out:
            out[key] = {
                name: harden(sub) if isinstance(sub, dict) else sub
                for name, sub in out[key].items()
            }
    return out


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One tool, in the form you author it.

    Attributes:
        name: What the model calls. Snake case, no spaces.
        description: **When to use it, and when not to.** This is the field that
            decides whether a weak model picks the right tool, and the field
            everyone writes in three words. Part 04's exercise grades it.
        parameters: JSON Schema for the arguments, as an ``object`` schema.
        strict: Ask the provider to guarantee the arguments validate. Requires a
            closed schema, which :meth:`to_anthropic` enforces by hardening.
    """

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    strict: bool = True

    def __post_init__(self) -> None:
        if not self.name or " " in self.name:
            raise ConfigError(f"tool name {self.name!r} must be a non-empty identifier")
        if self.parameters.get("type") != "object":
            raise ConfigError(
                f"tool {self.name!r}: `parameters` must be a JSON Schema object, "
                f"got type={self.parameters.get('type')!r}. Both providers require "
                "the top level of a tool's arguments to be an object."
            )

    @classmethod
    def from_model(
        cls, name: str, description: str, model: Any, *, strict: bool = True
    ) -> ToolSpec:
        """Build a spec from a Pydantic model of the arguments.

        The model is the single definition of the shape: the provider gets its
        JSON Schema, and the same class validates whatever comes back. Writing
        the schema twice is how the two drift.
        """
        schema = model.model_json_schema()
        schema.pop("title", None)
        return cls(name=name, description=description, parameters=schema, strict=strict)

    def to_openai(self) -> dict[str, Any]:
        """The OpenAI-compatible encoding, used by Ollama and friends."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": harden(self.parameters) if self.strict else self.parameters,
            },
        }

    def to_anthropic(self) -> dict[str, Any]:
        """The Anthropic Messages API encoding.

        ``strict`` is sent alongside the schema rather than inside it, and it is
        only honoured on a closed schema -- hence :func:`harden`.
        """
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": harden(self.parameters) if self.strict else self.parameters,
        }
        if self.strict:
            out["strict"] = True
        return out


def encode_tools(tools: Sequence[ToolSpec], *, wire: str) -> list[dict[str, Any]]:
    """Encode a tool list for ``"openai"`` or ``"anthropic"``."""
    if wire == "openai":
        return [t.to_openai() for t in tools]
    if wire == "anthropic":
        return [t.to_anthropic() for t in tools]
    raise ConfigError(f"unknown tool wire format {wire!r}")


def encode_tool_choice(choice: ToolChoice | None, *, wire: str, tools: Sequence[ToolSpec]) -> Any:
    """Translate a tool-choice into the provider's spelling.

    The vocabularies overlap without matching: OpenAI says ``"required"`` where
    Anthropic says ``{"type": "any"}``, and naming a specific tool is a bare
    string on one side and an object on the other.
    """
    if choice is None:
        return None
    names = {t.name for t in tools}
    if wire == "openai":
        if choice in {"auto", "none"}:
            return choice
        if choice in {"required", "any"}:
            return "required"
        if choice in names:
            return {"type": "function", "function": {"name": choice}}
    elif wire == "anthropic":
        if choice == "auto":
            return {"type": "auto"}
        if choice == "none":
            return {"type": "none"}
        if choice in {"required", "any"}:
            return {"type": "any"}
        if choice in names:
            return {"type": "tool", "name": choice}
    else:
        raise ConfigError(f"unknown tool wire format {wire!r}")
    raise ConfigError(
        f"tool_choice {choice!r} is neither a mode (auto|none|required) nor one "
        f"of the tools passed ({', '.join(sorted(names)) or 'none'})"
    )


def decode_arguments(raw: str | dict[str, Any] | None) -> tuple[dict[str, Any], str | None]:
    """Normalise a provider's arguments payload into ``(decoded, unparsed_text)``.

    OpenAI-compatible servers send a JSON *string*, and a weak model sends a
    string that is not always JSON. Returning the unparsed text rather than
    raising keeps the failure describable: :mod:`fsllm.structured` puts it in a
    repair prompt, which is the only thing that has ever fixed it.
    """
    if raw is None:
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        return {}, raw
    if not isinstance(decoded, dict):
        return {}, raw
    return decoded, None
