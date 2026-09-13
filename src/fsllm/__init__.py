"""The dual-path harness behind the Fullstack LLM Engineering curriculum.

Everything downstream imports from here:

    >>> from fsllm import llm_call, budget
    >>> with budget(0.25):                                  # doctest: +SKIP
    ...     answer = llm_call("Explain reciprocal rank fusion in one sentence.")

``FSLLM_PATH`` decides who serves the call -- ``local`` (Ollama, free),
``frontier`` (Claude, metered) or ``fake`` (offline, deterministic, keyless).
Nothing else changes.

From Part 04, the same facade carries tools and schemas:

    >>> from fsllm import ToolSpec, call_structured
    >>> from pydantic import BaseModel
    >>> class Ticket(BaseModel):                            # doctest: +SKIP
    ...     summary: str
    ...     priority: int
    >>> call_structured("disk full on db-3", Ticket).value  # doctest: +SKIP
"""

from __future__ import annotations

from fsllm.caching import NO_CACHE, CachePolicy, CacheReport, break_even_calls
from fsllm.config import Path, Settings, get_settings, reload_settings
from fsllm.context import ContextPolicy, Fitted, fit, would_overflow
from fsllm.errors import (
    BudgetExceeded,
    ConfigError,
    FsllmError,
    PermanentError,
    ProviderError,
    RefusalError,
    RetryExhausted,
    StreamInterrupted,
    TransientError,
)
from fsllm.harness import llm_call
from fsllm.meter import CallRecord, CostMeter, budget, reset_session_meter, session_meter
from fsllm.retry import RetryPolicy, retry_call
from fsllm.structured import (
    DEFAULT_MAX_REPAIRS,
    SchemaViolation,
    Structured,
    call_structured,
    describe_errors,
    schema_of,
    validate_text,
    validate_tool_call,
)
from fsllm.tokens import TokenCount, calibrate, count_tokens, observed
from fsllm.tools import ToolSpec, harden
from fsllm.types import (
    Completion,
    Message,
    ToolCall,
    Usage,
    assistant,
    system,
    tool_result,
    user,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MAX_REPAIRS",
    "NO_CACHE",
    "BudgetExceeded",
    "CachePolicy",
    "CacheReport",
    "CallRecord",
    "Completion",
    "ConfigError",
    "ContextPolicy",
    "CostMeter",
    "Fitted",
    "FsllmError",
    "Message",
    "Path",
    "PermanentError",
    "ProviderError",
    "RefusalError",
    "RetryExhausted",
    "RetryPolicy",
    "SchemaViolation",
    "Settings",
    "StreamInterrupted",
    "Structured",
    "TokenCount",
    "ToolCall",
    "ToolSpec",
    "TransientError",
    "Usage",
    "__version__",
    "assistant",
    "break_even_calls",
    "budget",
    "calibrate",
    "call_structured",
    "count_tokens",
    "describe_errors",
    "fit",
    "get_settings",
    "harden",
    "llm_call",
    "observed",
    "reload_settings",
    "reset_session_meter",
    "retry_call",
    "schema_of",
    "session_meter",
    "system",
    "tool_result",
    "user",
    "validate_text",
    "validate_tool_call",
    "would_overflow",
]
