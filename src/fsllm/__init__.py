"""The dual-path harness behind the Fullstack LLM Engineering curriculum.

Everything downstream imports from here:

    >>> from fsllm import llm_call, budget
    >>> with budget(0.25):                                  # doctest: +SKIP
    ...     answer = llm_call("Explain reciprocal rank fusion in one sentence.")

``FSLLM_PATH`` decides who serves the call -- ``local`` (Ollama, free),
``frontier`` (Claude, metered) or ``fake`` (offline, deterministic, keyless).
Nothing else changes.
"""

from __future__ import annotations

from fsllm.config import Path, Settings, get_settings, reload_settings
from fsllm.errors import (
    BudgetExceeded,
    ConfigError,
    FsllmError,
    PermanentError,
    ProviderError,
    RefusalError,
    RetryExhausted,
    TransientError,
)
from fsllm.harness import llm_call
from fsllm.meter import CallRecord, CostMeter, budget, reset_session_meter, session_meter
from fsllm.retry import RetryPolicy, retry_call
from fsllm.types import Completion, Message, Usage, assistant, system, user

__version__ = "0.1.0"

__all__ = [
    "BudgetExceeded",
    "CallRecord",
    "Completion",
    "ConfigError",
    "CostMeter",
    "FsllmError",
    "Message",
    "Path",
    "PermanentError",
    "ProviderError",
    "RefusalError",
    "RetryExhausted",
    "RetryPolicy",
    "Settings",
    "TransientError",
    "Usage",
    "__version__",
    "assistant",
    "budget",
    "get_settings",
    "llm_call",
    "reload_settings",
    "reset_session_meter",
    "retry_call",
    "session_meter",
    "system",
    "user",
]
