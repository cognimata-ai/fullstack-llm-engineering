"""Layered configuration.

Precedence, highest first: explicit keyword arguments to :func:`fsllm.llm_call`,
then environment variables, then ``.env``, then the defaults here. Nested
settings use ``__`` as the delimiter, so the local model is
``FSLLM_LOCAL__MODEL`` and the budget is ``FSLLM_BUDGET__LIMIT_USD``.

**One variable selects the path.** ``FSLLM_PATH=local`` runs everything against
Ollama for free; ``FSLLM_PATH=frontier`` runs the identical code against Claude;
``FSLLM_PATH=fake`` runs it against a deterministic offline provider with no
network and no key, which is how CI runs. Every exercise in the curriculum must
work under all three, and nothing below this line may require an API key to
import.

Adapted in shape from ``jamwithai/production-agentic-rag-course`` (MIT) --
``src/config.py`` -- which is where the ``env_nested_delimiter`` layering comes
from. The path selector, the retry and budget blocks, and the capability gating
are ours.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Path(StrEnum):
    """The dual-path selector, plus the offline third rail that keeps CI keyless."""

    LOCAL = "local"
    FRONTIER = "frontier"
    FAKE = "fake"


class LocalSettings(BaseModel):
    """The free path: Ollama, or any OpenAI-compatible local server.

    ``base_url`` keeps the ``/v1`` suffix because that is Ollama's
    OpenAI-compatible surface; its native API lives at ``/api`` and speaks a
    different wire format.
    """

    base_url: str = "http://localhost:11434/v1"
    model: str = "llama3.2:1b"
    api_key: str = "ollama"  # Ollama ignores it; the OpenAI client insists on one.
    timeout_s: float = 120.0
    num_ctx: int | None = None
    """Override the model's context window. Part 05 sets this small on purpose."""


class FrontierSettings(BaseModel):
    """The paid path: the Anthropic Messages API."""

    model: str = "claude-opus-5"
    max_tokens: int = 4096
    api_key: SecretStr | None = None
    """Falls back to the SDK's own resolution (``ANTHROPIC_API_KEY``, then an
    ``ant auth login`` profile) when unset. Leave it unset in normal use."""
    timeout_s: float = 120.0
    effort: str | None = "medium"
    """``output_config.effort``. The curriculum makes many small calls, so the
    API default of ``high`` is wasteful here; raise it for genuinely hard work."""
    adaptive_thinking: bool = True
    """Send ``thinking={"type": "adaptive"}`` where the model supports it."""
    server_fallbacks: bool = True
    """Rescue a policy refusal by re-running on a fallback model server-side.
    Only sent to models that accept it."""

    @field_validator("effort")
    @classmethod
    def _known_effort(cls, v: str | None) -> str | None:
        allowed = {"low", "medium", "high", "xhigh", "max"}
        if v is not None and v not in allowed:
            raise ValueError(f"effort must be one of {sorted(allowed)}, got {v!r}")
        return v


class RetrySettings(BaseModel):
    """Defaults for the ladder in :mod:`fsllm.retry`."""

    max_attempts: int = Field(default=4, ge=1)
    base_delay_s: float = Field(default=0.5, ge=0)
    max_delay_s: float = Field(default=30.0, ge=0)
    multiplier: float = Field(default=2.0, ge=1)
    jitter: str = "full"
    respect_retry_after: bool = True
    max_retry_after_s: float = 60.0

    @field_validator("jitter")
    @classmethod
    def _known_jitter(cls, v: str) -> str:
        if v not in {"full", "equal", "none"}:
            raise ValueError("jitter must be 'full', 'equal' or 'none'")
        return v


class BudgetSettings(BaseModel):
    """Session spending cap. ``None`` means no gate, only a ledger."""

    limit_usd: float | None = None


class Settings(BaseSettings):
    """Everything the harness reads from the environment."""

    model_config = SettingsConfigDict(
        env_prefix="FSLLM_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    path: Path = Path.LOCAL
    """``FSLLM_PATH``. The one variable that moves the whole curriculum between
    free and paid compute."""

    local: LocalSettings = Field(default_factory=LocalSettings)
    frontier: FrontierSettings = Field(default_factory=FrontierSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)

    @property
    def model(self) -> str:
        """The model the current path will use."""
        if self.path is Path.FRONTIER:
            return self.frontier.model
        if self.path is Path.LOCAL:
            return self.local.model
        return "fake-echo"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once.

    Call :func:`reload_settings` after mutating the environment -- tests and
    notebooks do this constantly, so it is a supported move rather than a hack.
    """
    return Settings()


def reload_settings() -> Settings:
    """Drop the cache and re-read the environment.

    Also resets the process cost meter, so a new ``FSLLM_BUDGET__LIMIT_USD``
    takes effect rather than being masked by a meter built under the old value.
    """
    from fsllm.meter import reset_session_meter

    get_settings.cache_clear()
    reset_session_meter()
    return get_settings()
