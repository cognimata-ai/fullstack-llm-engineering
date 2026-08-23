"""Provider adapters.

Imports are lazy on purpose. ``import fsllm`` must work with neither the
``openai`` nor the ``anthropic`` package installed, so a learner on the free
path never installs an SDK for a service they are not calling, and CI on the
fake path installs neither.
"""

from __future__ import annotations

from fsllm.config import Path, Settings
from fsllm.errors import ConfigError
from fsllm.providers.base import Provider

__all__ = ["Provider", "get_provider"]


def get_provider(settings: Settings) -> Provider:
    """Build the adapter for the configured path.

    Raises:
        ConfigError: The path's SDK is not installed.
    """
    if settings.path is Path.FAKE:
        from fsllm.providers.fake import FakeProvider

        return FakeProvider()

    if settings.path is Path.LOCAL:
        try:
            from fsllm.providers.ollama import OllamaProvider
        except ImportError as exc:  # pragma: no cover - exercised by hand
            raise ConfigError(
                "the local path needs the OpenAI client: `uv sync --extra local`"
            ) from exc
        return OllamaProvider(
            base_url=settings.local.base_url,
            api_key=settings.local.api_key,
            timeout_s=settings.local.timeout_s,
            num_ctx=settings.local.num_ctx,
        )

    try:
        from fsllm.providers.frontier import AnthropicProvider
    except ImportError as exc:  # pragma: no cover - exercised by hand
        raise ConfigError(
            "the frontier path needs the Anthropic SDK: `uv sync --extra frontier`"
        ) from exc
    key = settings.frontier.api_key
    return AnthropicProvider(
        api_key=key.get_secret_value() if key is not None else None,
        timeout_s=settings.frontier.timeout_s,
        effort=settings.frontier.effort,
        adaptive_thinking=settings.frontier.adaptive_thinking,
        server_fallbacks=settings.frontier.server_fallbacks,
    )
