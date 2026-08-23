"""The frontier adapter's guard rails, exercised without a network.

Every assertion here fires *before* an HTTP request is made, which is the point:
a parameter the API rejects should be refused locally with an explanation, not
discovered as a 400 in production.
"""

from __future__ import annotations

import pytest

from fsllm.errors import ConfigError
from fsllm.providers.base import Provider
from fsllm.providers.frontier import AnthropicProvider
from fsllm.types import Message

DUMMY_KEY = "test-key-not-real"


@pytest.fixture
def provider() -> AnthropicProvider:
    return AnthropicProvider(api_key=DUMMY_KEY)


def _complete(provider: AnthropicProvider, **kwargs: object):
    return provider.complete(
        [Message("user", "hi")],
        model=kwargs.pop("model", "claude-opus-5"),  # type: ignore[arg-type]
        max_tokens=64,
        **kwargs,  # type: ignore[arg-type]
    )


def test_satisfies_the_provider_protocol(provider: AnthropicProvider) -> None:
    assert isinstance(provider, Provider)


class TestSamplingIsRemoved:
    """`temperature` returns a 400 on current models. Catch it here, not there."""

    @pytest.mark.parametrize(
        "model", ["claude-opus-5", "claude-sonnet-5", "claude-opus-4-7", "claude-fable-5"]
    )
    def test_temperature_is_refused_with_an_explanation(
        self, provider: AnthropicProvider, model: str
    ) -> None:
        with pytest.raises(ConfigError, match="temperature"):
            _complete(provider, model=model, temperature=0.7)

    def test_the_message_names_the_replacement(self, provider: AnthropicProvider) -> None:
        with pytest.raises(ConfigError, match="EFFORT"):
            _complete(provider, temperature=0.0)

    def test_temperature_zero_is_still_a_temperature(self, provider: AnthropicProvider) -> None:
        """0.0 is falsy; a truthiness check here would let it through to a 400."""
        with pytest.raises(ConfigError):
            _complete(provider, temperature=0.0)


class TestOtherGuards:
    def test_seed_is_refused(self, provider: AnthropicProvider) -> None:
        with pytest.raises(ConfigError, match="seed"):
            _complete(provider, seed=42)

    def test_unknown_model_refuses_rather_than_guessing_a_price(
        self, provider: AnthropicProvider
    ) -> None:
        with pytest.raises(ConfigError, match="unknown frontier model"):
            _complete(provider, model="claude-imaginary-9")

    def test_missing_credentials_are_explained_not_dumped(self) -> None:
        """The SDK raises a bare TypeError about headers. Say what is wrong instead."""
        keyless = AnthropicProvider()
        with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
            keyless.complete([Message("user", "hi")], model="claude-opus-5", max_tokens=8)

    def test_a_system_only_conversation_is_refused(self, provider: AnthropicProvider) -> None:
        with pytest.raises(ConfigError, match="non-system turn"):
            provider.complete([Message("system", "be terse")], model="claude-opus-5", max_tokens=8)
