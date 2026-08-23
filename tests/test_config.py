"""One environment variable moves the whole curriculum between free and paid."""

from __future__ import annotations

import pytest

from fsllm.config import Path, Settings, reload_settings


class TestPathSelector:
    def test_defaults_to_the_free_path(self) -> None:
        assert Settings().path is Path.LOCAL

    @pytest.mark.parametrize("value", ["local", "frontier", "fake"])
    def test_one_variable_selects_the_path(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("FSLLM_PATH", value)
        assert reload_settings().path == Path(value)

    def test_an_unknown_path_is_rejected_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FSLLM_PATH", "gpu-cluster")
        with pytest.raises(ValueError):
            reload_settings()

    def test_model_property_follows_the_path(self) -> None:
        assert Settings(path=Path.LOCAL).model == "llama3.2:1b"
        assert Settings(path=Path.FRONTIER).model == "claude-opus-5"


class TestNestedEnvLayering:
    def test_double_underscore_reaches_nested_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FSLLM_LOCAL__MODEL", "qwen2.5:3b")
        monkeypatch.setenv("FSLLM_FRONTIER__MAX_TOKENS", "256")
        monkeypatch.setenv("FSLLM_BUDGET__LIMIT_USD", "2.50")
        settings = reload_settings()
        assert settings.local.model == "qwen2.5:3b"
        assert settings.frontier.max_tokens == 256
        assert settings.budget.limit_usd == 2.50

    def test_api_key_is_a_secret(self) -> None:
        settings = Settings(frontier={"api_key": "sk-ant-secret"})
        assert "sk-ant-secret" not in repr(settings)
        assert settings.frontier.api_key is not None
        assert settings.frontier.api_key.get_secret_value() == "sk-ant-secret"


class TestValidation:
    def test_effort_is_constrained(self) -> None:
        with pytest.raises(ValueError):
            Settings(frontier={"effort": "turbo"})
        assert Settings(frontier={"effort": "xhigh"}).frontier.effort == "xhigh"

    def test_jitter_is_constrained(self) -> None:
        with pytest.raises(ValueError):
            Settings(retry={"jitter": "gaussian"})

    def test_max_attempts_must_be_at_least_one(self) -> None:
        with pytest.raises(ValueError):
            Settings(retry={"max_attempts": 0})
