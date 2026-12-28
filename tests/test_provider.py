from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.models import Classification, DependencyError
from app.provider import OpenAIProvider


def test_provider_sdk_calls() -> None:
    with patch("app.provider.OpenAI") as sdk:
        settings = Settings(
            openai_api_key=SecretStr("test"),
            embedding_size=2,
            openai_base_url="https://example.invalid/v1",
        )
        provider = OpenAIProvider(settings)
        assert sdk.call_args.kwargs["base_url"] == settings.openai_base_url
        create = sdk.return_value.chat.completions.create
        message = SimpleNamespace(content='{"route":"summary"}')
        create.return_value.choices = [SimpleNamespace(message=message)]
        assert provider.complete("Classify", {}, Classification).route == "summary"
        message.content = "invalid JSON"
        with pytest.raises(DependencyError):
            provider.complete("Classify", {}, Classification)
        embed = sdk.return_value.embeddings.create
        embed.return_value.data = [
            SimpleNamespace(index=1, embedding=[0.0, 1.0]),
            SimpleNamespace(index=0, embedding=[1.0, 0.0]),
        ]
        assert provider.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
        with pytest.raises(DependencyError):
            provider.embed(["a"])
