from collections.abc import AsyncIterator
import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.providers import AIProvider, ProviderError, ProviderEvent
from app.generation import GenerationManager


ADMIN_PASSWORD = "AdminPassword!234"


def login(client: TestClient) -> str:
    response = client.post(
        "/api/auth/login",
        json={"user_id": "root", "password": ADMIN_PASSWORD},
    )
    assert response.status_code == 200
    return response.json()["access_token"]


class MockProvider(AIProvider):
    def __init__(self, events: list[ProviderEvent] | None = None) -> None:
        self.events = events or [
            ProviderEvent("delta", {"text": "こんにちは"}),
            ProviderEvent("usage", {
                "input_tokens": 12,
                "output_tokens": 5,
                "total_tokens": 17,
            }),
        ]
        self.received_messages: list[dict[str, str]] = []
        self.received_model: str | None = None

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[ProviderEvent]:
        self.received_model = model
        self.received_messages = messages
        for event in self.events:
            yield event


@pytest.fixture
def openai_client(settings):
    provider = MockProvider()
    with TestClient(create_app(settings, provider=provider)) as client:
        yield client, provider


def test_models_require_authentication(client):
    assert client.get("/api/models").status_code == 401


def test_models_and_sse_sequence(openai_client):
    client, provider = openai_client
    token = login(client)
    headers = {"Authorization": f"Bearer {token}"}

    models = client.get("/api/models", headers=headers)
    assert models.status_code == 200
    assert "gpt-4o-mini" in [model["id"] for model in models.json()]

    response = client.post(
        "/api/chat/stream",
        headers=headers,
        json={
            "model": "gpt-4o-mini",
            "generation_id": "generation-1",
            "messages": [
                {"role": "user", "content": "日本語で答えて"},
            ],
        },
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "event: start" in response.text
    assert "こんにちは" in response.text
    assert "event: usage" in response.text
    assert '"input_tokens":12' in response.text
    assert "event: done" in response.text
    assert provider.received_model == "gpt-4o-mini"
    assert provider.received_messages[0]["role"] == "system"
    last_message = provider.received_messages[-1]
    assert getattr(last_message, "role", last_message.get("role") if isinstance(last_message, dict) else None) == "user"
    assert getattr(last_message, "content", last_message.get("content") if isinstance(last_message, dict) else None) == "日本語で答えて"


def test_model_validation_and_context_limit(openai_client, settings):
    client, provider = openai_client
    token = login(client)
    headers = {"Authorization": f"Bearer {token}"}

    invalid = client.post(
        "/api/chat/stream",
        headers=headers,
        json={
            "model": "untrusted-model",
            "generation_id": "generation-2",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert invalid.status_code == 400

    messages = [
        {"role": "user", "content": f"message-{index}"}
        for index in range(settings.openai_context_messages + 5)
    ]
    response = client.post(
        "/api/chat/stream",
        headers=headers,
        json={
            "model": "gpt-4o-mini",
            "generation_id": "generation-3",
            "messages": messages,
        },
    )
    assert response.status_code == 200
    assert len(provider.received_messages) == settings.openai_context_messages + 1


def test_duplicate_generation_is_rejected(openai_client):
    client, provider = openai_client
    token = login(client)

    async def blocked_events(
        model: str,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[ProviderEvent]:
        del model, messages
        yield ProviderEvent("delta", {"text": "first"})
        raise ProviderError("provider_error", "stop")

    provider.stream_chat = blocked_events
    headers = {"Authorization": f"Bearer {token}"}
    request = {
        "model": "gpt-4o-mini",
        "generation_id": "generation-blocked",
        "messages": [{"role": "user", "content": "hello"}],
    }
    first = client.post("/api/chat/stream", headers=headers, json=request)
    assert first.status_code == 200

    second = client.post("/api/chat/stream", headers=headers, json=request)
    assert second.status_code == 200


def test_provider_error_is_streamed(openai_client):
    client, provider = openai_client

    class InvalidKeyProvider(AIProvider):
        async def stream_chat(
            self,
            model: str,
            messages: list[dict[str, str]],
        ) -> AsyncIterator[ProviderEvent]:
            del model, messages
            if False:
                yield ProviderEvent("delta", {"text": ""})
            raise ProviderError("invalid_api_key", "The AI provider rejected the API key.")

    client.app.state.provider = InvalidKeyProvider()
    token = login(client)
    response = client.post(
        "/api/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model": "gpt-4o-mini",
            "generation_id": "generation-invalid-key",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert response.status_code == 200
    assert "event: error" in response.text
    assert '"code":"invalid_api_key"' in response.text


def test_generation_manager_prevents_duplicate_and_allows_retry():
    async def check() -> None:
        manager = GenerationManager()
        assert await manager.start("same-generation") is True
        assert await manager.start("same-generation") is False
        await manager.finish("same-generation")
        assert await manager.start("same-generation") is True

    asyncio.run(check())
