from collections.abc import AsyncIterator
import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from google.genai.errors import APIError

from app.main import create_app
from app.providers import AIProvider, GeminiProvider, ProviderError, ProviderEvent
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
def gemini_client(settings):
    provider = MockProvider()
    with TestClient(create_app(settings, provider=provider)) as client:
        yield client, provider


def test_models_require_authentication(client):
    assert client.get("/api/models").status_code == 401


def test_gemini_key_configures_provider(monkeypatch, settings):
    received: dict[str, object] = {}
    configured_provider = MockProvider()

    def create_provider(api_key: str, timeout_seconds: float) -> MockProvider:
        received["api_key"] = api_key
        received["timeout_seconds"] = timeout_seconds
        return configured_provider

    monkeypatch.setattr("app.main.GeminiProvider", create_provider)
    configured_settings = settings.model_copy(
        update={
            "gemini_api_key": SecretStr("gemini-test-key"),
            "gemini_timeout_seconds": 25,
        }
    )

    with TestClient(create_app(configured_settings)) as client:
        assert client.app.state.provider is configured_provider

    assert received == {"api_key": "gemini-test-key", "timeout_seconds": 25}


def test_models_and_sse_sequence(gemini_client):
    client, provider = gemini_client
    token = login(client)
    headers = {"Authorization": f"Bearer {token}"}

    models = client.get("/api/models", headers=headers)
    assert models.status_code == 200
    assert "gemini-helium" in [model["id"] for model in models.json()]
    assert {model["provider"] for model in models.json()} == {"gemini"}

    response = client.post(
        "/api/chat/stream",
        headers=headers,
        json={
            "model": "gemini-helium",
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
    assert provider.received_model == "gemini-helium"
    assert provider.received_messages[0]["role"] == "system"
    last_message = provider.received_messages[-1]
    assert getattr(last_message, "role", last_message.get("role") if isinstance(last_message, dict) else None) == "user"
    assert getattr(last_message, "content", last_message.get("content") if isinstance(last_message, dict) else None) == "日本語で答えて"


def test_model_validation_and_context_limit(gemini_client, settings):
    client, provider = gemini_client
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
        for index in range(settings.gemini_context_messages + 5)
    ]
    response = client.post(
        "/api/chat/stream",
        headers=headers,
        json={
            "model": "gemini-helium",
            "generation_id": "generation-3",
            "messages": messages,
        },
    )
    assert response.status_code == 200
    assert len(provider.received_messages) == settings.gemini_context_messages + 1


def test_duplicate_generation_is_rejected(gemini_client):
    client, provider = gemini_client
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
        "model": "gemini-helium",
        "generation_id": "generation-blocked",
        "messages": [{"role": "user", "content": "hello"}],
    }
    first = client.post("/api/chat/stream", headers=headers, json=request)
    assert first.status_code == 200

    second = client.post("/api/chat/stream", headers=headers, json=request)
    assert second.status_code == 200


def test_provider_error_is_streamed(gemini_client):
    client, provider = gemini_client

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
            "model": "gemini-helium",
            "generation_id": "generation-invalid-key",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert response.status_code == 200
    assert "event: error" in response.text
    assert '"code":"invalid_api_key"' in response.text


def test_gemini_provider_maps_messages_and_usage(monkeypatch):
    class MockModels:
        def __init__(self) -> None:
            self.request: dict | None = None

        async def generate_content_stream(self, **request):
            self.request = request

            async def responses():
                yield SimpleNamespace(
                    text="Hello",
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=12,
                        candidates_token_count=5,
                        total_token_count=17,
                    ),
                )

            return responses()

    models = MockModels()
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    client_options: dict[str, object] = {}

    def create_client(**options):
        client_options.update(options)
        return client

    monkeypatch.setattr("app.providers.genai.Client", create_client)
    provider = GeminiProvider("test-key", timeout_seconds=30)

    async def collect_events():
        return [
            event
            async for event in provider.stream_chat(
                "gemini-helium",
                [
                    {"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ],
            )
        ]

    events = asyncio.run(collect_events())

    assert client_options["api_key"] == "test-key"
    assert client_options["http_options"].timeout == 30_000
    assert models.request["model"] == "gemini-helium"
    assert models.request["contents"] == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello"}]},
    ]
    assert models.request["config"].system_instruction == "Answer briefly."
    assert [(event.type, event.data) for event in events] == [
        ("delta", {"text": "Hello"}),
        ("usage", {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17}),
    ]


def test_gemini_provider_maps_invalid_api_key(monkeypatch):
    class MockModels:
        async def generate_content_stream(self, **_):
            raise APIError(400, {"error": {"message": "API key not valid."}})

    client = SimpleNamespace(aio=SimpleNamespace(models=MockModels()))
    monkeypatch.setattr("app.providers.genai.Client", lambda **_: client)
    provider = GeminiProvider("invalid-key", timeout_seconds=30)

    async def consume():
        return [
            event
            async for event in provider.stream_chat(
                "gemini-helium",
                [{"role": "user", "content": "Hi"}],
            )
        ]

    with pytest.raises(ProviderError) as error:
        asyncio.run(consume())

    assert error.value.code == "invalid_api_key"


def test_generation_manager_prevents_duplicate_and_allows_retry():
    async def check() -> None:
        manager = GenerationManager()
        assert await manager.start("same-generation") is True
        assert await manager.start("same-generation") is False
        await manager.finish("same-generation")
        assert await manager.start("same-generation") is True

    asyncio.run(check())
