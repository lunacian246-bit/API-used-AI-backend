from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from google import genai
from google.genai import errors, types
from httpx2 import NetworkError, TimeoutException


ProviderEventType = Literal["start", "delta", "usage", "error", "done"]


@dataclass(frozen=True)
class ProviderEvent:
    type: ProviderEventType
    data: dict


class ProviderError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class AIProvider(ABC):
    @abstractmethod
    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[ProviderEvent]:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class GeminiProvider(AIProvider):
    def __init__(
        self,
        api_key: str,
        timeout_seconds: float,
    ) -> None:
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[ProviderEvent]:
        try:
            system_instruction = "\n\n".join(
                message["content"] for message in messages if message["role"] == "system"
            )
            contents = [
                {
                    "role": "model" if message["role"] == "assistant" else "user",
                    "parts": [{"text": message["content"]}],
                }
                for message in messages
                if message["role"] != "system"
            ]
            stream = await self._client.aio.models.generate_content_stream(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction or None,
                ),
            )
            async for chunk in stream:
                if chunk.text:
                    yield ProviderEvent("delta", {"text": chunk.text})
                usage = chunk.usage_metadata
                if usage is not None:
                    yield ProviderEvent(
                        "usage",
                        {
                            "input_tokens": usage.prompt_token_count or 0,
                            "output_tokens": usage.candidates_token_count or 0,
                            "total_tokens": usage.total_token_count or 0,
                        },
                    )
        except (TimeoutError, TimeoutException) as exc:
            raise ProviderError("timeout", "The AI provider timed out.") from exc
        except errors.APIError as exc:
            if exc.code in (401, 403) or (
                exc.code == 400 and "api key" in exc.message.lower()
            ):
                raise ProviderError("invalid_api_key", "The AI provider rejected the API key.") from exc
            if exc.code == 429:
                raise ProviderError("rate_limit", "The AI provider is rate limited.") from exc
            if exc.code in (408, 504):
                raise ProviderError("timeout", "The AI provider timed out.") from exc
            raise ProviderError("provider_error", "The AI provider returned an error.") from exc
        except (NetworkError, OSError) as exc:
            raise ProviderError("network_error", "Could not reach the AI provider.") from exc
        except Exception as exc:
            raise ProviderError("provider_error", "The AI provider returned an error.") from exc

    async def aclose(self) -> None:
        await self._client.aio.aclose()
        self._client.close()
