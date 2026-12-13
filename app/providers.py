from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI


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


class OpenAIProvider(AIProvider):
    def __init__(
        self,
        api_key: str,
        timeout_seconds: float,
        base_url: str | None = None,
    ) -> None:
        kwargs = {
            "api_key": api_key,
            "timeout": timeout_seconds,
        }
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncOpenAI(**kwargs)

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[ProviderEvent]:
        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
            )
            async with stream:
                async for chunk in stream:
                    if chunk.usage:
                        yield ProviderEvent(
                            "usage",
                            {
                                "input_tokens": chunk.usage.prompt_tokens,
                                "output_tokens": chunk.usage.completion_tokens,
                                "total_tokens": chunk.usage.total_tokens,
                            },
                        )
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield ProviderEvent("delta", {"text": delta})
        except APITimeoutError as exc:
            raise ProviderError("timeout", "The AI provider timed out.") from exc
        except APIConnectionError as exc:
            raise ProviderError("network_error", "Could not reach the AI provider.") from exc
        except APIStatusError as exc:
            if exc.status_code == 401:
                raise ProviderError("invalid_api_key", "The AI provider rejected the API key.") from exc
            if exc.status_code == 429:
                raise ProviderError("rate_limit", "The AI provider is rate limited.") from exc
            raise ProviderError("provider_error", "The AI provider returned an error.") from exc
        except Exception as exc:
            raise ProviderError("provider_error", "The AI provider returned an error.") from exc
