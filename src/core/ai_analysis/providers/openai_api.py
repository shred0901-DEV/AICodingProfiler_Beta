"""OpenAI (ChatGPT) REST API Provider."""

from __future__ import annotations

from typing import Any, Optional

from src.core.ai_analysis.models import AIProviderType
from src.core.ai_analysis.providers.http_api_base import BaseHttpApiProvider


class OpenAIApiProvider(BaseHttpApiProvider):
    """Provider for OpenAI Chat Completions API (ChatGPT)."""

    ENDPOINT_URL = "https://api.openai.com/v1/chat/completions"

    @property
    def provider_type(self) -> AIProviderType:
        return AIProviderType.OPENAI_API

    @property
    def display_name(self) -> str:
        return "ChatGPT API (OpenAI)"

    @property
    def setting_key(self) -> str:
        return "openai_api_key"

    @property
    def default_models(self) -> list[str]:
        return [
            "gpt-6.2-sol",
            "gpt-6.1-sol",
            "gpt-6.1-terra",
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt-6-astra",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "gpt-5.5",
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
            "o3-mini",
        ]

    @property
    def provider_notes(self) -> str:
        return "Official OpenAI REST API (JSON mode). Uses API key configured in Settings."

    def _build_http_request(
        self,
        api_key: str,
        model_id: str,
        sys_prompt: str,
        user_prompt: str,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        return self.ENDPOINT_URL, headers, payload

    def _parse_http_response(
        self,
        body: dict[str, Any],
    ) -> tuple[str, dict[str, Optional[int]]]:
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI API returned empty choices.")
        raw_content = choices[0].get("message", {}).get("content", "")

        usage = body.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}

        return raw_content, {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": prompt_details.get("cached_tokens"),
            "reasoning_tokens": completion_details.get("reasoning_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
