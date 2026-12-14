"""Google Gemini (Antigravity Agent) REST API Provider."""

from __future__ import annotations

from typing import Any, Optional

from src.core.ai_analysis.models import AIProviderType
from src.core.ai_analysis.providers.http_api_base import BaseHttpApiProvider


class GeminiApiProvider(BaseHttpApiProvider):
    """Provider for Google Gemini Generative Language REST API."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    @property
    def provider_type(self) -> AIProviderType:
        return AIProviderType.GEMINI_API

    @property
    def display_name(self) -> str:
        return "Antigravity Agent API (Gemini)"

    @property
    def setting_key(self) -> str:
        return "gemini_api_key"

    @property
    def default_models(self) -> list[str]:
        return [
            "gemini-4-argon",
            "gemini-3.8-flash",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
            "gemini-1.5-pro",
            "gemini-1.5-flash",
        ]

    @property
    def provider_notes(self) -> str:
        return "Official Google Gemini REST API (JSON output). Uses API key configured in Settings."

    def _build_http_request(
        self,
        api_key: str,
        model_id: str,
        sys_prompt: str,
        user_prompt: str,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.BASE_URL}/{model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload: dict[str, Any] = {
            "systemInstruction": {
                "parts": [{"text": sys_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
            },
        }
        return url, headers, payload

    def _parse_http_response(
        self,
        body: dict[str, Any],
    ) -> tuple[str, dict[str, Optional[int]]]:
        candidates = body.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini API returned empty candidates.")
        parts = candidates[0].get("content", {}).get("parts") or []
        raw_content = "".join(p.get("text", "") for p in parts if isinstance(p, dict))

        usage = body.get("usageMetadata") or {}
        return raw_content, {
            "prompt_tokens": usage.get("promptTokenCount"),
            "completion_tokens": usage.get("candidatesTokenCount"),
            "cached_tokens": usage.get("cachedContentTokenCount"),
            "reasoning_tokens": usage.get("thoughtsTokenCount"),
            "total_tokens": usage.get("totalTokenCount"),
        }
