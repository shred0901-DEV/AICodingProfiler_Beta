"""Anthropic Claude Messages REST API Provider."""

from __future__ import annotations

import json
from typing import Any, Optional

from src.core.ai_analysis.models import AIProviderType
from src.core.ai_analysis.prompts import ANALYSIS_OUTPUT_JSON_SCHEMA
from src.core.ai_analysis.providers.http_api_base import BaseHttpApiProvider


class ClaudeApiProvider(BaseHttpApiProvider):
    """Provider for Anthropic Claude Messages REST API."""

    ENDPOINT_URL = "https://api.anthropic.com/v1/messages"
    ANTHROPIC_VERSION = "2023-06-01"

    @property
    def provider_type(self) -> AIProviderType:
        return AIProviderType.CLAUDE_API

    @property
    def display_name(self) -> str:
        return "Claude API (Anthropic)"

    @property
    def setting_key(self) -> str:
        return "anthropic_api_key"

    @property
    def default_models(self) -> list[str]:
        return [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-fable-5-2",
            "claude-sonnet-4",
            "claude-opus-4",
            "claude-3-5-haiku-20241022",
            "claude-3-5-sonnet-20241022",
            "claude-3-7-sonnet-20250219",
        ]

    @property
    def provider_notes(self) -> str:
        return "Official Anthropic Messages API (Tool-forced JSON). Uses API key configured in Settings."

    def _build_http_request(
        self,
        api_key: str,
        model_id: str,
        sys_prompt: str,
        user_prompt: str,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": self.ANTHROPIC_VERSION,
        }
        payload: dict[str, Any] = {
            "model": model_id,
            "max_tokens": 4096,
            "system": sys_prompt,
            "messages": [
                {"role": "user", "content": user_prompt},
            ],
            "tools": [
                {
                    "name": "submit_analysis",
                    "description": (
                        "Submit the structured inefficiency analysis and prioritized "
                        "optimization recommendations."
                    ),
                    "input_schema": ANALYSIS_OUTPUT_JSON_SCHEMA,
                }
            ],
            "tool_choice": {
                "type": "tool",
                "name": "submit_analysis",
            },
        }
        return self.ENDPOINT_URL, headers, payload

    def _parse_http_response(
        self,
        body: dict[str, Any],
    ) -> tuple[str, dict[str, Optional[int]]]:
        blocks = body.get("content") or []
        raw_content = ""
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "tool_use" and blk.get("name") == "submit_analysis":
                raw_content = json.dumps(blk.get("input") or {}, ensure_ascii=False)
                break
        if not raw_content:
            text_parts = [
                blk.get("text", "")
                for blk in blocks
                if isinstance(blk, dict) and blk.get("type") == "text"
            ]
            raw_content = "".join(text_parts)

        usage = body.get("usage") or {}
        prompt_tokens = usage.get("input_tokens")
        completion_tokens = usage.get("output_tokens")
        cached_tokens = usage.get("cache_read_input_tokens")
        total_tokens = (
            (prompt_tokens or 0) + (completion_tokens or 0)
            if (prompt_tokens is not None or completion_tokens is not None)
            else None
        )

        return raw_content, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "reasoning_tokens": None,
            "total_tokens": total_tokens,
        }
