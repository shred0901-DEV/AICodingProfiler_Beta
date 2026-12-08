"""Ollama Provider for local LLMs."""

from __future__ import annotations

import json
import logging
import time
from typing import Callable, Optional
import urllib.error
import urllib.request
from uuid import uuid4

from src.core.ai_analysis.models import (
    AIProviderType,
    AnalysisContext,
    AnalysisResult,
    AnalysisRunRecord,
    ProviderAuthStatus,
    ProviderStatus,
)
from src.core.ai_analysis.prompts import (
    ANALYSIS_OUTPUT_JSON_SCHEMA,
    build_analysis_prompt,
    export_manual_prompt_markdown,
)
from src.core.ai_analysis.providers.base import BaseAIProvider
from src.core.ai_analysis.validator import AnalysisOutputValidator

logger = logging.getLogger(__name__)


class OllamaProvider(BaseAIProvider):
    """Provider for local Ollama service."""

    DEFAULT_BASE_URL = "http://127.0.0.1:11434"

    def __init__(self, base_url: str = DEFAULT_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")

    @property
    def provider_type(self) -> AIProviderType:
        return AIProviderType.OLLAMA

    @property
    def display_name(self) -> str:
        return "Ollama (Local LLM)"

    def detect(self) -> ProviderStatus:
        """Check Ollama service reachability and retrieve installed local models."""
        url = f"{self.base_url}/api/tags"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if resp.status != 200:
                    return self._unavailable_status("Ollama service responded with error status.")
                raw_bytes = resp.read()
                data = json.loads(raw_bytes.decode("utf-8"))

            raw_models = data.get("models", [])
            local_models: list[str] = []
            for m in raw_models:
                m_name = m.get("name", "")
                # Ignore non-local or cloud-proxied models if tagged as such
                if m_name and not m_name.startswith("cloud/"):
                    local_models.append(m_name)

            if not local_models:
                return ProviderStatus(
                    provider_id=self.provider_type,
                    display_name=self.display_name,
                    is_available=True,
                    is_configured=False,
                    auth_status=ProviderAuthStatus.LOCAL,
                    cli_version=None,
                    supported_models=[],
                    selected_model=None,
                    supports_execution=False,
                    execution_disabled_reason="No local models installed in Ollama. Pull a model (e.g. 'ollama pull qwen2.5-coder:7b') first.",
                    notes="Ollama is running locally. Model automatic download is disabled for safety.",
                    is_local=True,
                )

            return ProviderStatus(
                provider_id=self.provider_type,
                display_name=self.display_name,
                is_available=True,
                is_configured=True,
                auth_status=ProviderAuthStatus.LOCAL,
                cli_version=None,
                supported_models=local_models,
                selected_model=local_models[0],
                supports_execution=True,
                execution_disabled_reason=None,
                notes="100% private local execution via 127.0.0.1:11434. No cloud data transmission.",
                is_local=True,
                safety_level="VERIFIED",
                isolated_config=True,
                mcp_disabled=True,
                tools_restricted=True,
            )

        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return self._unavailable_status(f"Could not connect to Ollama at {self.base_url}: {e}")

    def execute_analysis(
        self,
        context: AnalysisContext,
        model_id: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[AnalysisResult, AnalysisRunRecord]:
        """Execute AI analysis through Ollama chat API."""
        status = self.detect()
        if not status.is_available or not status.supports_execution:
            raise RuntimeError(status.execution_disabled_reason or "Ollama is not available.")

        target_model = model_id or status.selected_model
        if not target_model or target_model not in status.supported_models:
            raise RuntimeError(
                f"Model '{target_model}' is not installed in local Ollama. Auto-download is strictly disabled."
            )

        run_id = f"run_{uuid4().hex[:12]}"
        sys_prompt, user_prompt = build_analysis_prompt(context, language="ja")

        # Attempt Structured Outputs (JSON schema format) first, fallback to "json" string
        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": ANALYSIS_OUTPUT_JSON_SCHEMA,
            "options": {
                "temperature": 0.2,
            },
        }

        url = f"{self.base_url}/api/chat"
        start_time = time.perf_counter()
        body = None

        try:
            req_data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            # If older Ollama rejects JSON Schema dictionary format, fallback to string "json"
            logger.info("Ollama rejected JSON schema format (%s); falling back to format='json'", he.code)
            payload["format"] = "json"
            req_data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=180.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
            except Exception as e2:
                duration_ms = int((time.perf_counter() - start_time) * 1000)
                err_msg = f"Ollama request failed: {e2}"
                logger.error(err_msg)
                raise RuntimeError(err_msg) from e2
        except Exception as e:
            duration_ms = int((time.perf_counter() - start_time) * 1000)
            err_msg = f"Ollama request failed: {e}"
            logger.error(err_msg)
            run_rec = AnalysisRunRecord(
                run_id=run_id,
                project_id=context.project_id,
                provider_id=self.provider_type,
                model_id=target_model,
                cli_version=None,
                context_hash=context.context_hash,
                cache_key="",
                status="FAILED",
                error_message=err_msg[:1000],
                execution_time_ms=duration_ms,
                is_profiler_internal=True,
            )
            raise RuntimeError(err_msg) from e

        duration_ms = int((time.perf_counter() - start_time) * 1000)

        # Extract message content
        raw_content = body.get("message", {}).get("content", "")
        prompt_eval_count = body.get("prompt_eval_count")
        eval_count = body.get("eval_count")
        total_tokens = (
            (prompt_eval_count or 0) + (eval_count or 0)
            if (prompt_eval_count is not None or eval_count is not None)
            else None
        )

        # Validate structured output
        result = AnalysisOutputValidator.parse_and_validate(raw_content, context, run_id)

        overhead = (
            prompt_eval_count - context.estimated_input_tokens
            if prompt_eval_count is not None
            else None
        )

        run_record = AnalysisRunRecord(
            run_id=run_id,
            project_id=context.project_id,
            provider_id=self.provider_type,
            model_id=target_model,
            cli_version=None,
            context_hash=context.context_hash,
            cache_key="",
            status="COMPLETED",
            prompt_tokens=prompt_eval_count or context.estimated_input_tokens,
            completion_tokens=eval_count,
            cached_tokens=0,
            reasoning_tokens=None,
            total_tokens=total_tokens,
            estimated_prompt_tokens=context.estimated_input_tokens,
            input_overhead_tokens=overhead,
            unexpected_tool_calls_detected=False,
            execution_time_ms=duration_ms,
            is_profiler_internal=True,
        )

        return result, run_record

    def export_prompt(
        self, context: AnalysisContext, model_id: Optional[str] = None
    ) -> str:
        """Export sanitized prompt markdown."""
        return export_manual_prompt_markdown(context, language="ja")

    def _unavailable_status(self, reason: str) -> ProviderStatus:
        return ProviderStatus(
            provider_id=self.provider_type,
            display_name=self.display_name,
            is_available=False,
            is_configured=False,
            auth_status=ProviderAuthStatus.LOCAL,
            cli_version=None,
            supported_models=[],
            selected_model=None,
            supports_execution=False,
            execution_disabled_reason=f"Ollama server is not running on {self.base_url}. Start Ollama service first.",
            notes="Requires local Ollama service running on port 11434.",
            is_local=True,
        )
