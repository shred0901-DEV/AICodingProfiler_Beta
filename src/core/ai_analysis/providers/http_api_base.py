"""Base class for HTTP REST API-based AI providers (no external SDK required)."""

from __future__ import annotations

from abc import abstractmethod
import json
import logging
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.request
from uuid import uuid4

from src.core.ai_analysis.models import (
    AnalysisContext,
    AnalysisResult,
    AnalysisRunRecord,
    ProviderAuthStatus,
    ProviderStatus,
)
from src.core.ai_analysis.prompts import (
    build_analysis_prompt,
    export_manual_prompt_markdown,
)
from src.core.ai_analysis.providers.base import BaseAIProvider
from src.core.ai_analysis.validator import AnalysisOutputValidator
from src.core.database import Database

logger = logging.getLogger(__name__)


class BaseHttpApiProvider(BaseAIProvider):
    """Shared base implementation for official HTTP REST API providers."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @property
    @abstractmethod
    def setting_key(self) -> str:
        """Key name in app_settings table where the API key is stored."""
        ...

    @property
    @abstractmethod
    def default_models(self) -> list[str]:
        """List of supported model IDs (first item is the default)."""
        ...

    @property
    def provider_notes(self) -> str:
        """Informational notes displayed in the UI provider card."""
        return "Official REST API using key configured in Settings."

    def _get_api_key(self) -> str:
        """Retrieve API key strictly from app_settings in SQLite (never env vars)."""
        raw = self.db.get_setting(self.setting_key)
        return (raw or "").strip()

    @abstractmethod
    def _build_http_request(
        self,
        api_key: str,
        model_id: str,
        sys_prompt: str,
        user_prompt: str,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build (url, headers, payload) for the provider's REST API."""
        ...

    @abstractmethod
    def _parse_http_response(
        self,
        body: dict[str, Any],
    ) -> tuple[str, dict[str, Optional[int]]]:
        """
        Parse raw JSON response body and return:
        (raw_content_str, usage_dict)
        usage_dict keys: prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens, total_tokens
        """
        ...

    def detect(self) -> ProviderStatus:
        """Check whether the API key is registered in app_settings."""
        api_key = self._get_api_key()
        if not api_key:
            return ProviderStatus(
                provider_id=self.provider_type,
                display_name=self.display_name,
                is_available=True,
                is_configured=False,
                auth_status=ProviderAuthStatus.UNAUTHENTICATED,
                cli_version=None,
                supported_models=list(self.default_models),
                selected_model=self.default_models[0] if self.default_models else None,
                supports_execution=False,
                execution_disabled_reason="API key is not configured. Please register your API key in Settings.",
                notes=self.provider_notes,
                is_local=False,
                safety_level="VERIFIED",
                isolated_config=True,
                mcp_disabled=True,
                tools_restricted=True,
            )

        return ProviderStatus(
            provider_id=self.provider_type,
            display_name=self.display_name,
            is_available=True,
            is_configured=True,
            auth_status=ProviderAuthStatus.API_KEY,
            cli_version=None,
            supported_models=list(self.default_models),
            selected_model=self.default_models[0] if self.default_models else None,
            supports_execution=True,
            execution_disabled_reason=None,
            notes=self.provider_notes,
            is_local=False,
            safety_level="VERIFIED",
            isolated_config=True,
            mcp_disabled=True,
            tools_restricted=True,
        )

    def execute_analysis(
        self,
        context: AnalysisContext,
        model_id: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[AnalysisResult, AnalysisRunRecord]:
        """Execute AI analysis via HTTPS REST API."""
        api_key = self._get_api_key()
        if not api_key:
            raise RuntimeError(
                f"{self.display_name}: API key is not configured. Please register it in Settings."
            )

        if cancel_check and cancel_check():
            raise RuntimeError("Analysis cancelled before execution.")

        target_model = model_id or (self.default_models[0] if self.default_models else "")
        if not target_model:
            raise RuntimeError(f"{self.display_name}: No model ID specified.")

        run_id = f"run_{uuid4().hex[:12]}"
        sys_prompt, user_prompt = build_analysis_prompt(context, language="ja")
        url, headers, payload = self._build_http_request(
            api_key=api_key,
            model_id=target_model,
            sys_prompt=sys_prompt,
            user_prompt=user_prompt,
        )

        start_time = time.perf_counter()
        try:
            req_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=req_data,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                raw_resp = resp.read().decode("utf-8")
                body = json.loads(raw_resp)
        except urllib.error.HTTPError as he:
            detail = ""
            try:
                err_body = he.read().decode("utf-8", errors="replace")
                err_json = json.loads(err_body)
                if isinstance(err_json, dict) and "error" in err_json:
                    err_obj = err_json["error"]
                    if isinstance(err_obj, dict):
                        detail = err_obj.get("message") or str(err_obj)
                    else:
                        detail = str(err_obj)
                else:
                    detail = err_body[:300]
            except Exception:
                detail = str(he.reason)
            err_msg = f"{self.display_name} HTTP {he.code}: {detail}"
            logger.error(err_msg)
            raise RuntimeError(err_msg) from he
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err_msg = f"{self.display_name} connection error: {e}"
            logger.error(err_msg)
            raise RuntimeError(err_msg) from e

        if cancel_check and cancel_check():
            raise RuntimeError("Analysis cancelled during execution.")

        duration_ms = int((time.perf_counter() - start_time) * 1000)
        raw_content, usage = self._parse_http_response(body)
        result = AnalysisOutputValidator.parse_and_validate(raw_content, context, run_id)

        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        cached_tokens = usage.get("cached_tokens")
        reasoning_tokens = usage.get("reasoning_tokens")
        total_tokens = usage.get("total_tokens")
        if total_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

        overhead = (
            prompt_tokens - context.estimated_input_tokens
            if prompt_tokens is not None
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
            prompt_tokens=prompt_tokens or context.estimated_input_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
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
