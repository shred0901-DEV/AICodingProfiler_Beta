"""AI Analysis Engine Service.

Coordinates context construction, provider selection, caching,
cancellation, execution tracking, and background analysis.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

from src.core.ai_analysis.cache import AnalysisCacheManager, generate_cache_key
from src.core.ai_analysis.context_builder import AnalysisContextBuilder
from src.core.ai_analysis.models import (
    AIProviderType,
    AnalysisContext,
    AnalysisResult,
    AnalysisRunRecord,
    ProviderStatus,
    RunAnalysisRequest,
)
from src.core.ai_analysis.providers.base import BaseAIProvider
from src.core.ai_analysis.providers.claude_api import ClaudeApiProvider
from src.core.ai_analysis.providers.codex_cli import CodexCliProvider
from src.core.ai_analysis.providers.gemini_api import GeminiApiProvider
from src.core.ai_analysis.providers.ollama import OllamaProvider
from src.core.ai_analysis.providers.openai_api import OpenAIApiProvider
from src.core.database import Database

logger = logging.getLogger(__name__)


class AIAnalysisService:
    """Core service for AI Inefficiency Analysis and Optimization Recommendations."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.context_builder = AnalysisContextBuilder(db)
        self.cache_manager = AnalysisCacheManager(db)

        # Initialize active providers
        self.providers: dict[AIProviderType, BaseAIProvider] = {
            AIProviderType.CODEX_CLI: CodexCliProvider(),
            AIProviderType.OLLAMA: OllamaProvider(),
            AIProviderType.OPENAI_API: OpenAIApiProvider(db),
            AIProviderType.GEMINI_API: GeminiApiProvider(db),
            AIProviderType.CLAUDE_API: ClaudeApiProvider(db),
        }

        # Active jobs tracking: run_id -> threading.Event
        self._active_jobs: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def get_provider_statuses(self) -> list[ProviderStatus]:
        """Detect and return current status of all supported AI providers."""
        statuses: list[ProviderStatus] = []
        for p in self.providers.values():
            try:
                st = p.detect()
                statuses.append(st)
            except Exception as e:
                logger.warning("Failed to detect provider %s: %s", p.provider_type, e)
                statuses.append(
                    ProviderStatus(
                        provider_id=p.provider_type,
                        display_name=p.display_name,
                        is_available=False,
                        is_configured=False,
                        execution_disabled_reason=f"Detection failed: {e}",
                    )
                )
        return statuses

    def get_context_preview(
        self,
        project_id_or_path: str,
        target_period: Optional[dict[str, str]] = None,
    ) -> AnalysisContext:
        """Build and return analysis context for UI preview without invoking AI."""
        return self.context_builder.build_context_for_project(
            project_id_or_path, target_period
        )

    def run_analysis(
        self,
        request: RunAnalysisRequest,
        progress_callback: Optional[Callable[[str, int], None]] = None,
    ) -> tuple[AnalysisResult, AnalysisRunRecord]:
        """
        Run AI analysis synchronously or from a worker thread.
        Honors caching unless force_refresh is True.
        """
        provider = self.providers.get(request.provider_id)
        if not provider:
            raise ValueError(f"Unknown provider: {request.provider_id}")

        if progress_callback:
            progress_callback("Detecting AI provider capabilities...", 10)

        # 1. Detect provider
        status = provider.detect()
        if not status.supports_execution:
            raise RuntimeError(
                status.execution_disabled_reason
                or f"Provider '{provider.display_name}' does not support automated execution under current terms."
            )

        target_model = request.model_id or status.selected_model or "default"

        if progress_callback:
            progress_callback("Building and optimizing analysis context...", 25)

        # 2. Build sanitized context
        context = self.context_builder.build_context_for_project(request.project_id)

        # 3. Compute cache key
        cache_key = generate_cache_key(
            project_id=context.project_id,
            context_hash=context.context_hash,
            context_builder_version=context.context_builder_version,
            prompt_version="1.0.0",
            provider_id=request.provider_id.value,
            cli_version=status.cli_version,
            model_id=target_model,
            language=request.language,
        )

        # 4. Check cache if not force_refresh
        if not request.force_refresh:
            if progress_callback:
                progress_callback("Checking analysis cache...", 40)

            cached = self.cache_manager.get_cached_result(cache_key)
            if cached:
                if progress_callback:
                    progress_callback("Loaded from cache.", 100)
                res, run_rec = cached
                return res, run_rec

        # 5. Prepare cancellation token
        cancel_event = threading.Event()
        with self._lock:
            self._active_jobs[context.project_id] = cancel_event

        if progress_callback:
            progress_callback(f"Executing analysis via {provider.display_name}...", 60)

        try:
            # 6. Execute analysis
            res, run_rec = provider.execute_analysis(
                context=context,
                model_id=target_model,
                cancel_check=lambda: cancel_event.is_set(),
            )

            run_rec.cache_key = cache_key

            if progress_callback:
                progress_callback("Persisting and validating findings...", 90)

            # 7. Persist to cache & database
            self.cache_manager.save_analysis(res, run_rec)

            if progress_callback:
                progress_callback("Completed analysis.", 100)

            return res, run_rec

        finally:
            with self._lock:
                self._active_jobs.pop(context.project_id, None)

    def cancel_analysis(self, project_id: str) -> bool:
        """Cancel an in-progress analysis for a project."""
        with self._lock:
            cancel_ev = self._active_jobs.get(project_id)
            if cancel_ev:
                cancel_ev.set()
                return True
        return False

    def export_prompt(
        self,
        project_id: str,
        provider_id: AIProviderType,
        model_id: Optional[str] = None,
    ) -> str:
        """Export sanitized prompt for manual CLI execution."""
        provider = self.providers.get(provider_id)
        if not provider:
            raise ValueError(f"Unknown provider: {provider_id}")

        context = self.context_builder.build_context_for_project(project_id)
        return provider.export_prompt(context, model_id)

    def get_history(self, project_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieve previous analysis runs for a project."""
        return self.cache_manager.get_analysis_history(project_id, limit)
