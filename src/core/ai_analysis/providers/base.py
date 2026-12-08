"""Abstract base interface for AI Analysis Engine providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

from src.core.ai_analysis.models import (
    AIProviderType,
    AnalysisContext,
    AnalysisResult,
    AnalysisRunRecord,
    ProviderStatus,
)


class BaseAIProvider(ABC):
    """Abstract interface for AI analysis providers."""

    @property
    @abstractmethod
    def provider_type(self) -> AIProviderType:
        """The identifier of this provider."""
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        """User-friendly name of the provider."""
        ...

    @abstractmethod
    def detect(self) -> ProviderStatus:
        """
        Detect whether the CLI/service is installed, available, configured, and its auth status.
        Must NOT read user secrets or tokens.
        """
        ...

    @abstractmethod
    def execute_analysis(
        self,
        context: AnalysisContext,
        model_id: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[AnalysisResult, AnalysisRunRecord]:
        """
        Execute AI analysis for the given context.
        Returns validated AnalysisResult and detailed AnalysisRunRecord.
        """
        ...

    @abstractmethod
    def export_prompt(
        self,
        context: AnalysisContext,
        model_id: Optional[str] = None,
    ) -> str:
        """
        Export a sanitized, ready-to-use prompt for manual input into official CLIs.
        """
        ...
