"""Base classes and evaluation context for diagnostic rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
from typing import Any, Optional, Sequence

from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
    NormalizedUsageEvent,
    SessionSummary,
    ToolExecutionEvent,
)


@dataclass
class DiagnosticContext:
    """
    Context passed to each diagnostic rule for a single session.
    Provides verified session summary, time-ordered usage events,
    and extracted tool execution metadata.
    """
    session: SessionSummary
    events: list[NormalizedUsageEvent] = field(default_factory=list)
    tool_events: list[ToolExecutionEvent] = field(default_factory=list)
    estimated_cost_usd: Optional[float] = None


class BaseDiagnosticRule(ABC):
    """
    Abstract base class for diagnostic rules.
    Each rule is an independent module with clear evidence metrics and conservative thresholds.
    """

    rule_id: str
    name_ja: str
    name_en: str
    category: str  # 'context', 'cache', 'tool'

    @abstractmethod
    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        """
        Evaluate efficiency patterns for the given session context.
        Returns a list of DiagnosticFinding instances (empty if no inefficiency found).
        """
        raise NotImplementedError

    def create_finding(
        self,
        context: DiagnosticContext,
        severity: DiagnosticSeverity,
        confidence: DiagnosticConfidence,
        title: str,
        description: str,
        evidence: dict[str, Any],
        suggestion: str,
        caveats: str,
        related_tool_info: Optional[dict[str, Any]] = None,
        related_events_count: int = 0,
        sub_key: str = "",
    ) -> DiagnosticFinding:
        """
        Helper method to construct a deterministic DiagnosticFinding.
        Uses SHA-256 hash of session ID + rule ID + sub_key for finding_id.
        """
        hash_src = f"{context.session.internal_session_id}:{self.rule_id}:{sub_key}"
        finding_id = hashlib.sha256(hash_src.encode("utf-8")).hexdigest()[:32]

        first_ts = context.session.started_at
        last_ts = context.session.ended_at or first_ts

        return DiagnosticFinding(
            finding_id=finding_id,
            rule_id=self.rule_id,
            internal_session_id=context.session.internal_session_id,
            raw_session_id=context.session.raw_session_id,
            provider=context.session.provider,
            severity=severity,
            confidence=confidence,
            title=title,
            description=description,
            evidence=evidence,
            suggestion=suggestion,
            caveats=caveats,
            related_tool_info=related_tool_info,
            related_events_count=related_events_count,
            first_detected_at=first_ts,
            last_detected_at=last_ts,
            estimated_cost_impact=context.estimated_cost_usd or context.session.estimated_cost_usd,
        )
