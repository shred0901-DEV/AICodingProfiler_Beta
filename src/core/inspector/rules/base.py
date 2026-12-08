"""Base class and context for Project Inspector diagnostic rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from typing import Any, Optional

from src.core.inspector.models import InspectorFinding, ProjectScanSummary
from src.core.models import DiagnosticConfidence, DiagnosticFinding, DiagnosticSeverity


@dataclass
class InspectorContext:
    """Context passed to Project Inspector rules."""
    summary: ProjectScanSummary
    linked_log_diagnostics: list[DiagnosticFinding] = field(default_factory=list)
    session_count: int = 0


class BaseInspectorRule(ABC):
    """Abstract base rule for Project Inspector static diagnostics."""

    rule_id: str
    name_ja: str
    name_en: str
    category: str  # 'search_ignore', 'artifacts', 'documentation', 'structure', 'log_correlation'

    @abstractmethod
    def evaluate(self, context: InspectorContext) -> list[InspectorFinding]:
        """Evaluate project scan summary and return findings (empty if healthy)."""
        raise NotImplementedError

    def create_finding(
        self,
        context: InspectorContext,
        severity: DiagnosticSeverity,
        confidence: DiagnosticConfidence,
        title: str,
        description: str,
        evidence: dict[str, Any],
        current_state: str,
        suggestion: str,
        caveats: str,
        related_log_rule_id: Optional[str] = None,
        key: Optional[str] = None,
    ) -> InspectorFinding:
        """Helper to create a deterministic, well-typed InspectorFinding."""
        k = key or self.rule_id
        seed = f"{context.summary.project_id}:{context.summary.scan_id}:{self.rule_id}:{k}"
        fid = f"insp_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"

        return InspectorFinding(
            finding_id=fid,
            scan_id=context.summary.scan_id,
            project_id=context.summary.project_id,
            rule_id=self.rule_id,
            severity=severity,
            confidence=confidence,
            title=title,
            description=description,
            evidence=evidence,
            current_state=current_state,
            suggestion=suggestion,
            caveats=caveats,
            related_log_rule_id=related_log_rule_id,
            created_at=datetime.now(timezone.utc),
        )
