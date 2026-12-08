"""Project Inspector Diagnostic Engine."""

from __future__ import annotations

import logging
from typing import Optional

from src.core.inspector.models import InspectorFinding, ProjectScanSummary
from src.core.inspector.rules import (
    BaseInspectorRule,
    DeepDirectoryRule,
    DuplicateInstructionFilesRule,
    GeneratedArtifactsRule,
    InspectorContext,
    LargeDocumentationRule,
    ProjectScanScopeRule,
    SearchIgnoreCoverageRule,
)
from src.core.models import DiagnosticFinding

logger = logging.getLogger(__name__)


class ProjectInspectorEngine:
    """
    Executes all Project Inspector static diagnostic rules against a ProjectScanSummary.
    Supports linking with historical log diagnostics.
    """

    def __init__(self, rules: Optional[list[BaseInspectorRule]] = None) -> None:
        self.rules: list[BaseInspectorRule] = rules or [
            SearchIgnoreCoverageRule(),
            GeneratedArtifactsRule(),
            LargeDocumentationRule(),
            DuplicateInstructionFilesRule(),
            DeepDirectoryRule(),
            ProjectScanScopeRule(),
        ]

    def evaluate(
        self,
        summary: ProjectScanSummary,
        linked_log_diagnostics: Optional[list[DiagnosticFinding]] = None,
        session_count: int = 0,
    ) -> list[InspectorFinding]:
        """Run all rules in isolation and gather findings."""
        context = InspectorContext(
            summary=summary,
            linked_log_diagnostics=linked_log_diagnostics or [],
            session_count=session_count,
        )

        all_findings: list[InspectorFinding] = []
        for rule in self.rules:
            try:
                findings = rule.evaluate(context)
                all_findings.extend(findings)
            except Exception as e:
                logger.exception(f"Error evaluating inspector rule {rule.rule_id}: {e}")

        # Deterministic sort: HIGH -> WARNING -> INFO, then rule_id
        severity_order = {"HIGH": 0, "WARNING": 1, "INFO": 2}
        all_findings.sort(
            key=lambda f: (severity_order.get(f.severity.value, 3), f.rule_id, f.title)
        )
        return all_findings
