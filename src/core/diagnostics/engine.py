"""Diagnostic Engine for evaluating inefficiency patterns across sessions."""

from __future__ import annotations

import logging
import time
from typing import Optional, Sequence

from src.core.database import Database
from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.diagnostics.rules import (
    BroadFileSearchRule,
    CacheEfficiencyRule,
    ContextBloatRule,
    FrequentCompactionRule,
    RepeatedCommandRule,
    RepeatedFileReadRule,
    TruncatedOutputRule,
)
from src.core.models import (
    DiagnosticFinding,
    DiagnosticSeverity,
    SessionSummary,
)

logger = logging.getLogger(__name__)


class DiagnosticEngine:
    """
    Orchestrates execution of all diagnostic rules for sessions.
    Operates strictly locally without any LLM API calls, preserving full privacy.
    """

    def __init__(self, db: Database, rules: Optional[Sequence[BaseDiagnosticRule]] = None) -> None:
        self.db = db
        if rules is not None:
            self.rules: list[BaseDiagnosticRule] = list(rules)
        else:
            self.rules = [
                ContextBloatRule(),
                FrequentCompactionRule(),
                CacheEfficiencyRule(),
                BroadFileSearchRule(),
                RepeatedFileReadRule(),
                TruncatedOutputRule(),
                RepeatedCommandRule(),
            ]

    def run_for_session(
        self, internal_session_id: str, save_to_db: bool = True
    ) -> list[DiagnosticFinding]:
        """
        Run all diagnostic rules for a single session.
        If save_to_db is True, cleanly persists findings and updates session diagnostic counts.
        """
        session = self.db.get_session(internal_session_id)
        if not session:
            return []

        events = self.db.get_events_for_session(internal_session_id)
        tool_events = self.db.get_tool_events_for_session(internal_session_id)

        context = DiagnosticContext(
            session=session,
            events=events,
            tool_events=tool_events,
            estimated_cost_usd=session.estimated_cost_usd,
        )

        all_findings: list[DiagnosticFinding] = []
        for rule in self.rules:
            try:
                findings = rule.evaluate(context)
                if findings:
                    all_findings.extend(findings)
            except Exception as e:
                logger.error(
                    "Rule %s failed for session %s: %s",
                    getattr(rule, "rule_id", str(rule)),
                    internal_session_id,
                    e,
                    exc_info=True,
                )

        if save_to_db:
            self.db.save_diagnostics_for_session(internal_session_id, all_findings)

        return all_findings

    def run_all_sessions(
        self, session_ids: Optional[Sequence[str]] = None
    ) -> dict[str, Any]:
        """
        Run diagnostics for all (or specified) sessions.
        Returns execution statistics (evaluated sessions, total findings, duration).
        """
        start_time = time.perf_counter()

        if session_ids is None:
            with self.db._get_connection() as conn:
                cursor = conn.execute("SELECT internal_session_id FROM sessions ORDER BY started_at DESC")
                target_ids = [row[0] for row in cursor.fetchall()]
        else:
            target_ids = list(session_ids)

        total_findings = 0
        sessions_with_findings = 0

        for sid in target_ids:
            findings = self.run_for_session(sid, save_to_db=True)
            if findings:
                total_findings += len(findings)
                sessions_with_findings += 1

        elapsed = time.perf_counter() - start_time

        return {
            "evaluated_sessions": len(target_ids),
            "sessions_with_findings": sessions_with_findings,
            "total_findings": total_findings,
            "elapsed_seconds": round(elapsed, 3),
        }
