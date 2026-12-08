"""Context Builder for AI Analysis Engine.

Integrates Step 5B log diagnostics and Step 6 Project Inspector findings
into an optimized, privacy-safe, token-budgeted prompt context.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from src.core.ai_analysis.models import AnalysisContext
from src.core.database import Database
from src.core.diagnostics.sanitizer import sanitize_command, sanitize_path
from src.core.models import normalize_project_path


def estimate_token_count(text: str) -> int:
    """
    Estimate token count for mixed Japanese/English text.
    Conservative heuristic:
    - ASCII words/numbers: ~4 chars per token
    - Non-ASCII (Japanese/CJK characters): ~1.2 chars per token
    """
    if not text:
        return 0
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    non_ascii_chars = len(text) - ascii_chars
    tokens = int(ascii_chars / 3.8) + int(non_ascii_chars * 0.9) + 5
    return max(1, tokens)


class AnalysisContextBuilder:
    """Builds token-budgeted, privacy-preserving analysis contexts for LLM engines."""

    VERSION = "1.0.0"
    MAX_DIAGNOSTICS_COUNT = 12
    TARGET_TOKEN_BUDGET = 3000
    MAX_BYTES_LIMIT = 20 * 1024  # 20 KB absolute safety limit

    def __init__(self, db: Database) -> None:
        self.db = db

    def build_context_for_project(
        self,
        project_id_or_path: str,
        target_period: Optional[dict[str, str]] = None,
    ) -> AnalysisContext:
        """
        Build analysis context for a registered project or a project path.
        """
        # 1. Resolve project info
        project_meta = self._resolve_project_meta(project_id_or_path)
        project_id = project_meta["project_id"]
        project_path = project_meta["project_path"]
        project_name = project_meta["project_name"]

        # 2. Gather usage summary
        usage_summary = self._gather_usage_summary(project_path, target_period)

        # 3. Gather and prioritize Step 5B log diagnostics
        top_diagnostics, omitted_count, log_evidence = self._gather_log_diagnostics(
            project_path, target_period
        )

        # 4. Gather Step 6 Project Inspector findings and scan summary
        inspector_summary, inspector_findings, insp_evidence = self._gather_inspector_data(
            project_id
        )

        # 5. Correlate log findings with inspector findings
        correlated_findings = self._correlate_findings(top_diagnostics, inspector_findings)

        # 6. Build combined evidence catalog for strict validation
        evidence_catalog: dict[str, str] = {}
        evidence_catalog.update(log_evidence)
        evidence_catalog.update(insp_evidence)

        # 7. Construct initial context model
        sanitized_path = sanitize_path(project_path) or project_name

        context = AnalysisContext(
            context_builder_version=self.VERSION,
            project_id=project_id,
            project_name=project_name,
            project_path_sanitized=sanitized_path,
            target_period=target_period,
            usage_summary=usage_summary,
            top_diagnostics=top_diagnostics,
            omitted_diagnostics_count=omitted_count,
            project_inspector_summary=inspector_summary,
            correlated_findings=correlated_findings,
            evidence_catalog=evidence_catalog,
        )

        # 8. Token budget and byte size optimization
        context = self._enforce_budget(context)

        # 9. Compute deterministic context hash
        context.context_hash = context.calculate_hash()
        return context

    def _resolve_project_meta(self, project_id_or_path: str) -> dict[str, Any]:
        """Resolve project_id, project_path, and project_name."""
        norm_path = normalize_project_path(project_id_or_path)

        with self.db._get_connection() as conn:
            # First, check inspector_projects by project_id
            row = conn.execute(
                "SELECT project_id, project_path, project_name FROM inspector_projects WHERE project_id = ?;",
                (project_id_or_path,),
            ).fetchone()
            if row:
                return {
                    "project_id": row["project_id"],
                    "project_path": row["project_path"],
                    "project_name": row["project_name"],
                }

            # Second, check by project_path
            row = conn.execute(
                "SELECT project_id, project_path, project_name FROM inspector_projects WHERE project_path = ?;",
                (norm_path,),
            ).fetchone()
            if row:
                return {
                    "project_id": row["project_id"],
                    "project_path": row["project_path"],
                    "project_name": row["project_name"],
                }

            # Third, fallback to synthesizing from session records
            row = conn.execute(
                "SELECT project_path FROM sessions WHERE project_path = ? LIMIT 1;",
                (norm_path,),
            ).fetchone()

            p_path = norm_path if row else project_id_or_path
            p_name = Path(p_path).name or "Project"
            from src.core.inspector.models import ProjectRegistration
            reg = ProjectRegistration.create(p_path)
            p_id = reg.project_id

            return {
                "project_id": p_id,
                "project_path": p_path,
                "project_name": p_name,
            }

    def _gather_usage_summary(
        self, project_path: str, target_period: Optional[dict[str, str]]
    ) -> dict[str, Any]:
        """Aggregate token usage and session statistics for the project."""
        query = """
        SELECT
            COUNT(*) as session_count,
            COALESCE(SUM(total_input_tokens), 0) as total_input,
            COALESCE(SUM(total_cached_tokens), 0) as total_cached,
            COALESCE(SUM(total_output_tokens), 0) as total_output,
            COALESCE(SUM(total_reasoning_tokens), 0) as total_reasoning,
            COALESCE(MAX(peak_context_tokens), 0) as peak_context,
            COALESCE(SUM(estimated_cost_usd), 0.0) as estimated_cost_usd,
            COALESCE(SUM(compaction_count), 0) as total_compactions
        FROM sessions
        WHERE project_path = ? AND is_profiler_internal = 0
        """
        params: list[Any] = [project_path]
        if target_period:
            if target_period.get("date_from"):
                query += " AND started_at >= ?"
                params.append(target_period["date_from"])
            if target_period.get("date_to"):
                query += " AND started_at <= ?"
                params.append(target_period["date_to"])

        with self.db._get_connection() as conn:
            row = conn.execute(query, params).fetchone()
            if not row or row["session_count"] == 0:
                return {
                    "session_count": 0,
                    "total_input_tokens": 0,
                    "total_cached_tokens": 0,
                    "total_output_tokens": 0,
                    "total_reasoning_tokens": 0,
                    "cache_efficiency_percent": 0.0,
                    "peak_context_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "total_compactions": 0,
                }

            total_input = row["total_input"]
            total_cached = row["total_cached"]
            cache_rate = (
                round((total_cached / total_input) * 100, 1)
                if total_input > 0
                else 0.0
            )

            return {
                "session_count": row["session_count"],
                "total_input_tokens": total_input,
                "total_cached_tokens": total_cached,
                "total_output_tokens": row["total_output"],
                "total_reasoning_tokens": row["total_reasoning"],
                "cache_efficiency_percent": cache_rate,
                "peak_context_tokens": row["peak_context"],
                "estimated_cost_usd": round(row["estimated_cost_usd"], 4),
                "total_compactions": row["total_compactions"],
            }

    def _gather_log_diagnostics(
        self, project_path: str, target_period: Optional[dict[str, str]]
    ) -> tuple[list[dict[str, Any]], int, dict[str, str]]:
        """
        Fetch and prioritize Step 5B log diagnostics.
        Returns: (top_diagnostics, omitted_count, evidence_catalog)
        """
        query = """
        SELECT
            d.finding_id,
            d.rule_id,
            d.severity,
            d.confidence,
            d.title,
            d.description,
            d.suggestion,
            d.caveats,
            d.evidence_json,
            d.related_events_count,
            s.raw_session_id
        FROM diagnostics d
        JOIN sessions s ON d.internal_session_id = s.internal_session_id
        WHERE s.project_path = ? AND s.is_profiler_internal = 0
        """
        params: list[Any] = [project_path]
        if target_period:
            if target_period.get("date_from"):
                query += " AND d.created_at >= ?"
                params.append(target_period["date_from"])
            if target_period.get("date_to"):
                query += " AND d.created_at <= ?"
                params.append(target_period["date_to"])

        with self.db._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()

        if not rows:
            return [], 0, {}

        # Priority weights: Severity (HIGH=3, WARNING=2, INFO=1), Confidence (CONFIRMED=2, SUSPECTED=1)
        sev_map = {"HIGH": 3, "WARNING": 2, "INFO": 1}
        conf_map = {"CONFIRMED": 2, "SUSPECTED": 1}

        # Sort all findings by priority
        sorted_rows = sorted(
            rows,
            key=lambda r: (
                sev_map.get(r["severity"], 0),
                conf_map.get(r["confidence"], 0),
                r["related_events_count"] or 0,
            ),
            reverse=True,
        )

        evidence_catalog: dict[str, str] = {}
        top_diagnostics: list[dict[str, Any]] = []

        # Allowlist extraction and summarization
        for r in sorted_rows:
            f_id = r["finding_id"]
            # Store in evidence catalog
            evidence_catalog[f_id] = f"[{r['rule_id']}] {r['title']}"

            if len(top_diagnostics) < self.MAX_DIAGNOSTICS_COUNT:
                # Parse evidence safely
                try:
                    ev_data = json.loads(r["evidence_json"]) if r["evidence_json"] else {}
                except Exception:
                    ev_data = {}

                # Sanitize evidence items
                sanitized_ev = self._sanitize_evidence_payload(ev_data)

                top_diagnostics.append(
                    {
                        "finding_id": f_id,
                        "rule_id": r["rule_id"],
                        "severity": r["severity"],
                        "confidence": r["confidence"],
                        "title": r["title"],
                        "evidence_summary": sanitized_ev,
                        "related_events_count": r["related_events_count"] or 1,
                    }
                )

        omitted_count = max(0, len(sorted_rows) - len(top_diagnostics))
        return top_diagnostics, omitted_count, evidence_catalog

    def _sanitize_evidence_payload(self, ev_data: dict[str, Any]) -> dict[str, Any]:
        """Extract only key numeric and identifier metrics, stripping any bulky text."""
        sanitized: dict[str, Any] = {}
        for k, v in ev_data.items():
            if k in ("file_path", "target_path", "path"):
                sanitized[k] = sanitize_path(str(v))
            elif k in ("command", "cmd"):
                sanitized[k] = sanitize_command(str(v), max_length=100)
            elif isinstance(v, (int, float, bool)):
                sanitized[k] = v
            elif isinstance(v, str) and len(v) < 120:
                sanitized[k] = sanitize_path(v)
            elif isinstance(v, list) and len(v) <= 5:
                sanitized[k] = [
                    sanitize_path(str(item)) if isinstance(item, str) else item
                    for item in v
                ]
        return sanitized

    def _gather_inspector_data(
        self, project_id: str
    ) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
        """Fetch Project Inspector scan summary and findings."""
        with self.db._get_connection() as conn:
            # Latest completed scan
            scan_row = conn.execute(
                """
                SELECT scan_id, total_files, total_dirs, total_size_bytes,
                       artifact_files, artifact_ratio_percent,
                       search_files_rg, search_files_no_ignore,
                       reduction_file_count, reduction_ratio_percent,
                       rg_available
                FROM inspector_scans
                WHERE project_id = ? AND status = 'COMPLETED'
                ORDER BY scanned_at DESC
                LIMIT 1;
                """,
                (project_id,),
            ).fetchone()

            if not scan_row:
                return None, [], {}

            scan_id = scan_row["scan_id"]
            inspector_summary = {
                "total_files": scan_row["total_files"],
                "total_dirs": scan_row["total_dirs"],
                "total_size_mb": round(scan_row["total_size_bytes"] / (1024 * 1024), 2),
                "artifact_files": scan_row["artifact_files"],
                "artifact_ratio_percent": scan_row["artifact_ratio_percent"],
                "rg_available": bool(scan_row["rg_available"]),
                "search_files_rg": scan_row["search_files_rg"],
                "search_files_no_ignore": scan_row["search_files_no_ignore"],
                "search_reduction_files": scan_row["reduction_file_count"],
                "search_reduction_percent": scan_row["reduction_ratio_percent"],
            }

            # Inspector findings (up to 5 key findings)
            find_rows = conn.execute(
                """
                SELECT finding_id, rule_id, severity, confidence, title,
                       current_state, related_log_rule_id
                FROM inspector_findings
                WHERE scan_id = ?
                ORDER BY
                    CASE severity WHEN 'HIGH' THEN 3 WHEN 'WARNING' THEN 2 ELSE 1 END DESC,
                    CASE confidence WHEN 'CONFIRMED' THEN 2 ELSE 1 END DESC
                LIMIT 5;
                """,
                (scan_id,),
            ).fetchall()

            inspector_findings: list[dict[str, Any]] = []
            insp_evidence: dict[str, str] = {}
            for fr in find_rows:
                fid = fr["finding_id"]
                insp_evidence[fid] = f"[{fr['rule_id']}] {fr['title']}"
                inspector_findings.append(
                    {
                        "finding_id": fid,
                        "rule_id": fr["rule_id"],
                        "severity": fr["severity"],
                        "confidence": fr["confidence"],
                        "title": fr["title"],
                        "current_state": fr["current_state"],
                        "related_log_rule_id": fr["related_log_rule_id"],
                    }
                )

            return inspector_summary, inspector_findings, insp_evidence

    def _correlate_findings(
        self,
        log_diagnostics: list[dict[str, Any]],
        inspector_findings: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Identify correlations between runtime log inefficiencies and static project structure."""
        correlations: list[dict[str, Any]] = []

        log_rules = {d["rule_id"] for d in log_diagnostics}

        for ifind in inspector_findings:
            rel_log_rule = ifind.get("related_log_rule_id")
            if rel_log_rule and rel_log_rule in log_rules:
                matching_logs = [d for d in log_diagnostics if d["rule_id"] == rel_log_rule]
                correlations.append(
                    {
                        "project_finding_id": ifind["finding_id"],
                        "project_rule_id": ifind["rule_id"],
                        "log_rule_id": rel_log_rule,
                        "matched_log_count": len(matching_logs),
                        "summary": (
                            f"Static inspection detected '{ifind['title']}' which directly correlates with "
                            f"{len(matching_logs)} occurrence(s) of '{rel_log_rule}' in execution logs."
                        ),
                    }
                )

        return correlations

    def _enforce_budget(self, context: AnalysisContext) -> AnalysisContext:
        """Enforce estimated token budget and byte size limits."""
        raw_json = json.dumps(context.model_dump(), ensure_ascii=False)
        est_tokens = estimate_token_count(raw_json)

        # If within budget, just set estimated tokens
        if est_tokens <= self.TARGET_TOKEN_BUDGET and len(raw_json.encode("utf-8")) <= self.MAX_BYTES_LIMIT:
            context.estimated_input_tokens = est_tokens
            return context

        # If over budget, incrementally trim lowest priority diagnostics
        while len(context.top_diagnostics) > 3:
            context.top_diagnostics.pop()  # remove lowest priority
            context.omitted_diagnostics_count += 1
            raw_json = json.dumps(context.model_dump(), ensure_ascii=False)
            est_tokens = estimate_token_count(raw_json)
            if est_tokens <= self.TARGET_TOKEN_BUDGET and len(raw_json.encode("utf-8")) <= self.MAX_BYTES_LIMIT:
                break

        context.estimated_input_tokens = est_tokens
        return context
