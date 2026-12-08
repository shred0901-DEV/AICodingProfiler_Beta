"""Cache and SQLite persistence manager for AI Analysis Engine."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from typing import Any, Optional

from src.core.ai_analysis.models import (
    AIProviderType,
    AnalysisFinding,
    AnalysisResult,
    AnalysisRunRecord,
)
from src.core.database import Database

logger = logging.getLogger(__name__)


def generate_cache_key(
    project_id: str,
    context_hash: str,
    context_builder_version: str,
    prompt_version: str,
    provider_id: str,
    cli_version: Optional[str],
    model_id: str,
    language: str = "ja",
    schema_version: str = "1.0.0",
) -> str:
    """Generate deterministic SHA-256 cache key for an analysis run."""
    raw = (
        f"{project_id}:{context_hash}:{context_builder_version}:"
        f"{prompt_version}:{provider_id}:{cli_version or 'none'}:"
        f"{model_id}:{language}:{schema_version}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class AnalysisCacheManager:
    """Manages cached AI analysis results in SQLite database."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def get_cached_result(self, cache_key: str) -> Optional[tuple[AnalysisResult, AnalysisRunRecord]]:
        """
        Check if a valid cached result exists for the given cache key.
        Returns: (AnalysisResult, AnalysisRunRecord) or None
        """
        with self.db._get_connection() as conn:
            # 1. Fetch latest completed run for this cache key
            run_row = conn.execute(
                """
                SELECT run_id, project_id, provider_id, model_id, cli_version,
                       context_hash, cache_key, status, prompt_tokens,
                       completion_tokens, cached_tokens, total_tokens,
                       reasoning_tokens, estimated_prompt_tokens, input_overhead_tokens,
                       unexpected_tool_calls_detected,
                       execution_time_ms, cli_session_id, is_profiler_internal,
                       created_at
                FROM ai_analysis_runs
                WHERE cache_key = ? AND status = 'COMPLETED'
                ORDER BY created_at DESC
                LIMIT 1;
                """,
                (cache_key,),
            ).fetchone()

            if not run_row:
                return None

            run_id = run_row["run_id"]

            # 2. Fetch analysis result
            res_row = conn.execute(
                """
                SELECT result_id, run_id, project_id, cache_key, summary,
                       root_cause_hypothesis, limitations, context_builder_version,
                       prompt_version, schema_version, created_at
                FROM ai_analysis_results
                WHERE run_id = ?;
                """,
                (run_id,),
            ).fetchone()

            if not res_row:
                return None

            result_id = res_row["result_id"]

            # 3. Fetch findings
            find_rows = conn.execute(
                """
                SELECT finding_id, result_id, priority, title, finding_type,
                       description, recommendation, expected_effect, caveats,
                       verification_steps_json, evidence_ids_json
                FROM ai_analysis_findings
                WHERE result_id = ?
                ORDER BY priority ASC;
                """,
                (result_id,),
            ).fetchall()

            findings: list[AnalysisFinding] = []
            for fr in find_rows:
                v_steps = json.loads(fr["verification_steps_json"]) if fr["verification_steps_json"] else []
                ev_ids = json.loads(fr["evidence_ids_json"]) if fr["evidence_ids_json"] else []
                findings.append(
                    AnalysisFinding(
                        finding_id=fr["finding_id"],
                        priority=fr["priority"],
                        title=fr["title"],
                        finding_type=fr["finding_type"],
                        description=fr["description"],
                        recommendation=fr["recommendation"],
                        expected_effect=fr["expected_effect"],
                        caveats=fr["caveats"],
                        verification_steps=v_steps,
                        evidence_ids=ev_ids,
                    )
                )

            # Reconstruct models
            result = AnalysisResult(
                result_id=res_row["result_id"],
                run_id=res_row["run_id"],
                project_id=res_row["project_id"],
                summary=res_row["summary"],
                root_cause_hypothesis=res_row["root_cause_hypothesis"],
                findings=findings,
                limitations=res_row["limitations"],
                context_builder_version=res_row["context_builder_version"],
                prompt_version=res_row["prompt_version"],
                schema_version=res_row["schema_version"],
                created_at=datetime.fromisoformat(res_row["created_at"]),
            )

            run_record = AnalysisRunRecord(
                run_id=run_row["run_id"],
                project_id=run_row["project_id"],
                provider_id=AIProviderType(run_row["provider_id"]),
                model_id=run_row["model_id"],
                cli_version=run_row["cli_version"],
                context_hash=run_row["context_hash"],
                cache_key=run_row["cache_key"],
                status=run_row["status"],
                prompt_tokens=run_row["prompt_tokens"],
                completion_tokens=run_row["completion_tokens"],
                cached_tokens=run_row["cached_tokens"],
                reasoning_tokens=run_row["reasoning_tokens"] if "reasoning_tokens" in run_row.keys() else None,
                total_tokens=run_row["total_tokens"],
                estimated_prompt_tokens=run_row["estimated_prompt_tokens"] if "estimated_prompt_tokens" in run_row.keys() else None,
                input_overhead_tokens=run_row["input_overhead_tokens"] if "input_overhead_tokens" in run_row.keys() else None,
                unexpected_tool_calls_detected=bool(run_row["unexpected_tool_calls_detected"]) if "unexpected_tool_calls_detected" in run_row.keys() else False,
                execution_time_ms=run_row["execution_time_ms"],
                is_cached=True,
                cli_session_id=run_row["cli_session_id"],
                is_profiler_internal=bool(run_row["is_profiler_internal"]),
                created_at=datetime.fromisoformat(run_row["created_at"]),
            )

            return result, run_record

    def save_analysis(
        self,
        result: AnalysisResult,
        run_record: AnalysisRunRecord,
    ) -> None:
        """Atomically persist analysis run, result, and findings."""
        with self.db.transaction() as conn:
            # 1. Insert run record
            conn.execute(
                """
                INSERT INTO ai_analysis_runs (
                    run_id, project_id, provider_id, model_id, cli_version,
                    context_hash, cache_key, status, prompt_tokens,
                    completion_tokens, cached_tokens, total_tokens,
                    reasoning_tokens, estimated_prompt_tokens, input_overhead_tokens,
                    unexpected_tool_calls_detected,
                    execution_time_ms, is_cached, error_message,
                    cli_session_id, is_profiler_internal, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_record.run_id,
                    run_record.project_id,
                    run_record.provider_id.value,
                    run_record.model_id,
                    run_record.cli_version,
                    run_record.context_hash,
                    run_record.cache_key,
                    run_record.status,
                    run_record.prompt_tokens,
                    run_record.completion_tokens,
                    run_record.cached_tokens,
                    run_record.total_tokens,
                    run_record.reasoning_tokens,
                    run_record.estimated_prompt_tokens,
                    run_record.input_overhead_tokens,
                    1 if run_record.unexpected_tool_calls_detected else 0,
                    run_record.execution_time_ms,
                    1 if run_record.is_cached else 0,
                    run_record.error_message,
                    run_record.cli_session_id,
                    1 if run_record.is_profiler_internal else 0,
                    run_record.created_at.isoformat(),
                ),
            )

            # 2. Insert result
            conn.execute(
                """
                INSERT INTO ai_analysis_results (
                    result_id, run_id, project_id, cache_key, summary,
                    root_cause_hypothesis, limitations, context_builder_version,
                    prompt_version, schema_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    result.result_id,
                    result.run_id,
                    result.project_id,
                    run_record.cache_key,
                    result.summary,
                    result.root_cause_hypothesis,
                    result.limitations,
                    result.context_builder_version,
                    result.prompt_version,
                    result.schema_version,
                    result.created_at.isoformat(),
                ),
            )

            # 3. Insert findings
            for finding in result.findings:
                conn.execute(
                    """
                    INSERT INTO ai_analysis_findings (
                        finding_id, result_id, priority, title, finding_type,
                        description, recommendation, expected_effect, caveats,
                        verification_steps_json, evidence_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        finding.finding_id,
                        result.result_id,
                        finding.priority,
                        finding.title,
                        finding.finding_type,
                        finding.description,
                        finding.recommendation,
                        finding.expected_effect,
                        finding.caveats,
                        json.dumps(finding.verification_steps, ensure_ascii=False),
                        json.dumps(finding.evidence_ids, ensure_ascii=False),
                    ),
                )

            # 4. If a CLI session ID was captured, mark matching session as internal
            if run_record.cli_session_id:
                conn.execute(
                    """
                    UPDATE sessions
                    SET is_profiler_internal = 1
                    WHERE raw_session_id = ? OR internal_session_id LIKE ?;
                    """,
                    (run_record.cli_session_id, f"%:{run_record.cli_session_id}"),
                )

    def get_analysis_history(self, project_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Fetch list of previous analysis runs for a project."""
        with self.db._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT r.run_id, r.project_id, r.provider_id, r.model_id,
                       r.status, r.prompt_tokens, r.completion_tokens,
                       r.cached_tokens, r.reasoning_tokens, r.total_tokens,
                       r.estimated_prompt_tokens, r.input_overhead_tokens,
                       r.unexpected_tool_calls_detected,
                       r.execution_time_ms, r.is_cached,
                       r.created_at, res.result_id, res.summary,
                       COUNT(f.finding_id) as findings_count
                FROM ai_analysis_runs r
                LEFT JOIN ai_analysis_results res ON r.run_id = res.run_id
                LEFT JOIN ai_analysis_findings f ON res.result_id = f.result_id
                WHERE r.project_id = ?
                GROUP BY r.run_id
                ORDER BY r.created_at DESC
                LIMIT ?;
                """,
                (project_id, limit),
            ).fetchall()

            history: list[dict[str, Any]] = []
            for row in rows:
                history.append(
                    {
                        "run_id": row["run_id"],
                        "project_id": row["project_id"],
                        "provider_id": row["provider_id"],
                        "model_id": row["model_id"],
                        "status": row["status"],
                        "prompt_tokens": row["prompt_tokens"],
                        "completion_tokens": row["completion_tokens"],
                        "cached_tokens": row["cached_tokens"] if "cached_tokens" in row.keys() else None,
                        "reasoning_tokens": row["reasoning_tokens"] if "reasoning_tokens" in row.keys() else None,
                        "total_tokens": row["total_tokens"],
                        "estimated_prompt_tokens": row["estimated_prompt_tokens"] if "estimated_prompt_tokens" in row.keys() else None,
                        "input_overhead_tokens": row["input_overhead_tokens"] if "input_overhead_tokens" in row.keys() else None,
                        "unexpected_tool_calls_detected": bool(row["unexpected_tool_calls_detected"]) if "unexpected_tool_calls_detected" in row.keys() else False,
                        "execution_time_ms": row["execution_time_ms"],
                        "is_cached": bool(row["is_cached"]),
                        "created_at": row["created_at"],
                        "result_id": row["result_id"],
                        "summary": row["summary"],
                        "findings_count": row["findings_count"],
                    }
                )
            return history
