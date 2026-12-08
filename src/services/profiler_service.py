"""Profiler service coordinating log discovery, parsing, and data retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import glob
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable, Optional

from src.adapters.antigravity import AntigravityLogAdapter
from src.adapters.claude_code import ClaudeCodeLogAdapter
from src.adapters.codex import CodexLogAdapter
from src.core.database import Database
from src.core.models import (
    DetectionStatus,
    ProviderStatusRecord,
    SessionSummary,
    ToolProvider,
    build_internal_session_id,
    normalize_project_path,
)
from src.core.reader import JsonlIncrementalReader
from src.core.ai_analysis.service import AIAnalysisService
from src.core.ai_analysis.models import AIProviderType, RunAnalysisRequest

logger = logging.getLogger(__name__)


@dataclass
class SyncProgress:
    """Current state of a sync/scan operation."""
    is_syncing: bool = False
    progress_percent: int = 0
    current_action: str = "Idle"
    items_completed: int = 0
    total_items: int = 0
    events_inserted: int = 0
    errors: list[str] = field(default_factory=list)
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None


def _safe_exists(p: Path | str) -> bool:
    """Check existence safely without crashing on permission errors."""
    try:
        return Path(p).exists()
    except (PermissionError, OSError):
        return False


def _safe_get_size(p: Path | str) -> int:
    """Get file size safely."""
    try:
        return os.path.getsize(str(p))
    except (PermissionError, OSError):
        return 0


class ProfilerService:
    """
    Coordinates data ingestion from tool logs and provides data access for UI.
    Thread-safe and non-blocking for background synchronization.
    """

    def __init__(self, db: Optional[Database] = None) -> None:
        self.db = db or Database()
        self.codex_adapter = CodexLogAdapter()
        self.antigravity_adapter = AntigravityLogAdapter()
        self.claude_code_adapter = ClaudeCodeLogAdapter()
        self.reader = JsonlIncrementalReader()

        self._lock = threading.Lock()
        self._progress = SyncProgress()
        self._sync_thread: Optional[threading.Thread] = None

        self._inspector_scanners: dict[str, Any] = {}
        self._inspector_progress: dict[str, dict[str, Any]] = {}

        self.ai_service = AIAnalysisService(self.db)
        self._ai_progress: dict[str, dict[str, Any]] = {}

    @property
    def progress(self) -> SyncProgress:
        with self._lock:
            # Return copy of state
            return SyncProgress(
                is_syncing=self._progress.is_syncing,
                progress_percent=self._progress.progress_percent,
                current_action=self._progress.current_action,
                items_completed=self._progress.items_completed,
                total_items=self._progress.total_items,
                events_inserted=self._progress.events_inserted,
                errors=list(self._progress.errors),
                started_at=self._progress.started_at,
                finished_at=self._progress.finished_at,
            )

    def _update_progress(
        self,
        action: Optional[str] = None,
        inc_completed: int = 0,
        add_events: int = 0,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            if action is not None:
                self._progress.current_action = action
            self._progress.items_completed += inc_completed
            self._progress.events_inserted += add_events
            if error:
                self._progress.errors.append(error)

            if self._progress.total_items > 0:
                pct = int((self._progress.items_completed / self._progress.total_items) * 100)
                self._progress.progress_percent = min(100, max(0, pct))

    def start_background_sync(
        self, on_complete: Optional[Callable[[SyncProgress], None]] = None
    ) -> bool:
        """
        Start log synchronization in a background thread if not already running.
        Returns True if started, False if already running.
        """
        with self._lock:
            if self._progress.is_syncing:
                return False

            self._progress = SyncProgress(
                is_syncing=True,
                progress_percent=0,
                current_action="Starting log scan...",
                items_completed=0,
                total_items=0,
                events_inserted=0,
                errors=[],
                started_at=datetime.now(timezone.utc),
            )

        def _worker() -> None:
            try:
                self.sync_all_logs()
            except Exception as e:
                logger.exception("Error during background sync")
                with self._lock:
                    self._progress.errors.append(f"Fatal sync error: {e}")
            finally:
                with self._lock:
                    self._progress.is_syncing = False
                    self._progress.progress_percent = 100
                    self._progress.current_action = "Completed"
                    self._progress.finished_at = datetime.now(timezone.utc)
                if on_complete:
                    try:
                        on_complete(self.progress)
                    except Exception:
                        pass

        self._sync_thread = threading.Thread(target=_worker, daemon=True)
        self._sync_thread.start()
        return True

    def sync_all_logs(self) -> dict[str, Any]:
        """
        Synchronize all supported tools (Codex, Antigravity) synchronously.
        Can be called directly or via background thread.
        """
        home = Path.home()
        codex_dir = Path(os.getenv("CODEX_LOGS_DIR", str(home / ".codex" / "sessions")))
        antigravity_dir = Path(os.getenv("ANTIGRAVITY_LOGS_DIR", str(home / ".gemini" / "antigravity")))
        claude_code_dir = Path(os.getenv("CLAUDE_CODE_LOGS_DIR", str(home / ".claude" / "projects")))

        # 1. Discover Codex log files and session metadata
        codex_files: list[str] = []
        codex_metadata: dict[str, dict[str, Any]] = {}
        codex_base = codex_dir.parent if codex_dir.name == "sessions" else codex_dir
        try:
            codex_metadata = self.codex_adapter.read_session_index_metadata(codex_base)
            if codex_metadata:
                self.codex_adapter.set_session_titles(
                    {sid: m["title"] for sid, m in codex_metadata.items() if m.get("title")}
                )
        except Exception as e:
            self._update_progress(error=f"Codex session index read warning: {e}")

        try:
            if _safe_exists(codex_dir):
                codex_files = sorted(
                    glob.glob(str(codex_dir / "**" / "*.jsonl"), recursive=True)
                )
                self.db.upsert_provider_status(
                    ToolProvider.CODEX,
                    DetectionStatus.DETECTED,
                    log_directory=str(codex_dir),
                    file_count=len(codex_files),
                )
            else:
                self.db.upsert_provider_status(
                    ToolProvider.CODEX,
                    DetectionStatus.NOT_FOUND,
                    log_directory=str(codex_dir),
                    file_count=0,
                )
        except Exception as e:
            self._update_progress(error=f"Codex discovery error: {e}")
            self.db.upsert_provider_status(
                ToolProvider.CODEX,
                DetectionStatus.READ_ERROR,
                log_directory=str(codex_dir),
                file_count=0,
            )

        # 2. Discover Antigravity metadata & transcripts
        antigravity_db = antigravity_dir / "conversation_summaries.db"
        brain_dir = antigravity_dir / "brain"
        antigravity_files: list[Path] = []
        antigravity_metadata: dict[str, dict[str, Any]] = {}

        try:
            if _safe_exists(antigravity_dir):
                if _safe_exists(antigravity_db):
                    try:
                        antigravity_metadata = self.antigravity_adapter.read_conversation_summaries_metadata(antigravity_db)
                    except Exception as e:
                        self._update_progress(error=f"Antigravity metadata read warning: {e}")

                if _safe_exists(brain_dir):
                    try:
                        for item in brain_dir.iterdir():
                            try:
                                if item.is_dir():
                                    tf = item / ".system_generated" / "logs" / "transcript.jsonl"
                                    if _safe_exists(tf):
                                        antigravity_files.append(tf)
                            except (PermissionError, OSError):
                                continue
                    except Exception as e:
                        self._update_progress(error=f"Antigravity transcript scan warning: {e}")

                self.db.upsert_provider_status(
                    ToolProvider.ANTIGRAVITY,
                    DetectionStatus.DETECTED if (_safe_exists(antigravity_db) or len(antigravity_files) > 0) else DetectionStatus.NOT_FOUND,
                    log_directory=str(antigravity_dir),
                    file_count=len(antigravity_files),
                )
            else:
                self.db.upsert_provider_status(
                    ToolProvider.ANTIGRAVITY,
                    DetectionStatus.NOT_FOUND,
                    log_directory=str(antigravity_dir),
                    file_count=0,
                )
        except Exception as e:
            self._update_progress(error=f"Antigravity discovery error: {e}")
            self.db.upsert_provider_status(
                ToolProvider.ANTIGRAVITY,
                DetectionStatus.READ_ERROR,
                log_directory=str(antigravity_dir),
                file_count=0,
            )

        # 3. Discover Claude Code log files
        claude_code_files: list[str] = []
        try:
            if _safe_exists(claude_code_dir):
                claude_code_files = sorted(
                    glob.glob(str(claude_code_dir / "**" / "*.jsonl"), recursive=True)
                )
                self.db.upsert_provider_status(
                    ToolProvider.CLAUDE_CODE,
                    DetectionStatus.DETECTED,
                    log_directory=str(claude_code_dir),
                    file_count=len(claude_code_files),
                )
            else:
                self.db.upsert_provider_status(
                    ToolProvider.CLAUDE_CODE,
                    DetectionStatus.NOT_FOUND,
                    log_directory=str(claude_code_dir),
                    file_count=0,
                )
        except Exception as e:
            self._update_progress(error=f"Claude Code discovery error: {e}")
            self.db.upsert_provider_status(
                ToolProvider.CLAUDE_CODE,
                DetectionStatus.READ_ERROR,
                log_directory=str(claude_code_dir),
                file_count=0,
            )

        total_work = (
            len(codex_files)
            + len(antigravity_files)
            + len(claude_code_files)
            + (len(antigravity_metadata) if antigravity_metadata else 0)
        )
        with self._lock:
            self._progress.total_items = max(1, total_work)

        total_inserted = 0

        # --- Process Codex Files ---
        for i, c_file in enumerate(codex_files):
            f_name = os.path.basename(c_file)
            self._update_progress(action=f"Parsing Codex: {f_name}")
            try:
                inserted = self.codex_adapter.process_and_save(c_file, self.db, self.reader)
                total_inserted += inserted
                self._update_progress(inc_completed=1, add_events=inserted)
            except Exception as e:
                logger.warning(f"Failed parsing Codex log {c_file}: {e}")
                self._update_progress(inc_completed=1, error=f"Codex parse error ({f_name}): {e}")

        # --- Update official Codex Chat Titles in SQLite ---
        if codex_metadata:
            self._update_progress(action="Updating Codex session titles...")
            with self.db.transaction() as conn:
                now_iso = datetime.now(timezone.utc).isoformat()
                for sid, meta in codex_metadata.items():
                    if meta.get("title"):
                        internal_id = build_internal_session_id(ToolProvider.CODEX, sid)
                        cursor = conn.execute(
                            "SELECT total_input_tokens FROM sessions WHERE internal_session_id = ?",
                            (internal_id,),
                        )
                        if cursor.fetchone() is not None:
                            conn.execute(
                                """
                                UPDATE sessions SET
                                    title = ?,
                                    updated_at = ?
                                WHERE internal_session_id = ?
                                """,
                                (meta["title"], now_iso, internal_id),
                            )
                # Ensure sessions without an official chat title have title = NULL (display ID only)
                cursor = conn.execute(
                    "SELECT internal_session_id, raw_session_id, title FROM sessions WHERE provider = ?",
                    (ToolProvider.CODEX.value,),
                )
                for row in cursor.fetchall():
                    raw_sid = row["raw_session_id"]
                    if raw_sid not in codex_metadata or not codex_metadata[raw_sid].get("title"):
                        if row["title"] is not None:
                            conn.execute(
                                "UPDATE sessions SET title = NULL WHERE internal_session_id = ?",
                                (row["internal_session_id"],),
                            )

        # --- Process Claude Code Files ---
        for cc_file in claude_code_files:
            f_name = os.path.basename(cc_file)
            self._update_progress(action=f"Parsing Claude Code: {f_name}")
            try:
                inserted = self.claude_code_adapter.process_and_save(cc_file, self.db, self.reader)
                total_inserted += inserted
                self._update_progress(inc_completed=1, add_events=inserted)
            except Exception as e:
                logger.warning(f"Failed parsing Claude Code log {cc_file}: {e}")
                self._update_progress(inc_completed=1, error=f"Claude Code parse error ({f_name}): {e}")

        # --- Process Antigravity Transcript Files ---
        for i, a_file in enumerate(antigravity_files):
            conv_id = self.antigravity_adapter.extract_session_id_from_path(str(a_file))
            short_id = conv_id[:8] if conv_id else "unknown"
            self._update_progress(action=f"Parsing Antigravity: {short_id}")
            try:
                inserted = self.antigravity_adapter.process_and_save(a_file, self.db, self.reader)
                total_inserted += inserted
                self._update_progress(inc_completed=1, add_events=inserted)
            except Exception as e:
                logger.warning(f"Failed parsing Antigravity transcript {a_file}: {e}")
                self._update_progress(inc_completed=1, error=f"Antigravity parse error ({short_id}): {e}")

        # --- Register Antigravity Metadata-Only Sessions (Unparsed) ---
        if antigravity_metadata:
            self._update_progress(action="Registering Antigravity session catalog...")
            with self.db.transaction() as conn:
                for conv_id, meta in antigravity_metadata.items():
                    internal_id = build_internal_session_id(ToolProvider.ANTIGRAVITY, conv_id)
                    # Check if session already exists
                    cursor = conn.execute(
                        "SELECT total_input_tokens FROM sessions WHERE internal_session_id = ?",
                        (internal_id,),
                    )
                    row = cursor.fetchone()

                    now_iso = datetime.now(timezone.utc).isoformat()
                    started_iso = meta["started_at"].isoformat() if meta.get("started_at") else now_iso
                    ended_iso = meta["ended_at"].isoformat() if meta.get("ended_at") else None

                    if row is None:
                        # Insert as metadata-only session (total_input_tokens is NULL)
                        conn.execute(
                            """
                            INSERT INTO sessions (
                                internal_session_id, raw_session_id, provider, title, project_path,
                                started_at, ended_at, total_input_tokens, total_cached_tokens,
                                total_output_tokens, total_reasoning_tokens, total_api_calls,
                                total_estimated_api_calls, total_usage_records, compaction_count,
                                peak_context_tokens, context_window_capacity, estimated_cost_usd,
                                created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL, NULL, NULL, ?, ?)
                            """,
                            (
                                internal_id,
                                conv_id,
                                ToolProvider.ANTIGRAVITY.value,
                                meta.get("title"),
                                meta.get("project_path"),
                                started_iso,
                                ended_iso,
                                now_iso,
                                now_iso,
                            ),
                        )
                    else:
                        # Session exists: update title / project_path without overwriting parsed tokens
                        # If session is metadata-only (row[0] is None), also refresh started_at / ended_at from real timestamps
                        if row[0] is None and meta.get("started_at"):
                            conn.execute(
                                """
                                UPDATE sessions SET
                                    title = COALESCE(?, title),
                                    project_path = COALESCE(?, project_path),
                                    started_at = ?,
                                    ended_at = COALESCE(?, ended_at),
                                    updated_at = ?
                                WHERE internal_session_id = ?
                                """,
                                (meta.get("title"), meta.get("project_path"), started_iso, ended_iso, now_iso, internal_id),
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE sessions SET
                                    title = COALESCE(?, title),
                                    project_path = COALESCE(?, project_path),
                                    updated_at = ?
                                WHERE internal_session_id = ?
                                """,
                                (meta.get("title"), meta.get("project_path"), now_iso, internal_id),
                            )
                    self._update_progress(inc_completed=1)

        # --- Normalize any legacy project paths in sessions table ---
        with self.db.transaction() as conn:
            cursor = conn.execute("SELECT DISTINCT project_path FROM sessions WHERE project_path IS NOT NULL")
            for row in cursor.fetchall():
                orig = row[0]
                norm = normalize_project_path(orig)
                if norm and norm != orig:
                    conn.execute("UPDATE sessions SET project_path = ? WHERE project_path = ?", (norm, orig))

        # --- Run Inefficiency Diagnostics ---
        self._update_progress(action="Running inefficiency diagnostics...")
        try:
            from src.core.diagnostics.engine import DiagnosticEngine
            diag_engine = DiagnosticEngine(self.db)
            diag_stats = diag_engine.run_all_sessions()
            logger.info("Diagnostics execution completed: %s", diag_stats)
        except Exception as e:
            logger.error("Failed running diagnostics: %s", e, exc_info=True)
            self._update_progress(error=f"Diagnostics error: {e}")

        return {
            "codex_files_count": len(codex_files),
            "antigravity_files_count": len(antigravity_files),
            "antigravity_metadata_count": len(antigravity_metadata),
            "total_events_inserted": total_inserted,
        }

    # --- Query Methods for UI ---

    def get_overview_data(
        self,
        provider: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        project_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Fetch all overview data: summary KPIs, daily trends, and comparison."""
        stats = self.db.query_overview_stats(
            provider=provider,
            date_from=date_from,
            date_to=date_to,
            project_path=project_path,
        )
        daily_usage = self.db.query_daily_usage(
            provider=provider,
            date_from=date_from,
            date_to=date_to,
            project_path=project_path,
        )
        projects = self.db.get_distinct_projects()
        provider_statuses = self.db.get_all_provider_statuses()

        return {
            "stats": stats,
            "daily_usage": daily_usage,
            "projects": projects,
            "provider_statuses": {k: v.model_dump(mode="json") for k, v in provider_statuses.items()},
        }

    def get_sessions_page(
        self,
        provider: Optional[str] = None,
        project_path: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        search_text: Optional[str] = None,
        has_tokens_only: Optional[bool] = None,
        cost_status: Optional[str] = None,
        sort_by: str = "started_at",
        sort_desc: bool = True,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        """Fetch paginated sessions with metadata and confidence classification."""
        offset = max(0, (page - 1) * page_size)
        sessions, total_count = self.db.query_sessions(
            provider=provider,
            project_path=project_path,
            date_from=date_from,
            date_to=date_to,
            search_text=search_text,
            has_tokens_only=has_tokens_only,
            cost_status=cost_status,
            sort_by=sort_by,
            sort_desc=sort_desc,
            limit=page_size,
            offset=offset,
        )

        total_pages = (total_count + page_size - 1) // page_size if total_count > 0 else 1
        usd_jpy_rate = self.db.get_usd_jpy_rate()

        items = []
        for s in sessions:
            d = s.model_dump(mode="json")
            # Explicit confidence and reliability flags
            d["has_token_data"] = s.total_input_tokens is not None
            d["api_call_status"] = "EXACT" if s.total_api_calls is not None else (
                "ESTIMATED" if s.total_estimated_api_calls is not None or s.total_usage_records > 0 else "UNKNOWN"
            )
            d["cost_status"] = s.cost_status or "UNPRICED"
            d["cost_coverage_ratio"] = s.cost_coverage_ratio
            d["estimated_cost_usd"] = s.estimated_cost_usd
            d["estimated_cost_jpy"] = round(s.estimated_cost_usd * usd_jpy_rate, 2) if s.estimated_cost_usd is not None else None
            items.append(d)

        return {
            "items": items,
            "total_count": total_count,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def get_session_detail(self, internal_session_id: str) -> Optional[dict[str, Any]]:
        """Fetch session detail with timeline and confidence labels."""
        detail = self.db.get_session_details_with_timeline(internal_session_id)
        if not detail:
            return None

        # Add explicit reliability notes
        s_data = detail["session"]
        s_data["has_token_data"] = s_data.get("total_input_tokens") is not None
        cost_status = s_data.get("cost_status") or "UNPRICED"
        detail["reliability"] = {
            "token_metrics": "EXACT_LOG" if s_data["has_token_data"] else "UNAVAILABLE",
            "api_calls": "EXACT_LOG" if s_data.get("total_api_calls") is not None else (
                "ESTIMATED_RECORDS" if (s_data.get("total_usage_records", 0) > 0) else "UNKNOWN"
            ),
            "cost_calculation": cost_status,
            "cost_coverage_ratio": s_data.get("cost_coverage_ratio"),
        }
        detail["diagnostics"] = self.db.get_diagnostics_for_session(internal_session_id)
        return detail

    def get_settings_data(self) -> dict[str, Any]:
        """Fetch settings, directory detection, pricing rules, and catalog stats."""
        home = Path.home()
        codex_dir = str(Path(os.getenv("CODEX_LOGS_DIR", str(home / ".codex" / "sessions"))))
        antigravity_dir = str(Path(os.getenv("ANTIGRAVITY_LOGS_DIR", str(home / ".gemini" / "antigravity"))))
        claude_code_dir = str(Path(os.getenv("CLAUDE_CODE_LOGS_DIR", str(home / ".claude" / "projects"))))

        db_path = str(self.db.db_path)
        db_size_bytes = _safe_get_size(db_path)

        provider_statuses = self.db.get_all_provider_statuses()
        overview_stats = self.db.query_overview_stats()
        pricing_rules = [r.model_dump(mode="json") for r in self.db.get_pricing_rules()]
        app_settings = self.db.get_all_settings()
        usd_jpy_rate = self.db.get_usd_jpy_rate()

        p = self.progress
        progress_dict = {
            "is_syncing": p.is_syncing,
            "progress_percent": p.progress_percent,
            "current_action": p.current_action,
            "items_completed": p.items_completed,
            "total_items": p.total_items,
            "events_inserted": p.events_inserted,
            "errors": p.errors,
            "started_at": p.started_at.isoformat() if p.started_at else None,
            "finished_at": p.finished_at.isoformat() if p.finished_at else None,
        }

        return {
            "paths": {
                "codex_dir": codex_dir,
                "codex_exists": _safe_exists(codex_dir),
                "antigravity_dir": antigravity_dir,
                "antigravity_exists": _safe_exists(antigravity_dir),
                "claude_code_dir": claude_code_dir,
                "claude_code_exists": _safe_exists(claude_code_dir),
                "database_path": db_path,
                "database_size_bytes": db_size_bytes,
            },
            "provider_statuses": {k: v.model_dump(mode="json") for k, v in provider_statuses.items()},
            "catalog_stats": {
                "total_sessions": overview_stats["total_sessions"],
                "parsed_sessions": overview_stats["parsed_sessions"],
                "unparsed_sessions": overview_stats["unparsed_sessions"],
                "by_provider": overview_stats["by_provider"],
            },
            "pricing_rules": pricing_rules,
            "app_settings": app_settings,
            "usd_jpy_rate": usd_jpy_rate,
            "last_sync_progress": progress_dict,
        }

    # --- Pricing & Settings Management ---

    def get_pricing_rules(self) -> list[dict[str, Any]]:
        """Fetch all pricing rules as list of dictionaries."""
        return [r.model_dump(mode="json") for r in self.db.get_pricing_rules()]

    def save_pricing_rule(self, rule_data: dict[str, Any]) -> None:
        """Insert or update a pricing rule."""
        self.db.upsert_pricing_rule(rule_data)

    def delete_pricing_rule(self, rule_id: str) -> bool:
        """Delete a pricing rule."""
        return self.db.delete_pricing_rule(rule_id)

    def reset_pricing_rules(self) -> int:
        """Reset pricing rules to official defaults."""
        return self.db.reset_pricing_rules()

    def get_app_settings(self) -> dict[str, str]:
        """Fetch all settings."""
        return self.db.get_all_settings()

    def save_app_settings(self, settings: dict[str, Any]) -> None:
        """Save settings dictionary."""
        for k, v in settings.items():
            self.db.set_setting(k, str(v))

    def recalculate_all_costs(self) -> dict[str, Any]:
        """Recalculate costs for all events and sessions across the database."""
        return self.db.recalculate_all_costs()

    # --- Diagnostics Management ---

    def get_diagnostics(
        self,
        severity: Optional[str] = None,
        confidence: Optional[str] = None,
        provider: Optional[str] = None,
        rule_id: Optional[str] = None,
        project_path: Optional[str] = None,
        session_query: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch diagnostics with filters and pagination."""
        items, total = self.db.get_diagnostics(
            severity=severity,
            confidence=confidence,
            provider=provider,
            rule_id=rule_id,
            project_path=project_path,
            session_query=session_query,
            limit=limit,
            offset=offset,
        )
        return {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    def get_session_diagnostics(self, internal_session_id: str) -> list[dict[str, Any]]:
        """Fetch diagnostics for a single session."""
        return self.db.get_diagnostics_for_session(internal_session_id)

    def get_diagnostic_stats(
        self,
        severity: Optional[str] = None,
        confidence: Optional[str] = None,
        provider: Optional[str] = None,
        rule_id: Optional[str] = None,
        project_path: Optional[str] = None,
        session_query: Optional[str] = None,
    ) -> dict[str, Any]:
        """Fetch summary diagnostic counts and statistics with optional filters."""
        return self.db.get_diagnostic_stats(
            severity=severity,
            confidence=confidence,
            provider=provider,
            rule_id=rule_id,
            project_path=project_path,
            session_query=session_query,
        )

    def run_diagnostics(
        self, session_ids: Optional[Sequence[str]] = None
    ) -> dict[str, Any]:
        """Manually trigger diagnostic evaluation."""
        from src.core.diagnostics.engine import DiagnosticEngine
        engine = DiagnosticEngine(self.db)
        return engine.run_all_sessions(session_ids)

    # --- Project Inspector Service Methods ---

    def get_inspector_overview(self) -> dict[str, Any]:
        """Fetch all registered projects and unregistered log candidate projects."""
        projects = self.db.get_inspector_projects()
        candidates = self.db.get_candidate_projects_from_logs()
        return {
            "projects": projects,
            "candidates": candidates,
        }

    def register_inspector_project(self, project_path: str) -> dict[str, Any]:
        """Register a new project directory for inspection."""
        return self.db.register_inspector_project(project_path)

    def unregister_inspector_project(self, project_id: str) -> bool:
        """Unregister project and cascade delete its scan findings."""
        # Cancel any active scan first
        self.cancel_inspector_scan(project_id)
        with self._lock:
            self._inspector_progress.pop(project_id, None)
            self._inspector_scanners.pop(project_id, None)
        return self.db.unregister_inspector_project(project_id)

    def start_inspector_scan(
        self, project_id: str, options: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Launch asynchronous project directory scan and analysis."""
        project = self.db.get_inspector_project(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")

        opts = options or {}
        max_files = int(opts.get("max_files", 500_000))
        max_size_bytes = int(opts.get("max_size_bytes", 100 * 1024 * 1024 * 1024))
        timeout_sec = float(opts.get("timeout_seconds", 180.0))

        # Check if already scanning
        with self._lock:
            if project_id in self._inspector_scanners:
                return {"started": False, "message": "Scan already in progress"}

        scan_id = f"scan_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{project_id[-6:]}"

        from src.core.inspector.scanner import ProjectScanner
        from src.core.inspector.engine import ProjectInspectorEngine
        from src.core.inspector.models import ProjectScanStatus

        scanner = ProjectScanner(
            project_path=project["project_path"],
            max_files=max_files,
            max_size_bytes=max_size_bytes,
            timeout_seconds=timeout_sec,
        )

        with self._lock:
            self._inspector_scanners[project_id] = scanner
            self._inspector_progress[project_id] = {
                "project_id": project_id,
                "scan_id": scan_id,
                "status": "SCANNING",
                "phase": "traversing",
                "files_scanned": 0,
                "dirs_scanned": 0,
                "bytes_scanned": 0,
                "current_path": "",
                "percent": 0.0,
                "error": None,
            }

        self.db.update_inspector_project_status(project_id, "SCANNING")

        def _progress_cb(files: int, dirs: int, size: int, path: str) -> None:
            with self._lock:
                if project_id in self._inspector_progress:
                    prog = self._inspector_progress[project_id]
                    prog["files_scanned"] = files
                    prog["dirs_scanned"] = dirs
                    prog["bytes_scanned"] = size
                    prog["current_path"] = path
                    if path == "completed":
                        prog["phase"] = "completed"
                        prog["percent"] = 100.0

        scanner.set_progress_callback(_progress_cb)

        def _worker() -> None:
            try:
                logger.info(f"Starting Project Inspector scan for {project['project_path']}...")
                summary = scanner.scan(scan_id, project_id)

                if summary.status == ProjectScanStatus.CANCELLED:
                    logger.info(f"Scan cancelled for {project_id}")
                    self.db.update_inspector_project_status(project_id, "CANCELLED")
                    with self._lock:
                        if project_id in self._inspector_progress:
                            self._inspector_progress[project_id]["status"] = "CANCELLED"
                    return

                if summary.status == ProjectScanStatus.ERROR:
                    logger.error(f"Scan error for {project_id}: {summary.error_message}")
                    self.db.update_inspector_project_status(
                        project_id, "ERROR", summary.error_message
                    )
                    with self._lock:
                        if project_id in self._inspector_progress:
                            self._inspector_progress[project_id]["status"] = "ERROR"
                            self._inspector_progress[project_id]["error"] = summary.error_message
                    return

                # Evaluate static diagnostic rules and link with session log diagnostics
                logger.info(f"Evaluating static inspector rules for {project_id}...")
                linked_diags, session_count = self.db.get_linked_log_diagnostics_for_project(
                    project["project_path"]
                )

                engine = ProjectInspectorEngine()
                findings = engine.evaluate(
                    summary=summary,
                    linked_log_diagnostics=linked_diags,
                    session_count=session_count,
                )

                # Persist to SQLite
                self.db.save_inspector_scan(summary, findings)
                logger.info(
                    f"Scan completed for {project_id}: {summary.total_files:,} files, "
                    f"{len(findings)} findings saved."
                )

                with self._lock:
                    if project_id in self._inspector_progress:
                        self._inspector_progress[project_id]["status"] = "COMPLETED"
                        self._inspector_progress[project_id]["phase"] = "completed"
                        self._inspector_progress[project_id]["percent"] = 100.0

            except Exception as e:
                logger.exception(f"Unhandled error during inspector scan for {project_id}: {e}")
                self.db.update_inspector_project_status(project_id, "ERROR", str(e))
                with self._lock:
                    if project_id in self._inspector_progress:
                        self._inspector_progress[project_id]["status"] = "ERROR"
                        self._inspector_progress[project_id]["error"] = str(e)
            finally:
                with self._lock:
                    self._inspector_scanners.pop(project_id, None)

        thread = threading.Thread(target=_worker, daemon=True, name=f"InspectorScan-{project_id}")
        thread.start()
        return {"started": True, "scan_id": scan_id}

    def cancel_inspector_scan(self, project_id: str) -> bool:
        """Cancel an ongoing project scan."""
        with self._lock:
            scanner = self._inspector_scanners.get(project_id)
            if scanner:
                scanner.cancel()
                if project_id in self._inspector_progress:
                    self._inspector_progress[project_id]["status"] = "CANCELLED"
                return True
        return False

    def get_inspector_scan_progress(self, project_id: str) -> dict[str, Any]:
        """Fetch current live progress of an active scan."""
        with self._lock:
            prog = self._inspector_progress.get(project_id)
            if prog:
                return dict(prog)

        project = self.db.get_inspector_project(project_id)
        if not project:
            return {"project_id": project_id, "status": "UNKNOWN"}

        return {
            "project_id": project_id,
            "status": project.get("scan_status", "IDLE"),
            "error": project.get("last_error"),
        }

    def get_inspector_project_detail(self, project_id: str) -> dict[str, Any]:
        """Fetch complete project registration, latest scan summary, and findings."""
        project = self.db.get_inspector_project(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")

        scan = self.db.get_latest_inspector_scan(project_id)
        findings = self.db.get_inspector_findings(project_id)

        return {
            "project": project,
            "scan": scan,
            "findings": findings,
        }

    def get_inspector_scans(self, project_id: str) -> list[dict[str, Any]]:
        """Fetch historical completed scans for a project."""
        return self.db.get_inspector_scans(project_id)

    def get_inspector_scan(self, scan_id: str) -> Optional[dict[str, Any]]:
        """Fetch a specific scan snapshot by its ID."""
        return self.db.get_inspector_scan(scan_id)

    def delete_inspector_scan(self, scan_id: str) -> bool:
        """Delete a scan snapshot without touching disk."""
        return self.db.delete_inspector_scan(scan_id)

    def compare_inspector_scans(
        self,
        project_id: str,
        before_scan_id: str,
        after_scan_id: str,
    ) -> dict[str, Any]:
        """Compare two inspection snapshots for a project."""
        before_scan = self.db.get_inspector_scan(before_scan_id)
        if not before_scan:
            raise ValueError(f"Before scan not found: {before_scan_id}")

        after_scan = self.db.get_inspector_scan(after_scan_id)
        if not after_scan:
            raise ValueError(f"After scan not found: {after_scan_id}")

        before_findings = self.db.get_inspector_findings(project_id, scan_id=before_scan_id)
        after_findings = self.db.get_inspector_findings(project_id, scan_id=after_scan_id)
        improvements = self.db.get_inspector_improvements(project_id)

        from src.core.inspector.delta import DeltaComparisonEngine
        return DeltaComparisonEngine.compare_scans(
            before_scan=before_scan,
            after_scan=after_scan,
            before_findings=before_findings,
            after_findings=after_findings,
            improvements=improvements,
        )

    def compare_session_usage(
        self,
        before_start: str | datetime,
        before_end: str | datetime,
        after_start: str | datetime,
        after_end: str | datetime,
        project_path: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        include_profiler_internal: bool = False,
    ) -> dict[str, Any]:
        """Compare session usage efficiency across two time windows."""
        from src.core.inspector.session_delta import SessionUsageComparisonEngine
        return SessionUsageComparisonEngine.compare_periods(
            db=self.db,
            before_start=before_start,
            before_end=before_end,
            after_start=after_start,
            after_end=after_end,
            project_path=project_path,
            provider=provider,
            model=model,
            include_profiler_internal=include_profiler_internal,
        )

    def record_inspector_improvement(
        self,
        project_id: str,
        title: str,
        category: str,
        description: Optional[str] = None,
        implemented_at: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record an optimization or improvement event for a project."""
        return self.db.record_inspector_improvement(
            project_id=project_id,
            title=title,
            category=category,
            description=description,
            implemented_at=implemented_at,
        )

    def get_inspector_improvements(self, project_id: str) -> list[dict[str, Any]]:
        """Fetch recorded improvements for a project."""
        return self.db.get_inspector_improvements(project_id)

    def delete_inspector_improvement(self, improvement_id: str) -> bool:
        """Delete an improvement record."""
        return self.db.delete_inspector_improvement(improvement_id)

    # --- AI Analysis Engine APIs ---

    def get_ai_providers(self) -> list[dict[str, Any]]:
        """Return status and capabilities of all supported AI providers."""
        statuses = self.ai_service.get_provider_statuses()
        return [s.model_dump() for s in statuses]

    def get_ai_context_preview(
        self, project_id: str, target_period: Optional[dict[str, str]] = None
    ) -> dict[str, Any]:
        """Fetch sanitized context metadata preview without invoking external LLMs."""
        ctx = self.ai_service.get_context_preview(project_id, target_period)
        return ctx.model_dump()

    def start_ai_analysis(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Trigger asynchronous AI analysis.
        Runs in background thread and updates progress state.
        """
        project_id = str(params.get("project_id", "")).strip()
        provider_id_str = str(params.get("provider_id", "")).strip()
        model_id = params.get("model_id")
        force_refresh = bool(params.get("force_refresh", False))
        language = str(params.get("language", "ja"))

        if not project_id:
            raise ValueError("project_id is required")
        if not provider_id_str:
            raise ValueError("provider_id is required")

        try:
            prov_enum = AIProviderType(provider_id_str)
        except ValueError:
            raise ValueError(f"Invalid provider_id: {provider_id_str}")

        req = RunAnalysisRequest(
            project_id=project_id,
            provider_id=prov_enum,
            model_id=model_id,
            force_refresh=force_refresh,
            language=language,
        )

        with self._lock:
            self._ai_progress[project_id] = {
                "project_id": project_id,
                "status": "RUNNING",
                "current_action": "Initializing AI Analysis...",
                "progress_percent": 5,
                "error": None,
                "result": None,
            }

        def _worker():
            def _on_progress(action: str, percent: int):
                with self._lock:
                    if project_id in self._ai_progress:
                        self._ai_progress[project_id]["current_action"] = action
                        self._ai_progress[project_id]["progress_percent"] = percent

            try:
                res, run_rec = self.ai_service.run_analysis(req, progress_callback=_on_progress)
                with self._lock:
                    self._ai_progress[project_id] = {
                        "project_id": project_id,
                        "status": "COMPLETED",
                        "current_action": "Analysis Complete",
                        "progress_percent": 100,
                        "error": None,
                        "result": res.model_dump(),
                        "run_record": run_rec.model_dump(),
                    }
            except Exception as e:
                logger.exception("AI Analysis background execution failed")
                with self._lock:
                    self._ai_progress[project_id] = {
                        "project_id": project_id,
                        "status": "FAILED",
                        "current_action": "Failed",
                        "progress_percent": 100,
                        "error": str(e),
                        "result": None,
                    }

        thread = threading.Thread(
            target=_worker, daemon=True, name=f"AIAnalysis-{project_id}"
        )
        thread.start()
        return {"started": True, "project_id": project_id}

    def cancel_ai_analysis(self, project_id: str) -> bool:
        """Cancel in-progress AI analysis."""
        cancelled = self.ai_service.cancel_analysis(project_id)
        with self._lock:
            if project_id in self._ai_progress:
                self._ai_progress[project_id]["status"] = "CANCELLED"
                self._ai_progress[project_id]["current_action"] = "Cancelled by user"
        return cancelled

    def get_ai_analysis_progress(self, project_id: str) -> dict[str, Any]:
        """Fetch current status and progress of ongoing AI analysis."""
        with self._lock:
            prog = self._ai_progress.get(project_id)
            if prog:
                return dict(prog)
        return {"project_id": project_id, "status": "IDLE"}

    def export_ai_prompt(
        self, project_id: str, provider_id: str, model_id: Optional[str] = None
    ) -> str:
        """Generate sanitized markdown prompt for manual execution."""
        prov_enum = AIProviderType(provider_id)
        return self.ai_service.export_prompt(project_id, prov_enum, model_id)

    def get_ai_analysis_history(self, project_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Fetch previous analysis runs and findings."""
        return self.ai_service.get_history(project_id, limit)



