"""SQLite database manager and repository for AI Coding Profiler."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Generator, Iterable, Optional, Sequence
import uuid

from src.core.models import (
    ConfidenceLevel,
    DetectionStatus,
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
    LogFileState,
    LogFileStatus,
    NormalizedUsageEvent,
    PricingRule,
    ProviderStatusRecord,
    SessionSummary,
    ToolExecutionEvent,
    ToolProvider,
    normalize_project_path,
)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

-- 1. ログファイル読み込み状態管理
CREATE TABLE IF NOT EXISTS log_file_states (
    file_path TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    last_modified_time REAL NOT NULL,
    last_parsed_offset INTEGER NOT NULL,      -- 次回読み出し開始バイト位置
    file_hash_head TEXT,                      -- ファイル先頭ハッシュ(置換検知用)
    status TEXT NOT NULL,                     -- 'SUCCESS', 'PARTIAL', 'ERROR'
    updated_at TEXT NOT NULL
);

-- 2. セッション一覧
CREATE TABLE IF NOT EXISTS sessions (
    internal_session_id TEXT PRIMARY KEY,     -- "{provider}:{raw_session_id}"
    raw_session_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    title TEXT,
    project_path TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    total_input_tokens INTEGER,
    total_cached_tokens INTEGER,
    total_output_tokens INTEGER,
    total_reasoning_tokens INTEGER,
    total_api_calls INTEGER,                 -- 確定値合計(不明ならNULL)
    total_estimated_api_calls INTEGER,
    total_usage_records INTEGER DEFAULT 0,
    compaction_count INTEGER DEFAULT 0,
    peak_context_tokens INTEGER,
    context_window_capacity INTEGER,
    estimated_cost_usd REAL,
    cost_status TEXT DEFAULT 'UNPRICED',
    cost_coverage_ratio REAL,
    diagnostic_count INTEGER DEFAULT 0,
    max_severity TEXT,
    is_profiler_internal INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 3. 使用量イベント
CREATE TABLE IF NOT EXISTS usage_events (
    event_id TEXT PRIMARY KEY,
    internal_session_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    source_file_path TEXT NOT NULL,           -- ファイル置換時の旧イベント無効化用
    timestamp TEXT NOT NULL,
    model_name TEXT,
    model_confidence TEXT NOT NULL,          -- 'EXACT_LOG', 'ESTIMATED', 'UNKNOWN'
    input_tokens INTEGER,
    cached_input_tokens INTEGER,
    cache_write_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_output_tokens INTEGER,
    context_window_capacity INTEGER,
    context_size_tokens INTEGER,
    estimated_context_tokens INTEGER,
    is_compaction_event INTEGER DEFAULT 0,
    actual_api_call_count INTEGER,
    estimated_api_call_count INTEGER,
    usage_record_count INTEGER DEFAULT 1,
    raw_event_type TEXT,
    estimated_cost_usd REAL,
    FOREIGN KEY(internal_session_id) REFERENCES sessions(internal_session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_events_session ON usage_events(internal_session_id);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON usage_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_source_file ON usage_events(source_file_path);

-- 4. プロバイダー状態管理
CREATE TABLE IF NOT EXISTS provider_status (
    provider TEXT PRIMARY KEY,
    detection_status TEXT NOT NULL,          -- 'DETECTED', 'NOT_FOUND', 'UNKNOWN_PATH', 'READ_ERROR'
    log_directory TEXT,
    file_count INTEGER DEFAULT 0,
    last_scan_time TEXT
);

-- 5. API料金マスター
CREATE TABLE IF NOT EXISTS pricing_rules (
    rule_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_pattern TEXT,
    input_cost_per_1m REAL NOT NULL,
    cached_input_cost_per_1m REAL NOT NULL,
    cache_write_cost_per_1m REAL DEFAULT 0.0,
    output_cost_per_1m REAL NOT NULL,
    currency TEXT DEFAULT 'USD',
    effective_date TEXT NOT NULL,
    effective_to TEXT,
    context_threshold_tokens INTEGER,
    tier_name TEXT DEFAULT 'standard',
    source_url_or_note TEXT,
    is_custom INTEGER DEFAULT 0
);

-- 6. アプリケーション設定（為替レート・サブスク設定等）
CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 7. ツール実行イベント（軽量メタデータ・機密情報ゼロ）
CREATE TABLE IF NOT EXISTS session_tool_events (
    tool_event_id TEXT PRIMARY KEY,
    internal_session_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    source_file_path TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    target_summary TEXT,
    is_truncated INTEGER DEFAULT 0,
    has_error INTEGER DEFAULT 0,
    output_length INTEGER,
    FOREIGN KEY(internal_session_id) REFERENCES sessions(internal_session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_tool_events_session ON session_tool_events(internal_session_id);
CREATE INDEX IF NOT EXISTS idx_tool_events_tool ON session_tool_events(tool_name);
CREATE INDEX IF NOT EXISTS idx_tool_events_source_file ON session_tool_events(source_file_path);

-- 8. 診断結果
CREATE TABLE IF NOT EXISTS diagnostics (
    finding_id TEXT PRIMARY KEY,
    rule_id TEXT NOT NULL,
    internal_session_id TEXT NOT NULL,
    raw_session_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    suggestion TEXT NOT NULL,
    caveats TEXT NOT NULL,
    related_tool_info_json TEXT,
    related_events_count INTEGER DEFAULT 0,
    first_detected_at TEXT,
    last_detected_at TEXT,
    estimated_cost_impact REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(internal_session_id) REFERENCES sessions(internal_session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_diag_session ON diagnostics(internal_session_id);
CREATE INDEX IF NOT EXISTS idx_diag_rule ON diagnostics(rule_id);
CREATE INDEX IF NOT EXISTS idx_diag_severity ON diagnostics(severity);
CREATE INDEX IF NOT EXISTS idx_diag_confidence ON diagnostics(confidence);
CREATE INDEX IF NOT EXISTS idx_diag_created ON diagnostics(created_at);

-- 9. Project Inspector: 登録プロジェクト
CREATE TABLE IF NOT EXISTS inspector_projects (
    project_id TEXT PRIMARY KEY,
    project_path TEXT UNIQUE NOT NULL,
    project_name TEXT NOT NULL,
    registered_at TEXT NOT NULL,
    last_scanned_at TEXT,
    scan_status TEXT NOT NULL DEFAULT 'IDLE',
    last_error TEXT,
    is_git_repo INTEGER DEFAULT 0,
    has_gitignore INTEGER DEFAULT 0,
    has_rgignore INTEGER DEFAULT 0,
    has_ignore INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_insp_project_path ON inspector_projects(project_path);

-- 10. Project Inspector: スキャン履歴・サマリー
CREATE TABLE IF NOT EXISTS inspector_scans (
    scan_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    scanned_at TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    total_files INTEGER NOT NULL,
    total_dirs INTEGER NOT NULL,
    total_size_bytes INTEGER NOT NULL,
    artifact_files INTEGER DEFAULT 0,
    artifact_size_bytes INTEGER DEFAULT 0,
    artifact_ratio_percent REAL DEFAULT 0.0,
    search_files_rg INTEGER DEFAULT 0,
    search_files_no_ignore INTEGER DEFAULT 0,
    reduction_file_count INTEGER DEFAULT 0,
    reduction_ratio_percent REAL DEFAULT 0.0,
    rg_available INTEGER DEFAULT 0,
    rg_version TEXT,
    summary_json TEXT NOT NULL,
    status TEXT NOT NULL,
    scanner_version TEXT DEFAULT '1.0.0',
    comparison_method TEXT DEFAULT 'ripgrep_exact',
    output_size_bytes_rg INTEGER DEFAULT 0,
    output_size_bytes_no_ignore INTEGER DEFAULT 0,
    doc_files_count INTEGER DEFAULT 0,
    doc_total_lines INTEGER DEFAULT 0,
    doc_total_bytes INTEGER DEFAULT 0,
    high_findings_count INTEGER DEFAULT 0,
    warning_findings_count INTEGER DEFAULT 0,
    info_findings_count INTEGER DEFAULT 0,
    skipped_count INTEGER DEFAULT 0,
    measurement_confidence TEXT DEFAULT 'EXACT',
    label TEXT,
    FOREIGN KEY(project_id) REFERENCES inspector_projects(project_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_insp_scans_project ON inspector_scans(project_id);
CREATE INDEX IF NOT EXISTS idx_insp_scans_date ON inspector_scans(scanned_at);

-- 11. Project Inspector: 診断結果 (所見)
CREATE TABLE IF NOT EXISTS inspector_findings (
    finding_id TEXT PRIMARY KEY,
    scan_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    current_state TEXT NOT NULL,
    suggestion TEXT NOT NULL,
    caveats TEXT NOT NULL,
    related_log_rule_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(scan_id) REFERENCES inspector_scans(scan_id) ON DELETE CASCADE,
    FOREIGN KEY(project_id) REFERENCES inspector_projects(project_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_insp_findings_scan ON inspector_findings(scan_id);
CREATE INDEX IF NOT EXISTS idx_insp_findings_project ON inspector_findings(project_id);
CREATE INDEX IF NOT EXISTS idx_insp_findings_rule ON inspector_findings(rule_id);
CREATE INDEX IF NOT EXISTS idx_insp_findings_severity ON inspector_findings(severity);

-- 12. Project Inspector: 改善施策の記録
CREATE TABLE IF NOT EXISTS inspector_improvements (
    improvement_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT,
    implemented_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES inspector_projects(project_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_insp_improvements_proj ON inspector_improvements(project_id);
CREATE INDEX IF NOT EXISTS idx_insp_improvements_date ON inspector_improvements(implemented_at);

-- 13. Project Inspector: 改善比較（Delta結果）保存
CREATE TABLE IF NOT EXISTS inspector_comparisons (
    comparison_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    before_scan_id TEXT NOT NULL,
    after_scan_id TEXT NOT NULL,
    comparison_type TEXT NOT NULL DEFAULT 'STRUCTURAL',
    created_at TEXT NOT NULL,
    notes TEXT,
    result_json TEXT NOT NULL,
    FOREIGN KEY(project_id) REFERENCES inspector_projects(project_id) ON DELETE CASCADE,
    FOREIGN KEY(before_scan_id) REFERENCES inspector_scans(scan_id) ON DELETE CASCADE,
    FOREIGN KEY(after_scan_id) REFERENCES inspector_scans(scan_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_insp_comparisons_proj ON inspector_comparisons(project_id);

-- 12. AI分析実行履歴（AI Coding Profiler自身の利用量・実行メタデータ）
CREATE TABLE IF NOT EXISTS ai_analysis_runs (
    run_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    cli_version TEXT,
    context_hash TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    status TEXT NOT NULL,                 -- 'PENDING', 'RUNNING', 'COMPLETED', 'FAILED', 'CANCELLED'
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cached_tokens INTEGER,
    reasoning_tokens INTEGER,
    total_tokens INTEGER,
    estimated_prompt_tokens INTEGER,
    input_overhead_tokens INTEGER,
    unexpected_tool_calls_detected INTEGER DEFAULT 0,
    execution_time_ms INTEGER NOT NULL DEFAULT 0,
    is_cached INTEGER DEFAULT 0,
    error_message TEXT,
    cli_session_id TEXT,
    is_profiler_internal INTEGER DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ai_runs_project ON ai_analysis_runs(project_id);
CREATE INDEX IF NOT EXISTS idx_ai_runs_cache_key ON ai_analysis_runs(cache_key);
CREATE INDEX IF NOT EXISTS idx_ai_runs_created ON ai_analysis_runs(created_at);

-- 13. AI分析結果（検証済みサマリー・根本原因仮説）
CREATE TABLE IF NOT EXISTS ai_analysis_results (
    result_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    summary TEXT NOT NULL,
    root_cause_hypothesis TEXT NOT NULL,
    limitations TEXT NOT NULL,
    context_builder_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES ai_analysis_runs(run_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_ai_results_run ON ai_analysis_results(run_id);
CREATE INDEX IF NOT EXISTS idx_ai_results_project ON ai_analysis_results(project_id);
CREATE INDEX IF NOT EXISTS idx_ai_results_cache_key ON ai_analysis_results(cache_key);

-- 14. AI分析改善提案（最大5件、優先度順）
CREATE TABLE IF NOT EXISTS ai_analysis_findings (
    finding_id TEXT PRIMARY KEY,
    result_id TEXT NOT NULL,
    priority INTEGER NOT NULL,            -- 1〜5
    title TEXT NOT NULL,
    finding_type TEXT NOT NULL,
    description TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    expected_effect TEXT NOT NULL,
    caveats TEXT NOT NULL,
    verification_steps_json TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    FOREIGN KEY(result_id) REFERENCES ai_analysis_results(result_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_ai_findings_result ON ai_analysis_findings(result_id);
CREATE INDEX IF NOT EXISTS idx_ai_findings_priority ON ai_analysis_findings(priority);
"""


def default_db_path() -> Path:
    """
    Return portable database path inside the application directory:
    <app_root>/data/profiler.db.
    Ensures zero pollution outside the application folder.
    """
    env_path = os.getenv("AICODINGPROFILER_DB")
    if env_path:
        p = Path(env_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # Locate application root directory (parent of 'src')
    app_root = Path(__file__).resolve().parent.parent.parent
    local_dir = app_root / "data"
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir / "profiler.db"
    except (PermissionError, OSError):
        fallback_dir = Path.cwd() / "data"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir / "profiler.db"


class Database:
    """SQLite Database Manager for AI Coding Profiler."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = str(db_path) if db_path is not None else str(default_db_path())
        if self.db_path != ":memory:" and not self.db_path.startswith("file:"):
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create and configure a new SQLite connection with foreign keys and WAL mode."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:" and not self.db_path.startswith("file:"):
            # WAL mode is persistent across connections for file databases
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_db(self) -> None:
        """Apply schema migrations/initialization."""
        with self._get_connection() as conn:
            conn.executescript(SCHEMA_SQL)
            self._apply_migrations(conn)
            self._seed_default_settings(conn)
            from src.core.pricing import PricingEngine
            PricingEngine(self).seed_default_rules(conn)

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        """Ensure columns added in newer versions exist on pre-existing tables."""
        # Check sessions table
        cursor = conn.execute("PRAGMA table_info(sessions);")
        sess_cols = {row["name"] for row in cursor.fetchall()}
        if "cost_status" not in sess_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN cost_status TEXT DEFAULT 'UNPRICED';")
        if "cost_coverage_ratio" not in sess_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN cost_coverage_ratio REAL;")
        if "diagnostic_count" not in sess_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN diagnostic_count INTEGER DEFAULT 0;")
        if "max_severity" not in sess_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN max_severity TEXT;")
        if "is_profiler_internal" not in sess_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN is_profiler_internal INTEGER DEFAULT 0;")

        # Check usage_events table
        cursor = conn.execute("PRAGMA table_info(usage_events);")
        evt_cols = {row["name"] for row in cursor.fetchall()}
        if "estimated_cost_usd" not in evt_cols:
            conn.execute("ALTER TABLE usage_events ADD COLUMN estimated_cost_usd REAL;")

        # Check pricing_rules table
        cursor = conn.execute("PRAGMA table_info(pricing_rules);")
        rule_cols = {row["name"] for row in cursor.fetchall()}
        if "model_pattern" not in rule_cols:
            conn.execute("ALTER TABLE pricing_rules ADD COLUMN model_pattern TEXT;")
        if "effective_to" not in rule_cols:
            conn.execute("ALTER TABLE pricing_rules ADD COLUMN effective_to TEXT;")
        if "context_threshold_tokens" not in rule_cols:
            conn.execute("ALTER TABLE pricing_rules ADD COLUMN context_threshold_tokens INTEGER;")
        if "tier_name" not in rule_cols:
            conn.execute("ALTER TABLE pricing_rules ADD COLUMN tier_name TEXT DEFAULT 'standard';")
        if "is_custom" not in rule_cols:
            conn.execute("ALTER TABLE pricing_rules ADD COLUMN is_custom INTEGER DEFAULT 0;")

        # Check ai_analysis_runs table
        cursor = conn.execute("PRAGMA table_info(ai_analysis_runs);")
        ai_cols = {row["name"] for row in cursor.fetchall()}
        if ai_cols:  # table exists
            if "reasoning_tokens" not in ai_cols:
                conn.execute("ALTER TABLE ai_analysis_runs ADD COLUMN reasoning_tokens INTEGER;")
            if "estimated_prompt_tokens" not in ai_cols:
                conn.execute("ALTER TABLE ai_analysis_runs ADD COLUMN estimated_prompt_tokens INTEGER;")
            if "input_overhead_tokens" not in ai_cols:
                conn.execute("ALTER TABLE ai_analysis_runs ADD COLUMN input_overhead_tokens INTEGER;")
            if "unexpected_tool_calls_detected" not in ai_cols:
                conn.execute("ALTER TABLE ai_analysis_runs ADD COLUMN unexpected_tool_calls_detected INTEGER DEFAULT 0;")

        # Check inspector_scans table
        cursor = conn.execute("PRAGMA table_info(inspector_scans);")
        scan_cols = {row["name"] for row in cursor.fetchall()}
        if scan_cols:
            if "scanner_version" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN scanner_version TEXT DEFAULT '1.0.0';")
            if "comparison_method" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN comparison_method TEXT DEFAULT 'ripgrep_exact';")
            if "output_size_bytes_rg" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN output_size_bytes_rg INTEGER DEFAULT 0;")
            if "output_size_bytes_no_ignore" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN output_size_bytes_no_ignore INTEGER DEFAULT 0;")
            if "doc_files_count" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN doc_files_count INTEGER DEFAULT 0;")
            if "doc_total_lines" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN doc_total_lines INTEGER DEFAULT 0;")
            if "doc_total_bytes" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN doc_total_bytes INTEGER DEFAULT 0;")
            if "high_findings_count" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN high_findings_count INTEGER DEFAULT 0;")
            if "warning_findings_count" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN warning_findings_count INTEGER DEFAULT 0;")
            if "info_findings_count" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN info_findings_count INTEGER DEFAULT 0;")
            if "skipped_count" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN skipped_count INTEGER DEFAULT 0;")
            if "measurement_confidence" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN measurement_confidence TEXT DEFAULT 'EXACT';")
            if "label" not in scan_cols:
                conn.execute("ALTER TABLE inspector_scans ADD COLUMN label TEXT;")

        # Check inspector_improvements table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS inspector_improvements (
            improvement_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT,
            implemented_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(project_id) REFERENCES inspector_projects(project_id) ON DELETE CASCADE
        );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_insp_improvements_proj ON inspector_improvements(project_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_insp_improvements_date ON inspector_improvements(implemented_at);")

        # Check inspector_comparisons table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS inspector_comparisons (
            comparison_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            before_scan_id TEXT NOT NULL,
            after_scan_id TEXT NOT NULL,
            comparison_type TEXT NOT NULL DEFAULT 'STRUCTURAL',
            created_at TEXT NOT NULL,
            notes TEXT,
            result_json TEXT NOT NULL,
            FOREIGN KEY(project_id) REFERENCES inspector_projects(project_id) ON DELETE CASCADE,
            FOREIGN KEY(before_scan_id) REFERENCES inspector_scans(scan_id) ON DELETE CASCADE,
            FOREIGN KEY(after_scan_id) REFERENCES inspector_scans(scan_id) ON DELETE CASCADE
        );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_insp_comparisons_proj ON inspector_comparisons(project_id);")

    def _seed_default_settings(self, conn: sqlite3.Connection) -> None:
        """Seed default application settings if not already present."""
        now_iso = datetime.now(timezone.utc).isoformat()
        defaults = [
            ("usd_jpy_rate", "155.0"),
            ("rate_updated_at", now_iso),
            ("codex_subscription_monthly_usd", "20.0"),
            ("antigravity_subscription_monthly_usd", "20.0"),
            ("claude_code_subscription_monthly_usd", "20.0"),
            ("preferred_currency", "USD"),
        ]
        conn.executemany(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO NOTHING
            """,
            [(k, v, now_iso) for k, v in defaults],
        )

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager for explicit transaction.
        Commits on normal exit, rolls back on exception.
        """
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # --- Log File States ---

    def get_log_file_state(self, file_path: str) -> Optional[LogFileState]:
        """Fetch saved state for a log file, or None if never parsed."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM log_file_states WHERE file_path = ?", (file_path,)
            )
            row = cursor.fetchone()
            if not row:
                return None
            return LogFileState(
                file_path=row["file_path"],
                provider=ToolProvider(row["provider"]),
                file_size_bytes=row["file_size_bytes"],
                last_modified_time=row["last_modified_time"],
                last_parsed_offset=row["last_parsed_offset"],
                file_hash_head=row["file_hash_head"],
                status=LogFileStatus(row["status"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )

    def upsert_log_file_state(self, state: LogFileState, conn: sqlite3.Connection) -> None:
        """Upsert log file state inside an active transaction."""
        conn.execute(
            """
            INSERT INTO log_file_states (
                file_path, provider, file_size_bytes, last_modified_time,
                last_parsed_offset, file_hash_head, status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                file_size_bytes = excluded.file_size_bytes,
                last_modified_time = excluded.last_modified_time,
                last_parsed_offset = excluded.last_parsed_offset,
                file_hash_head = excluded.file_hash_head,
                status = excluded.status,
                updated_at = excluded.updated_at;
            """,
            (
                state.file_path,
                state.provider.value,
                state.file_size_bytes,
                state.last_modified_time,
                state.last_parsed_offset,
                state.file_hash_head,
                state.status.value,
                state.updated_at.isoformat(),
            ),
        )

    # --- Sessions ---

    def upsert_session(self, session: SessionSummary, conn: sqlite3.Connection) -> None:
        """Upsert session summary."""
        # Detect if this session matches a profiler internal analysis run
        cursor = conn.execute(
            "SELECT 1 FROM ai_analysis_runs WHERE cli_session_id = ? OR cli_session_id = ? LIMIT 1;",
            (session.raw_session_id, session.internal_session_id),
        )
        is_internal = 1 if cursor.fetchone() else (1 if getattr(session, "is_profiler_internal", False) else 0)

        conn.execute(
            """
            INSERT INTO sessions (
                internal_session_id, raw_session_id, provider, title, project_path,
                started_at, ended_at, total_input_tokens, total_cached_tokens,
                total_output_tokens, total_reasoning_tokens, total_api_calls,
                total_estimated_api_calls, total_usage_records, compaction_count,
                peak_context_tokens, context_window_capacity, estimated_cost_usd,
                cost_status, cost_coverage_ratio, diagnostic_count, max_severity,
                is_profiler_internal, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(internal_session_id) DO UPDATE SET
                title = CASE 
                    WHEN sessions.title IS NOT NULL AND sessions.title != '' THEN sessions.title 
                    ELSE excluded.title 
                END,
                project_path = COALESCE(excluded.project_path, sessions.project_path),
                started_at = MIN(sessions.started_at, excluded.started_at),
                ended_at = CASE 
                    WHEN sessions.ended_at IS NULL THEN excluded.ended_at 
                    WHEN excluded.ended_at IS NULL THEN sessions.ended_at 
                    ELSE MAX(sessions.ended_at, excluded.ended_at) 
                END,
                total_input_tokens = excluded.total_input_tokens,
                total_cached_tokens = excluded.total_cached_tokens,
                total_output_tokens = excluded.total_output_tokens,
                total_reasoning_tokens = excluded.total_reasoning_tokens,
                total_api_calls = excluded.total_api_calls,
                total_estimated_api_calls = excluded.total_estimated_api_calls,
                total_usage_records = excluded.total_usage_records,
                compaction_count = excluded.compaction_count,
                peak_context_tokens = excluded.peak_context_tokens,
                context_window_capacity = COALESCE(excluded.context_window_capacity, sessions.context_window_capacity),
                estimated_cost_usd = excluded.estimated_cost_usd,
                cost_status = excluded.cost_status,
                cost_coverage_ratio = excluded.cost_coverage_ratio,
                diagnostic_count = COALESCE(excluded.diagnostic_count, sessions.diagnostic_count),
                max_severity = COALESCE(excluded.max_severity, sessions.max_severity),
                is_profiler_internal = MAX(sessions.is_profiler_internal, excluded.is_profiler_internal),
                updated_at = excluded.updated_at;
            """,
            (
                session.internal_session_id,
                session.raw_session_id,
                session.provider.value,
                session.title,
                normalize_project_path(session.project_path),
                session.started_at.isoformat(),
                session.ended_at.isoformat() if session.ended_at else None,
                session.total_input_tokens,
                session.total_cached_tokens,
                session.total_output_tokens,
                session.total_reasoning_tokens,
                session.total_api_calls,
                session.total_estimated_api_calls,
                session.total_usage_records,
                session.compaction_count,
                session.peak_context_tokens,
                session.context_window_capacity,
                session.estimated_cost_usd,
                session.cost_status or "UNPRICED",
                session.cost_coverage_ratio,
                session.diagnostic_count,
                session.max_severity.value if session.max_severity else None,
                is_internal,
                session.created_at.isoformat(),
                session.updated_at.isoformat(),
            ),
        )

    def get_session(self, internal_session_id: str) -> Optional[SessionSummary]:
        """Fetch session summary by internal_session_id."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM sessions WHERE internal_session_id = ?",
                (internal_session_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_session(row)

    def _row_to_session(self, row: sqlite3.Row) -> SessionSummary:
        row_keys = row.keys()
        max_sev = row["max_severity"] if "max_severity" in row_keys and row["max_severity"] else None
        return SessionSummary(
            internal_session_id=row["internal_session_id"],
            raw_session_id=row["raw_session_id"],
            provider=ToolProvider(row["provider"]),
            title=row["title"],
            project_path=row["project_path"],
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None,
            total_input_tokens=row["total_input_tokens"],
            total_cached_tokens=row["total_cached_tokens"],
            total_output_tokens=row["total_output_tokens"],
            total_reasoning_tokens=row["total_reasoning_tokens"],
            total_api_calls=row["total_api_calls"],
            total_estimated_api_calls=row["total_estimated_api_calls"],
            total_usage_records=row["total_usage_records"] or 0,
            compaction_count=row["compaction_count"] or 0,
            peak_context_tokens=row["peak_context_tokens"],
            context_window_capacity=row["context_window_capacity"],
            estimated_cost_usd=row["estimated_cost_usd"],
            cost_status=row["cost_status"] if "cost_status" in row_keys else "UNPRICED",
            cost_coverage_ratio=row["cost_coverage_ratio"] if "cost_coverage_ratio" in row_keys else None,
            diagnostic_count=row["diagnostic_count"] if "diagnostic_count" in row_keys and row["diagnostic_count"] is not None else 0,
            max_severity=DiagnosticSeverity(max_sev) if max_sev else None,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    # --- Usage Events ---

    def insert_usage_events(
        self, events: Sequence[NormalizedUsageEvent], conn: sqlite3.Connection
    ) -> int:
        """
        Insert usage events with ON CONFLICT(event_id) DO NOTHING.
        Automatically computes estimated_cost_usd if matching pricing rule exists.
        Returns the number of rows actually inserted.
        """
        if not events:
            return 0

        from src.core.pricing import PricingEngine
        pe = PricingEngine(self)

        rows = []
        for e in events:
            cost_usd = e.estimated_cost_usd
            if cost_usd is None and (e.input_tokens is not None or e.output_tokens is not None):
                c_breakdown = pe.calculate_event_cost(e, conn=conn)
                if c_breakdown:
                    cost_usd = c_breakdown.total_cost_usd

            rows.append(
                (
                    e.event_id,
                    e.internal_session_id,
                    e.provider.value,
                    e.source_file_path,
                    e.timestamp.isoformat(),
                    e.model_name,
                    e.model_confidence.value,
                    e.input_tokens,
                    e.cached_input_tokens,
                    e.cache_write_tokens,
                    e.output_tokens,
                    e.reasoning_output_tokens,
                    e.context_window_capacity,
                    e.context_size_tokens,
                    e.estimated_context_tokens,
                    1 if e.is_compaction_event else 0,
                    e.actual_api_call_count,
                    e.estimated_api_call_count,
                    e.usage_record_count,
                    e.raw_event_type,
                    cost_usd,
                )
            )

        initial_changes = conn.total_changes
        conn.executemany(
            """
            INSERT INTO usage_events (
                event_id, internal_session_id, provider, source_file_path, timestamp,
                model_name, model_confidence, input_tokens, cached_input_tokens,
                cache_write_tokens, output_tokens, reasoning_output_tokens,
                context_window_capacity, context_size_tokens, estimated_context_tokens,
                is_compaction_event, actual_api_call_count, estimated_api_call_count,
                usage_record_count, raw_event_type, estimated_cost_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(event_id) DO NOTHING;
            """,
            rows,
        )
        return conn.total_changes - initial_changes

    def get_events_for_session(
        self, internal_session_id: str
    ) -> list[NormalizedUsageEvent]:
        """Fetch all events for a session ordered by timestamp."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM usage_events WHERE internal_session_id = ? ORDER BY timestamp ASC, event_id ASC",
                (internal_session_id,),
            )
            return [self._row_to_event(row) for row in cursor.fetchall()]

    def get_session_model_state(
        self, internal_session_id: str
    ) -> tuple[Optional[str], int]:
        """
        Return (last_known_model_name, null_model_event_count) for the specified session.
        Used for chronological model carry-over and retroactive backfilling.
        """
        with self._get_connection() as conn:
            last_row = conn.execute(
                """
                SELECT model_name FROM usage_events
                WHERE internal_session_id = ? AND model_name IS NOT NULL
                ORDER BY timestamp DESC, event_id DESC
                LIMIT 1
                """,
                (internal_session_id,),
            ).fetchone()
            last_model = last_row["model_name"] if last_row else None

            null_row = conn.execute(
                """
                SELECT COUNT(*) as cnt FROM usage_events
                WHERE internal_session_id = ? AND model_name IS NULL
                """,
                (internal_session_id,),
            ).fetchone()
            null_cnt = int(null_row["cnt"]) if null_row else 0
            return last_model, null_cnt

    def backfill_event_models(
        self,
        internal_session_id: str,
        resolved_events: Sequence[NormalizedUsageEvent],
    ) -> int:
        """
        Backfill model_name, model_confidence, context_window_capacity, and estimated_cost_usd
        for existing usage_events in the database where model_name IS NULL.
        Recalculates session summary if any events were updated.
        Returns the number of updated events.
        """
        model_map = {
            e.event_id: e for e in resolved_events if e.model_name is not None
        }
        if not model_map:
            return 0

        with self.transaction() as conn:
            null_rows = conn.execute(
                """
                SELECT * FROM usage_events
                WHERE internal_session_id = ? AND model_name IS NULL
                """,
                (internal_session_id,),
            ).fetchall()
            if not null_rows:
                return 0

            from src.core.pricing import PricingEngine
            pe = PricingEngine(self)

            updates = []
            for row in null_rows:
                ev_id = row["event_id"]
                resolved = model_map.get(ev_id)
                if resolved and resolved.model_name:
                    evt_obj = self._row_to_event(row)
                    cap = resolved.context_window_capacity or evt_obj.context_window_capacity
                    evt_obj = evt_obj.model_copy(
                        update={
                            "model_name": resolved.model_name,
                            "model_confidence": resolved.model_confidence,
                            "context_window_capacity": cap,
                        }
                    )

                    cost_usd = evt_obj.estimated_cost_usd
                    if evt_obj.input_tokens is not None or evt_obj.output_tokens is not None:
                        c_breakdown = pe.calculate_event_cost(evt_obj, conn=conn)
                        if c_breakdown:
                            cost_usd = c_breakdown.total_cost_usd

                    updates.append(
                        (
                            resolved.model_name,
                            resolved.model_confidence.value,
                            cap,
                            cost_usd,
                            ev_id,
                        )
                    )

            if not updates:
                return 0

            conn.executemany(
                """
                UPDATE usage_events
                SET model_name = ?,
                    model_confidence = ?,
                    context_window_capacity = COALESCE(?, context_window_capacity),
                    estimated_cost_usd = ?
                WHERE event_id = ? AND model_name IS NULL
                """,
                updates,
            )
            self.recalculate_session_summary(internal_session_id, conn)
            return len(updates)

    def _row_to_event(self, row: sqlite3.Row) -> NormalizedUsageEvent:
        row_keys = row.keys()
        return NormalizedUsageEvent(
            event_id=row["event_id"],
            internal_session_id=row["internal_session_id"],
            raw_session_id=row["internal_session_id"].split(":", 1)[1],
            provider=ToolProvider(row["provider"]),
            source_file_path=row["source_file_path"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            model_name=row["model_name"],
            model_confidence=ConfidenceLevel(row["model_confidence"]),
            input_tokens=row["input_tokens"],
            cached_input_tokens=row["cached_input_tokens"],
            cache_write_tokens=row["cache_write_tokens"],
            output_tokens=row["output_tokens"],
            reasoning_output_tokens=row["reasoning_output_tokens"],
            context_window_capacity=row["context_window_capacity"],
            context_size_tokens=row["context_size_tokens"],
            estimated_context_tokens=row["estimated_context_tokens"],
            is_compaction_event=bool(row["is_compaction_event"]),
            actual_api_call_count=row["actual_api_call_count"],
            estimated_api_call_count=row["estimated_api_call_count"],
            usage_record_count=row["usage_record_count"],
            raw_event_type=row["raw_event_type"],
            estimated_cost_usd=row["estimated_cost_usd"] if "estimated_cost_usd" in row_keys else None,
        )

    # --- Session Aggregation ---

    def recalculate_session_summary(
        self, internal_session_id: str, conn: sqlite3.Connection
    ) -> Optional[SessionSummary]:
        """
        Recalculate summary metrics for a session strictly from existing usage_events.
        Respects: Unmeasured metrics remain NULL (not zero).
        """
        cursor = conn.execute(
            """
            SELECT
                COUNT(*) as total_events,
                SUM(usage_record_count) as total_records,
                MIN(timestamp) as min_ts,
                MAX(timestamp) as max_ts,
                SUM(input_tokens) as sum_input,
                COUNT(input_tokens) as count_input,
                SUM(cached_input_tokens) as sum_cached,
                COUNT(cached_input_tokens) as count_cached,
                SUM(output_tokens) as sum_output,
                COUNT(output_tokens) as count_output,
                SUM(reasoning_output_tokens) as sum_reasoning,
                COUNT(reasoning_output_tokens) as count_reasoning,
                SUM(actual_api_call_count) as sum_actual_calls,
                COUNT(actual_api_call_count) as count_actual_calls,
                SUM(estimated_api_call_count) as sum_est_calls,
                COUNT(estimated_api_call_count) as count_est_calls,
                SUM(CASE WHEN is_compaction_event = 1 THEN 1 ELSE 0 END) as compaction_cnt,
                MAX(context_size_tokens) as max_context_size,
                MAX(estimated_context_tokens) as max_est_context,
                MAX(context_window_capacity) as max_window_cap,
                SUM(estimated_cost_usd) as sum_cost,
                COUNT(estimated_cost_usd) as count_priced,
                COUNT(CASE WHEN input_tokens IS NOT NULL OR output_tokens IS NOT NULL THEN 1 END) as count_token_events
            FROM usage_events
            WHERE internal_session_id = ?
            """,
            (internal_session_id,),
        )
        row = cursor.fetchone()
        if not row or row["total_events"] == 0:
            # Check if session exists; if it does, set totals to null/zero
            conn.execute(
                """
                UPDATE sessions SET
                    total_input_tokens = NULL,
                    total_cached_tokens = NULL,
                    total_output_tokens = NULL,
                    total_reasoning_tokens = NULL,
                    total_api_calls = NULL,
                    total_estimated_api_calls = NULL,
                    total_usage_records = 0,
                    compaction_count = 0,
                    peak_context_tokens = NULL,
                    updated_at = ?
                WHERE internal_session_id = ?
                """,
                (datetime.now(timezone.utc).isoformat(), internal_session_id),
            )
            return None

        # Determine peak context
        peak = row["max_context_size"]
        if peak is None:
            peak = row["max_est_context"]

        # Token sums: NULL if COUNT == 0, else SUM
        total_input = row["sum_input"] if row["count_input"] > 0 else None
        total_cached = row["sum_cached"] if row["count_cached"] > 0 else None
        total_output = row["sum_output"] if row["count_output"] > 0 else None
        total_reasoning = row["sum_reasoning"] if row["count_reasoning"] > 0 else None
        total_actual_calls = row["sum_actual_calls"] if row["count_actual_calls"] > 0 else None
        total_est_calls = row["sum_est_calls"] if row["count_est_calls"] > 0 else None

        token_events = row["count_token_events"] or 0
        priced_events = row["count_priced"] or 0
        sum_cost = row["sum_cost"]

        if token_events == 0:
            cost_status = "NO_TOKENS"
            cost_val = None
            coverage_val = None
        elif priced_events == 0:
            cost_status = "UNPRICED"
            cost_val = None
            coverage_val = 0.0
        elif priced_events == token_events:
            cost_status = "CALCULATED"
            cost_val = round(float(sum_cost), 6) if sum_cost is not None else 0.0
            coverage_val = 1.0
        else:
            cost_status = "PARTIAL"
            cost_val = round(float(sum_cost), 6) if sum_cost is not None else 0.0
            coverage_val = round(priced_events / token_events, 4)

        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            UPDATE sessions SET
                started_at = COALESCE(?, started_at),
                ended_at = COALESCE(?, ended_at),
                total_input_tokens = ?,
                total_cached_tokens = ?,
                total_output_tokens = ?,
                total_reasoning_tokens = ?,
                total_api_calls = ?,
                total_estimated_api_calls = ?,
                total_usage_records = ?,
                compaction_count = ?,
                peak_context_tokens = ?,
                context_window_capacity = COALESCE(?, context_window_capacity),
                estimated_cost_usd = ?,
                cost_status = ?,
                cost_coverage_ratio = ?,
                updated_at = ?
            WHERE internal_session_id = ?
            """,
            (
                row["min_ts"],
                row["max_ts"],
                total_input,
                total_cached,
                total_output,
                total_reasoning,
                total_actual_calls,
                total_est_calls,
                row["total_records"] or 0,
                row["compaction_cnt"] or 0,
                peak,
                row["max_window_cap"],
                cost_val,
                cost_status,
                coverage_val,
                now_iso,
                internal_session_id,
            ),
        )

        cursor = conn.execute(
            "SELECT * FROM sessions WHERE internal_session_id = ?",
            (internal_session_id,),
        )
        updated_row = cursor.fetchone()
        return self._row_to_session(updated_row) if updated_row else None

    # --- Atomic Batch & Log Handling Operations ---

    def save_batch_atomic(
        self,
        events: Sequence[NormalizedUsageEvent],
        state: LogFileState,
        sessions: Optional[Sequence[SessionSummary]] = None,
        tool_events: Optional[Sequence[ToolExecutionEvent]] = None,
        recalculate_sessions: bool = True,
    ) -> int:
        """
        Atomically save events, tool events, update log file state, and register/update sessions.
        Ensures log offset and events are committed in the SAME transaction.
        """
        with self.transaction() as conn:
            # 1. Upsert sessions if provided
            if sessions:
                for s in sessions:
                    self.upsert_session(s, conn)

            # 2. Insert usage events
            inserted = self.insert_usage_events(events, conn)

            # 3. Insert tool events if provided
            if tool_events:
                self.insert_tool_events(tool_events, conn)

            # 4. Update log file offset and state
            self.upsert_log_file_state(state, conn)

            # 5. Recalculate session totals for touched sessions
            if recalculate_sessions:
                session_ids = {e.internal_session_id for e in events}
                if sessions:
                    session_ids.update(s.internal_session_id for s in sessions)
                for sid in session_ids:
                    self.recalculate_session_summary(sid, conn)

            return inserted

    def handle_log_replacement_atomic(
        self,
        file_path: str,
        new_state: LogFileState,
        new_events: Sequence[NormalizedUsageEvent],
        sessions: Optional[Sequence[SessionSummary]] = None,
        tool_events: Optional[Sequence[ToolExecutionEvent]] = None,
    ) -> int:
        """
        Handle file truncation, shrinkage, or rotation atomically.
        1. Query affected sessions.
        2. Delete old events and tool events for this source_file_path.
        3. Insert new events and tool events from fresh parse.
        4. Upsert log file state.
        5. Recalculate all affected sessions.
        """
        with self.transaction() as conn:
            # 1. Identify existing sessions associated with this file
            cursor = conn.execute(
                "SELECT DISTINCT internal_session_id FROM usage_events WHERE source_file_path = ?",
                (file_path,),
            )
            affected_session_ids = {row[0] for row in cursor.fetchall()}

            # 2. Delete all existing events and tool events from this file
            conn.execute(
                "DELETE FROM usage_events WHERE source_file_path = ?",
                (file_path,),
            )
            conn.execute(
                "DELETE FROM session_tool_events WHERE source_file_path = ?",
                (file_path,),
            )

            # 3. Upsert sessions
            if sessions:
                for s in sessions:
                    self.upsert_session(s, conn)
                    affected_session_ids.add(s.internal_session_id)

            # 4. Insert new parsed events
            inserted = self.insert_usage_events(new_events, conn)

            # 5. Insert new parsed tool events
            if tool_events:
                self.insert_tool_events(tool_events, conn)

            # 6. Upsert new file state
            self.upsert_log_file_state(new_state, conn)

            # 7. Recalculate all affected sessions
            affected_session_ids.update(e.internal_session_id for e in new_events)
            for sid in affected_session_ids:
                self.recalculate_session_summary(sid, conn)

            return inserted

    # --- Tool Execution Events ---

    def insert_tool_events(
        self, events: Sequence[ToolExecutionEvent], conn: sqlite3.Connection
    ) -> int:
        """Insert lightweight tool execution events with ON CONFLICT DO NOTHING."""
        if not events:
            return 0
        rows = [
            (
                e.tool_event_id,
                e.internal_session_id,
                e.provider.value,
                e.source_file_path,
                e.timestamp.isoformat(),
                e.tool_name,
                e.target_summary,
                1 if e.is_truncated else 0,
                1 if e.has_error else 0,
                e.output_length,
            )
            for e in events
        ]
        initial = conn.total_changes
        conn.executemany(
            """
            INSERT INTO session_tool_events (
                tool_event_id, internal_session_id, provider, source_file_path,
                timestamp, tool_name, target_summary, is_truncated, has_error, output_length
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tool_event_id) DO NOTHING;
            """,
            rows,
        )
        return conn.total_changes - initial

    def get_tool_events_for_session(
        self, internal_session_id: str
    ) -> list[ToolExecutionEvent]:
        """Fetch all tool events for a session ordered by timestamp."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT * FROM session_tool_events
                WHERE internal_session_id = ?
                ORDER BY timestamp ASC, tool_event_id ASC
                """,
                (internal_session_id,),
            )
            results = []
            for row in cursor.fetchall():
                results.append(
                    ToolExecutionEvent(
                        tool_event_id=row["tool_event_id"],
                        internal_session_id=row["internal_session_id"],
                        raw_session_id=row["internal_session_id"].split(":", 1)[1],
                        provider=ToolProvider(row["provider"]),
                        source_file_path=row["source_file_path"],
                        timestamp=datetime.fromisoformat(row["timestamp"]),
                        tool_name=row["tool_name"],
                        target_summary=row["target_summary"],
                        is_truncated=bool(row["is_truncated"]),
                        has_error=bool(row["has_error"]),
                        output_length=row["output_length"],
                    )
                )
            return results

    # --- Diagnostics ---

    def save_diagnostics_for_session(
        self,
        internal_session_id: str,
        findings: Sequence[DiagnosticFinding],
        conn: Optional[sqlite3.Connection] = None,
    ) -> int:
        """
        Cleanly persist diagnostic findings for a session.
        Deletes old findings for this session to guarantee idempotence and avoid duplicate inflation.
        Updates session diagnostic_count and max_severity.
        """
        import json

        def _do_save(c: sqlite3.Connection) -> int:
            # 1. Cleanly delete existing findings for this session
            c.execute("DELETE FROM diagnostics WHERE internal_session_id = ?", (internal_session_id,))

            if not findings:
                c.execute(
                    """
                    UPDATE sessions SET
                        diagnostic_count = 0,
                        max_severity = NULL,
                        updated_at = ?
                    WHERE internal_session_id = ?
                    """,
                    (datetime.now(timezone.utc).isoformat(), internal_session_id),
                )
                return 0

            # 2. Insert new findings
            rows = []
            now_iso = datetime.now(timezone.utc).isoformat()
            max_sev_rank = {"INFO": 1, "WARNING": 2, "HIGH": 3}
            highest_sev = DiagnosticSeverity.INFO

            for f in findings:
                if max_sev_rank.get(f.severity.value, 0) > max_sev_rank.get(highest_sev.value, 0):
                    highest_sev = f.severity

                rows.append((
                    f.finding_id,
                    f.rule_id,
                    f.internal_session_id,
                    f.raw_session_id,
                    f.provider.value,
                    f.severity.value,
                    f.confidence.value,
                    f.title,
                    f.description,
                    json.dumps(f.evidence, ensure_ascii=False),
                    f.suggestion,
                    f.caveats,
                    json.dumps(f.related_tool_info, ensure_ascii=False) if f.related_tool_info else None,
                    f.related_events_count,
                    f.first_detected_at.isoformat() if f.first_detected_at else None,
                    f.last_detected_at.isoformat() if f.last_detected_at else None,
                    f.estimated_cost_impact,
                    f.created_at.isoformat(),
                    now_iso,
                ))

            c.executemany(
                """
                INSERT INTO diagnostics (
                    finding_id, rule_id, internal_session_id, raw_session_id, provider,
                    severity, confidence, title, description, evidence_json, suggestion,
                    caveats, related_tool_info_json, related_events_count, first_detected_at,
                    last_detected_at, estimated_cost_impact, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(finding_id) DO UPDATE SET
                    severity = excluded.severity,
                    confidence = excluded.confidence,
                    title = excluded.title,
                    description = excluded.description,
                    evidence_json = excluded.evidence_json,
                    suggestion = excluded.suggestion,
                    caveats = excluded.caveats,
                    related_tool_info_json = excluded.related_tool_info_json,
                    related_events_count = excluded.related_events_count,
                    first_detected_at = excluded.first_detected_at,
                    last_detected_at = excluded.last_detected_at,
                    estimated_cost_impact = excluded.estimated_cost_impact,
                    updated_at = excluded.updated_at;
                """,
                rows,
            )

            # 3. Update session summary
            c.execute(
                """
                UPDATE sessions SET
                    diagnostic_count = ?,
                    max_severity = ?,
                    updated_at = ?
                WHERE internal_session_id = ?
                """,
                (len(findings), highest_sev.value, now_iso, internal_session_id),
            )
            return len(findings)

        if conn is not None:
            return _do_save(conn)
        else:
            with self.transaction() as c:
                return _do_save(c)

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
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Query diagnostic findings with multi-dimensional filtering and pagination.
        Returns (findings_list, total_count).
        """
        import json

        conditions: list[str] = []
        params: list[Any] = []

        if severity:
            conditions.append("d.severity = ?")
            params.append(severity.upper())
        if confidence:
            conditions.append("d.confidence = ?")
            params.append(confidence.upper())
        if provider:
            conditions.append("d.provider = ?")
            params.append(provider.lower())
        if rule_id:
            conditions.append("d.rule_id = ?")
            params.append(rule_id)
        if project_path:
            conditions.append("s.project_path LIKE ?")
            params.append(f"%{project_path}%")
        if session_query:
            conditions.append(
                "(s.title LIKE ? OR s.raw_session_id LIKE ? OR s.internal_session_id LIKE ?)"
            )
            term = f"%{session_query}%"
            params.extend([term, term, term])

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with self._get_connection() as conn:
            # Count total
            count_query = f"""
                SELECT COUNT(*) FROM diagnostics d
                LEFT JOIN sessions s ON d.internal_session_id = s.internal_session_id
                {where_clause}
            """
            cursor = conn.execute(count_query, params)
            total_count = cursor.fetchone()[0]

            # Fetch rows
            fetch_query = f"""
                SELECT 
                    d.*,
                    s.title as session_title,
                    s.project_path,
                    s.estimated_cost_usd as session_cost_usd,
                    s.total_input_tokens,
                    s.total_output_tokens
                FROM diagnostics d
                LEFT JOIN sessions s ON d.internal_session_id = s.internal_session_id
                {where_clause}
                ORDER BY 
                    CASE d.severity WHEN 'HIGH' THEN 1 WHEN 'WARNING' THEN 2 ELSE 3 END ASC,
                    d.created_at DESC
                LIMIT ? OFFSET ?
            """
            cursor = conn.execute(fetch_query, params + [limit, offset])

            results: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                ev = {}
                tool_info = None
                try:
                    if row["evidence_json"]:
                        ev = json.loads(row["evidence_json"])
                    if row["related_tool_info_json"]:
                        tool_info = json.loads(row["related_tool_info_json"])
                except Exception:
                    pass

                results.append({
                    "finding_id": row["finding_id"],
                    "rule_id": row["rule_id"],
                    "internal_session_id": row["internal_session_id"],
                    "raw_session_id": row["raw_session_id"],
                    "provider": row["provider"],
                    "severity": row["severity"],
                    "confidence": row["confidence"],
                    "title": row["title"],
                    "description": row["description"],
                    "evidence": ev,
                    "suggestion": row["suggestion"],
                    "caveats": row["caveats"],
                    "related_tool_info": tool_info,
                    "related_events_count": row["related_events_count"],
                    "first_detected_at": row["first_detected_at"],
                    "last_detected_at": row["last_detected_at"],
                    "estimated_cost_impact": row["estimated_cost_impact"],
                    "session_title": row["session_title"],
                    "project_path": row["project_path"],
                    "session_cost_usd": row["session_cost_usd"],
                    "total_input_tokens": row["total_input_tokens"],
                    "total_output_tokens": row["total_output_tokens"],
                    "created_at": row["created_at"],
                })

            return results, total_count

    def get_diagnostics_for_session(
        self, internal_session_id: str
    ) -> list[dict[str, Any]]:
        """Fetch all diagnostic findings for a specific session."""
        findings, _ = self.get_diagnostics(limit=100, offset=0)
        # Or direct query:
        import json
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT * FROM diagnostics
                WHERE internal_session_id = ?
                ORDER BY CASE severity WHEN 'HIGH' THEN 1 WHEN 'WARNING' THEN 2 ELSE 3 END ASC, created_at DESC
                """,
                (internal_session_id,),
            )
            results = []
            for row in cursor.fetchall():
                ev = {}
                tool_info = None
                try:
                    if row["evidence_json"]:
                        ev = json.loads(row["evidence_json"])
                    if row["related_tool_info_json"]:
                        tool_info = json.loads(row["related_tool_info_json"])
                except Exception:
                    pass
                results.append({
                    "finding_id": row["finding_id"],
                    "rule_id": row["rule_id"],
                    "internal_session_id": row["internal_session_id"],
                    "raw_session_id": row["raw_session_id"],
                    "provider": row["provider"],
                    "severity": row["severity"],
                    "confidence": row["confidence"],
                    "title": row["title"],
                    "description": row["description"],
                    "evidence": ev,
                    "suggestion": row["suggestion"],
                    "caveats": row["caveats"],
                    "related_tool_info": tool_info,
                    "related_events_count": row["related_events_count"],
                    "first_detected_at": row["first_detected_at"],
                    "last_detected_at": row["last_detected_at"],
                    "estimated_cost_impact": row["estimated_cost_impact"],
                    "created_at": row["created_at"],
                })
            return results

    def get_diagnostic_stats(
        self,
        severity: Optional[str] = None,
        confidence: Optional[str] = None,
        provider: Optional[str] = None,
        rule_id: Optional[str] = None,
        project_path: Optional[str] = None,
        session_query: Optional[str] = None,
    ) -> dict[str, Any]:
        """Fetch summary statistics of diagnostics for dashboard overview with optional filters."""
        conditions = []
        params: list[Any] = []
        if severity:
            conditions.append("d.severity = ?")
            params.append(severity.upper())
        if confidence:
            conditions.append("d.confidence = ?")
            params.append(confidence.upper())
        if provider:
            conditions.append("d.provider = ?")
            params.append(provider.lower())
        if rule_id:
            conditions.append("d.rule_id = ?")
            params.append(rule_id)
        if project_path:
            conditions.append("s.project_path LIKE ?")
            params.append(f"%{project_path}%")
        if session_query:
            conditions.append(
                "(s.title LIKE ? OR s.raw_session_id LIKE ? OR s.internal_session_id LIKE ?)"
            )
            term = f"%{session_query}%"
            params.extend([term, term, term])

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with self._get_connection() as conn:
            cursor = conn.execute(
                f"""
                SELECT
                    COUNT(*) as total_findings,
                    COUNT(DISTINCT d.internal_session_id) as affected_sessions,
                    SUM(CASE WHEN d.severity = 'HIGH' THEN 1 ELSE 0 END) as count_high,
                    SUM(CASE WHEN d.severity = 'WARNING' THEN 1 ELSE 0 END) as count_warning,
                    SUM(CASE WHEN d.severity = 'INFO' THEN 1 ELSE 0 END) as count_info,
                    SUM(CASE WHEN d.confidence = 'CONFIRMED' THEN 1 ELSE 0 END) as count_confirmed,
                    SUM(CASE WHEN d.confidence = 'SUSPECTED' THEN 1 ELSE 0 END) as count_suspected
                FROM diagnostics d
                LEFT JOIN sessions s ON d.internal_session_id = s.internal_session_id
                {where_clause}
                """,
                params,
            )
            row = cursor.fetchone()

            # Rule breakdown
            cursor = conn.execute(
                f"""
                SELECT d.rule_id, COUNT(*) as cnt
                FROM diagnostics d
                LEFT JOIN sessions s ON d.internal_session_id = s.internal_session_id
                {where_clause}
                GROUP BY d.rule_id
                ORDER BY cnt DESC
                """,
                params,
            )
            rule_counts = {r["rule_id"]: r["cnt"] for r in cursor.fetchall()}

            return {
                "total_findings": row["total_findings"] or 0,
                "affected_sessions": row["affected_sessions"] or 0,
                "count_high": row["count_high"] or 0,
                "count_warning": row["count_warning"] or 0,
                "count_info": row["count_info"] or 0,
                "count_confirmed": row["count_confirmed"] or 0,
                "count_suspected": row["count_suspected"] or 0,
                "rule_counts": rule_counts,
            }

    # --- Query & Dashboard Operations ---

    def query_sessions(
        self,
        provider: Optional[str] = None,
        project_path: Optional[str] = None,
        date_from: Optional[str | datetime] = None,
        date_to: Optional[str | datetime] = None,
        search_text: Optional[str] = None,
        has_tokens_only: Optional[bool] = None,
        cost_status: Optional[str] = None,
        sort_by: str = "started_at",
        sort_desc: bool = True,
        limit: int = 20,
        offset: int = 0,
        include_profiler_internal: bool = False,
    ) -> tuple[list[SessionSummary], int]:
        """
        Query sessions with filtering, sorting, and pagination.
        By default excludes profiler internal AI analysis sessions.
        Returns: (sessions, total_count)
        """
        conditions: list[str] = []
        params: list[Any] = []

        if not include_profiler_internal:
            conditions.append("(is_profiler_internal = 0 OR is_profiler_internal IS NULL)")

        if provider and provider != "all":
            conditions.append("provider = ?")
            params.append(provider)

        if project_path:
            conditions.append("project_path LIKE ?")
            params.append(f"%{project_path}%")

        if date_from:
            from_str = date_from.isoformat() if isinstance(date_from, datetime) else str(date_from)
            conditions.append("started_at >= ?")
            params.append(from_str)

        if date_to:
            to_str = date_to.isoformat() if isinstance(date_to, datetime) else str(date_to)
            conditions.append("started_at <= ?")
            params.append(to_str)

        if search_text:
            search_pattern = f"%{search_text.strip()}%"
            conditions.append("(title LIKE ? OR raw_session_id LIKE ? OR internal_session_id LIKE ?)")
            params.extend([search_pattern, search_pattern, search_pattern])

        if has_tokens_only is True:
            conditions.append("total_input_tokens IS NOT NULL")
        elif has_tokens_only is False:
            conditions.append("total_input_tokens IS NULL")

        if cost_status and cost_status != "all":
            conditions.append("cost_status = ?")
            params.append(cost_status)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        # Validate sort column to avoid SQL injection
        allowed_sort_cols = {
            "started_at": "started_at",
            "ended_at": "ended_at",
            "total_input_tokens": "total_input_tokens",
            "total_output_tokens": "total_output_tokens",
            "total_cached_tokens": "total_cached_tokens",
            "total_api_calls": "total_api_calls",
            "total_usage_records": "total_usage_records",
            "compaction_count": "compaction_count",
            "peak_context_tokens": "peak_context_tokens",
            "estimated_cost_usd": "estimated_cost_usd",
        }
        sort_col = allowed_sort_cols.get(sort_by, "started_at")
        sort_direction = "DESC" if sort_desc else "ASC"

        with self._get_connection() as conn:
            # 1. Total count
            count_sql = f"SELECT COUNT(*) FROM sessions {where_clause}"
            total_count = conn.execute(count_sql, params).fetchone()[0]

            # 2. Page of sessions
            # Use NULLS LAST for numeric columns if descending, NULLS FIRST if ascending
            query_sql = f"""
                SELECT * FROM sessions
                {where_clause}
                ORDER BY {sort_col} IS NULL, {sort_col} {sort_direction}
                LIMIT ? OFFSET ?
            """
            cursor = conn.execute(query_sql, (*params, max(1, limit), max(0, offset)))
            sessions = [self._row_to_session(r) for r in cursor.fetchall()]

            return sessions, total_count

    def query_overview_stats(
        self,
        provider: Optional[str] = None,
        date_from: Optional[str | datetime] = None,
        date_to: Optional[str | datetime] = None,
        project_path: Optional[str] = None,
        include_profiler_internal: bool = False,
    ) -> dict[str, Any]:
        """
        Aggregate usage statistics across sessions and events for Overview dashboard.
        By default excludes profiler internal AI analysis sessions.
        """
        has_date_filter = bool(date_from or date_to)

        # 1. Event-based conditions (aligned with query_daily_usage)
        event_conditions: list[str] = []
        event_params: list[Any] = []

        if not include_profiler_internal:
            event_conditions.append("(s.is_profiler_internal = 0 OR s.is_profiler_internal IS NULL)")

        if provider and provider != "all":
            event_conditions.append("e.provider = ?")
            event_params.append(provider)

        if project_path:
            event_conditions.append("s.project_path LIKE ?")
            event_params.append(f"%{project_path}%")

        if date_from:
            from_str = date_from.isoformat() if isinstance(date_from, datetime) else str(date_from)
            event_conditions.append("e.timestamp >= ?")
            event_params.append(from_str)

        if date_to:
            to_str = date_to.isoformat() if isinstance(date_to, datetime) else str(date_to)
            event_conditions.append("e.timestamp <= ?")
            event_params.append(to_str)

        event_where = f"WHERE {' AND '.join(event_conditions)}" if event_conditions else ""

        # 2. Standalone sessions conditions (for all-time unparsed sessions and mock-data fallback)
        sess_conditions: list[str] = []
        sess_params: list[Any] = []

        if not include_profiler_internal:
            sess_conditions.append("(s.is_profiler_internal = 0 OR s.is_profiler_internal IS NULL)")

        if provider and provider != "all":
            sess_conditions.append("s.provider = ?")
            sess_params.append(provider)

        if project_path:
            sess_conditions.append("s.project_path LIKE ?")
            sess_params.append(f"%{project_path}%")

        sess_where = f"WHERE {' AND '.join(sess_conditions)}" if sess_conditions else ""

        with self._get_connection() as conn:
            # Exchange rate and subscription settings
            usd_jpy_rate = self.get_usd_jpy_rate()
            rate_updated_at = self.get_setting("rate_updated_at", datetime.now(timezone.utc).isoformat())
            codex_sub_usd = float(
                self.get_setting("codex_monthly_usd")
                or self.get_setting("codex_subscription_monthly_usd", "20.0")
                or 20.0
            )
            codex_sub_jpy = round(codex_sub_usd * usd_jpy_rate, 0)
            antigravity_sub_usd = float(
                self.get_setting("antigravity_monthly_usd")
                or self.get_setting("antigravity_subscription_monthly_usd", "20.0")
                or 20.0
            )
            antigravity_sub_jpy = round(antigravity_sub_usd * usd_jpy_rate, 0)
            claude_code_sub_usd = float(
                self.get_setting("claude_code_monthly_usd")
                or self.get_setting("claude_code_subscription_monthly_usd", "20.0")
                or 20.0
            )
            claude_code_sub_jpy = round(claude_code_sub_usd * usd_jpy_rate, 0)

            # 1. Overall session counts, token sums, and cost metrics
            if has_date_filter:
                # In date-filtered views, strictly aggregate from actual events (matching daily usage)
                summary_sql = f"""
                    SELECT
                        COUNT(DISTINCT e.internal_session_id) as total_sessions,
                        COUNT(DISTINCT e.internal_session_id) as parsed_sessions,
                        0 as unparsed_sessions,
                        SUM(e.input_tokens) as sum_input,
                        SUM(e.cached_input_tokens) as sum_cached,
                        SUM(e.output_tokens) as sum_output,
                        SUM(e.reasoning_output_tokens) as sum_reasoning,
                        SUM(e.actual_api_call_count) as sum_actual_api_calls,
                        SUM(e.estimated_api_call_count) as sum_est_api_calls,
                        SUM(e.usage_record_count) as sum_usage_records,
                        0 as sum_compactions,
                        SUM(e.estimated_cost_usd) as sum_cost,
                        COUNT(DISTINCT CASE WHEN e.estimated_cost_usd IS NOT NULL THEN e.internal_session_id END) as calculated_sessions,
                        0 as partial_sessions,
                        COUNT(DISTINCT CASE WHEN e.estimated_cost_usd IS NULL THEN e.internal_session_id END) as unpriced_sessions,
                        MAX(e.timestamp) as last_updated
                    FROM usage_events e
                    LEFT JOIN sessions s ON e.internal_session_id = s.internal_session_id
                    {event_where}
                """
                row = conn.execute(summary_sql, event_params).fetchone()
            else:
                # All-time view: aggregate across sessions (including unparsed/metadata-only sessions)
                summary_sql = f"""
                    SELECT
                        COUNT(*) as total_sessions,
                        COUNT(CASE WHEN s.total_input_tokens IS NOT NULL THEN 1 END) as parsed_sessions,
                        COUNT(CASE WHEN s.total_input_tokens IS NULL THEN 1 END) as unparsed_sessions,
                        SUM(s.total_input_tokens) as sum_input,
                        SUM(s.total_cached_tokens) as sum_cached,
                        SUM(s.total_output_tokens) as sum_output,
                        SUM(s.total_reasoning_tokens) as sum_reasoning,
                        SUM(s.total_api_calls) as sum_actual_api_calls,
                        SUM(s.total_estimated_api_calls) as sum_est_api_calls,
                        SUM(s.total_usage_records) as sum_usage_records,
                        SUM(s.compaction_count) as sum_compactions,
                        SUM(s.estimated_cost_usd) as sum_cost,
                        COUNT(CASE WHEN s.cost_status = 'CALCULATED' THEN 1 END) as calculated_sessions,
                        COUNT(CASE WHEN s.cost_status = 'PARTIAL' THEN 1 END) as partial_sessions,
                        COUNT(CASE WHEN s.cost_status = 'UNPRICED' THEN 1 END) as unpriced_sessions,
                        MAX(s.updated_at) as last_updated
                    FROM sessions s
                    {sess_where}
                """
                row = conn.execute(summary_sql, sess_params).fetchone()

            # 2. Per-provider breakdown
            if has_date_filter:
                provider_breakdown_sql = f"""
                    SELECT
                        e.provider,
                        COUNT(DISTINCT e.internal_session_id) as session_count,
                        COUNT(DISTINCT e.internal_session_id) as parsed_count,
                        0 as unparsed_count,
                        SUM(e.input_tokens) as input_tokens,
                        SUM(e.cached_input_tokens) as cached_tokens,
                        SUM(e.output_tokens) as output_tokens,
                        SUM(e.reasoning_output_tokens) as reasoning_tokens,
                        SUM(e.actual_api_call_count) as actual_api_calls,
                        SUM(e.estimated_api_call_count) as est_api_calls,
                        SUM(e.usage_record_count) as usage_records,
                        SUM(e.estimated_cost_usd) as estimated_cost,
                        COUNT(DISTINCT CASE WHEN e.estimated_cost_usd IS NOT NULL THEN e.internal_session_id END) as calc_cnt,
                        0 as partial_cnt,
                        COUNT(DISTINCT CASE WHEN e.estimated_cost_usd IS NULL THEN e.internal_session_id END) as unpriced_cnt
                    FROM usage_events e
                    LEFT JOIN sessions s ON e.internal_session_id = s.internal_session_id
                    {event_where}
                    GROUP BY e.provider
                """
                provider_rows = conn.execute(provider_breakdown_sql, event_params).fetchall()
            else:
                provider_breakdown_sql = f"""
                    SELECT
                        s.provider,
                        COUNT(*) as session_count,
                        COUNT(CASE WHEN s.total_input_tokens IS NOT NULL THEN 1 END) as parsed_count,
                        COUNT(CASE WHEN s.total_input_tokens IS NULL THEN 1 END) as unparsed_count,
                        SUM(s.total_input_tokens) as input_tokens,
                        SUM(s.total_cached_tokens) as cached_tokens,
                        SUM(s.total_output_tokens) as output_tokens,
                        SUM(s.total_reasoning_tokens) as reasoning_tokens,
                        SUM(s.total_api_calls) as actual_api_calls,
                        SUM(s.total_estimated_api_calls) as est_api_calls,
                        SUM(s.total_usage_records) as usage_records,
                        SUM(s.estimated_cost_usd) as estimated_cost,
                        COUNT(CASE WHEN s.cost_status = 'CALCULATED' THEN 1 END) as calc_cnt,
                        COUNT(CASE WHEN s.cost_status = 'PARTIAL' THEN 1 END) as partial_cnt,
                        COUNT(CASE WHEN s.cost_status = 'UNPRICED' THEN 1 END) as unpriced_cnt
                    FROM sessions s
                    {sess_where}
                    GROUP BY s.provider
                """
                provider_rows = conn.execute(provider_breakdown_sql, sess_params).fetchall()

            by_provider: dict[str, dict[str, Any]] = {}
            for prow in provider_rows:
                p_cost = prow["estimated_cost"]
                p_cost_usd = round(float(p_cost), 4) if p_cost is not None else None
                p_cost_jpy = round(float(p_cost * usd_jpy_rate), 1) if p_cost is not None else None
                p_token_sess = (prow["calc_cnt"] or 0) + (prow["partial_cnt"] or 0) + (prow["unpriced_cnt"] or 0)
                p_ratio = round((prow["calc_cnt"] or 0) / p_token_sess, 4) if p_token_sess > 0 else 0.0

                p_name = prow["provider"]
                if p_name == "codex":
                    p_conf = "EXACT_LOG"
                    p_note = "モデル名はCodex公式ログから直接特定されています（高信頼性）"
                    p_note_en = "Identified directly from official Codex logs (high confidence)"
                elif p_name == "claude_code":
                    p_conf = "EXACT_LOG"
                    p_note = "モデル名はClaude Code公式ログから直接特定されています（高信頼性）"
                    p_note_en = "Identified directly from official Claude Code logs (high confidence)"
                elif p_name == "antigravity":
                    p_conf = "ESTIMATED"
                    p_note = "モデル名は設定変更通知から推定されており、料金算出の信頼性は推定精度に依存します"
                    p_note_en = "Model inferred from settings notifications; cost accuracy depends on inference"
                else:
                    p_conf = "UNKNOWN"
                    p_note = "推定"
                    p_note_en = "Estimated"

                by_provider[p_name] = {
                    "provider": p_name,
                    "session_count": prow["session_count"],
                    "parsed_count": prow["parsed_count"],
                    "unparsed_count": prow["unparsed_count"],
                    "input_tokens": prow["input_tokens"] or 0,
                    "cached_tokens": prow["cached_tokens"] or 0,
                    "output_tokens": prow["output_tokens"] or 0,
                    "reasoning_tokens": prow["reasoning_tokens"],
                    "actual_api_calls": prow["actual_api_calls"],
                    "est_api_calls": prow["est_api_calls"],
                    "usage_records": prow["usage_records"] or 0,
                    "estimated_cost_usd": p_cost_usd,
                    "estimated_cost_jpy": p_cost_jpy,
                    "cost_status": "CALCULATED" if p_ratio == 1.0 else ("PARTIAL" if p_ratio > 0 else "UNPRICED"),
                    "cost_coverage_ratio": p_ratio,
                    "confidence": p_conf,
                    "confidence_note": p_note,
                    "confidence_note_en": p_note_en,
                }

            # 3. Model breakdown
            model_sql = f"""
                SELECT
                    e.provider,
                    COALESCE(e.model_name, '(未記録/Unknown)') as model_name,
                    e.model_confidence,
                    COUNT(*) as event_count,
                    SUM(COALESCE(e.input_tokens, 0) + COALESCE(e.output_tokens, 0)) as total_tokens,
                    SUM(e.estimated_cost_usd) as total_cost_usd,
                    COUNT(e.estimated_cost_usd) as priced_event_count
                FROM usage_events e
                LEFT JOIN sessions s ON e.internal_session_id = s.internal_session_id
                {event_where}
                GROUP BY e.provider, e.model_name, e.model_confidence
                ORDER BY total_tokens DESC
            """
            model_rows = conn.execute(model_sql, event_params).fetchall()
            by_model: list[dict[str, Any]] = []
            for mrow in model_rows:
                m_cost = mrow["total_cost_usd"]
                m_cost_usd = round(float(m_cost), 4) if m_cost is not None else None
                m_cost_jpy = round(float(m_cost * usd_jpy_rate), 1) if m_cost is not None else None
                by_model.append({
                    "provider": mrow["provider"],
                    "model_name": mrow["model_name"],
                    "confidence": mrow["model_confidence"],
                    "event_count": mrow["event_count"],
                    "total_tokens": mrow["total_tokens"] or 0,
                    "cost_usd": m_cost_usd,
                    "cost_jpy": m_cost_jpy,
                    "is_priced": m_cost is not None,
                })

            # 4. Project breakdown
            if has_date_filter:
                project_sql = f"""
                    SELECT
                        COALESCE(s.project_path, '(未設定/None)') as project_path,
                        COUNT(DISTINCT e.internal_session_id) as session_count,
                        SUM(COALESCE(e.input_tokens, 0) + COALESCE(e.output_tokens, 0)) as total_tokens,
                        SUM(e.estimated_cost_usd) as total_cost_usd,
                        COUNT(DISTINCT CASE WHEN e.estimated_cost_usd IS NOT NULL THEN e.internal_session_id END) as priced_sessions
                    FROM usage_events e
                    LEFT JOIN sessions s ON e.internal_session_id = s.internal_session_id
                    {event_where}
                    GROUP BY COALESCE(s.project_path, '(未設定/None)')
                    ORDER BY total_tokens DESC
                    LIMIT 15
                """
                project_rows = conn.execute(project_sql, event_params).fetchall()
            else:
                project_sql = f"""
                    SELECT
                        COALESCE(s.project_path, '(未設定/None)') as project_path,
                        COUNT(*) as session_count,
                        SUM(COALESCE(s.total_input_tokens, 0) + COALESCE(s.total_output_tokens, 0)) as total_tokens,
                        SUM(s.estimated_cost_usd) as total_cost_usd,
                        COUNT(s.estimated_cost_usd) as priced_sessions
                    FROM sessions s
                    {sess_where}
                    GROUP BY s.project_path
                    ORDER BY total_tokens DESC
                    LIMIT 15
                """
                project_rows = conn.execute(project_sql, sess_params).fetchall()
            by_project: list[dict[str, Any]] = []
            for proj in project_rows:
                pr_cost = proj["total_cost_usd"]
                pr_cost_usd = round(float(pr_cost), 4) if pr_cost is not None else None
                pr_cost_jpy = round(float(pr_cost * usd_jpy_rate), 1) if pr_cost is not None else None
                by_project.append({
                    "project_path": proj["project_path"],
                    "session_count": proj["session_count"],
                    "total_tokens": proj["total_tokens"] or 0,
                    "cost_usd": pr_cost_usd,
                    "cost_jpy": pr_cost_jpy,
                    "priced_sessions": proj["priced_sessions"],
                })

            # 5. Unpriced models list
            from src.core.pricing import PricingEngine
            pe = PricingEngine(self)
            unpriced_models = pe.get_unpriced_models_summary(conn)

            # Multi-dimensional coverage calculation (Sessions, Events, Tokens)
            cov_conditions = ["(e.input_tokens IS NOT NULL OR e.output_tokens IS NOT NULL)"] + event_conditions
            cov_where = f"WHERE {' AND '.join(cov_conditions)}"
            cov_sql = f"""
                SELECT
                    COUNT(*) as total_events,
                    COUNT(e.estimated_cost_usd) as priced_events,
                    SUM(COALESCE(e.input_tokens, 0) + COALESCE(e.output_tokens, 0)) as total_tokens,
                    SUM(CASE WHEN e.estimated_cost_usd IS NOT NULL THEN COALESCE(e.input_tokens, 0) + COALESCE(e.output_tokens, 0) ELSE 0 END) as priced_tokens
                FROM usage_events e
                LEFT JOIN sessions s ON e.internal_session_id = s.internal_session_id
                {cov_where}
            """
            cov_row = conn.execute(cov_sql, event_params).fetchone()
            tot_ev = cov_row["total_events"] or 0
            pr_ev = cov_row["priced_events"] or 0
            ev_ratio = round(pr_ev / tot_ev, 4) if tot_ev > 0 else 0.0

            tot_tok = cov_row["total_tokens"] or 0
            pr_tok = cov_row["priced_tokens"] or 0
            tok_ratio = round(pr_tok / tot_tok, 4) if tot_tok > 0 else 0.0

            # Cost totals and coverage
            total_cost = row["sum_cost"] if row else None
            tot_cost_usd = round(float(total_cost), 4) if total_cost is not None else None
            tot_cost_jpy = round(float(total_cost * usd_jpy_rate), 1) if total_cost is not None else None

            tot_calc_sess = row["calculated_sessions"] if row else 0
            tot_part_sess = row["partial_sessions"] if row else 0
            tot_unpr_sess = row["unpriced_sessions"] if row else 0
            token_sessions = tot_calc_sess + tot_part_sess + tot_unpr_sess
            overall_ratio = round(tot_calc_sess / token_sessions, 4) if token_sessions > 0 else 0.0

            return {
                "total_sessions": row["total_sessions"] if row else 0,
                "parsed_sessions": row["parsed_sessions"] if row else 0,
                "unparsed_sessions": row["unparsed_sessions"] if row else 0,
                "total_input_tokens": row["sum_input"] or 0 if row else 0,
                "total_cached_tokens": row["sum_cached"] or 0 if row else 0,
                "total_output_tokens": row["sum_output"] or 0 if row else 0,
                "total_reasoning_tokens": row["sum_reasoning"] if row else None,
                "total_actual_api_calls": row["sum_actual_api_calls"] if row else None,
                "total_est_api_calls": row["sum_est_api_calls"] if row else None,
                "total_usage_records": row["sum_usage_records"] or 0 if row else 0,
                "total_compactions": row["sum_compactions"] or 0 if row else 0,
                "last_updated": row["last_updated"] if row else None,
                "total_estimated_cost_usd": tot_cost_usd,
                "total_estimated_cost_jpy": tot_cost_jpy,
                "cost_coverage_ratio": overall_ratio,
                "session_coverage_ratio": overall_ratio,
                "event_coverage_ratio": ev_ratio,
                "token_coverage_ratio": tok_ratio,
                "total_token_events": tot_ev,
                "priced_token_events": pr_ev,
                "total_tokens_count": tot_tok,
                "priced_tokens_count": pr_tok,
                "calculated_sessions": tot_calc_sess,
                "partial_sessions": tot_part_sess,
                "unpriced_sessions": tot_unpr_sess,
                "actual_billed_cost_usd": None,
                "actual_billed_cost_note": "API請求データ未取得（サブスクリプション契約利用のためAPI直接請求なし）",
                "actual_billed_cost_note_en": "API billing data not retrieved (using flat subscription plan; no direct API billing)",
                "subscriptions": {
                    "codex_monthly_usd": codex_sub_usd,
                    "codex_monthly_jpy": codex_sub_jpy,
                    "antigravity_monthly_usd": antigravity_sub_usd,
                    "antigravity_monthly_jpy": antigravity_sub_jpy,
                    "claude_code_monthly_usd": claude_code_sub_usd,
                    "claude_code_monthly_jpy": claude_code_sub_jpy,
                    "total_monthly_usd": codex_sub_usd + antigravity_sub_usd + claude_code_sub_usd,
                    "total_monthly_jpy": codex_sub_jpy + antigravity_sub_jpy + claude_code_sub_jpy,
                },
                "exchange_rate": {
                    "rate": usd_jpy_rate,
                    "currency_pair": "USD/JPY",
                    "updated_at": rate_updated_at,
                    "source_note": "手動設定レート（外部通信なし）",
                    "source_note_en": "Manually configured exchange rate (no external calls)",
                },
                "by_provider": by_provider,
                "by_model": by_model,
                "by_project": by_project,
                "unpriced_models": unpriced_models,
            }

    def query_daily_usage(
        self,
        provider: Optional[str] = None,
        date_from: Optional[str | datetime] = None,
        date_to: Optional[str | datetime] = None,
        project_path: Optional[str] = None,
        include_profiler_internal: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Aggregate token usage and costs grouped by date (YYYY-MM-DD) and provider.
        Aggregates directly from usage_events joined with sessions.
        By default excludes profiler internal AI analysis sessions.
        """
        conditions: list[str] = []
        params: list[Any] = []

        if not include_profiler_internal:
            conditions.append("(s.is_profiler_internal = 0 OR s.is_profiler_internal IS NULL)")

        if provider and provider != "all":
            conditions.append("e.provider = ?")
            params.append(provider)

        if project_path:
            conditions.append("s.project_path LIKE ?")
            params.append(f"%{project_path}%")

        if date_from:
            from_str = date_from.isoformat() if isinstance(date_from, datetime) else str(date_from)
            conditions.append("e.timestamp >= ?")
            params.append(from_str)

        if date_to:
            to_str = date_to.isoformat() if isinstance(date_to, datetime) else str(date_to)
            conditions.append("e.timestamp <= ?")
            params.append(to_str)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        sql = f"""
            SELECT
                COALESCE(strftime('%Y-%m-%d', e.timestamp, 'localtime'), SUBSTR(e.timestamp, 1, 10)) as date_str,
                e.provider,
                SUM(e.input_tokens) as input_tokens,
                SUM(e.cached_input_tokens) as cached_input_tokens,
                SUM(e.output_tokens) as output_tokens,
                SUM(e.reasoning_output_tokens) as reasoning_tokens,
                SUM(e.actual_api_call_count) as actual_api_calls,
                SUM(e.estimated_api_call_count) as est_api_calls,
                SUM(e.usage_record_count) as usage_records,
                COUNT(DISTINCT e.internal_session_id) as session_count,
                SUM(e.estimated_cost_usd) as cost_usd
            FROM usage_events e
            LEFT JOIN sessions s ON e.internal_session_id = s.internal_session_id
            {where_clause}
            GROUP BY date_str, e.provider
            ORDER BY date_str ASC, e.provider ASC
        """
        usd_jpy_rate = self.get_usd_jpy_rate()

        with self._get_connection() as conn:
            cursor = conn.execute(sql, params)
            results: list[dict[str, Any]] = []
            for r in cursor.fetchall():
                c_usd = round(float(r["cost_usd"]), 4) if r["cost_usd"] is not None else None
                c_jpy = round(float(r["cost_usd"] * usd_jpy_rate), 1) if r["cost_usd"] is not None else None
                results.append({
                    "date": r["date_str"],
                    "provider": r["provider"],
                    "input_tokens": r["input_tokens"] or 0,
                    "cached_input_tokens": r["cached_input_tokens"] or 0,
                    "output_tokens": r["output_tokens"] or 0,
                    "reasoning_tokens": r["reasoning_tokens"],
                    "actual_api_calls": r["actual_api_calls"],
                    "est_api_calls": r["est_api_calls"],
                    "usage_records": r["usage_records"] or 0,
                    "session_count": r["session_count"] or 0,
                    "cost_usd": c_usd,
                    "cost_jpy": c_jpy,
                    "estimated_cost_usd": c_usd,
                    "estimated_cost_jpy": c_jpy,
                })
            return results

    def get_distinct_projects(self) -> list[str]:
        """Fetch all unique non-empty normalized project paths from sessions."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT DISTINCT project_path
                FROM sessions
                WHERE project_path IS NOT NULL AND TRIM(project_path) != ''
                ORDER BY project_path ASC
                """
            )
            paths = set()
            for row in cursor.fetchall():
                norm = normalize_project_path(row[0])
                if norm:
                    paths.add(norm)
            return sorted(list(paths))

    def get_session_details_with_timeline(
        self, internal_session_id: str, max_timeline_points: int = 1000
    ) -> Optional[dict[str, Any]]:
        """
        Fetch full session details including source files, timeline points, and model info.
        """
        session = self.get_session(internal_session_id)
        if not session:
            return None

        usd_jpy_rate = self.get_usd_jpy_rate()

        with self._get_connection() as conn:
            # 1. Source files
            src_cursor = conn.execute(
                "SELECT DISTINCT source_file_path FROM usage_events WHERE internal_session_id = ?",
                (internal_session_id,),
            )
            source_files = [r[0] for r in src_cursor.fetchall()]

            # 2. Models used and confidence
            models_cursor = conn.execute(
                """
                SELECT DISTINCT model_name, model_confidence
                FROM usage_events
                WHERE internal_session_id = ? AND model_name IS NOT NULL
                """,
                (internal_session_id,),
            )
            models_used = [
                {"model_name": r["model_name"], "confidence": r["model_confidence"]}
                for r in models_cursor.fetchall()
            ]

            # 3. Cost breakdown and cache savings
            cost_cursor = conn.execute(
                """
                SELECT
                    SUM(COALESCE(input_tokens, 0) - COALESCE(cached_input_tokens, 0)) as uncached_in,
                    SUM(COALESCE(cached_input_tokens, 0)) as cached_in,
                    SUM(COALESCE(cache_write_tokens, 0)) as cache_write,
                    SUM(COALESCE(output_tokens, 0)) as output_tokens,
                    SUM(estimated_cost_usd) as total_cost,
                    COUNT(estimated_cost_usd) as priced_events,
                    COUNT(CASE WHEN input_tokens IS NOT NULL OR output_tokens IS NOT NULL THEN 1 END) as token_events
                FROM usage_events
                WHERE internal_session_id = ?
                """,
                (internal_session_id,),
            )
            cost_row = cost_cursor.fetchone()
            tot_cost_usd = round(float(cost_row["total_cost"]), 6) if cost_row and cost_row["total_cost"] is not None else None
            tot_cost_jpy = round(tot_cost_usd * usd_jpy_rate, 2) if tot_cost_usd is not None else None

            # 4. Timeline points (downsampled if event count exceeds max_timeline_points)
            # Always preserve compaction events, plus first and last events
            events = self.get_events_for_session(internal_session_id)
            total_events = len(events)

            if total_events > max_timeline_points and max_timeline_points > 0:
                kept_indices: set[int] = {0, total_events - 1}
                for idx, ev in enumerate(events):
                    if ev.is_compaction_event:
                        kept_indices.add(idx)

                remaining_slots = max_timeline_points - len(kept_indices)
                if remaining_slots > 0:
                    other_indices = [idx for idx in range(total_events) if idx not in kept_indices]
                    if len(other_indices) <= remaining_slots:
                        kept_indices.update(other_indices)
                    else:
                        step = len(other_indices) / remaining_slots
                        for i in range(remaining_slots):
                            kept_indices.add(other_indices[int(i * step)])

                sampled_events = [events[idx] for idx in sorted(kept_indices)]
            else:
                sampled_events = events

            timeline = [
                {
                    "event_id": e.event_id,
                    "timestamp": e.timestamp.isoformat(),
                    "input_tokens": e.input_tokens,
                    "cached_input_tokens": e.cached_input_tokens,
                    "output_tokens": e.output_tokens,
                    "context_size_tokens": e.context_size_tokens,
                    "estimated_context_tokens": e.estimated_context_tokens,
                    "context_window_capacity": e.context_window_capacity,
                    "is_compaction_event": e.is_compaction_event,
                    "actual_api_call_count": e.actual_api_call_count,
                    "estimated_api_call_count": e.estimated_api_call_count,
                    "usage_record_count": e.usage_record_count,
                    "model_name": e.model_name,
                    "model_confidence": e.model_confidence.value,
                    "estimated_cost_usd": e.estimated_cost_usd,
                    "estimated_cost_jpy": round(e.estimated_cost_usd * usd_jpy_rate, 4) if e.estimated_cost_usd else None,
                }
                for e in sampled_events
            ]

            session_dict = session.model_dump(mode="json")
            session_dict["estimated_cost_jpy"] = round(session.estimated_cost_usd * usd_jpy_rate, 2) if session.estimated_cost_usd else None

            return {
                "session": session_dict,
                "source_files": source_files,
                "models_used": models_used,
                "total_event_count": total_events,
                "timeline": timeline,
                "cost_breakdown": {
                    "uncached_input_tokens": cost_row["uncached_in"] or 0 if cost_row else 0,
                    "cached_input_tokens": cost_row["cached_in"] or 0 if cost_row else 0,
                    "cache_write_tokens": cost_row["cache_write"] or 0 if cost_row else 0,
                    "output_tokens": cost_row["output_tokens"] or 0 if cost_row else 0,
                    "total_cost_usd": tot_cost_usd,
                    "total_cost_jpy": tot_cost_jpy,
                    "priced_events": cost_row["priced_events"] or 0 if cost_row else 0,
                    "token_events": cost_row["token_events"] or 0 if cost_row else 0,
                },
            }

    def upsert_provider_status(
        self,
        provider: ToolProvider | str,
        detection_status: DetectionStatus | str,
        log_directory: Optional[str] = None,
        file_count: int = 0,
    ) -> None:
        """Upsert provider status record."""
        p_val = provider.value if isinstance(provider, ToolProvider) else str(provider)
        d_val = detection_status.value if isinstance(detection_status, DetectionStatus) else str(detection_status)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO provider_status (provider, detection_status, log_directory, file_count, last_scan_time)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    detection_status = excluded.detection_status,
                    log_directory = excluded.log_directory,
                    file_count = excluded.file_count,
                    last_scan_time = excluded.last_scan_time;
                """,
                (p_val, d_val, log_directory, file_count, now_iso),
            )

    def get_all_provider_statuses(self) -> dict[str, ProviderStatusRecord]:
        """Fetch all provider status records."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM provider_status")
            results = {}
            for r in cursor.fetchall():
                results[r["provider"]] = ProviderStatusRecord(
                    provider=ToolProvider(r["provider"]),
                    detection_status=DetectionStatus(r["detection_status"]),
                    log_directory=r["log_directory"],
                    file_count=r["file_count"] or 0,
                    last_scan_time=datetime.fromisoformat(r["last_scan_time"]) if r["last_scan_time"] else None,
                )
            return results

    # --- Settings Operations ---

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Fetch setting value by key."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,))
            row = cursor.fetchone()
            return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Update or insert setting value."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, str(value), now_iso),
            )

    def get_all_settings(self) -> dict[str, str]:
        """Fetch all settings as key-value dictionary."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT key, value FROM app_settings")
            return {r["key"]: r["value"] for r in cursor.fetchall()}

    def get_usd_jpy_rate(self) -> float:
        """Fetch current USD/JPY exchange rate."""
        val = self.get_setting("usd_jpy_rate", "155.0")
        try:
            return float(val or 155.0)
        except ValueError:
            return 155.0

    # --- Pricing Rules Operations ---

    def get_pricing_rules(self) -> list[PricingRule]:
        """Fetch all pricing rules from database."""
        from src.core.pricing import PricingEngine
        pe = PricingEngine(self)
        return pe.get_all_rules()

    def upsert_pricing_rule(self, rule: PricingRule | dict[str, Any]) -> None:
        """Insert or update a pricing rule."""
        if isinstance(rule, dict):
            rule_obj = PricingRule(**rule)
        else:
            rule_obj = rule

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO pricing_rules (
                    rule_id, provider, model_id, model_pattern,
                    input_cost_per_1m, cached_input_cost_per_1m, cache_write_cost_per_1m,
                    output_cost_per_1m, currency, effective_date, effective_to,
                    context_threshold_tokens, tier_name, source_url_or_note, is_custom
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    provider = excluded.provider,
                    model_id = excluded.model_id,
                    model_pattern = excluded.model_pattern,
                    input_cost_per_1m = excluded.input_cost_per_1m,
                    cached_input_cost_per_1m = excluded.cached_input_cost_per_1m,
                    cache_write_cost_per_1m = excluded.cache_write_cost_per_1m,
                    output_cost_per_1m = excluded.output_cost_per_1m,
                    currency = excluded.currency,
                    effective_date = excluded.effective_date,
                    effective_to = excluded.effective_to,
                    context_threshold_tokens = excluded.context_threshold_tokens,
                    tier_name = excluded.tier_name,
                    source_url_or_note = excluded.source_url_or_note,
                    is_custom = excluded.is_custom;
                """,
                (
                    rule_obj.rule_id,
                    rule_obj.provider,
                    rule_obj.model_id,
                    rule_obj.model_pattern,
                    rule_obj.input_cost_per_1m,
                    rule_obj.cached_input_cost_per_1m,
                    rule_obj.cache_write_cost_per_1m,
                    rule_obj.output_cost_per_1m,
                    rule_obj.currency,
                    rule_obj.effective_date,
                    rule_obj.effective_to,
                    rule_obj.context_threshold_tokens,
                    rule_obj.tier_name,
                    rule_obj.source_url_or_note,
                    1 if rule_obj.is_custom else 0,
                ),
            )

    def delete_pricing_rule(self, rule_id: str) -> bool:
        """Delete a custom pricing rule."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM pricing_rules WHERE rule_id = ?", (rule_id,))
            return cursor.rowcount > 0

    def reset_pricing_rules(self) -> int:
        """Reset pricing rules table to official default rules."""
        with self.transaction() as conn:
            conn.execute("DELETE FROM pricing_rules;")
            from src.core.pricing import PricingEngine
            pe = PricingEngine(self)
            pe.invalidate_cache()
            return pe.seed_default_rules(conn)

    def recalculate_all_costs(self) -> dict[str, Any]:
        """Recalculate costs for all events and sessions across the database."""
        from src.core.pricing import PricingEngine
        pe = PricingEngine(self)
        return pe.recalculate_all_costs()

    # --- Project Inspector Repository Methods ---

    def register_inspector_project(self, project_path: str | Path) -> dict[str, Any]:
        """
        Register a new directory for project inspection.
        Path is normalized, validated, and assigned a deterministic ID.
        """
        norm = normalize_project_path(project_path)
        if not norm:
            raise ValueError("Invalid project path specified")

        p = Path(norm)
        project_name = p.name or norm
        pid = f"proj_{hashlib.sha256(norm.lower().encode('utf-8')).hexdigest()[:16]}"
        now_iso = datetime.now(timezone.utc).isoformat()

        is_git_repo = 1 if (p / ".git").exists() else 0
        has_gitignore = 1 if (p / ".gitignore").exists() else 0
        has_rgignore = 1 if (p / ".rgignore").exists() else 0
        has_ignore = 1 if (p / ".ignore").exists() else 0

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO inspector_projects (
                    project_id, project_path, project_name, registered_at,
                    scan_status, is_git_repo, has_gitignore, has_rgignore, has_ignore
                ) VALUES (?, ?, ?, ?, 'IDLE', ?, ?, ?, ?)
                ON CONFLICT(project_path) DO UPDATE SET
                    is_git_repo = excluded.is_git_repo,
                    has_gitignore = excluded.has_gitignore,
                    has_rgignore = excluded.has_rgignore,
                    has_ignore = excluded.has_ignore;
                """,
                (pid, norm, project_name, now_iso, is_git_repo, has_gitignore, has_rgignore, has_ignore),
            )

        return self.get_inspector_project(pid) or {}

    def unregister_inspector_project(self, project_id: str) -> bool:
        """
        Unregister project and cascade delete its scan history and findings.
        Completely leaves project files on disk untouched.
        """
        with self.transaction() as conn:
            cursor = conn.execute("DELETE FROM inspector_projects WHERE project_id = ?;", (project_id,))
            return cursor.rowcount > 0

    def get_inspector_projects(self) -> list[dict[str, Any]]:
        """Fetch all registered projects with their latest scan summary metrics."""
        with self._get_connection() as conn:
            query = """
                SELECT
                    p.project_id, p.project_path, p.project_name, p.registered_at,
                    p.last_scanned_at, p.scan_status, p.last_error,
                    p.is_git_repo, p.has_gitignore, p.has_rgignore, p.has_ignore,
                    s.total_files, s.total_dirs, s.total_size_bytes,
                    s.artifact_files, s.artifact_size_bytes, s.artifact_ratio_percent,
                    s.search_files_rg, s.search_files_no_ignore, s.reduction_ratio_percent,
                    s.duration_ms,
                    (SELECT COUNT(*) FROM inspector_findings f WHERE f.scan_id = s.scan_id) AS findings_count,
                    (SELECT COUNT(*) FROM inspector_findings f WHERE f.scan_id = s.scan_id AND f.severity = 'HIGH') AS high_findings_count
                FROM inspector_projects p
                LEFT JOIN inspector_scans s ON s.scan_id = (
                    SELECT s2.scan_id FROM inspector_scans s2
                    WHERE s2.project_id = p.project_id AND s2.status = 'COMPLETED'
                    ORDER BY s2.scanned_at DESC, s2.rowid DESC LIMIT 1
                )
                ORDER BY p.registered_at DESC;
            """
            cursor = conn.execute(query)
            return [dict(row) for row in cursor.fetchall()]

    def get_inspector_project(self, project_id: str) -> Optional[dict[str, Any]]:
        """Fetch single registered project by ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT
                    p.project_id, p.project_path, p.project_name, p.registered_at,
                    p.last_scanned_at, p.scan_status, p.last_error,
                    p.is_git_repo, p.has_gitignore, p.has_rgignore, p.has_ignore,
                    s.total_files, s.total_dirs, s.total_size_bytes,
                    s.artifact_files, s.artifact_size_bytes, s.artifact_ratio_percent,
                    s.search_files_rg, s.search_files_no_ignore, s.reduction_ratio_percent,
                    s.duration_ms,
                    (SELECT COUNT(*) FROM inspector_findings f WHERE f.scan_id = s.scan_id) AS findings_count
                FROM inspector_projects p
                LEFT JOIN inspector_scans s ON s.scan_id = (
                    SELECT s2.scan_id FROM inspector_scans s2
                    WHERE s2.project_id = p.project_id AND s2.status = 'COMPLETED'
                    ORDER BY s2.scanned_at DESC, s2.rowid DESC LIMIT 1
                )
                WHERE p.project_id = ?;
                """,
                (project_id,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_inspector_project_status(
        self,
        project_id: str,
        status: str,
        last_error: Optional[str] = None,
    ) -> None:
        """Update scan status and last error message."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            if status == "COMPLETED":
                conn.execute(
                    """
                    UPDATE inspector_projects
                    SET scan_status = ?, last_scanned_at = ?, last_error = NULL
                    WHERE project_id = ?;
                    """,
                    (status, now_iso, project_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE inspector_projects
                    SET scan_status = ?, last_error = ?
                    WHERE project_id = ?;
                    """,
                    (status, last_error, project_id),
                )

    def save_inspector_scan(
        self,
        summary: Any,  # ProjectScanSummary
        findings: list[Any],  # list[InspectorFinding]
    ) -> str:
        """
        Atomically save scan summary and findings as an immutable snapshot.
        Preserves scan history for delta comparison.
        """
        now_iso = summary.scanned_at.isoformat() if hasattr(summary.scanned_at, "isoformat") else str(summary.scanned_at)
        summary_dict = summary.model_dump() if hasattr(summary, "model_dump") else summary
        summary_json = json.dumps(summary_dict, default=str)

        cmp = summary.ignore_comparison
        docs = getattr(summary, "documentation_files", []) or []
        doc_files_count = len(docs)
        doc_total_lines = sum(getattr(d, "line_count", 0) for d in docs)
        doc_total_bytes = sum(getattr(d, "size_bytes", 0) for d in docs)

        high_count = sum(1 for f in findings if (getattr(f.severity, "value", str(f.severity)) == "HIGH"))
        warning_count = sum(1 for f in findings if (getattr(f.severity, "value", str(f.severity)) == "WARNING"))
        info_count = sum(1 for f in findings if (getattr(f.severity, "value", str(f.severity)) == "INFO"))

        skipped = getattr(summary, "skipped_items", []) or []
        skipped_count = len(skipped)

        comparison_method = getattr(cmp, "comparison_method", "ripgrep_exact") or "ripgrep_exact"
        measurement_confidence = "EXACT" if getattr(cmp, "rg_available", False) else "SIMULATED"
        output_size_rg = getattr(cmp, "output_size_bytes_rg", 0) or 0
        output_size_no_ignore = getattr(cmp, "output_size_bytes_no_ignore", 0) or 0

        with self.transaction() as conn:
            # 1. Insert new scan snapshot (history is preserved)
            conn.execute(
                """
                INSERT INTO inspector_scans (
                    scan_id, project_id, scanned_at, duration_ms,
                    total_files, total_dirs, total_size_bytes,
                    artifact_files, artifact_size_bytes, artifact_ratio_percent,
                    search_files_rg, search_files_no_ignore, reduction_file_count, reduction_ratio_percent,
                    rg_available, rg_version, summary_json, status,
                    scanner_version, comparison_method, output_size_bytes_rg, output_size_bytes_no_ignore,
                    doc_files_count, doc_total_lines, doc_total_bytes,
                    high_findings_count, warning_findings_count, info_findings_count,
                    skipped_count, measurement_confidence, label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    summary.scan_id,
                    summary.project_id,
                    now_iso,
                    summary.duration_ms,
                    summary.total_files,
                    summary.total_dirs,
                    summary.total_size_bytes,
                    summary.artifact_files,
                    summary.artifact_size_bytes,
                    summary.artifact_ratio_percent,
                    cmp.search_files_rg,
                    cmp.search_files_no_ignore,
                    cmp.reduction_file_count,
                    cmp.reduction_ratio_percent,
                    1 if cmp.rg_available else 0,
                    cmp.rg_version,
                    summary_json,
                    summary.status.value if hasattr(summary.status, "value") else str(summary.status),
                    "1.0.0",
                    comparison_method,
                    output_size_rg,
                    output_size_no_ignore,
                    doc_files_count,
                    doc_total_lines,
                    doc_total_bytes,
                    high_count,
                    warning_count,
                    info_count,
                    skipped_count,
                    measurement_confidence,
                    None,
                ),
            )

            # 2. Insert findings for this scan_id
            for f in findings:
                ev_json = json.dumps(f.evidence, default=str) if isinstance(f.evidence, dict) else str(f.evidence)
                f_created = f.created_at.isoformat() if hasattr(f.created_at, "isoformat") else str(f.created_at)
                conn.execute(
                    """
                    INSERT INTO inspector_findings (
                        finding_id, scan_id, project_id, rule_id,
                        severity, confidence, title, description,
                        evidence_json, current_state, suggestion, caveats,
                        related_log_rule_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        f.finding_id,
                        summary.scan_id,
                        summary.project_id,
                        f.rule_id,
                        f.severity.value if hasattr(f.severity, "value") else str(f.severity),
                        f.confidence.value if hasattr(f.confidence, "value") else str(f.confidence),
                        f.title,
                        f.description,
                        ev_json,
                        f.current_state,
                        f.suggestion,
                        f.caveats,
                        f.related_log_rule_id,
                        f_created,
                    ),
                )

            # 3. Update project flags and status
            conn.execute(
                """
                UPDATE inspector_projects
                SET
                    last_scanned_at = ?,
                    scan_status = 'COMPLETED',
                    last_error = NULL,
                    is_git_repo = ?,
                    has_gitignore = ?,
                    has_rgignore = ?,
                    has_ignore = ?
                WHERE project_id = ?;
                """,
                (
                    now_iso,
                    1 if summary.is_git_repo else 0,
                    1 if summary.has_gitignore else 0,
                    1 if summary.has_rgignore else 0,
                    1 if summary.has_ignore else 0,
                    summary.project_id,
                ),
            )

        return summary.scan_id

    def get_latest_inspector_scan(self, project_id: str) -> Optional[dict[str, Any]]:
        """Retrieve most recent scan details including parsed JSON summary."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT * FROM inspector_scans
                WHERE project_id = ? AND status = 'COMPLETED'
                ORDER BY scanned_at DESC, rowid DESC LIMIT 1;
                """,
                (project_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)
            try:
                res["summary"] = json.loads(res.pop("summary_json"))
            except Exception:
                res["summary"] = {}
            return res

    def get_inspector_scans(self, project_id: str) -> list[dict[str, Any]]:
        """Retrieve all completed scans for a project ordered by scanned_at DESC."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT
                    scan_id, project_id, scanned_at, duration_ms,
                    total_files, total_dirs, total_size_bytes,
                    artifact_files, artifact_size_bytes, artifact_ratio_percent,
                    search_files_rg, search_files_no_ignore, reduction_file_count, reduction_ratio_percent,
                    rg_available, rg_version, status,
                    scanner_version, comparison_method, output_size_bytes_rg, output_size_bytes_no_ignore,
                    doc_files_count, doc_total_lines, doc_total_bytes,
                    high_findings_count, warning_findings_count, info_findings_count,
                    skipped_count, measurement_confidence, label
                FROM inspector_scans
                WHERE project_id = ? AND status = 'COMPLETED'
                ORDER BY scanned_at DESC, rowid DESC;
                """,
                (project_id,),
            )
            return [dict(r) for r in cursor.fetchall()]

    def get_inspector_scan(self, scan_id: str) -> Optional[dict[str, Any]]:
        """Retrieve single scan snapshot by scan_id with full parsed summary_json."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM inspector_scans WHERE scan_id = ?;",
                (scan_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)
            try:
                res["summary"] = json.loads(res.pop("summary_json"))
            except Exception:
                res["summary"] = {}
            return res

    def delete_inspector_scan(self, scan_id: str) -> bool:
        """
        Delete a single scan snapshot and its findings from SQLite.
        Leaves project files on disk untouched.
        """
        with self.transaction() as conn:
            cursor = conn.execute("DELETE FROM inspector_scans WHERE scan_id = ?;", (scan_id,))
            return cursor.rowcount > 0

    def get_inspector_findings(
        self,
        project_id: str,
        severity: Optional[str] = None,
        confidence: Optional[str] = None,
        rule_id: Optional[str] = None,
        scan_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Fetch findings for a project with optional filters. Defaults to latest completed scan."""
        with self._get_connection() as conn:
            target_scan_id = scan_id
            if not target_scan_id:
                latest = conn.execute(
                    "SELECT scan_id FROM inspector_scans WHERE project_id = ? AND status = 'COMPLETED' ORDER BY scanned_at DESC, rowid DESC LIMIT 1;",
                    (project_id,),
                ).fetchone()
                if latest:
                    target_scan_id = latest["scan_id"]
                else:
                    return []

            query = "SELECT * FROM inspector_findings WHERE scan_id = ?"
            params: list[Any] = [target_scan_id]

            if severity:
                query += " AND severity = ?"
                params.append(severity)
            if confidence:
                query += " AND confidence = ?"
                params.append(confidence)
            if rule_id:
                query += " AND rule_id = ?"
                params.append(rule_id)

            query += " ORDER BY CASE severity WHEN 'HIGH' THEN 1 WHEN 'WARNING' THEN 2 WHEN 'INFO' THEN 3 ELSE 4 END, rule_id ASC;"
            cursor = conn.execute(query, params)

            findings: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                d = dict(row)
                try:
                    d["evidence"] = json.loads(d.pop("evidence_json"))
                except Exception:
                    d["evidence"] = {}
                findings.append(d)
            return findings

    def record_inspector_improvement(
        self,
        project_id: str,
        title: str,
        category: str,
        description: Optional[str] = None,
        implemented_at: Optional[str | datetime] = None,
    ) -> dict[str, Any]:
        """Record an optimization or structural improvement for a project."""
        imp_id = f"imp_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        if implemented_at is None:
            impl_iso = now_iso
        elif isinstance(implemented_at, datetime):
            impl_iso = implemented_at.isoformat()
        else:
            impl_iso = str(implemented_at)

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO inspector_improvements (
                    improvement_id, project_id, title, category,
                    description, implemented_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (imp_id, project_id, title, category, description, impl_iso, now_iso),
            )
        return {
            "improvement_id": imp_id,
            "project_id": project_id,
            "title": title,
            "category": category,
            "description": description,
            "implemented_at": impl_iso,
            "created_at": now_iso,
        }

    def get_inspector_improvements(self, project_id: str) -> list[dict[str, Any]]:
        """Fetch recorded improvements for a project ordered by implemented_at DESC."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT * FROM inspector_improvements
                WHERE project_id = ?
                ORDER BY implemented_at DESC, created_at DESC;
                """,
                (project_id,),
            )
            return [dict(r) for r in cursor.fetchall()]

    def delete_inspector_improvement(self, improvement_id: str) -> bool:
        """Delete an improvement record."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM inspector_improvements WHERE improvement_id = ?;",
                (improvement_id,),
            )
            return cursor.rowcount > 0

    def save_inspector_comparison(
        self,
        project_id: str,
        before_scan_id: str,
        after_scan_id: str,
        result_json: str,
        comparison_type: str = "STRUCTURAL",
        notes: Optional[str] = None,
    ) -> str:
        """Save a computed delta comparison for fast retrieval."""
        comp_id = f"cmp_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO inspector_comparisons (
                    comparison_id, project_id, before_scan_id, after_scan_id,
                    comparison_type, created_at, notes, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (comp_id, project_id, before_scan_id, after_scan_id, comparison_type, now_iso, notes, result_json),
            )
        return comp_id

    def get_inspector_comparisons(self, project_id: str) -> list[dict[str, Any]]:
        """Fetch saved comparisons for a project."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT comparison_id, project_id, before_scan_id, after_scan_id,
                       comparison_type, created_at, notes
                FROM inspector_comparisons
                WHERE project_id = ?
                ORDER BY created_at DESC;
                """,
                (project_id,),
            )
            return [dict(r) for r in cursor.fetchall()]

    def delete_inspector_comparison(self, comparison_id: str) -> bool:
        """Delete a saved comparison."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM inspector_comparisons WHERE comparison_id = ?;",
                (comparison_id,),
            )
            return cursor.rowcount > 0

    def get_candidate_projects_from_logs(self) -> list[dict[str, Any]]:
        """
        Find candidate project directories identified in Codex / Antigravity session logs
        that are not yet registered in Project Inspector.
        """
        with self._get_connection() as conn:
            query = """
                SELECT
                    project_path,
                    COUNT(*) AS session_count,
                    MAX(started_at) AS last_active_at,
                    GROUP_CONCAT(DISTINCT provider) AS providers
                FROM sessions
                WHERE project_path IS NOT NULL AND TRIM(project_path) != ''
                  AND project_path NOT IN (SELECT project_path FROM inspector_projects)
                GROUP BY project_path
                ORDER BY session_count DESC, last_active_at DESC;
            """
            cursor = conn.execute(query)
            candidates: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                p = Path(row["project_path"])
                candidates.append({
                    "project_path": row["project_path"],
                    "project_name": p.name or row["project_path"],
                    "session_count": row["session_count"],
                    "last_active_at": row["last_active_at"],
                    "providers": row["providers"].split(",") if row["providers"] else [],
                })
            return candidates

    def get_linked_log_diagnostics_for_project(
        self, project_path: str
    ) -> tuple[list[DiagnosticFinding], int]:
        """
        Retrieve existing log diagnostic findings and session count for a project path.
        Uses path normalization for exact cross-tool matching.
        """
        norm = normalize_project_path(project_path)
        if not norm:
            return [], 0

        with self._get_connection() as conn:
            # Count sessions
            s_cursor = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE project_path = ?;", (norm,)
            )
            session_count = s_cursor.fetchone()[0]

            # Fetch linked diagnostics
            query = """
                SELECT d.* FROM diagnostics d
                JOIN sessions s ON s.internal_session_id = d.internal_session_id
                WHERE s.project_path = ?
                ORDER BY d.created_at DESC;
            """
            cursor = conn.execute(query, (norm,))
            findings: list[DiagnosticFinding] = []
            for row in cursor.fetchall():
                try:
                    ev = json.loads(row["evidence_json"]) if row["evidence_json"] else {}
                    tool_info = json.loads(row["related_tool_info_json"]) if row["related_tool_info_json"] else None
                    findings.append(
                        DiagnosticFinding(
                            finding_id=row["finding_id"],
                            rule_id=row["rule_id"],
                            internal_session_id=row["internal_session_id"],
                            raw_session_id=row["raw_session_id"],
                            provider=ToolProvider(row["provider"]),
                            severity=DiagnosticSeverity(row["severity"]),
                            confidence=DiagnosticConfidence(row["confidence"]),
                            title=row["title"],
                            description=row["description"],
                            evidence=ev,
                            suggestion=row["suggestion"],
                            caveats=row["caveats"],
                            related_tool_info=tool_info,
                            related_events_count=row["related_events_count"],
                            first_detected_at=datetime.fromisoformat(row["first_detected_at"]) if row["first_detected_at"] else None,
                            last_detected_at=datetime.fromisoformat(row["last_detected_at"]) if row["last_detected_at"] else None,
                            estimated_cost_impact=row["estimated_cost_impact"],
                            created_at=datetime.fromisoformat(row["created_at"]),
                            updated_at=datetime.fromisoformat(row["updated_at"]),
                        )
                    )
                except Exception:
                    continue

            return findings, session_count

