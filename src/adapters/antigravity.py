"""Antigravity log adapter for AI Coding Profiler."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional, Sequence
import urllib.parse

from src.adapters.base import BaseLogAdapter, LogParseResult
from src.core.diagnostics.sanitizer import sanitize_command, sanitize_path
from src.core.models import (
    ConfidenceLevel,
    LogFileState,
    NormalizedUsageEvent,
    SessionSummary,
    ToolExecutionEvent,
    ToolProvider,
    build_internal_session_id,
    generate_event_id,
    normalize_project_path,
)
from src.core.reader import JsonlIncrementalReader, LogLine

UUID_PATTERN = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

MODEL_SETTING_PATTERN = re.compile(
    r"The user changed setting `?Model Selection`? from (.+?) to (.+?)(?:\.\s+[A-Z]|\.\s*[\r\n]|\.\s*$|[\r\n]|$)",
    re.IGNORECASE,
)

_EMPTY_MODEL_VALUES = {"none", "null", "unknown", "default", ""}


def _clean_model_name(raw_val: Optional[str]) -> Optional[str]:
    """Normalize extracted model name and filter out placeholder values like 'None'."""
    if not raw_val:
        return None
    cleaned = raw_val.strip().strip("`").rstrip(".").strip()
    if cleaned.lower() in _EMPTY_MODEL_VALUES:
        return None
    return cleaned


def _estimate_model_capacity(model_name: Optional[str]) -> Optional[int]:
    """Estimate context window capacity for standard Gemini/Antigravity models (typically 1M tokens)."""
    if model_name and any(k in model_name.lower() for k in ("flash", "pro", "gemini")):
        return 1_048_576
    return None


def _parse_timestamp(raw_val: Any) -> datetime:
    """Parse raw timestamp (ISO string, 7-digit microsecond string, or unix epoch) into UTC datetime."""
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
        if val > 1e11:  # Milliseconds epoch
            val = val / 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc)
    if isinstance(raw_val, str):
        raw_str = raw_val.strip()
        # Check numeric epoch string
        try:
            val = float(raw_str)
            if val > 1e11:
                val = val / 1000.0
            return datetime.fromtimestamp(val, tz=timezone.utc)
        except ValueError:
            pass

        try:
            cleaned = raw_str.replace("Z", "+00:00")
            # Truncate 7+ decimal digits of fractional seconds to 6 for standard Python fromisoformat
            cleaned = re.sub(r"(\.\d{6})\d+", r"\1", cleaned)
            dt = datetime.fromisoformat(cleaned)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _decode_workspace_uri(uri_str: str) -> Optional[str]:
    """Convert file:/// URL to OS file path."""
    if not uri_str:
        return None
    try:
        parsed = urllib.parse.urlparse(uri_str)
        if parsed.scheme == "file":
            # On Windows, path is /e:/... or e:/...
            path = urllib.parse.unquote(parsed.path)
            if re.match(r"^/[a-zA-Z]:", path):
                path = path[1:]
            return normalize_project_path(path)
        return normalize_project_path(uri_str)
    except Exception:
        return normalize_project_path(uri_str)


class AntigravityLogAdapter(BaseLogAdapter):
    """
    Adapter for Google Antigravity session logs.

    Supports:
    - Safe reading of SQLite metadata (conversation_summaries.db) using mode=ro WAL-safe connections.
    - Parsing transcript.jsonl and transcript_full.jsonl for token metrics.
    - Calculating total input tokens (new input + cache read) and cached input tokens.
    - Extracting tool calls and thinking tokens / outputs.
    - Detecting model name from user settings notifications with ConfidenceLevel.ESTIMATED.
    - Distinguishing measured zeros from unmeasured values (None).
    - Incremental deduplication and idempotent parsing.
    """

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self._custom_db_path = Path(db_path) if db_path else None
        self._cached_metadata: Optional[dict[str, dict[str, Any]]] = None
        self._backfilled_sessions: set[str] = set()

    @property
    def provider(self) -> ToolProvider:
        return ToolProvider.ANTIGRAVITY

    def can_handle(self, file_path: str | Path) -> bool:
        """Check if file is an Antigravity transcript JSONL log."""
        p = Path(file_path)
        str_path = str(p).lower().replace("\\", "/")
        if not (str_path.endswith(".jsonl") or str_path.endswith(".jsonl.gz")):
            return False

        if "transcript" in p.name:
            return True

        if "antigravity" in str_path or "brain" in str_path:
            return True

        # Fallback inspection of head
        try:
            with open(p, "rb") as f:
                head = f.read(1024).decode("utf-8", errors="ignore")
                if "PLANNER_RESPONSE" in head or "step_index" in head or "USER_INPUT" in head:
                    return True
        except Exception:
            pass

        return False

    def extract_session_id_from_path(self, file_path: str) -> str:
        """Extract primary conversation/session UUID from file path."""
        p = Path(file_path)
        # Search path parts for UUID (e.g. brain/<uuid>/.system_generated/logs/transcript.jsonl)
        for part in reversed(p.parts):
            match = UUID_PATTERN.search(part)
            if match:
                return match.group(0)
        return p.stem

    def get_default_summaries_db_path(self) -> Optional[Path]:
        """Find default conversation_summaries.db path if exists."""
        if self._custom_db_path:
            return self._custom_db_path
        home = Path.home()
        candidate = home / ".gemini" / "antigravity" / "conversation_summaries.db"
        if candidate.exists():
            return candidate
        return None

    def read_conversation_summaries_metadata(
        self, db_path: Optional[Path | str] = None
    ) -> dict[str, dict[str, Any]]:
        """
        Safely read session metadata from conversation_summaries.db using WAL-safe read-only connection.
        Returns a dict mapping conversation_id to metadata dict.
        """
        target_path = Path(db_path) if db_path else self.get_default_summaries_db_path()
        if not target_path or not target_path.exists():
            return {}

        results: dict[str, dict[str, Any]] = {}
        # Strictly use mode=ro URI to safely inspect WAL without modifying or locking
        path_posix = target_path.resolve().as_posix()
        if not path_posix.startswith("/"):
            path_posix = "/" + path_posix
        uri = f"file:{path_posix}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                cursor = conn.cursor()
                # Check if conversation_summaries table exists
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='conversation_summaries'"
                )
                if not cursor.fetchone():
                    return {}

                cursor.execute(
                    """
                    SELECT 
                        conversation_id, title, workspace_uris, step_count,
                        last_modified_time, status, parent_conversation_id, agent_name
                    FROM conversation_summaries
                    """
                )
                for row in cursor.fetchall():
                    cid = row["conversation_id"]
                    workspace_path = None
                    uris_raw = row["workspace_uris"]
                    if uris_raw:
                        try:
                            uris_list = json.loads(uris_raw)
                            if isinstance(uris_list, list) and uris_list:
                                workspace_path = _decode_workspace_uri(uris_list[0])
                        except Exception:
                            workspace_path = _decode_workspace_uri(str(uris_raw))

                    mod_time = None
                    raw_mod = row["last_modified_time"]
                    if raw_mod is not None:
                        try:
                            mod_time = _parse_timestamp(raw_mod)
                        except Exception:
                            mod_time = None

                    results[cid] = {
                        "title": row["title"],
                        "project_path": workspace_path,
                        "step_count": row["step_count"],
                        "status": row["status"],
                        "parent_conversation_id": row["parent_conversation_id"],
                        "agent_name": row["agent_name"],
                        "started_at": mod_time,
                        "ended_at": mod_time,
                        "last_modified_time": mod_time,
                    }
            finally:
                conn.close()
        except Exception:
            # If database cannot be opened due to permissions or lock, return empty dict safely
            pass

        return results

    def parse_lines(
        self,
        lines: Sequence[LogLine],
        file_path: str,
        initial_model: Optional[str] = None,
    ) -> LogParseResult:
        """
        Parse Antigravity JSONL transcript lines into normalized events and session summary.
        Supports chronological model tracking across model switches and retroactive backfilling
        for events preceding a model change notification.
        """
        errors: list[str] = []
        raw_session_id = self.extract_session_id_from_path(file_path)

        # Retrieve conversation metadata if available
        if self._cached_metadata is None:
            self._cached_metadata = self.read_conversation_summaries_metadata(self._custom_db_path)
        meta = self._cached_metadata.get(raw_session_id, {})

        session_title = meta.get("title")
        project_path = meta.get("project_path")
        first_timestamp: Optional[datetime] = None
        last_timestamp: Optional[datetime] = None

        current_model: Optional[str] = _clean_model_name(initial_model)
        current_conf = ConfidenceLevel.ESTIMATED if current_model else ConfidenceLevel.UNKNOWN
        current_capacity: Optional[int] = _estimate_model_capacity(current_model)
        session_max_capacity: Optional[int] = current_capacity

        events: list[NormalizedUsageEvent] = []
        tool_events: list[ToolExecutionEvent] = []

        for line in lines:
            if not line.text.strip():
                continue

            try:
                data = json.loads(line.text)
            except Exception as e:
                errors.append(f"Line {line.line_number}: Invalid JSON: {e}")
                continue

            record_type = data.get("type")
            raw_ts = data.get("created_at") or data.get("timestamp")
            dt = _parse_timestamp(raw_ts)

            if first_timestamp is None:
                first_timestamp = dt
            last_timestamp = dt

            # 1. Chronological model tracking & retroactive backfill on USER_INPUT / SYSTEM_MESSAGE
            if record_type in ("USER_INPUT", "SYSTEM_MESSAGE"):
                content = str(data.get("content") or "")
                for match in MODEL_SETTING_PATTERN.finditer(content):
                    from_model = _clean_model_name(match.group(1))
                    to_model = _clean_model_name(match.group(2))

                    # Backfill preceding events in this batch that still have model_name=None
                    retro_model = from_model or to_model
                    if retro_model:
                        retro_cap = _estimate_model_capacity(retro_model)
                        if retro_cap and session_max_capacity is None:
                            session_max_capacity = retro_cap
                        for idx, prev_evt in enumerate(events):
                            if prev_evt.model_name is None:
                                upd: dict[str, Any] = {
                                    "model_name": retro_model,
                                    "model_confidence": ConfidenceLevel.ESTIMATED,
                                }
                                if prev_evt.context_window_capacity is None and retro_cap:
                                    upd["context_window_capacity"] = retro_cap
                                events[idx] = prev_evt.model_copy(update=upd)

                    # Update active model for subsequent events
                    if to_model:
                        current_model = to_model
                        current_conf = ConfidenceLevel.ESTIMATED
                        current_capacity = _estimate_model_capacity(to_model)
                        if current_capacity:
                            session_max_capacity = current_capacity

            # 2. Check subagent invocation tool_calls for fallback model hint
            tc_list = data.get("tool_calls") or []
            for tc in tc_list:
                args = tc.get("args") or tc.get("parameters") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if isinstance(args, dict):
                    m_arg = args.get("Model")
                    if m_arg and m_arg != "inherit" and not current_model:
                        current_model = f"gemini-{m_arg}"
                        current_conf = ConfidenceLevel.ESTIMATED
                        current_capacity = 1_048_576
                        session_max_capacity = 1_048_576
                        for idx, prev_evt in enumerate(events):
                            if prev_evt.model_name is None:
                                upd_sub: dict[str, Any] = {
                                    "model_name": current_model,
                                    "model_confidence": ConfidenceLevel.ESTIMATED,
                                }
                                if prev_evt.context_window_capacity is None:
                                    upd_sub["context_window_capacity"] = current_capacity
                                events[idx] = prev_evt.model_copy(update=upd_sub)

            if record_type == "PLANNER_RESPONSE":
                step_index = data.get("step_index")
                raw_inp = data.get("input_tokens")
                raw_cache = data.get("cache_read_tokens")
                raw_out = data.get("output_tokens")
                tool_calls = data.get("tool_calls") or []
                trunc_fields = data.get("truncated_fields") or []
                is_trunc = bool(trunc_fields)

                # Extract lightweight tool execution metadata
                for tc_idx, tc in enumerate(tool_calls):
                    t_name = tc.get("name") or "tool"
                    if ":" in t_name:
                        t_name = t_name.split(":", 1)[1]
                    t_args = tc.get("args") or tc.get("parameters") or {}
                    if isinstance(t_args, str):
                        try:
                            t_args = json.loads(t_args)
                        except Exception:
                            t_args = {}

                    target_summary = None
                    if "command" in t_name.lower():
                        cmd = t_args.get("CommandLine") or t_args.get("command") or tc.get("toolSummary")
                        target_summary = sanitize_command(cmd)
                    elif any(k in t_name.lower() for k in ("read", "edit", "write", "file")):
                        p = t_args.get("Path") or t_args.get("path")
                        target_summary = sanitize_path(p)
                    else:
                        summary = tc.get("toolSummary") or str(t_args.get("CommandLine") or "")
                        target_summary = sanitize_command(summary) if summary else None

                    t_id = generate_event_id(
                        ToolProvider.ANTIGRAVITY,
                        raw_session_id,
                        f"tool_{step_index or line.start_offset}",
                        tc_idx,
                    )
                    tool_events.append(
                        ToolExecutionEvent(
                            tool_event_id=t_id,
                            internal_session_id=build_internal_session_id(
                                ToolProvider.ANTIGRAVITY, raw_session_id
                            ),
                            raw_session_id=raw_session_id,
                            provider=ToolProvider.ANTIGRAVITY,
                            source_file_path=file_path,
                            timestamp=dt,
                            tool_name=t_name,
                            target_summary=target_summary,
                            is_truncated=is_trunc,
                            has_error=False,
                            output_length=None,
                        )
                    )

                # Distinguish unmeasured (None) from measured zero (0)
                if raw_inp is None and raw_out is None and raw_cache is None:
                    # No token measurements in this planner step
                    input_tokens = None
                    cached_input_tokens = None
                    output_tokens = None
                    context_size = None
                else:
                    cache_tokens = raw_cache if raw_cache is not None else 0
                    inp_tokens = raw_inp if raw_inp is not None else 0
                    # Total input tokens in Gemini API = prompt new input + cached read input
                    input_tokens = inp_tokens + cache_tokens
                    cached_input_tokens = raw_cache
                    output_tokens = raw_out
                    context_size = input_tokens

                # Generate deterministic event_id
                if step_index is not None:
                    event_id = generate_event_id(
                        ToolProvider.ANTIGRAVITY, raw_session_id, "step_index", step_index
                    )
                else:
                    event_id = generate_event_id(
                        ToolProvider.ANTIGRAVITY, raw_session_id, "offset", line.start_offset
                    )

                try:
                    event = NormalizedUsageEvent(
                        event_id=event_id,
                        internal_session_id=build_internal_session_id(
                            ToolProvider.ANTIGRAVITY, raw_session_id
                        ),
                        raw_session_id=raw_session_id,
                        provider=ToolProvider.ANTIGRAVITY,
                        source_file_path=file_path,
                        timestamp=dt,
                        model_name=current_model,
                        model_confidence=current_conf,
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        cache_write_tokens=None,
                        output_tokens=output_tokens,
                        reasoning_output_tokens=None,
                        context_window_capacity=current_capacity,
                        context_size_tokens=context_size,
                        estimated_context_tokens=context_size,
                        is_compaction_event=False,
                        actual_api_call_count=1,
                        estimated_api_call_count=None,
                        usage_record_count=1,
                        raw_event_type="PLANNER_RESPONSE",
                    )
                    events.append(event)
                except Exception as e:
                    errors.append(f"Event validation failed at line {line.line_number}: {e}")

            elif record_type in ("TOOL_RESPONSE", "TOOL_OUTPUT") or data.get("status") == "ERROR":
                if tool_events and data.get("status") == "ERROR":
                    last_te = tool_events[-1]
                    tool_events[-1] = ToolExecutionEvent(
                        tool_event_id=last_te.tool_event_id,
                        internal_session_id=last_te.internal_session_id,
                        raw_session_id=last_te.raw_session_id,
                        provider=last_te.provider,
                        source_file_path=last_te.source_file_path,
                        timestamp=last_te.timestamp,
                        tool_name=last_te.tool_name,
                        target_summary=last_te.target_summary,
                        is_truncated=last_te.is_truncated,
                        has_error=True,
                        output_length=last_te.output_length,
                    )

        # Construct SessionSummary
        sessions: list[SessionSummary] = []
        if first_timestamp is not None:
            sessions.append(
                SessionSummary(
                    internal_session_id=build_internal_session_id(
                        ToolProvider.ANTIGRAVITY, raw_session_id
                    ),
                    raw_session_id=raw_session_id,
                    provider=ToolProvider.ANTIGRAVITY,
                    title=session_title,
                    project_path=project_path,
                    started_at=first_timestamp,
                    ended_at=last_timestamp,
                    compaction_count=0,
                    context_window_capacity=session_max_capacity,
                )
            )

        return LogParseResult(events=events, sessions=sessions, tool_events=tool_events, errors=errors)

    def parse_file_incremental(
        self,
        file_path: str | Path,
        previous_state: Optional[LogFileState] = None,
        reader: Optional[JsonlIncrementalReader] = None,
        initial_model: Optional[str] = None,
    ) -> tuple[LogParseResult, LogFileState, bool]:
        """
        Incrementally read and parse new lines since last offset,
        carrying over initial_model when resuming an existing session log.
        """
        r = reader or JsonlIncrementalReader()
        read_result = r.read_incremental(
            file_path=file_path,
            provider=self.provider,
            previous_state=previous_state,
        )
        effective_initial_model = None if read_result.was_reset else initial_model
        parse_result = self.parse_lines(
            read_result.lines,
            str(Path(file_path).resolve()),
            initial_model=effective_initial_model,
        )
        return parse_result, read_result.new_state, read_result.was_reset

    def process_and_save(
        self,
        file_path: str | Path,
        db: Any,
        reader: Optional[JsonlIncrementalReader] = None,
    ) -> int:
        """
        Execute incremental parse with chronological model carry-over and
        retroactive backfilling for any earlier unrecorded (model_name IS NULL) events.
        """
        resolved_path = str(Path(file_path).resolve())
        raw_session_id = self.extract_session_id_from_path(resolved_path)
        internal_session_id = build_internal_session_id(ToolProvider.ANTIGRAVITY, raw_session_id)

        last_model, null_cnt = db.get_session_model_state(internal_session_id)
        previous_state = db.get_log_file_state(resolved_path)

        parse_result, new_state, was_reset = self.parse_file_incremental(
            file_path=resolved_path,
            previous_state=previous_state,
            reader=reader,
            initial_model=last_model,
        )

        if was_reset:
            inserted = db.handle_log_replacement_atomic(
                file_path=resolved_path,
                new_state=new_state,
                new_events=parse_result.events,
                sessions=parse_result.sessions,
                tool_events=parse_result.tool_events,
            )
        else:
            inserted = db.save_batch_atomic(
                events=parse_result.events,
                state=new_state,
                sessions=parse_result.sessions,
                tool_events=parse_result.tool_events,
            )

        # Retroactive backfill for existing NULL model events in the database
        new_has_model = any(e.model_name is not None for e in parse_result.events)
        if not was_reset and null_cnt > 0 and (new_has_model or internal_session_id not in self._backfilled_sessions):
            r = reader or JsonlIncrementalReader()
            full_read = r.read_incremental(
                file_path=resolved_path,
                provider=self.provider,
                previous_state=None,
            )
            full_parsed = self.parse_lines(full_read.lines, resolved_path, initial_model=None)
            db.backfill_event_models(internal_session_id, full_parsed.events)
            self._backfilled_sessions.add(internal_session_id)

        return inserted
