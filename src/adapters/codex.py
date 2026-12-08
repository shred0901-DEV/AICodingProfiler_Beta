"""Codex log adapter for AI Coding Profiler."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional, Sequence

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
EXEC_CMD_RE = re.compile(
    r'tools\.exec_command\(\s*\{\s*cmd\s*:\s*(?:"((?:\\"|[^"])*)"|\'((?:\\\'|[^\'])*)\')',
    re.DOTALL,
)


def _parse_timestamp(raw_val: Any) -> datetime:
    """Parse raw timestamp (ISO string or unix epoch) into UTC datetime."""
    if isinstance(raw_val, (int, float)):
        return datetime.fromtimestamp(raw_val, tz=timezone.utc)
    if isinstance(raw_val, str):
        try:
            # Handle standard ISO formats, including Z suffix and offsets
            cleaned = raw_val.replace("Z", "+00:00")
            dt = datetime.fromisoformat(cleaned)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.now(timezone.utc)


class CodexLogAdapter(BaseLogAdapter):
    """
    Adapter for OpenAI Codex CLI / IDE session logs.
    
    Supports:
    - `token_usage_record / payload.usage`
    - `event_msg / token_count / last_token_usage`
    - Deduplication across both formats while allowing multiple distinct calls per turn
    - Tracking compaction events (`compacted` type)
    - Extracting context window capacity and active context size
    - Associating models per turn from `turn_context`
    - Resolving official chat titles from session_index.jsonl and state_*.sqlite
    """

    def __init__(self, known_titles: Optional[dict[str, str]] = None) -> None:
        super().__init__()
        self._known_titles: dict[str, str] = dict(known_titles or {})
        self._backfilled_sessions: set[str] = set()

    def set_session_titles(self, titles: dict[str, str]) -> None:
        """Register known chat titles mapping (session_id -> chat title)."""
        self._known_titles.update(titles)

    def read_session_index_metadata(
        self, codex_dir: Optional[Path | str] = None
    ) -> dict[str, dict[str, Any]]:
        """
        Safely read official Codex chat titles and session metadata from session_index.jsonl
        and state_*.sqlite.
        Returns a dict mapping session_id to metadata dict (e.g. {'title': ..., 'updated_at': ...}).
        """
        if codex_dir is not None:
            base_dir = Path(codex_dir)
            if base_dir.name == "sessions":
                base_dir = base_dir.parent
        else:
            base_dir = Path.home() / ".codex"

        if not base_dir.exists():
            return {}

        results: dict[str, dict[str, Any]] = {}

        # 1. Read session_index.jsonl (primary UI index)
        index_file = base_dir / "session_index.jsonl"
        if index_file.exists():
            try:
                with open(index_file, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                            sid = data.get("id")
                            title = data.get("thread_name")
                            if sid and title:
                                results[sid] = {
                                    "title": title,
                                    "updated_at": data.get("updated_at"),
                                }
                        except Exception:
                            pass
            except Exception:
                pass

        # 2. Read state_*.sqlite (threads table enrichment)
        for state_file in sorted(base_dir.glob("state_*.sqlite"), reverse=True):
            try:
                uri = f"file:{state_file.resolve().as_posix()}?mode=ro"
                conn = sqlite3.connect(uri, uri=True, timeout=5.0)
                conn.row_factory = sqlite3.Row
                try:
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='threads'"
                    )
                    if cur.fetchone():
                        for row in cur.execute(
                            "SELECT id, name, cwd FROM threads WHERE name IS NOT NULL AND name != ''"
                        ).fetchall():
                            sid = row["id"]
                            t = row["name"]
                            if sid and t:
                                if sid not in results or not results[sid].get("title"):
                                    results[sid] = {
                                        "title": t,
                                        "project_path": normalize_project_path(row["cwd"]),
                                    }
                finally:
                    conn.close()
            except Exception:
                pass

        return results

    @property
    def provider(self) -> ToolProvider:
        return ToolProvider.CODEX

    def can_handle(self, file_path: str | Path) -> bool:
        """Check if file is a Codex session JSONL log."""
        p = Path(file_path)
        str_path = str(p).lower()
        if not (str_path.endswith(".jsonl") or str_path.endswith(".jsonl.gz")):
            return False

        if ".codex" in str_path or "sessions" in str_path:
            return True

        if p.name.startswith("rollout-"):
            return True

        # Fallback inspection of head
        try:
            with open(p, "rb") as f:
                head = f.read(1024).decode("utf-8", errors="ignore")
                if "session_meta" in head or "token_usage_record" in head or "codex" in head:
                    return True
        except Exception:
            pass

        return False

    def extract_session_id_from_path(self, file_path: str) -> str:
        """Extract primary session UUID from file name or path."""
        file_name = Path(file_path).name
        match = UUID_PATTERN.search(file_name)
        if match:
            return match.group(0)
        return Path(file_path).stem

    def parse_lines(
        self,
        lines: Sequence[LogLine],
        file_path: str,
        initial_model: Optional[str] = None,
    ) -> LogParseResult:
        """Parse Codex JSONL log lines into normalized events and session summary."""
        errors: list[str] = []
        default_session_id = self.extract_session_id_from_path(file_path)
        current_session_id = default_session_id

        project_path: Optional[str] = None
        turn_models: dict[str, str] = {}
        latest_model: Optional[str] = initial_model
        latest_window_cap: Optional[int] = None
        latest_context_size: Optional[int] = None
        compaction_response_ids: set[str] = set()

        # Track cumulative tokens to avoid double-counting between TUR and TC
        processed_tur_cumulative_tokens: set[int] = set()
        processed_tc_cumulative_tokens: set[int] = set()

        # Track session-specific metadata for proper multi-session/fork handling
        session_stats: dict[str, dict[str, Any]] = {}

        def _get_or_init_session_stats(sid: str) -> dict[str, Any]:
            if sid not in session_stats:
                session_stats[sid] = {
                    "project_path": project_path,
                    "first_timestamp": None,
                    "last_timestamp": None,
                    "compaction_count": 0,
                    "context_window_capacity": latest_window_cap,
                    "title": self._known_titles.get(sid),
                }
            return session_stats[sid]

        # Intermediate storage for events to allow two-pass enrichment (e.g., compaction linking)
        raw_events: list[dict[str, Any]] = []

        # Pre-pass: collect compaction response IDs, session metadata, turn contexts
        for line in lines:
            if not line.text.strip():
                continue
            try:
                data = json.loads(line.text)
                record_type = data.get("type")
                payload = data.get("payload", {})
                if record_type == "compacted":
                    c_resp_id = payload.get("compaction_response_id")
                    if c_resp_id:
                        compaction_response_ids.add(c_resp_id)
                elif record_type == "session_meta":
                    sid = payload.get("id") or payload.get("session_id")
                    if sid:
                        current_session_id = str(sid)
                    cwd = payload.get("cwd")
                    if cwd:
                        project_path = normalize_project_path(str(cwd))
                    st = _get_or_init_session_stats(current_session_id)
                    if cwd:
                        st["project_path"] = project_path
                    source = payload.get("source") or payload.get("originator")
                    if isinstance(source, dict) and "subagent" in source:
                        sub = source["subagent"]
                        name = sub.get("other") or sub.get("type") or "subagent" if isinstance(sub, dict) else str(sub)
                        if not st.get("title"):
                            st["title"] = f"[Subagent: {name}]"
                elif record_type == "turn_context":
                    tid = payload.get("turn_id")
                    m = payload.get("model")
                    if tid and m:
                        turn_models[tid] = m
                    cwd = payload.get("cwd")
                    if cwd and not project_path:
                        project_path = normalize_project_path(str(cwd))
            except Exception:
                pass

        # Reset current_session_id for main pass
        current_session_id = default_session_id
        tool_events: list[ToolExecutionEvent] = []
        pending_tool_calls_by_call_id: dict[str, int] = {}

        # Main pass: parse token usage records and event_msg
        for line in lines:
            if not line.text.strip():
                continue

            try:
                data = json.loads(line.text)
            except Exception as e:
                errors.append(f"Line {line.line_number}: Invalid JSON: {e}")
                continue

            record_type = data.get("type")
            payload = data.get("payload", {})
            raw_ts = data.get("timestamp") or payload.get("timestamp")
            dt = _parse_timestamp(raw_ts)

            if record_type == "session_meta":
                sid = payload.get("id") or payload.get("session_id")
                if sid:
                    current_session_id = str(sid)
                cwd = payload.get("cwd")
                if cwd:
                    project_path = str(cwd)
                st = _get_or_init_session_stats(current_session_id)
                if cwd:
                    st["project_path"] = str(cwd)
                if st["first_timestamp"] is None or dt < st["first_timestamp"]:
                    st["first_timestamp"] = dt
                if st["last_timestamp"] is None or dt > st["last_timestamp"]:
                    st["last_timestamp"] = dt

            elif record_type == "turn_context":
                tid = payload.get("turn_id")
                m = payload.get("model")
                if m:
                    if tid:
                        turn_models[tid] = m
                    latest_model = m
                    # Backfill any preceding raw_events in this batch that still lack a model
                    for rev in raw_events:
                        if rev["model_name"] is None:
                            rev["model_name"] = m
                            rev["model_confidence"] = ConfidenceLevel.ESTIMATED

            elif record_type == "token_usage_record":
                sid = payload.get("session_id") or current_session_id
                if sid:
                    current_session_id = str(sid)

                st = _get_or_init_session_stats(current_session_id)
                if st["first_timestamp"] is None or dt < st["first_timestamp"]:
                    st["first_timestamp"] = dt
                if st["last_timestamp"] is None or dt > st["last_timestamp"]:
                    st["last_timestamp"] = dt

                turn_id = payload.get("turn_id")
                response_id = payload.get("response_id")
                usage = payload.get("usage", {})
                thread_usage = payload.get("thread_token_usage", {})
                thread_tokens = thread_usage.get("total_tokens")

                if thread_tokens is not None:
                    processed_tur_cumulative_tokens.add(thread_tokens)

                # Determine model
                model_name = None
                model_conf = ConfidenceLevel.UNKNOWN
                if turn_id and turn_id in turn_models:
                    model_name = turn_models[turn_id]
                    model_conf = ConfidenceLevel.EXACT_LOG
                elif latest_model:
                    model_name = latest_model
                    model_conf = ConfidenceLevel.ESTIMATED

                # Use response_id if available, fallback to turn_id + line offset
                if response_id:
                    event_id = generate_event_id(
                        ToolProvider.CODEX, current_session_id, "response_id", response_id
                    )
                elif turn_id:
                    event_id = generate_event_id(
                        ToolProvider.CODEX, current_session_id, "turn_id", turn_id, line.start_offset
                    )
                else:
                    event_id = generate_event_id(
                        ToolProvider.CODEX, current_session_id, "offset", line.start_offset
                    )

                is_compaction = (response_id in compaction_response_ids) if response_id else False

                raw_events.append({
                    "event_id": event_id,
                    "internal_session_id": build_internal_session_id(ToolProvider.CODEX, current_session_id),
                    "raw_session_id": current_session_id,
                    "provider": ToolProvider.CODEX,
                    "source_file_path": file_path,
                    "timestamp": dt,
                    "model_name": model_name,
                    "model_confidence": model_conf,
                    "input_tokens": usage.get("input_tokens"),
                    "cached_input_tokens": usage.get("cached_input_tokens"),
                    "cache_write_tokens": usage.get("cache_write_input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "reasoning_output_tokens": usage.get("reasoning_output_tokens"),
                    "context_window_capacity": latest_window_cap,
                    "context_size_tokens": latest_context_size,
                    "estimated_context_tokens": usage.get("input_tokens"),
                    "is_compaction_event": is_compaction,
                    "actual_api_call_count": 1,
                    "estimated_api_call_count": None,
                    "usage_record_count": 1,
                    "raw_event_type": "token_usage_record",
                    "_response_id": response_id,
                })

            elif record_type == "event_msg":
                msg_type = payload.get("type")
                if msg_type == "token_count":
                    info = payload.get("info", {})
                    window_cap = info.get("model_context_window")
                    if window_cap is not None:
                        latest_window_cap = window_cap
                        # Backfill context_window_capacity into recent raw_events if missing
                        for rev in reversed(raw_events):
                            if rev["context_window_capacity"] is None:
                                rev["context_window_capacity"] = window_cap
                            else:
                                break

                    tot_usage = info.get("total_token_usage", {})
                    last_usage = info.get("last_token_usage", {})
                    tc_total_tokens = tot_usage.get("total_tokens")
                    last_input = last_usage.get("input_tokens", 0)
                    last_output = last_usage.get("output_tokens", 0)
                    last_total = last_usage.get("total_tokens", 0)

                    # Update session stats timestamp
                    st = _get_or_init_session_stats(current_session_id)
                    if st["first_timestamp"] is None or dt < st["first_timestamp"]:
                        st["first_timestamp"] = dt
                    if st["last_timestamp"] is None or dt > st["last_timestamp"]:
                        st["last_timestamp"] = dt

                    # Check if this TC is a companion notification for a TUR call we already processed
                    if tc_total_tokens is not None and tc_total_tokens in processed_tur_cumulative_tokens:
                        if last_total > 0:
                            latest_context_size = last_total
                            if raw_events:
                                raw_events[-1]["context_size_tokens"] = last_total
                        continue

                    # Check for context-size-only notification (e.g. post-compaction context count)
                    if last_input == 0 and last_output == 0 and last_total > 0:
                        latest_context_size = last_total
                        if raw_events:
                            raw_events[-1]["context_size_tokens"] = last_total
                        continue

                    # Safe fallback for legacy logs OR calls where TUR was omitted/missing
                    if last_input > 0 or last_output > 0:
                        if tc_total_tokens is not None and tc_total_tokens in processed_tc_cumulative_tokens:
                            continue
                        if tc_total_tokens is not None:
                            processed_tc_cumulative_tokens.add(tc_total_tokens)

                        model_name = latest_model
                        model_conf = (
                            ConfidenceLevel.ESTIMATED if latest_model else ConfidenceLevel.UNKNOWN
                        )
                        event_id = generate_event_id(
                            ToolProvider.CODEX,
                            current_session_id,
                            "token_count",
                            tc_total_tokens if tc_total_tokens is not None else line.start_offset,
                        )

                        raw_events.append({
                            "event_id": event_id,
                            "internal_session_id": build_internal_session_id(
                                ToolProvider.CODEX, current_session_id
                            ),
                            "raw_session_id": current_session_id,
                            "provider": ToolProvider.CODEX,
                            "source_file_path": file_path,
                            "timestamp": dt,
                            "model_name": model_name,
                            "model_confidence": model_conf,
                            "input_tokens": last_usage.get("input_tokens"),
                            "cached_input_tokens": last_usage.get("cached_input_tokens"),
                            "cache_write_tokens": last_usage.get("cache_write_input_tokens"),
                            "output_tokens": last_usage.get("output_tokens"),
                            "reasoning_output_tokens": last_usage.get("reasoning_output_tokens"),
                            "context_window_capacity": latest_window_cap,
                            "context_size_tokens": last_total if last_total > 0 else None,
                            "estimated_context_tokens": last_usage.get("input_tokens"),
                            "is_compaction_event": False,
                            "actual_api_call_count": 1,
                            "estimated_api_call_count": None,
                            "usage_record_count": 1,
                            "raw_event_type": "event_msg:token_count",
                            "_response_id": None,
                        })

            elif record_type == "compacted":
                st = _get_or_init_session_stats(current_session_id)
                st["compaction_count"] += 1
                c_resp_id = payload.get("compaction_response_id")
                # If matching previous event, mark it as compaction
                if c_resp_id:
                    for rev in reversed(raw_events):
                        if rev.get("_response_id") == c_resp_id:
                            rev["is_compaction_event"] = True
                            break

            # Tool call extraction for Codex
            t_name = None
            t_cmd = None
            t_path = None
            call_id = None

            if record_type == "response_item":
                r_type = payload.get("type")
                call_id = payload.get("call_id")

                if r_type in ("function_call", "custom_tool_call"):
                    raw_name = payload.get("name") or r_type
                    inp = str(payload.get("input") or "")

                    if r_type == "custom_tool_call":
                        m_exec = EXEC_CMD_RE.search(inp)
                        if m_exec:
                            t_name = "exec_command"
                            raw_cmd = m_exec.group(1) or m_exec.group(2)
                            if raw_cmd:
                                try:
                                    raw_cmd = raw_cmd.encode().decode("unicode_escape", errors="ignore")
                                except Exception:
                                    pass
                                t_cmd = raw_cmd
                        elif "apply_patch" in inp:
                            t_name = "apply_patch"
                            t_cmd = "patch"
                        elif "view_image" in inp:
                            t_name = "view_image"
                            t_path = "image"
                        else:
                            t_name = raw_name
                            t_cmd = inp[:150]
                    else:  # function_call
                        t_name = raw_name
                        args = payload.get("arguments") or payload.get("args") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {"raw": args}
                        if isinstance(args, dict):
                            t_cmd = args.get("cmd") or args.get("command") or args.get("CommandLine")
                            t_path = args.get("path") or args.get("Path") or args.get("file_path")

                elif r_type in ("function_call_output", "custom_tool_call_output"):
                    out = payload.get("output") or ""
                    if isinstance(out, list):
                        out_str = "\n".join(
                            item.get("text", "") for item in out if isinstance(item, dict)
                        )
                    elif isinstance(out, str):
                        out_str = out
                    else:
                        out_str = str(out or "")

                    out_lower = out_str.lower()
                    is_trunc = (
                        "warning: truncated output" in out_lower
                        or "[output truncated]" in out_lower
                        or '"truncated":true' in out_lower
                        or '"truncated": true' in out_lower
                        or len(out_str) >= 30000
                    )
                    has_err = False
                    if payload.get("exit_code") not in (None, 0):
                        has_err = True
                    elif "exit_code" in out_lower and '"exit_code":0' not in out_lower and '"exit_code": 0' not in out_lower:
                        has_err = True

                    target_idx = pending_tool_calls_by_call_id.get(call_id) if call_id else None
                    if target_idx is not None and target_idx < len(tool_events):
                        prev_te = tool_events[target_idx]
                        tool_events[target_idx] = ToolExecutionEvent(
                            tool_event_id=prev_te.tool_event_id,
                            internal_session_id=prev_te.internal_session_id,
                            raw_session_id=prev_te.raw_session_id,
                            provider=prev_te.provider,
                            source_file_path=prev_te.source_file_path,
                            timestamp=prev_te.timestamp,
                            tool_name=prev_te.tool_name,
                            target_summary=prev_te.target_summary,
                            is_truncated=is_trunc,
                            has_error=has_err,
                            output_length=len(out_str),
                        )
                    elif tool_events:
                        prev_te = tool_events[-1]
                        tool_events[-1] = ToolExecutionEvent(
                            tool_event_id=prev_te.tool_event_id,
                            internal_session_id=prev_te.internal_session_id,
                            raw_session_id=prev_te.raw_session_id,
                            provider=prev_te.provider,
                            source_file_path=prev_te.source_file_path,
                            timestamp=prev_te.timestamp,
                            tool_name=prev_te.tool_name,
                            target_summary=prev_te.target_summary,
                            is_truncated=is_trunc,
                            has_error=has_err,
                            output_length=len(out_str),
                        )

            elif record_type == "event_msg":
                ev_type = payload.get("type")
                if ev_type in ("exec_command", "tool_call", "tool_use"):
                    info = payload.get("info") or payload
                    t_name = info.get("tool") or info.get("name") or "exec_command"
                    t_cmd = info.get("command") or info.get("cmd")
                    t_path = info.get("path") or info.get("file_path")
                    if info.get("truncated"):
                        is_trunc = True

            if t_name:
                target_sum = sanitize_command(t_cmd) if t_cmd else sanitize_path(t_path)
                t_id = generate_event_id(
                    ToolProvider.CODEX,
                    current_session_id,
                    "tool",
                    f"{line.start_offset}_{len(tool_events)}",
                )
                new_te = ToolExecutionEvent(
                    tool_event_id=t_id,
                    internal_session_id=build_internal_session_id(
                        ToolProvider.CODEX, current_session_id
                    ),
                    raw_session_id=current_session_id,
                    provider=ToolProvider.CODEX,
                    source_file_path=file_path,
                    timestamp=dt,
                    tool_name=t_name,
                    target_summary=target_sum,
                    is_truncated=False,
                    has_error=False,
                    output_length=None,
                )
                tool_events.append(new_te)
                if call_id:
                    pending_tool_calls_by_call_id[call_id] = len(tool_events) - 1

        # Finalize NormalizedUsageEvent instances
        events: list[NormalizedUsageEvent] = []
        for r in raw_events:
            r.pop("_response_id", None)
            r.pop("_thread_tokens", None)
            try:
                events.append(NormalizedUsageEvent(**r))
            except Exception as e:
                errors.append(f"Event validation failed: {e}")

        # Construct SessionSummary instances for all identified sessions
        sessions: list[SessionSummary] = []
        if not session_stats:
            # Fallback if no specific records found but default_session_id exists
            session_stats[default_session_id] = {
                "project_path": project_path,
                "first_timestamp": datetime.now(timezone.utc),
                "last_timestamp": None,
                "compaction_count": 0,
                "context_window_capacity": latest_window_cap,
                "title": self._known_titles.get(default_session_id),
            }

        for sid, stats in session_stats.items():
            if stats["first_timestamp"] is not None:
                sessions.append(
                    SessionSummary(
                        internal_session_id=build_internal_session_id(ToolProvider.CODEX, sid),
                        raw_session_id=sid,
                        provider=ToolProvider.CODEX,
                        title=stats["title"] or self._known_titles.get(sid),
                        project_path=stats["project_path"],
                        started_at=stats["first_timestamp"],
                        ended_at=stats["last_timestamp"],
                        compaction_count=stats["compaction_count"],
                        context_window_capacity=latest_window_cap or stats["context_window_capacity"],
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
        internal_session_id = build_internal_session_id(ToolProvider.CODEX, raw_session_id)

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
