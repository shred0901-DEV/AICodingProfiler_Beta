"""Claude Code log adapter for AI Coding Profiler."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Optional, Sequence

from src.adapters.base import BaseLogAdapter, LogParseResult
from src.core.diagnostics.sanitizer import sanitize_command, sanitize_path
from src.core.models import (
    ConfidenceLevel,
    NormalizedUsageEvent,
    SessionSummary,
    ToolExecutionEvent,
    ToolProvider,
    build_internal_session_id,
    generate_event_id,
    normalize_project_path,
)
from src.core.reader import LogLine

UUID_PATTERN = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

TRUNCATION_MARKERS = (
    "warning: truncated",
    "[output truncated",
    "output truncated",
    "... [truncated",
)

# Known Claude context window capacities (tokens)
CLAUDE_CONTEXT_WINDOWS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"^claude-(?:opus|sonnet)-5(?:[.-]|$)", re.IGNORECASE), 1_000_000),
    (re.compile(r"^claude-(?:haiku)-5(?:[.-]|$)", re.IGNORECASE), 200_000),
    (re.compile(r"^claude-(?:opus|sonnet|haiku)-4(?:[.-]|$)", re.IGNORECASE), 200_000),
    (re.compile(r"^claude-3(?:[.-]5|[.-]7)?-(?:sonnet|haiku|opus)", re.IGNORECASE), 200_000),
]


def _parse_timestamp(raw_val: Any) -> datetime:
    """Parse raw timestamp (ISO string or unix epoch) into UTC datetime."""
    if isinstance(raw_val, (int, float)):
        ts = float(raw_val)
        if ts > 1e12:
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    if isinstance(raw_val, str):
        try:
            cleaned = raw_val.replace("Z", "+00:00")
            dt = datetime.fromisoformat(cleaned)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def infer_claude_context_window(model_name: Optional[str]) -> Optional[int]:
    """Infer context window capacity for known Claude models."""
    if not model_name:
        return None
    for pattern, capacity in CLAUDE_CONTEXT_WINDOWS:
        if pattern.match(model_name.strip()):
            return capacity
    return None


def _extract_tool_target_summary(tool_name: str, tool_input: Any) -> Optional[str]:
    """Extract sanitized target summary from a Claude Code tool_use input."""
    if not isinstance(tool_input, dict):
        return None
    if tool_name == "bash":
        cmd = tool_input.get("command")
        return sanitize_command(str(cmd)) if cmd else None
    if tool_name in ("read", "write", "edit", "multiedit", "notebookedit"):
        fp = tool_input.get("file_path") or tool_input.get("notebook_path")
        if not fp:
            return None
        summary = sanitize_path(str(fp))
        # Preserve partial read hint if offset/limit are specified
        if tool_name == "read" and (tool_input.get("offset") is not None or tool_input.get("limit") is not None):
            parts = [summary]
            if tool_input.get("offset") is not None:
                parts.append(f"offset={tool_input['offset']}")
            if tool_input.get("limit") is not None:
                parts.append(f"limit={tool_input['limit']}")
            return " ".join(parts)
        return summary
    if tool_name in ("glob", "grep"):
        pattern = str(tool_input.get("pattern") or "").strip()
        path = str(tool_input.get("path") or "").strip()
        combined = f"{pattern} {path}".strip()
        return sanitize_command(combined) if combined else None
    try:
        return sanitize_command(json.dumps(tool_input, ensure_ascii=False)[:200])
    except Exception:
        return None


def _extract_result_text(content: Any) -> str:
    """Flatten tool_result content into text for truncation inspection."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


class ClaudeCodeLogAdapter(BaseLogAdapter):
    """
    Adapter for Anthropic Claude Code CLI / IDE session logs.

    Supports:
    - `~/.claude/projects/<encoded-project>/<session-uuid>.jsonl`
    - Deduplicating multi-block `assistant` records sharing the same `message.id` / `requestId`
    - Converting Anthropic additive cache fields into the profiler's unified token model
    - Extracting `ai-title` session titles and normalized `cwd` project paths
    - Extracting `tool_use` / `tool_result` pairs into sanitized `ToolExecutionEvent`s
    - Detecting `compact_boundary` / `compactMetadata` compaction events
    """

    @property
    def provider(self) -> ToolProvider:
        return ToolProvider.CLAUDE_CODE

    def can_handle(self, file_path: str | Path) -> bool:
        p = Path(file_path)
        if p.suffix.lower() != ".jsonl":
            return False
        s_lower = str(p).lower().replace("\\", "/")
        if "/.claude/projects/" in s_lower:
            return True
        if UUID_PATTERN.search(p.stem) and "/.codex/" not in s_lower and "/.gemini/" not in s_lower:
            return True
        return False

    def extract_session_id_from_path(self, file_path: str | Path) -> str:
        p = Path(file_path)
        m = UUID_PATTERN.search(p.stem)
        if m:
            return m.group(0)
        return p.stem

    def parse_lines(self, lines: Sequence[LogLine], file_path: str) -> LogParseResult:
        """
        Parse Claude Code JSONL lines into normalized usage events, session summaries,
        and sanitized tool execution events.
        """
        fallback_sid = self.extract_session_id_from_path(file_path)
        errors: list[str] = []

        # Aggregate assistant usage records by deduplication key (message.id -> requestId -> offset)
        grouped_usage: dict[str, dict[str, Any]] = {}
        group_order: list[str] = []

        compaction_events: list[NormalizedUsageEvent] = []
        tool_events: list[ToolExecutionEvent] = []
        tool_idx_by_id: dict[str, int] = {}

        session_stats: dict[str, dict[str, Any]] = {}

        def _ensure_session(sid: str, ts: datetime) -> dict[str, Any]:
            if sid not in session_stats:
                session_stats[sid] = {
                    "first_timestamp": ts,
                    "last_timestamp": ts,
                    "title": None,
                    "project_path": None,
                    "compaction_count": 0,
                    "context_window_capacity": None,
                }
            else:
                if ts < session_stats[sid]["first_timestamp"]:
                    session_stats[sid]["first_timestamp"] = ts
                if ts > session_stats[sid]["last_timestamp"]:
                    session_stats[sid]["last_timestamp"] = ts
            return session_stats[sid]

        for line in lines:
            try:
                data = json.loads(line.text)
            except json.JSONDecodeError as exc:
                errors.append(f"JSON decode error at offset {line.start_offset}: {exc}")
                continue

            if not isinstance(data, dict):
                continue

            rec_type = data.get("type")
            sid = data.get("sessionId") or fallback_sid
            ts = _parse_timestamp(data.get("timestamp")) if "timestamp" in data else None

            if ts is not None:
                stats = _ensure_session(sid, ts)
            else:
                stats = session_stats.get(sid)

            if stats is not None:
                if data.get("cwd") and not stats["project_path"]:
                    stats["project_path"] = normalize_project_path(data["cwd"])
                if rec_type == "ai-title" and data.get("aiTitle"):
                    stats["title"] = str(data["aiTitle"]).strip()

            # 1. Detect compaction events
            if (
                (rec_type == "system" and data.get("subtype") == "compact_boundary")
                or ("compactMetadata" in data and data.get("compactMetadata") is not None)
            ):
                eff_ts = ts or datetime.now(timezone.utc)
                stats = _ensure_session(sid, eff_ts)
                stats["compaction_count"] += 1
                compaction_events.append(
                    NormalizedUsageEvent(
                        event_id=generate_event_id(
                            ToolProvider.CLAUDE_CODE, sid, "compaction_offset", line.start_offset
                        ),
                        internal_session_id=build_internal_session_id(ToolProvider.CLAUDE_CODE, sid),
                        raw_session_id=sid,
                        provider=ToolProvider.CLAUDE_CODE,
                        source_file_path=file_path,
                        timestamp=eff_ts,
                        model_name=None,
                        model_confidence=ConfidenceLevel.UNKNOWN,
                        is_compaction_event=True,
                        actual_api_call_count=None,
                        usage_record_count=1,
                        raw_event_type="compact_boundary",
                    )
                )
                continue

            # 2. Extract assistant usage & tool_use blocks
            if rec_type == "assistant":
                msg = data.get("message")
                if not isinstance(msg, dict):
                    continue
                eff_ts = ts or datetime.now(timezone.utc)
                stats = _ensure_session(sid, eff_ts)

                model_name = msg.get("model") or data.get("requestedModel")
                win_cap = infer_claude_context_window(model_name)
                if win_cap is not None:
                    stats["context_window_capacity"] = win_cap

                msg_id = msg.get("id")
                req_id = data.get("requestId")
                if msg_id:
                    dedup_key = f"{sid}:msg:{msg_id}"
                    id_type, id_val = "message_id", str(msg_id)
                elif req_id:
                    dedup_key = f"{sid}:req:{req_id}"
                    id_type, id_val = "request_id", str(req_id)
                else:
                    dedup_key = f"{sid}:off:{line.start_offset}"
                    id_type, id_val = "offset", line.start_offset

                usage = msg.get("usage")
                if isinstance(usage, dict):
                    raw_in = usage.get("input_tokens")
                    cache_read = usage.get("cache_read_input_tokens")
                    cache_write = usage.get("cache_creation_input_tokens")
                    out_tok = usage.get("output_tokens")

                    thinking_tok: Optional[int] = None
                    out_details = usage.get("output_tokens_details")
                    if isinstance(out_details, dict) and out_details.get("thinking_tokens") is not None:
                        thinking_tok = int(out_details["thinking_tokens"])

                    if raw_in is not None or cache_read is not None:
                        total_input: Optional[int] = int(raw_in or 0) + int(cache_read or 0)
                    else:
                        total_input = None

                    if raw_in is not None or cache_read is not None or cache_write is not None:
                        context_size: Optional[int] = (
                            int(raw_in or 0) + int(cache_read or 0) + int(cache_write or 0)
                        )
                    else:
                        context_size = None

                    if dedup_key not in grouped_usage:
                        grouped_usage[dedup_key] = {
                            "event_id": generate_event_id(ToolProvider.CLAUDE_CODE, sid, id_type, id_val),
                            "sid": sid,
                            "timestamp": eff_ts,
                            "model_name": model_name,
                            "model_confidence": ConfidenceLevel.EXACT_LOG if model_name else ConfidenceLevel.UNKNOWN,
                            "input_tokens": total_input,
                            "cached_input_tokens": int(cache_read) if cache_read is not None else None,
                            "cache_write_tokens": int(cache_write) if cache_write is not None else None,
                            "output_tokens": int(out_tok) if out_tok is not None else None,
                            "reasoning_output_tokens": thinking_tok,
                            "context_window_capacity": win_cap,
                            "context_size_tokens": context_size,
                            "usage_record_count": 1,
                        }
                        group_order.append(dedup_key)
                    else:
                        grp = grouped_usage[dedup_key]
                        grp["usage_record_count"] += 1
                        grp["timestamp"] = max(grp["timestamp"], eff_ts)
                        if model_name and not grp["model_name"]:
                            grp["model_name"] = model_name
                            grp["model_confidence"] = ConfidenceLevel.EXACT_LOG
                        if total_input is not None:
                            grp["input_tokens"] = total_input
                        if cache_read is not None:
                            grp["cached_input_tokens"] = int(cache_read)
                        if cache_write is not None:
                            grp["cache_write_tokens"] = int(cache_write)
                        if out_tok is not None:
                            grp["output_tokens"] = int(out_tok)
                        if thinking_tok is not None:
                            grp["reasoning_output_tokens"] = thinking_tok
                        if context_size is not None:
                            grp["context_size_tokens"] = context_size

                # Extract tool_use blocks
                content = msg.get("content")
                if isinstance(content, list):
                    internal_sid = build_internal_session_id(ToolProvider.CLAUDE_CODE, sid)
                    for idx, block in enumerate(content):
                        if not isinstance(block, dict) or block.get("type") != "tool_use":
                            continue
                        raw_tname = str(block.get("name") or "unknown")
                        tname = raw_tname.lower()
                        tid = str(block.get("id") or f"off_{line.start_offset}_{idx}")
                        summary = _extract_tool_target_summary(tname, block.get("input"))
                        te = ToolExecutionEvent(
                            tool_event_id=generate_event_id(
                                ToolProvider.CLAUDE_CODE, sid, "tool_use", tid
                            ),
                            internal_session_id=internal_sid,
                            raw_session_id=sid,
                            provider=ToolProvider.CLAUDE_CODE,
                            source_file_path=file_path,
                            timestamp=eff_ts,
                            tool_name=tname,
                            target_summary=summary,
                            is_truncated=False,
                            has_error=False,
                        )
                        tool_idx_by_id[tid] = len(tool_events)
                        tool_events.append(te)

            # 3. Match user tool_result blocks back to tool_use
            elif rec_type == "user":
                msg = data.get("message")
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    tuid = block.get("tool_use_id")
                    if not tuid or tuid not in tool_idx_by_id:
                        continue
                    idx = tool_idx_by_id[tuid]
                    orig = tool_events[idx]
                    is_err = bool(block.get("is_error"))
                    res_text = _extract_result_text(block.get("content"))
                    res_lower = res_text.lower()
                    is_trunc = len(res_text) >= 30000 or any(m in res_lower for m in TRUNCATION_MARKERS)
                    out_len = len(res_text) if res_text else None
                    if is_err != orig.has_error or is_trunc != orig.is_truncated or out_len is not None:
                        tool_events[idx] = ToolExecutionEvent(
                            tool_event_id=orig.tool_event_id,
                            internal_session_id=orig.internal_session_id,
                            raw_session_id=orig.raw_session_id,
                            provider=orig.provider,
                            source_file_path=orig.source_file_path,
                            timestamp=orig.timestamp,
                            tool_name=orig.tool_name,
                            target_summary=orig.target_summary,
                            is_truncated=is_trunc or orig.is_truncated,
                            has_error=is_err or orig.has_error,
                            output_length=out_len if out_len is not None else orig.output_length,
                        )

        events: list[NormalizedUsageEvent] = []
        for key in group_order:
            g = grouped_usage[key]
            sid = g["sid"]
            events.append(
                NormalizedUsageEvent(
                    event_id=g["event_id"],
                    internal_session_id=build_internal_session_id(ToolProvider.CLAUDE_CODE, sid),
                    raw_session_id=sid,
                    provider=ToolProvider.CLAUDE_CODE,
                    source_file_path=file_path,
                    timestamp=g["timestamp"],
                    model_name=g["model_name"],
                    model_confidence=g["model_confidence"],
                    input_tokens=g["input_tokens"],
                    cached_input_tokens=g["cached_input_tokens"],
                    cache_write_tokens=g["cache_write_tokens"],
                    output_tokens=g["output_tokens"],
                    reasoning_output_tokens=g["reasoning_output_tokens"],
                    context_window_capacity=g["context_window_capacity"],
                    context_size_tokens=g["context_size_tokens"],
                    is_compaction_event=False,
                    actual_api_call_count=1,
                    usage_record_count=g["usage_record_count"],
                    raw_event_type="assistant",
                )
            )

        events.extend(compaction_events)
        events.sort(key=lambda e: e.timestamp)

        sessions: list[SessionSummary] = []
        for sid, st in session_stats.items():
            sessions.append(
                SessionSummary(
                    internal_session_id=build_internal_session_id(ToolProvider.CLAUDE_CODE, sid),
                    raw_session_id=sid,
                    provider=ToolProvider.CLAUDE_CODE,
                    title=st["title"],
                    project_path=st["project_path"],
                    started_at=st["first_timestamp"],
                    ended_at=st["last_timestamp"],
                    compaction_count=st["compaction_count"],
                    context_window_capacity=st["context_window_capacity"],
                )
            )

        return LogParseResult(events=events, sessions=sessions, tool_events=tool_events, errors=errors)
