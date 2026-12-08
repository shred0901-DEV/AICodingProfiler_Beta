"""Base interface and coordinator for log parsing adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from src.core.database import Database
from src.core.models import (
    LogFileState,
    NormalizedUsageEvent,
    SessionSummary,
    ToolExecutionEvent,
    ToolProvider,
)
from src.core.reader import JsonlIncrementalReader, LogLine


@dataclass
class LogParseResult:
    """Encapsulates events, sessions, tool events, and non-fatal warnings from a parse run."""
    events: list[NormalizedUsageEvent] = field(default_factory=list)
    sessions: list[SessionSummary] = field(default_factory=list)
    tool_events: list[ToolExecutionEvent] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class BaseLogAdapter(ABC):
    """
    Abstract base class for provider-specific log adapters.
    
    Subclasses implement format-specific logic (Codex, Antigravity, Claude Code, etc.),
    while BaseLogAdapter provides standard incremental reading and atomic database saving.
    """

    @property
    @abstractmethod
    def provider(self) -> ToolProvider:
        """The tool provider this adapter handles."""
        raise NotImplementedError

    @abstractmethod
    def can_handle(self, file_path: str | Path) -> bool:
        """Return True if this adapter can process the given log file path."""
        raise NotImplementedError

    @abstractmethod
    def parse_lines(self, lines: Sequence[LogLine], file_path: str) -> LogParseResult:
        """
        Parse raw log lines into normalized events and session definitions.
        
        Must respect:
        - Exact byte offsets or turn/response IDs for deterministic event_id generation.
        - Strict distinction between unmeasured values (None) and measured zeros (0).
        """
        raise NotImplementedError

    def parse_file_incremental(
        self,
        file_path: str | Path,
        previous_state: Optional[LogFileState] = None,
        reader: Optional[JsonlIncrementalReader] = None,
    ) -> tuple[LogParseResult, LogFileState, bool]:
        """
        Incrementally read and parse new lines since last offset.
        Returns:
            (LogParseResult, new_LogFileState, was_reset)
        """
        r = reader or JsonlIncrementalReader()
        read_result = r.read_incremental(
            file_path=file_path,
            provider=self.provider,
            previous_state=previous_state,
        )

        parse_result = self.parse_lines(read_result.lines, str(Path(file_path).resolve()))
        return parse_result, read_result.new_state, read_result.was_reset

    def process_and_save(
        self,
        file_path: str | Path,
        db: Database,
        reader: Optional[JsonlIncrementalReader] = None,
    ) -> int:
        """
        Execute incremental parse and atomically persist events, sessions, and state.
        Handles log replacement/truncation cleanly by removing old records and recalculating.
        Returns the number of new events inserted.
        """
        resolved_path = str(Path(file_path).resolve())
        previous_state = db.get_log_file_state(resolved_path)

        parse_result, new_state, was_reset = self.parse_file_incremental(
            file_path=resolved_path,
            previous_state=previous_state,
            reader=reader,
        )

        if was_reset:
            # File was truncated, shrunk, or replaced: clean rebuild for this file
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

        return inserted
