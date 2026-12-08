"""Streaming, byte-exact, incremental JSONL log reader with replacement detection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Generator, Optional

from src.core.models import LogFileState, LogFileStatus, ToolProvider


@dataclass(frozen=True)
class LogLine:
    """Represents a single parsed line with exact byte offsets."""
    line_number: int
    start_offset: int
    end_offset: int
    text: str


@dataclass(frozen=True)
class ReadResult:
    """Result of incremental read containing parsed lines and new state."""
    lines: list[LogLine]
    new_state: LogFileState
    was_reset: bool
    had_incomplete_line: bool


def compute_file_hash_head(file_path: str | Path, head_bytes: int = 4096) -> str:
    """
    Compute SHA256 of the head of the file up to head_bytes.
    Opens the file in strict read-only binary mode.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        chunk = f.read(head_bytes)
        hasher.update(chunk)
    return hasher.hexdigest()


def verify_head_hash_match(
    file_path: str | Path,
    previous_head_hash: Optional[str],
    previous_file_size: int,
    head_bytes: int = 4096,
) -> bool:
    """
    Verify if the head chunk of the file still matches the previous hash.
    For files that started smaller than head_bytes, checks min(previous_file_size, head_bytes)
    so appending to a small file does not falsely trigger a head mismatch.
    """
    if previous_head_hash is None or previous_file_size <= 0:
        return True
    bytes_to_check = min(previous_file_size, head_bytes)
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        chunk = f.read(bytes_to_check)
        if len(chunk) < bytes_to_check:
            return False
        hasher.update(chunk)
    return hasher.hexdigest() == previous_head_hash


class JsonlIncrementalReader:
    """
    Strict read-only JSONL reader that tracks byte offsets and handles:
    1. Incremental reading starting from last_parsed_offset
    2. Rewinding incomplete trailing lines (not terminated by newline)
    3. Detecting log truncation / replacement / rotation via head hash and file size
    """

    def __init__(self, head_hash_bytes: int = 4096) -> None:
        self.head_hash_bytes = head_hash_bytes

    def read_incremental(
        self,
        file_path: str | Path,
        provider: ToolProvider,
        previous_state: Optional[LogFileState] = None,
    ) -> ReadResult:
        """
        Incrementally read lines from log file.
        The file is opened in strict read-only mode ('rb').
        """
        p = Path(file_path).resolve()
        str_path = str(p)

        if not p.is_file():
            raise FileNotFoundError(f"Log file not found: {str_path}")

        file_size = os.path.getsize(str_path)
        mtime = os.path.getmtime(str_path)
        current_head_hash = compute_file_hash_head(str_path, self.head_hash_bytes)

        was_reset = False
        start_offset = 0

        if previous_state is not None:
            # Check for file shrinkage or rotation/replacement
            is_shrunk = file_size < previous_state.last_parsed_offset
            is_head_valid = verify_head_hash_match(
                str_path,
                previous_state.file_hash_head,
                previous_state.file_size_bytes,
                self.head_hash_bytes,
            )

            if is_shrunk or not is_head_valid:
                was_reset = True
                start_offset = 0
            else:
                start_offset = previous_state.last_parsed_offset

        # If nothing new to read
        if start_offset >= file_size:
            state = LogFileState(
                file_path=str_path,
                provider=provider,
                file_size_bytes=file_size,
                last_modified_time=mtime,
                last_parsed_offset=start_offset,
                file_hash_head=current_head_hash,
                status=LogFileStatus.SUCCESS,
            )
            return ReadResult(
                lines=[],
                new_state=state,
                was_reset=was_reset,
                had_incomplete_line=False,
            )

        lines: list[LogLine] = []
        last_valid_offset = start_offset
        had_incomplete = False
        line_num = 0

        # Open in binary read-only mode to measure exact byte offsets
        with open(str_path, "rb") as f:
            f.seek(start_offset)
            while True:
                line_start = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break

                # Check if the line ends with a newline character (\n or \r\n)
                if not (raw_line.endswith(b"\n") or raw_line.endswith(b"\r")):
                    # Incomplete line at EOF!
                    # Do not consume this line; rewind offset to line_start so it will be re-read next time.
                    had_incomplete = True
                    last_valid_offset = line_start
                    break

                line_end = f.tell()
                line_num += 1
                decoded = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")

                lines.append(
                    LogLine(
                        line_number=line_num,
                        start_offset=line_start,
                        end_offset=line_end,
                        text=decoded,
                    )
                )
                last_valid_offset = line_end

        new_state = LogFileState(
            file_path=str_path,
            provider=provider,
            file_size_bytes=file_size,
            last_modified_time=mtime,
            last_parsed_offset=last_valid_offset,
            file_hash_head=current_head_hash,
            status=LogFileStatus.PARTIAL if had_incomplete else LogFileStatus.SUCCESS,
        )

        return ReadResult(
            lines=lines,
            new_state=new_state,
            was_reset=was_reset,
            had_incomplete_line=had_incomplete,
        )
