"""Data models for AI Coding Profiler using Pydantic v2."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
from pathlib import Path
import re
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ToolProvider(str, Enum):
    """Supported AI coding tool providers."""
    CODEX = "codex"
    ANTIGRAVITY = "antigravity"
    CLAUDE_CODE = "claude_code"


class ConfidenceLevel(str, Enum):
    """Confidence level of extracted data."""
    EXACT_LOG = "EXACT_LOG"       # Direct measurement from log
    ESTIMATED = "ESTIMATED"       # Inferred or calculated
    UNKNOWN = "UNKNOWN"           # Cannot be confirmed


class DiagnosticSeverity(str, Enum):
    """Severity level of diagnostic finding."""
    INFO = "INFO"                 # Informational / minor optimization opportunity
    WARNING = "WARNING"           # Moderate inefficiency / clear caution needed
    HIGH = "HIGH"                 # Significant token waste / critical inefficiency loop


class DiagnosticConfidence(str, Enum):
    """Confidence of diagnostic evaluation."""
    CONFIRMED = "CONFIRMED"       # Directly verified by log records / exact measurement
    SUSPECTED = "SUSPECTED"       # Inferred from heuristic pattern or estimated tokens


class LogFileStatus(str, Enum):
    """Status of log file parsing."""
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    ERROR = "ERROR"


class DetectionStatus(str, Enum):
    """Status of provider directory detection."""
    DETECTED = "DETECTED"
    NOT_FOUND = "NOT_FOUND"
    UNKNOWN_PATH = "UNKNOWN_PATH"
    READ_ERROR = "READ_ERROR"


def build_internal_session_id(provider: ToolProvider | str, raw_session_id: str) -> str:
    """Format unified internal session ID."""
    p_val = provider.value if isinstance(provider, ToolProvider) else str(provider)
    return f"{p_val}:{raw_session_id}"


def generate_event_id(
    provider: ToolProvider | str,
    raw_session_id: str,
    identifier_type: str,
    identifier_value: str | int,
    sub_index: Optional[int] = None,
) -> str:
    """
    Generate deterministic event_id supporting multiple identifier formats.
    
    Examples of identifier_type:
    - 'turn_id': provider's turn identifier
    - 'response_id': API response ID
    - 'request_id': API request ID
    - 'offset': byte offset in log file
    - 'hash': sha256 hash of log line content
    """
    p_val = provider.value if isinstance(provider, ToolProvider) else str(provider)
    base = f"{p_val}:{raw_session_id}:{identifier_type}:{identifier_value}"
    if sub_index is not None:
        base = f"{base}:{sub_index}"
    # Use sha256 hex digest to keep key length consistent and safe for all characters
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:32]


def normalize_project_path(p: str | Path | None) -> Optional[str]:
    """
    Normalize project directory path for consistent cross-tool / Windows matching.
    - Strips Windows extended path prefix ('\\\\?\\' or '//?/')
    - Normalizes slashes and resolves directory structure
    - Capitalizes Windows drive letter ('e:\\' -> 'E:\\')
    - Preserves POSIX leading '/' for absolute Unix paths
    - Strips trailing slashes
    """
    if not p:
        return None
    s = str(p).strip()
    if not s:
        return None
    if s.startswith("\\\\?\\") or s.startswith("//?/"):
        s = s[4:]
    # Check for POSIX root-based path
    if s.startswith("/") and not (len(s) >= 3 and s[2] == ":"):
        parts = [part for part in s.split("/") if part]
        return "/" + "/".join(parts)
    # Check for Windows drive letter
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        drive = s[0].upper() + ":"
        rest = s[2:].replace("/", "\\")
        parts = [part for part in rest.split("\\") if part]
        return drive + "\\" + "\\".join(parts)
    try:
        norm = str(Path(s))
        if len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha():
            norm = norm[0].upper() + norm[1:]
        return norm.rstrip("\\/")
    except Exception:
        return s.replace("/", "\\").rstrip("\\/")


class NormalizedUsageEvent(BaseModel):
    """
    Normalized event representing token usage, context state, and API call count.
    
    Adheres strictly to the principle:
    - Unconfirmed metrics must be None (not 0).
    - Source file tracking is mandatory for clean rollback/replacement.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(..., description="Unique event ID (e.g. SHA256 of session + turn/response/offset)")
    internal_session_id: str = Field(..., description="Unified session ID: {provider}:{raw_session_id}")
    raw_session_id: str = Field(..., description="Original session ID from provider")
    provider: ToolProvider = Field(..., description="Provider identifier")
    source_file_path: str = Field(..., description="Absolute path of the source log file")
    timestamp: datetime = Field(..., description="UTC timestamp of the event")

    # Model info
    model_name: Optional[str] = Field(default=None, description="Model identifier if known")
    model_confidence: ConfidenceLevel = Field(
        default=ConfidenceLevel.UNKNOWN,
        description="Confidence level of model identification",
    )

    # Token counts (None = unmeasured, 0 = measured zero)
    input_tokens: Optional[int] = Field(default=None, ge=0, description="Total input tokens")
    cached_input_tokens: Optional[int] = Field(default=None, ge=0, description="Cached input tokens")
    cache_write_tokens: Optional[int] = Field(default=None, ge=0, description="Cache creation/write tokens")
    output_tokens: Optional[int] = Field(default=None, ge=0, description="Total output tokens")
    reasoning_output_tokens: Optional[int] = Field(default=None, ge=0, description="Reasoning/thinking tokens")

    # Context window info
    context_window_capacity: Optional[int] = Field(default=None, ge=0, description="Max context window size")
    context_size_tokens: Optional[int] = Field(default=None, ge=0, description="Exact active context token count")
    estimated_context_tokens: Optional[int] = Field(default=None, ge=0, description="Estimated context tokens")
    is_compaction_event: bool = Field(default=False, description="Whether this event represents a context compaction")

    # Call counts (distinguish actual verified calls from estimates and record count)
    actual_api_call_count: Optional[int] = Field(
        default=None, ge=0, description="Directly verified API request count from log (None if unknown)"
    )
    estimated_api_call_count: Optional[int] = Field(
        default=None, ge=0, description="Estimated API request count"
    )
    usage_record_count: int = Field(
        default=1, ge=1, description="Number of log records represented by this event"
    )

    raw_event_type: Optional[str] = Field(default=None, description="Original event type string from raw log")
    estimated_cost_usd: Optional[float] = Field(default=None, ge=0.0, description="Estimated API cost in USD")

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp_tz(cls, v: datetime) -> datetime:
        """Ensure timestamp has timezone info (default to UTC if naive)."""
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v

    @model_validator(mode="after")
    def validate_session_ids(self) -> NormalizedUsageEvent:
        """Ensure internal_session_id matches provider:raw_session_id pattern."""
        expected = build_internal_session_id(self.provider, self.raw_session_id)
        if self.internal_session_id != expected:
            raise ValueError(
                f"internal_session_id '{self.internal_session_id}' does not match expected '{expected}'"
            )
        return self


class SessionSummary(BaseModel):
    """Aggregated session summary."""
    model_config = ConfigDict(extra="forbid")

    internal_session_id: str
    raw_session_id: str
    provider: ToolProvider
    title: Optional[str] = None
    project_path: Optional[str] = None
    started_at: datetime
    ended_at: Optional[datetime] = None

    # Aggregated token totals (None if all events were None)
    total_input_tokens: Optional[int] = Field(default=None, ge=0)
    total_cached_tokens: Optional[int] = Field(default=None, ge=0)
    total_output_tokens: Optional[int] = Field(default=None, ge=0)
    total_reasoning_tokens: Optional[int] = Field(default=None, ge=0)

    # API call totals
    total_api_calls: Optional[int] = Field(default=None, ge=0, description="Sum of verified API calls (None if unknown)")
    total_estimated_api_calls: Optional[int] = Field(default=None, ge=0)
    total_usage_records: int = Field(default=0, ge=0)
    compaction_count: int = Field(default=0, ge=0)

    # Context & Cost
    peak_context_tokens: Optional[int] = Field(default=None, ge=0)
    context_window_capacity: Optional[int] = Field(default=None, ge=0)
    estimated_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    cost_status: Optional[str] = Field(default="UNPRICED", description="CALCULATED, PARTIAL, UNPRICED, or NO_TOKENS")
    cost_coverage_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Ratio of priced events")

    # Diagnostics summary
    diagnostic_count: int = Field(default=0, ge=0, description="Number of inefficiency diagnostic findings")
    max_severity: Optional[DiagnosticSeverity] = Field(default=None, description="Maximum severity of findings")

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("project_path", mode="before")
    @classmethod
    def validate_project_path(cls, v: Any) -> Optional[str]:
        return normalize_project_path(v)

    @model_validator(mode="after")
    def validate_session_ids(self) -> SessionSummary:
        expected = build_internal_session_id(self.provider, self.raw_session_id)
        if self.internal_session_id != expected:
            raise ValueError(
                f"internal_session_id '{self.internal_session_id}' does not match expected '{expected}'"
            )
        return self


class LogFileState(BaseModel):
    """File parsing progress and state."""
    model_config = ConfigDict(extra="forbid")

    file_path: str = Field(..., description="Absolute path of log file")
    provider: ToolProvider
    file_size_bytes: int = Field(..., ge=0)
    last_modified_time: float = Field(..., ge=0.0)
    last_parsed_offset: int = Field(..., ge=0, description="Next read offset in bytes")
    file_hash_head: Optional[str] = Field(default=None, description="SHA256 of first N bytes for rotation detection")
    status: LogFileStatus = LogFileStatus.SUCCESS
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProviderStatusRecord(BaseModel):
    """Provider directory detection status."""
    model_config = ConfigDict(extra="forbid")

    provider: ToolProvider
    detection_status: DetectionStatus
    log_directory: Optional[str] = None
    file_count: int = Field(default=0, ge=0)
    last_scan_time: Optional[datetime] = None


class PricingRule(BaseModel):
    """Pricing master rule per 1M tokens."""
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    provider: str = Field(..., description="Provider or category, e.g. 'codex', 'openai', 'antigravity', 'google'")
    model_id: str
    model_pattern: Optional[str] = Field(default=None, description="Optional regex or wildcard pattern for model matching")
    input_cost_per_1m: float = Field(..., ge=0.0)
    cached_input_cost_per_1m: float = Field(..., ge=0.0)
    cache_write_cost_per_1m: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m: float = Field(..., ge=0.0)
    currency: str = "USD"
    effective_date: str = Field(..., description="Effective start date YYYY-MM-DD")
    effective_to: Optional[str] = Field(default=None, description="Optional effective end date YYYY-MM-DD")
    context_threshold_tokens: Optional[int] = Field(default=None, ge=0, description="Context window threshold for tiered pricing")
    tier_name: str = Field(default="standard", description="Pricing tier name (standard, <=128k, >128k, etc.)")
    source_url_or_note: Optional[str] = None
    is_custom: bool = Field(default=False, description="Whether this rule was added/customized by user")


class CostBreakdown(BaseModel):
    """Detailed breakdown of calculated costs."""
    model_config = ConfigDict(extra="forbid")

    uncached_input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    input_cost_usd: float = 0.0
    cached_input_cost_usd: float = 0.0
    cache_write_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    rule_id: Optional[str] = None
    rule_model_id: Optional[str] = None
    confidence: ConfidenceLevel = ConfidenceLevel.UNKNOWN


class ToolExecutionEvent(BaseModel):
    """
    Lightweight metadata of tool invocation for inefficiency diagnostics.
    Does NOT store full code, prompts, or sensitive arguments.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_event_id: str = Field(..., description="Unique tool event ID (hash)")
    internal_session_id: str = Field(..., description="Unified session ID: {provider}:{raw_session_id}")
    raw_session_id: str = Field(..., description="Original session ID")
    provider: ToolProvider = Field(..., description="Provider identifier")
    source_file_path: str = Field(..., description="Absolute path of source log")
    timestamp: datetime = Field(..., description="UTC timestamp of invocation")
    tool_name: str = Field(..., description="Tool or command category, e.g. run_command, read_file, edit_file")
    target_summary: Optional[str] = Field(default=None, description="Sanitized, shortened command or normalized file path")
    is_truncated: bool = Field(default=False, description="Whether tool output was truncated")
    has_error: bool = Field(default=False, description="Whether execution resulted in an error")
    output_length: Optional[int] = Field(default=None, ge=0, description="Approximate length of output in characters")

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp_tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v


class DiagnosticFinding(BaseModel):
    """
    Diagnostic finding identified by an inefficiency rule.
    Includes severity, confidence, evidence metrics, and actionable recommendations.
    """
    model_config = ConfigDict(extra="forbid")

    finding_id: str = Field(..., description="Unique finding ID (hash of session + rule + key)")
    rule_id: str = Field(..., description="ID of detecting rule, e.g. ContextBloatRule")
    internal_session_id: str = Field(..., description="Unified session ID")
    raw_session_id: str = Field(..., description="Original raw session ID")
    provider: ToolProvider = Field(..., description="Tool provider")
    severity: DiagnosticSeverity = Field(..., description="INFO, WARNING, or HIGH")
    confidence: DiagnosticConfidence = Field(..., description="CONFIRMED or SUSPECTED")
    title: str = Field(..., description="Human-readable title (bilingual or localized key)")
    description: str = Field(..., description="Detailed description of identified pattern")
    evidence: dict[str, Any] = Field(default_factory=dict, description="Structured factual evidence metrics")
    suggestion: str = Field(..., description="Recommended mitigation or optimization action")
    caveats: str = Field(..., description="Caveats, potential side effects, or false-positive scenarios")
    related_tool_info: Optional[dict[str, Any]] = Field(default=None, description="Sanitized relevant tool details if applicable")
    related_events_count: int = Field(default=0, ge=0, description="Number of associated events or occurrences")
    first_detected_at: Optional[datetime] = Field(default=None, description="Timestamp of first occurrence")
    last_detected_at: Optional[datetime] = Field(default=None, description="Timestamp of most recent occurrence")
    estimated_cost_impact: Optional[float] = Field(default=None, ge=0.0, description="Associated session cost context (informational only)")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

