"""Pydantic data models for AI Analysis Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from typing import Any, Optional
from pydantic import BaseModel, Field


class AIProviderType(str, Enum):
    # Active providers
    CODEX_CLI = "codex_cli"
    OLLAMA = "ollama"
    OPENAI_API = "openai_api"
    GEMINI_API = "gemini_api"
    CLAUDE_API = "claude_api"

    # Deprecated / Legacy providers (retained for backward compatibility to view past history in DB)
    CLAUDE_CODE_CLI = "claude_code_cli"
    ANTIGRAVITY_CLI = "antigravity_cli"


class ProviderAuthStatus(str, Enum):
    AUTHENTICATED = "authenticated"
    API_KEY = "api_key"
    SUBSCRIPTION = "subscription"
    UNAUTHENTICATED = "unauthenticated"
    LOCAL = "local"
    UNSUPPORTED_THIRD_PARTY = "unsupported_third_party"
    UNKNOWN = "unknown"


class ProviderStatus(BaseModel):
    provider_id: AIProviderType
    display_name: str
    is_available: bool = False
    is_configured: bool = False
    auth_status: ProviderAuthStatus = ProviderAuthStatus.UNKNOWN
    cli_version: Optional[str] = None
    cli_path: Optional[str] = None
    supported_models: list[str] = Field(default_factory=list)
    selected_model: Optional[str] = None
    supports_execution: bool = False
    execution_disabled_reason: Optional[str] = None
    notes: Optional[str] = None
    is_local: bool = False
    safety_level: str = "VERIFIED"  # "VERIFIED", "PARTIAL", "UNVERIFIED"
    isolated_config: bool = True
    mcp_disabled: bool = True
    tools_restricted: bool = True


class AnalysisFinding(BaseModel):
    finding_id: str
    priority: int = Field(ge=1, le=5, description="1 is highest priority, 5 is lowest")
    title: str = Field(min_length=3, max_length=150)
    finding_type: str = Field(
        default="general",
        description="Category: prompt_strategy, search_ignore, context_management, tool_usage, workflow",
    )
    description: str
    recommendation: str
    expected_effect: str
    caveats: str
    verification_steps: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="IDs of diagnostic findings or inspector findings that support this recommendation",
    )


class AnalysisResult(BaseModel):
    result_id: str
    run_id: str
    project_id: str
    summary: str
    root_cause_hypothesis: str
    findings: list[AnalysisFinding] = Field(default_factory=list, max_length=5)
    limitations: str
    context_builder_version: str = "1.0.0"
    prompt_version: str = "1.0.0"
    schema_version: str = "1.0.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AnalysisContext(BaseModel):
    context_builder_version: str = "1.0.0"
    project_id: str
    project_name: str
    project_path_sanitized: str
    target_period: Optional[dict[str, str]] = None
    usage_summary: dict[str, Any] = Field(default_factory=dict)
    top_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    omitted_diagnostics_count: int = 0
    project_inspector_summary: Optional[dict[str, Any]] = None
    correlated_findings: list[dict[str, Any]] = Field(default_factory=list)
    evidence_catalog: dict[str, str] = Field(
        default_factory=dict,
        description="Map of finding_id/rule_id to brief evidence summary for validation",
    )
    estimated_input_tokens: int = 0
    context_hash: str = ""

    def calculate_hash(self) -> str:
        """Compute deterministic SHA-256 hash of context contents (excluding tokens and hash itself)."""
        data = {
            "v": self.context_builder_version,
            "project_id": self.project_id,
            "path": self.project_path_sanitized,
            "usage": self.usage_summary,
            "diagnostics": self.top_diagnostics,
            "inspector": self.project_inspector_summary,
            "correlated": self.correlated_findings,
        }
        raw_json = json.dumps(data, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(raw_json.encode("utf-8")).hexdigest()


class AnalysisRunRecord(BaseModel):
    run_id: str
    project_id: str
    provider_id: AIProviderType
    model_id: str
    cli_version: Optional[str] = None
    context_hash: str
    cache_key: str
    status: str = "PENDING"  # PENDING, RUNNING, COMPLETED, FAILED, CANCELLED
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_prompt_tokens: Optional[int] = None
    input_overhead_tokens: Optional[int] = None
    unexpected_tool_calls_detected: bool = False
    execution_time_ms: int = 0
    is_cached: bool = False
    error_message: Optional[str] = None
    cli_session_id: Optional[str] = None
    is_profiler_internal: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RunAnalysisRequest(BaseModel):
    project_id: str
    provider_id: AIProviderType
    model_id: Optional[str] = None
    force_refresh: bool = False
    language: str = "ja"  # "ja" or "en"
