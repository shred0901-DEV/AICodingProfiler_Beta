"""Data models for Project Inspector."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
from pathlib import Path
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field

from src.core.models import DiagnosticConfidence, DiagnosticSeverity, normalize_project_path


class ProjectScanStatus(str, Enum):
    """Execution status of project inspector scan."""
    IDLE = "IDLE"
    SCANNING = "SCANNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


class ArtifactCategory(str, Enum):
    """Category of detected generated/cache/artifact candidate directory."""
    BUILD_OUTPUT = "BUILD_OUTPUT"       # bin, obj, dist, build, target
    DEPENDENCIES = "DEPENDENCIES"       # node_modules, .venv, vendor
    CACHE = "CACHE"                     # .cache, __pycache__, .pytest_cache
    ARTIFACTS = "ARTIFACTS"             # artifacts, .artifacts, test-results
    IDE_METADATA = "IDE_METADATA"       # .vs, .idea, .vscode
    LOGS = "LOGS"                       # logs, *.log
    OTHER = "OTHER"


class DirectoryStat(BaseModel):
    """Aggregated statistics for a directory."""
    model_config = ConfigDict(frozen=True)

    relative_path: str
    file_count: int = 0
    total_size_bytes: int = 0
    depth: int = 0
    is_artifact_candidate: bool = False
    artifact_category: Optional[ArtifactCategory] = None


class ExtensionStat(BaseModel):
    """Aggregated statistics for a file extension."""
    model_config = ConfigDict(frozen=True)

    extension: str
    file_count: int = 0
    total_size_bytes: int = 0
    percentage_size: float = 0.0


class LargeFileInfo(BaseModel):
    """Metadata of an individual large file (no content)."""
    model_config = ConfigDict(frozen=True)

    relative_path: str
    size_bytes: int
    extension: str
    is_inside_artifact_dir: bool = False


class DocumentInfo(BaseModel):
    """Analysis of a documentation or agent instruction file."""
    model_config = ConfigDict(frozen=True)

    relative_path: str
    filename: str
    size_bytes: int
    line_count: int
    headings_count: int = 0
    headings_sample: list[str] = Field(default_factory=list)
    detected_references: list[str] = Field(default_factory=list)
    doc_type: str = "general_doc"  # 'agent_instruction', 'status_handoff', 'general_doc'


class SearchIgnoreComparison(BaseModel):
    """Comparison of search file counts with and without ignore files."""
    model_config = ConfigDict(frozen=True)

    search_files_rg: int = 0                # Files returned by standard rg --files (with ignores, excludes hidden)
    search_files_no_ignore: int = 0         # Files returned by rg --files --no-ignore (ignores disabled, excludes hidden)
    reduction_file_count: int = 0           # Files eliminated from search (search_files_no_ignore - search_files_rg)
    reduction_ratio_percent: float = 0.0    # Reduction percentage based on search_files_no_ignore as denominator
    output_size_bytes_rg: int = 0           # Estimated byte size of file list with ignore
    output_size_bytes_no_ignore: int = 0    # Estimated byte size of file list without ignore
    rg_available: bool = False
    rg_version: Optional[str] = None
    comparison_method: str = "ripgrep_exact"  # 'ripgrep_exact' or 'simulated_estimation'
    denominator_label: str = "ignore無効時検索対象数（非隠しファイル）"
    notes: Optional[str] = None


class SkippedItem(BaseModel):
    """Item skipped during scan for safety or permission."""
    model_config = ConfigDict(frozen=True)

    path: str
    reason: str  # 'symlink_escape', 'permission_denied', 'depth_limit', 'file_limit'
    details: Optional[str] = None


class ProjectRegistration(BaseModel):
    """Registered project metadata."""
    model_config = ConfigDict(extra="forbid")

    project_id: str
    project_path: str
    project_name: str
    registered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_scanned_at: Optional[datetime] = None
    scan_status: ProjectScanStatus = ProjectScanStatus.IDLE
    last_error: Optional[str] = None
    is_git_repo: bool = False
    has_gitignore: bool = False
    has_rgignore: bool = False
    has_ignore: bool = False

    @classmethod
    def create(cls, project_path: str | Path) -> ProjectRegistration:
        norm = normalize_project_path(project_path)
        if not norm:
            raise ValueError("Invalid project path")
        p = Path(norm)
        # Create deterministic project_id based on normalized path
        pid = hashlib.sha256(norm.lower().encode("utf-8")).hexdigest()[:16]
        return cls(
            project_id=f"proj_{pid}",
            project_path=norm,
            project_name=p.name or norm,
        )


class InspectorFinding(BaseModel):
    """Diagnostic finding produced by Project Inspector."""
    model_config = ConfigDict(extra="forbid")

    finding_id: str
    scan_id: str
    project_id: str
    rule_id: str
    severity: DiagnosticSeverity
    confidence: DiagnosticConfidence
    title: str
    description: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    current_state: str
    suggestion: str
    caveats: str
    related_log_rule_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProjectScanSummary(BaseModel):
    """Full summary of a project inspection scan."""
    model_config = ConfigDict(extra="forbid")

    scan_id: str
    project_id: str
    project_path: str
    scanned_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: int = 0
    total_files: int = 0
    total_dirs: int = 0
    total_size_bytes: int = 0
    artifact_files: int = 0
    artifact_size_bytes: int = 0
    artifact_ratio_percent: float = 0.0

    # Ignore and search evaluation
    ignore_comparison: SearchIgnoreComparison = Field(default_factory=SearchIgnoreComparison)

    # Sub-aggregations
    top_directories: list[DirectoryStat] = Field(default_factory=list)
    top_extensions: list[ExtensionStat] = Field(default_factory=list)
    large_files: list[LargeFileInfo] = Field(default_factory=list)
    documentation_files: list[DocumentInfo] = Field(default_factory=list)
    skipped_items: list[SkippedItem] = Field(default_factory=list)

    # Git & ignore flags
    is_git_repo: bool = False
    has_gitignore: bool = False
    has_rgignore: bool = False
    has_ignore: bool = False

    # Status
    status: ProjectScanStatus = ProjectScanStatus.COMPLETED
    error_message: Optional[str] = None


class InspectorProgress(BaseModel):
    """Real-time progress reporting for UI."""
    project_id: str
    status: ProjectScanStatus = ProjectScanStatus.SCANNING
    phase: str = "traversing"  # 'traversing', 'evaluating_search', 'analyzing_docs', 'evaluating_rules', 'completed'
    files_scanned: int = 0
    dirs_scanned: int = 0
    bytes_scanned: int = 0
    current_path: str = ""
    percent: float = 0.0
    error: Optional[str] = None
