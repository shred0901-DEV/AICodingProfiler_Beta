"""Pure read-only, memory-safe project directory scanner and ignore evaluator."""

from __future__ import annotations

from datetime import datetime, timezone
import fnmatch
import heapq
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time
from typing import Callable, Optional

from src.core.inspector.models import (
    ArtifactCategory,
    DirectoryStat,
    DocumentInfo,
    ExtensionStat,
    LargeFileInfo,
    ProjectScanStatus,
    ProjectScanSummary,
    SearchIgnoreComparison,
    SkippedItem,
)
from src.core.models import normalize_project_path


def is_windows_junction(entry: os.DirEntry) -> bool:
    """
    Check if an os.DirEntry represents a Windows NTFS junction / mount point.
    Safe across Python 3.10, 3.11, and 3.12+.
    Never raises exceptions.
    """
    if sys.platform != "win32":
        return False

    # Python 3.12+ os.DirEntry.is_junction()
    if hasattr(entry, "is_junction"):
        try:
            return entry.is_junction()
        except (OSError, PermissionError):
            return False

    # Python 3.12+ os.path.isjunction()
    if hasattr(os.path, "isjunction"):
        try:
            return os.path.isjunction(entry.path)
        except (OSError, PermissionError):
            return False

    # Python 3.10 / 3.11 Windows fallback using reparse point attributes
    try:
        st = entry.stat(follow_symlinks=False)
        attrs = getattr(st, "st_file_attributes", 0)
        reparse_tag = getattr(st, "st_reparse_tag", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        mount_point_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
        return bool((attrs & reparse_flag) and (reparse_tag == mount_point_tag))
    except (OSError, PermissionError, AttributeError):
        return False


def is_reparse_point_or_link(entry: os.DirEntry) -> tuple[bool, str]:
    """
    Identify if DirEntry is a symlink, Windows junction, or other reparse point.
    Returns (is_link, link_type_description).
    Safe across all Python versions and platforms.
    """
    # 1. Standard symlink
    try:
        if entry.is_symlink():
            return True, "symlink"
    except (OSError, PermissionError):
        return True, "symlink"

    # 2. Windows NTFS junction or reparse point
    if sys.platform == "win32":
        if is_windows_junction(entry):
            return True, "junction"
        try:
            st = entry.stat(follow_symlinks=False)
            attrs = getattr(st, "st_file_attributes", 0)
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            if attrs & reparse_flag:
                return True, "reparse_point"
        except (OSError, PermissionError):
            pass

    return False, ""

# Standard artifact / cache directory names and their categories
KNOWN_ARTIFACT_NAMES: dict[str, ArtifactCategory] = {
    "artifacts": ArtifactCategory.ARTIFACTS,
    ".artifacts": ArtifactCategory.ARTIFACTS,
    "test-results": ArtifactCategory.ARTIFACTS,
    "test_results": ArtifactCategory.ARTIFACTS,
    "node_modules": ArtifactCategory.DEPENDENCIES,
    ".venv": ArtifactCategory.DEPENDENCIES,
    "venv": ArtifactCategory.DEPENDENCIES,
    "env": ArtifactCategory.DEPENDENCIES,
    "vendor": ArtifactCategory.DEPENDENCIES,
    ".cache": ArtifactCategory.CACHE,
    "__pycache__": ArtifactCategory.CACHE,
    ".pytest_cache": ArtifactCategory.CACHE,
    ".mypy_cache": ArtifactCategory.CACHE,
    ".ruff_cache": ArtifactCategory.CACHE,
    "bin": ArtifactCategory.BUILD_OUTPUT,
    "obj": ArtifactCategory.BUILD_OUTPUT,
    "dist": ArtifactCategory.BUILD_OUTPUT,
    "build": ArtifactCategory.BUILD_OUTPUT,
    "target": ArtifactCategory.BUILD_OUTPUT,
    "out": ArtifactCategory.BUILD_OUTPUT,
    ".vs": ArtifactCategory.IDE_METADATA,
    ".idea": ArtifactCategory.IDE_METADATA,
    ".vscode": ArtifactCategory.IDE_METADATA,
    "logs": ArtifactCategory.LOGS,
}

# Documentation filenames of special interest
DOC_FILENAMES = {
    "agents.md",
    "claude.md",
    "readme.md",
    "status.md",
    "handoff.md",
    "architecture.md",
    "design.md",
    "instructions.md",
    ".cursorrules",
    "copilot-instructions.md",
}


class ProjectScanner:
    """
    High-performance, read-only directory scanner with symlink containment,
    memory bounds, cancellation support, and search-ignore evaluation.
    """

    def __init__(
        self,
        project_path: str | Path,
        max_files: int = 500_000,
        max_size_bytes: int = 100 * 1024 * 1024 * 1024,  # 100 GB
        max_depth: int = 30,
        timeout_seconds: float = 180.0,
    ) -> None:
        norm = normalize_project_path(project_path)
        if not norm:
            raise ValueError(f"Invalid project path: {project_path}")
        self.raw_path = norm
        self.root_path = Path(norm).resolve()
        self.max_files = max_files
        self.max_size_bytes = max_size_bytes
        self.max_depth = max_depth
        self.timeout_seconds = timeout_seconds

        self._cancelled = False
        self._cancel_callback: Optional[Callable[[], bool]] = None
        self._progress_callback: Optional[Callable[[int, int, int, str], None]] = None

    def cancel(self) -> None:
        """Signal cancellation of the scan."""
        self._cancelled = True

    def set_cancel_callback(self, cb: Callable[[], bool]) -> None:
        """Register dynamic cancellation check."""
        self._cancel_callback = cb

    def set_progress_callback(self, cb: Callable[[int, int, int, str], None]) -> None:
        """Register progress update hook (files_scanned, dirs_scanned, bytes_scanned, current_path)."""
        self._progress_callback = cb

    def _is_cancelled(self) -> bool:
        if self._cancelled:
            return True
        if self._cancel_callback and self._cancel_callback():
            self._cancelled = True
            return True
        return False

    def scan(self, scan_id: str, project_id: str) -> ProjectScanSummary:
        """Execute full read-only scan and return comprehensive summary."""
        start_time = time.time()

        if not self.root_path.exists():
            return ProjectScanSummary(
                scan_id=scan_id,
                project_id=project_id,
                project_path=self.raw_path,
                status=ProjectScanStatus.ERROR,
                error_message=f"Directory does not exist: {self.raw_path}",
            )

        if not self.root_path.is_dir():
            return ProjectScanSummary(
                scan_id=scan_id,
                project_id=project_id,
                project_path=self.raw_path,
                status=ProjectScanStatus.ERROR,
                error_message=f"Path is not a directory: {self.raw_path}",
            )

        # Check git & ignore files in project root
        is_git_repo = (self.root_path / ".git").exists()
        has_gitignore = (self.root_path / ".gitignore").exists()
        has_rgignore = (self.root_path / ".rgignore").exists()
        has_ignore = (self.root_path / ".ignore").exists()

        # Running accumulators
        total_files = 0
        total_dirs = 0
        total_size_bytes = 0
        artifact_files = 0
        artifact_size_bytes = 0

        # Memory-safe aggregations
        dir_stats_map: dict[str, dict] = {}
        ext_stats_map: dict[str, list[int]] = {}  # ext -> [count, size]
        large_files_heap: list[tuple[int, str, str, bool]] = []  # min-heap of (size, rel_path, ext, is_artifact)
        doc_files: list[DocumentInfo] = []
        skipped_items: list[SkippedItem] = []

        # Directory traversal queue: (Path, relative_path, depth, is_inside_artifact, artifact_cat)
        queue: list[tuple[Path, str, int, bool, Optional[ArtifactCategory]]] = [
            (self.root_path, "", 0, False, None)
        ]
        visited_dirs: set[str] = set()

        last_progress_update = time.time()

        while queue:
            if self._is_cancelled():
                duration_ms = int((time.time() - start_time) * 1000)
                return ProjectScanSummary(
                    scan_id=scan_id,
                    project_id=project_id,
                    project_path=self.raw_path,
                    duration_ms=duration_ms,
                    status=ProjectScanStatus.CANCELLED,
                    is_git_repo=is_git_repo,
                    has_gitignore=has_gitignore,
                    has_rgignore=has_rgignore,
                    has_ignore=has_ignore,
                    error_message="Scan cancelled by user",
                )

            if time.time() - start_time > self.timeout_seconds:
                skipped_items.append(
                    SkippedItem(
                        path=self.raw_path,
                        reason="timeout_limit",
                        details=f"Scan exceeded timeout limit of {self.timeout_seconds}s",
                    )
                )
                break

            current_dir, rel_dir, depth, parent_is_artifact, parent_artifact_cat = queue.pop()
            total_dirs += 1

            if depth > self.max_depth:
                skipped_items.append(
                    SkippedItem(
                        path=rel_dir or ".",
                        reason="depth_limit",
                        details=f"Depth {depth} exceeded max depth limit {self.max_depth}",
                    )
                )
                continue

            # Prevent cyclic directory traversals
            try:
                current_real = str(current_dir.resolve())
                if current_real in visited_dirs:
                    skipped_items.append(
                        SkippedItem(
                            path=rel_dir or ".",
                            reason="cyclic_directory",
                            details="Directory already visited; skipping cyclic recursion",
                        )
                    )
                    continue
                visited_dirs.add(current_real)
            except (OSError, PermissionError):
                pass

            # Periodic progress reporting
            now = time.time()
            if now - last_progress_update >= 0.2:
                if self._progress_callback:
                    self._progress_callback(total_files, total_dirs, total_size_bytes, rel_dir or ".")
                last_progress_update = now

            # Directory entry scanning
            try:
                with os.scandir(current_dir) as entries:
                    dir_file_count = 0
                    dir_size_bytes = 0

                    for entry in entries:
                        if self._is_cancelled():
                            break

                        entry_name = entry.name
                        # Skip .git directory internal contents to avoid bloat, but count presence
                        if entry_name == ".git":
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    continue
                            except (OSError, PermissionError):
                                continue

                        entry_path = Path(entry.path)
                        rel_path = f"{rel_dir}/{entry_name}" if rel_dir else entry_name

                        # Check for symlink, Windows junction, or reparse point
                        is_link, link_type = is_reparse_point_or_link(entry)
                        if is_link:
                            try:
                                resolved = entry_path.resolve()
                                try:
                                    resolved.relative_to(self.root_path)
                                    # Inside project root: skip recursion for safety
                                    skipped_items.append(
                                        SkippedItem(
                                            path=rel_path,
                                            reason="junction_skip" if link_type == "junction" else "symlink_skip",
                                            details=f"{link_type.capitalize()} traversal skipped for recursion safety",
                                        )
                                    )
                                except ValueError:
                                    # Escapes project root
                                    skipped_items.append(
                                        SkippedItem(
                                            path=rel_path,
                                            reason="junction_escape" if link_type == "junction" else "symlink_escape",
                                            details=f"{link_type.capitalize()} points outside project root: {resolved}",
                                        )
                                    )
                            except (OSError, PermissionError) as e:
                                skipped_items.append(
                                    SkippedItem(
                                        path=rel_path,
                                        reason="broken_link",
                                        details=f"Failed to resolve {link_type}: {e}",
                                    )
                                )
                            # Do not recurse into links/junctions
                            continue

                        # Directory handling
                        try:
                            is_dir = entry.is_dir(follow_symlinks=False)
                        except (OSError, PermissionError) as e:
                            skipped_items.append(
                                SkippedItem(path=rel_path, reason="permission_denied", details=str(e))
                            )
                            continue

                        if is_dir:
                            # Check if this directory is an artifact candidate
                            lower_name = entry_name.lower()
                            dir_is_artifact = parent_is_artifact
                            dir_artifact_cat = parent_artifact_cat

                            if lower_name in KNOWN_ARTIFACT_NAMES:
                                dir_is_artifact = True
                                dir_artifact_cat = KNOWN_ARTIFACT_NAMES[lower_name]

                            queue.append(
                                (entry_path, rel_path, depth + 1, dir_is_artifact, dir_artifact_cat)
                            )
                            continue

                        # File handling
                        try:
                            stat_res = entry.stat(follow_symlinks=False)
                            file_size = stat_res.st_size
                        except (OSError, PermissionError) as e:
                            skipped_items.append(
                                SkippedItem(path=rel_path, reason="permission_denied", details=str(e))
                            )
                            continue

                        total_files += 1
                        total_size_bytes += file_size
                        dir_file_count += 1
                        dir_size_bytes += file_size

                        if parent_is_artifact:
                            artifact_files += 1
                            artifact_size_bytes += file_size

                        # Extension stats
                        ext = entry_path.suffix.lower() or "(no_ext)"
                        if ext not in ext_stats_map:
                            ext_stats_map[ext] = [0, 0]
                        ext_stats_map[ext][0] += 1
                        ext_stats_map[ext][1] += file_size

                        # Large files heap (track top 25 largest)
                        if len(large_files_heap) < 25:
                            heapq.heappush(
                                large_files_heap,
                                (file_size, rel_path, ext, parent_is_artifact),
                            )
                        elif file_size > large_files_heap[0][0]:
                            heapq.heappushpop(
                                large_files_heap,
                                (file_size, rel_path, ext, parent_is_artifact),
                            )

                        # Documentation detection
                        if self._is_documentation_candidate(entry_name, rel_path):
                            doc_info = self._analyze_documentation_file(entry_path, rel_path, file_size)
                            if doc_info:
                                doc_files.append(doc_info)

                        if total_files >= self.max_files:
                            skipped_items.append(
                                SkippedItem(
                                    path=self.raw_path,
                                    reason="file_limit",
                                    details=f"Exceeded max file scan limit {self.max_files}",
                                )
                            )
                            break

                    # Record stats for current directory
                    dir_stats_map[rel_dir or "."] = {
                        "file_count": dir_file_count,
                        "size_bytes": dir_size_bytes,
                        "depth": depth,
                        "is_artifact": parent_is_artifact,
                        "artifact_cat": parent_artifact_cat,
                    }

            except (OSError, PermissionError) as e:
                skipped_items.append(
                    SkippedItem(
                        path=rel_dir or ".",
                        reason="permission_denied",
                        details=str(e),
                    )
                )

            if total_files >= self.max_files:
                break

        # Check search ignore comparison
        ignore_comparison = self._evaluate_search_ignores(
            total_files=total_files,
            total_size_bytes=total_size_bytes,
            artifact_files=artifact_files,
            has_gitignore=has_gitignore,
            has_rgignore=has_rgignore,
            has_ignore=has_ignore,
        )

        # Sort and assemble top directories
        top_directories = self._assemble_top_directories(dir_stats_map)

        # Sort and assemble top extensions
        top_extensions = self._assemble_top_extensions(ext_stats_map, total_size_bytes)

        # Assemble large files
        large_files = [
            LargeFileInfo(
                relative_path=item[1],
                size_bytes=item[0],
                extension=item[2],
                is_inside_artifact_dir=item[3],
            )
            for item in sorted(large_files_heap, key=lambda x: x[0], reverse=True)
        ]

        artifact_ratio = (
            (artifact_files / total_files * 100.0) if total_files > 0 else 0.0
        )

        duration_ms = int((time.time() - start_time) * 1000)

        # Final progress update
        if self._progress_callback:
            self._progress_callback(total_files, total_dirs, total_size_bytes, "completed")

        return ProjectScanSummary(
            scan_id=scan_id,
            project_id=project_id,
            project_path=self.raw_path,
            scanned_at=datetime.now(timezone.utc),
            duration_ms=duration_ms,
            total_files=total_files,
            total_dirs=total_dirs,
            total_size_bytes=total_size_bytes,
            artifact_files=artifact_files,
            artifact_size_bytes=artifact_size_bytes,
            artifact_ratio_percent=round(artifact_ratio, 2),
            ignore_comparison=ignore_comparison,
            top_directories=top_directories,
            top_extensions=top_extensions,
            large_files=large_files,
            documentation_files=doc_files,
            skipped_items=skipped_items[:100],
            is_git_repo=is_git_repo,
            has_gitignore=has_gitignore,
            has_rgignore=has_rgignore,
            has_ignore=has_ignore,
            status=ProjectScanStatus.COMPLETED,
        )

    def _is_documentation_candidate(self, filename: str, rel_path: str) -> bool:
        """Check if file should be analyzed as project documentation or agent instruction."""
        low = filename.lower()
        if low in DOC_FILENAMES:
            return True
        if low.endswith(".md") and ("agent" in low or "instruction" in low or "prompt" in low):
            return True
        # Root level or doc level markdown files
        parts = rel_path.replace("\\", "/").split("/")
        if len(parts) <= 2 and low.endswith(".md"):
            return True
        return False

    def _analyze_documentation_file(
        self, file_path: Path, rel_path: str, file_size: int
    ) -> Optional[DocumentInfo]:
        """
        Safely inspect documentation metadata (line count, headings, links)
        without storing full content. Never executes text.
        """
        try:
            line_count = 0
            headings: list[str] = []
            references: set[str] = set()

            # Guard against reading huge text files into memory
            max_read_bytes = min(file_size, 5 * 1024 * 1024)  # 5MB cap

            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                bytes_read = 0
                for line in f:
                    line_count += 1
                    bytes_read += len(line.encode("utf-8", errors="replace"))

                    stripped = line.strip()
                    if stripped.startswith("#"):
                        # Extract heading text
                        h = stripped.lstrip("#").strip()
                        if h and len(headings) < 15:
                            headings.append(h[:100])

                    # Detect markdown links to other docs: [text](path.md)
                    for match in re.findall(r"\[.*?\]\(([\w\-\./]+\.md)\)", stripped, re.IGNORECASE):
                        if match and len(references) < 15:
                            references.add(match)

                    if bytes_read >= max_read_bytes:
                        break

            # Classify doc_type
            low = file_path.name.lower()
            if "agent" in low or "claude" in low or "cursorrules" in low or "instruction" in low:
                doc_type = "agent_instruction"
            elif "status" in low or "handoff" in low or "progress" in low or "changelog" in low:
                doc_type = "status_handoff"
            else:
                doc_type = "general_doc"

            return DocumentInfo(
                relative_path=rel_path.replace("\\", "/"),
                filename=file_path.name,
                size_bytes=file_size,
                line_count=line_count,
                headings_count=len(headings),
                headings_sample=headings,
                detected_references=sorted(list(references)),
                doc_type=doc_type,
            )
        except Exception:
            return None

    def _assemble_top_directories(self, dir_stats_map: dict[str, dict]) -> list[DirectoryStat]:
        """Sort and summarize top directory statistics."""
        stats_list: list[DirectoryStat] = []
        for path_str, data in dir_stats_map.items():
            norm_rel = path_str.replace("\\", "/")
            stats_list.append(
                DirectoryStat(
                    relative_path=norm_rel or "(root)",
                    file_count=data["file_count"],
                    total_size_bytes=data["size_bytes"],
                    depth=data["depth"],
                    is_artifact_candidate=data["is_artifact"],
                    artifact_category=data["artifact_cat"],
                )
            )

        # Sort primarily by size and file count
        stats_list.sort(key=lambda x: (x.total_size_bytes, x.file_count), reverse=True)
        return stats_list[:50]

    def _assemble_top_extensions(
        self, ext_stats_map: dict[str, list[int]], total_size_bytes: int
    ) -> list[ExtensionStat]:
        """Summarize extension breakdown sorted by file count and size."""
        ext_list: list[ExtensionStat] = []
        for ext, (cnt, sz) in ext_stats_map.items():
            pct = (sz / total_size_bytes * 100.0) if total_size_bytes > 0 else 0.0
            ext_list.append(
                ExtensionStat(
                    extension=ext,
                    file_count=cnt,
                    total_size_bytes=sz,
                    percentage_size=round(pct, 2),
                )
            )

        ext_list.sort(key=lambda x: (x.file_count, x.total_size_bytes), reverse=True)
        return ext_list[:30]

    def _evaluate_search_ignores(
        self,
        total_files: int,
        total_size_bytes: int,
        artifact_files: int,
        has_gitignore: bool,
        has_rgignore: bool,
        has_ignore: bool,
    ) -> SearchIgnoreComparison:
        """
        Evaluate search reduction with ripgrep if available,
        or fall back to simulated ignore estimation.
        """
        rg_path = shutil.which("rg")

        if rg_path:
            try:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

                # 1. Get rg version
                ver_res = subprocess.run(
                    [rg_path, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                    creationflags=creationflags,
                )
                rg_version = ver_res.stdout.splitlines()[0] if ver_res.stdout else "ripgrep"

                # 2. Run standard rg --files (with gitignore and rgignore applied)
                res_rg = subprocess.run(
                    [rg_path, "--files"],
                    cwd=str(self.root_path),
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                    creationflags=creationflags,
                )
                rg_file_lines = res_rg.stdout.splitlines() if res_rg.stdout else []
                search_files_rg = len(rg_file_lines)
                output_size_bytes_rg = len(res_rg.stdout.encode("utf-8")) if res_rg.stdout else 0

                # 3. Run rg --files --no-ignore (everything unignored)
                res_no_ignore = subprocess.run(
                    [rg_path, "--files", "--no-ignore"],
                    cwd=str(self.root_path),
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                    creationflags=creationflags,
                )
                no_ignore_lines = res_no_ignore.stdout.splitlines() if res_no_ignore.stdout else []
                search_files_no_ignore = len(no_ignore_lines)
                output_size_bytes_no_ignore = (
                    len(res_no_ignore.stdout.encode("utf-8")) if res_no_ignore.stdout else 0
                )

                reduction_count = max(0, search_files_no_ignore - search_files_rg)
                reduction_pct = (
                    (reduction_count / search_files_no_ignore * 100.0)
                    if search_files_no_ignore > 0
                    else 0.0
                )

                # Clarify comparison conditions and git status in notes
                git_note = ""
                if not (self.root_path / ".git").exists():
                    git_note = " (注: Gitリポジトリ未検出のため、ripgrep実行環境によっては.gitignoreが適用されない場合があります。.rgignoreは常に適用されます)"

                rg_notes = (
                    f"ripgrep実測値 (母集団: 非隠しファイル)。"
                    f"通常検索 (rg --files) と ignore無効時 (rg --files --no-ignore) の比較。"
                    f"削減率分母: ignore無効時検索対象数 ({search_files_no_ignore:,}件)。"
                    f"※本削減率はファイル検索対象数の削減率であり、トークン消費の直接削減率ではありません。{git_note}"
                )

                return SearchIgnoreComparison(
                    search_files_rg=search_files_rg,
                    search_files_no_ignore=search_files_no_ignore,
                    reduction_file_count=reduction_count,
                    reduction_ratio_percent=round(reduction_pct, 1),
                    output_size_bytes_rg=output_size_bytes_rg,
                    output_size_bytes_no_ignore=output_size_bytes_no_ignore,
                    rg_available=True,
                    rg_version=rg_version,
                    comparison_method="ripgrep_exact",
                    denominator_label="ignore無効時検索対象数 (非隠しファイル)",
                    notes=rg_notes,
                )
            except Exception:
                # Ripgrep timeout or invocation error, fall back to simulation
                pass

        # Fallback simulation when rg is not available or timed out
        simulated_unignored = total_files
        simulated_ignored = 0

        # Read ignore patterns if available
        patterns: list[str] = []
        for ign_filename in [".rgignore", ".gitignore", ".ignore"]:
            ign_file = self.root_path / ign_filename
            if ign_file.exists():
                try:
                    with open(ign_file, "r", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            s = line.strip()
                            if s and not s.startswith("#"):
                                patterns.append(s)
                except Exception:
                    pass

        if patterns or has_rgignore or has_gitignore:
            # When ignore files are present and artifacts were detected,
            # estimate that artifact files are filtered out
            simulated_ignored = artifact_files
            search_files_rg = max(0, total_files - simulated_ignored)
            search_files_no_ignore = total_files
        else:
            search_files_rg = total_files
            search_files_no_ignore = total_files

        reduction_count = max(0, search_files_no_ignore - search_files_rg)
        reduction_pct = (
            (reduction_count / search_files_no_ignore * 100.0)
            if search_files_no_ignore > 0
            else 0.0
        )

        sim_notes = (
            "ripgrep未検出 (またはタイムアウト) のため、検出された生成物・キャッシュディレクトリとignore設定に基づく簡易推定値です。"
            "Gitやripgrepの完全な構文解釈・隠しファイル除外とは結果が異なる場合があります。"
            "※本削減率はファイル検索対象数の簡易推定削減率であり、トークン消費の直接削減率ではありません。"
        )

        return SearchIgnoreComparison(
            search_files_rg=search_files_rg,
            search_files_no_ignore=search_files_no_ignore,
            reduction_file_count=reduction_count,
            reduction_ratio_percent=round(reduction_pct, 1),
            output_size_bytes_rg=search_files_rg * 60,
            output_size_bytes_no_ignore=search_files_no_ignore * 60,
            rg_available=False,
            rg_version=None,
            comparison_method="simulated_estimation",
            denominator_label="総ファイル数 (簡易推定・隠しファイル含む)",
            notes=sim_notes,
        )
