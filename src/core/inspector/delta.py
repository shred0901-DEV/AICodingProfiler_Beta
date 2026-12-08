"""Delta comparison engine for Project Inspector snapshots."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional


def safe_div_percent(after_val: float | int | None, before_val: float | int | None) -> Optional[float]:
    """Calculate percentage change: (after - before) / before * 100. Returns None if before is 0 or None."""
    if before_val is None or after_val is None or before_val == 0:
        return None
    return round(((after_val - before_val) / abs(before_val)) * 100.0, 2)


def calc_metric_diff(
    before_val: float | int | None,
    after_val: float | int | None,
    is_ratio_points: bool = False,
) -> dict[str, Any]:
    """Calculate absolute delta and percentage/points change safely."""
    b = 0 if before_val is None else before_val
    a = 0 if after_val is None else after_val
    delta = a - b

    if is_ratio_points:
        points_diff = round(a - b, 2)
        return {
            "before": round(b, 2) if isinstance(b, float) else b,
            "after": round(a, 2) if isinstance(a, float) else a,
            "delta": points_diff,
            "points_diff": points_diff,
            "change_percent": None,
            "is_ratio_points": True,
        }

    pct = safe_div_percent(a, b)
    return {
        "before": b,
        "after": a,
        "delta": round(delta, 2) if isinstance(delta, float) else delta,
        "points_diff": None,
        "change_percent": pct,
        "is_ratio_points": False,
    }


class DeltaComparisonEngine:
    """Evaluates and compares two project inspection scan snapshots."""

    @classmethod
    def compare_scans(
        cls,
        before_scan: dict[str, Any],
        after_scan: dict[str, Any],
        before_findings: Optional[list[dict[str, Any]]] = None,
        after_findings: Optional[list[dict[str, Any]]] = None,
        improvements: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """
        Compare two snapshots and return comprehensive structural delta metrics,
        findings changes, comparability warnings, and key highlights.
        """
        if not before_scan or not after_scan:
            raise ValueError("Both before_scan and after_scan are required")

        before_proj = before_scan.get("project_id")
        after_proj = after_scan.get("project_id")
        if before_proj != after_proj:
            raise ValueError(
                f"Cannot compare scans from different projects: '{before_proj}' vs '{after_proj}'"
            )

        before_id = before_scan.get("scan_id")
        after_id = after_scan.get("scan_id")
        is_same_scan = (before_id == after_id)

        # 1. Timestamps and Order check
        before_time_str = before_scan.get("scanned_at", "")
        after_time_str = after_scan.get("scanned_at", "")
        is_time_inverted = False
        try:
            b_dt = datetime.fromisoformat(before_time_str.replace("Z", "+00:00"))
            a_dt = datetime.fromisoformat(after_time_str.replace("Z", "+00:00"))
            if a_dt < b_dt:
                is_time_inverted = True
        except Exception:
            pass

        # 2. Comparability Evaluation
        before_method = before_scan.get("comparison_method", "ripgrep_exact")
        after_method = after_scan.get("comparison_method", "ripgrep_exact")
        before_rg = bool(before_scan.get("rg_available"))
        after_rg = bool(after_scan.get("rg_available"))
        before_rg_ver = before_scan.get("rg_version")
        after_rg_ver = after_scan.get("rg_version")

        comparability_warnings: list[dict[str, str]] = []
        comparability_level = "EXACT_COMPARABLE"

        if is_same_scan:
            comparability_warnings.append({
                "type": "IDENTICAL_SNAPSHOTS",
                "message_ja": "同一のスナップショット同士を比較しています。差分はゼロになります。",
                "message_en": "Comparing identical snapshot to itself. Delta is zero.",
            })

        if is_time_inverted:
            comparability_warnings.append({
                "type": "TIME_INVERTED",
                "message_ja": "比較元(Before)の日時が比較先(After)よりも新しい日時です。改善前後の時系列が逆転しています。",
                "message_en": "Before timestamp is newer than After timestamp. Chronological order is inverted.",
            })

        if before_rg != after_rg:
            comparability_level = "INCOMPATIBLE_METHODS"
            comparability_warnings.append({
                "type": "METHOD_MISMATCH",
                "message_ja": f"測定方式が異なります（Before: {'ripgrep実測' if before_rg else '簡易推定'} / After: {'ripgrep実測' if after_rg else '簡易推定'}）。計測ツールの違いが含まれるため純粋な改善効果として比較できません。",
                "message_en": f"Measurement method mismatch (Before: {'rg_exact' if before_rg else 'simulated'} / After: {'rg_exact' if after_rg else 'simulated'}). Simple delta may not reflect real structural change.",
            })
        elif not before_rg and not after_rg:
            comparability_level = "SIMULATED_ESTIMATION"
            comparability_warnings.append({
                "type": "SIMULATED_ONLY",
                "message_ja": "両スナップショットともripgrep未検出時のPython簡易推定値です。高度なignore構文の差異は反映されていない可能性があります。",
                "message_en": "Both snapshots were measured using simulated estimation. Complex ignore rules might differ.",
            })
        elif before_rg_ver and after_rg_ver and before_rg_ver != after_rg_ver:
            comparability_warnings.append({
                "type": "VERSION_DIFF",
                "message_ja": f"ripgrepのバージョンが異なります（Before: {before_rg_ver} / After: {after_rg_ver}）。",
                "message_en": f"ripgrep version differs (Before: {before_rg_ver} / After: {after_rg_ver}).",
            })

        # 3. Core Metrics Comparison
        metrics: dict[str, Any] = {
            # Search & Ignore
            "search_files_rg": calc_metric_diff(
                before_scan.get("search_files_rg"), after_scan.get("search_files_rg")
            ),
            "search_files_no_ignore": calc_metric_diff(
                before_scan.get("search_files_no_ignore"), after_scan.get("search_files_no_ignore")
            ),
            "reduction_file_count": calc_metric_diff(
                before_scan.get("reduction_file_count"), after_scan.get("reduction_file_count")
            ),
            "reduction_ratio_percent": calc_metric_diff(
                before_scan.get("reduction_ratio_percent"), after_scan.get("reduction_ratio_percent"), is_ratio_points=True
            ),
            "output_size_bytes_rg": calc_metric_diff(
                before_scan.get("output_size_bytes_rg"), after_scan.get("output_size_bytes_rg")
            ),
            "output_size_bytes_no_ignore": calc_metric_diff(
                before_scan.get("output_size_bytes_no_ignore"), after_scan.get("output_size_bytes_no_ignore")
            ),
            # General Project Stats
            "total_files": calc_metric_diff(
                before_scan.get("total_files"), after_scan.get("total_files")
            ),
            "total_dirs": calc_metric_diff(
                before_scan.get("total_dirs"), after_scan.get("total_dirs")
            ),
            "total_size_bytes": calc_metric_diff(
                before_scan.get("total_size_bytes"), after_scan.get("total_size_bytes")
            ),
            # Artifacts / Caches
            "artifact_files": calc_metric_diff(
                before_scan.get("artifact_files"), after_scan.get("artifact_files")
            ),
            "artifact_size_bytes": calc_metric_diff(
                before_scan.get("artifact_size_bytes"), after_scan.get("artifact_size_bytes")
            ),
            "artifact_ratio_percent": calc_metric_diff(
                before_scan.get("artifact_ratio_percent"), after_scan.get("artifact_ratio_percent"), is_ratio_points=True
            ),
            # Documentation
            "doc_files_count": calc_metric_diff(
                before_scan.get("doc_files_count"), after_scan.get("doc_files_count")
            ),
            "doc_total_lines": calc_metric_diff(
                before_scan.get("doc_total_lines"), after_scan.get("doc_total_lines")
            ),
            "doc_total_bytes": calc_metric_diff(
                before_scan.get("doc_total_bytes"), after_scan.get("doc_total_bytes")
            ),
            # Diagnostic Findings Counts
            "high_findings_count": calc_metric_diff(
                before_scan.get("high_findings_count"), after_scan.get("high_findings_count")
            ),
            "warning_findings_count": calc_metric_diff(
                before_scan.get("warning_findings_count"), after_scan.get("warning_findings_count")
            ),
            "info_findings_count": calc_metric_diff(
                before_scan.get("info_findings_count"), after_scan.get("info_findings_count")
            ),
            "skipped_count": calc_metric_diff(
                before_scan.get("skipped_count"), after_scan.get("skipped_count")
            ),
        }

        # 4. Directory Breakdown Diff
        before_summary = before_scan.get("summary") or {}
        after_summary = after_scan.get("summary") or {}

        before_dirs = {d["relative_path"]: d for d in before_summary.get("top_directories", []) if "relative_path" in d}
        after_dirs = {d["relative_path"]: d for d in after_summary.get("top_directories", []) if "relative_path" in d}
        all_dir_paths = set(before_dirs.keys()) | set(after_dirs.keys())

        directory_diffs: list[dict[str, Any]] = []
        for path in sorted(all_dir_paths):
            b_dir = before_dirs.get(path)
            a_dir = after_dirs.get(path)
            b_files = b_dir.get("file_count", 0) if b_dir else 0
            a_files = a_dir.get("file_count", 0) if a_dir else 0
            b_size = b_dir.get("total_size_bytes", 0) if b_dir else 0
            a_size = a_dir.get("total_size_bytes", 0) if a_dir else 0
            is_artifact = (a_dir.get("is_artifact_candidate") if a_dir else False) or (b_dir.get("is_artifact_candidate") if b_dir else False)
            category = (a_dir.get("artifact_category") if a_dir else None) or (b_dir.get("artifact_category") if b_dir else None)

            directory_diffs.append({
                "relative_path": path,
                "status": "ADDED" if not b_dir else ("REMOVED" if not a_dir else "MODIFIED"),
                "before_file_count": b_files,
                "after_file_count": a_files,
                "delta_file_count": a_files - b_files,
                "before_size_bytes": b_size,
                "after_size_bytes": a_size,
                "delta_size_bytes": a_size - b_size,
                "is_artifact_candidate": is_artifact,
                "artifact_category": category,
            })

        # Sort directory diffs: most significant reduction / increase first
        directory_diffs.sort(key=lambda d: abs(d["delta_size_bytes"]), reverse=True)

        # 5. Diagnostic Findings Diff
        b_findings = before_findings or []
        a_findings = after_findings or []

        b_map = {f.get("rule_id", ""): f for f in b_findings}
        a_map = {f.get("rule_id", ""): f for f in a_findings}

        resolved_findings: list[dict[str, Any]] = [
            f for rule_id, f in b_map.items() if rule_id not in a_map
        ]
        new_findings: list[dict[str, Any]] = [
            f for rule_id, f in a_map.items() if rule_id not in b_map
        ]
        persisting_findings: list[dict[str, Any]] = [
            f for rule_id, f in a_map.items() if rule_id in b_map
        ]

        # 6. Key Achievements & Summary Synthesis
        highlights: list[dict[str, Any]] = []

        # Search reduction highlight
        search_diff = metrics["search_files_rg"]["delta"]
        if search_diff < 0:
            pct_str = f" ({abs(metrics['search_files_rg']['change_percent']):.1f}%)" if metrics['search_files_rg']['change_percent'] is not None else ""
            highlights.append({
                "type": "IMPROVEMENT",
                "title_ja": f"通常検索対象ファイルを {abs(search_diff):,} 件削減{pct_str}",
                "title_en": f"Reduced searchable files by {abs(search_diff):,}{pct_str}",
                "metric": "search_files_rg",
            })
        elif search_diff > 0:
            highlights.append({
                "type": "INCREASE",
                "title_ja": f"通常検索対象ファイルが {search_diff:,} 件増加",
                "title_en": f"Searchable files increased by {search_diff:,}",
                "metric": "search_files_rg",
            })

        # Exclusion rate points highlight
        reduction_rate_diff = metrics["reduction_ratio_percent"]["points_diff"]
        if reduction_rate_diff > 0:
            highlights.append({
                "type": "IMPROVEMENT",
                "title_ja": f"検索除外率が {reduction_rate_diff:+.1f} pt 向上",
                "title_en": f"Search exclusion rate improved by {reduction_rate_diff:+.1f} pt",
                "metric": "reduction_ratio_percent",
            })

        # Artifacts size highlight
        art_size_diff = metrics["artifact_size_bytes"]["delta"]
        if art_size_diff < 0:
            mb_saved = abs(art_size_diff) / (1024 * 1024)
            highlights.append({
                "type": "IMPROVEMENT",
                "title_ja": f"生成物・キャッシュ容量を {mb_saved:.1f} MB 削減",
                "title_en": f"Reduced artifact size by {mb_saved:.1f} MB",
                "metric": "artifact_size_bytes",
            })

        # Resolved high findings highlight
        if len(resolved_findings) > 0:
            high_resolved = sum(1 for f in resolved_findings if f.get("severity") == "HIGH")
            if high_resolved > 0:
                highlights.append({
                    "type": "IMPROVEMENT",
                    "title_ja": f"HIGH重要度の診断所見を {high_resolved} 件解消",
                    "title_en": f"Resolved {high_resolved} HIGH severity diagnostic findings",
                    "metric": "high_findings_count",
                })
            else:
                highlights.append({
                    "type": "IMPROVEMENT",
                    "title_ja": f"診断所見を {len(resolved_findings)} 件解消",
                    "title_en": f"Resolved {len(resolved_findings)} diagnostic findings",
                    "metric": "findings",
                })

        # New findings warning
        if len(new_findings) > 0:
            high_new = sum(1 for f in new_findings if f.get("severity") == "HIGH")
            highlights.append({
                "type": "REGRESSION" if high_new > 0 else "WARNING",
                "title_ja": f"新しく {len(new_findings)} 件の診断所見を検出 (うちHIGH: {high_new}件)",
                "title_en": f"Detected {len(new_findings)} new findings ({high_new} HIGH)",
                "metric": "findings",
            })

        # 7. Disclaimers & Notes
        disclaimers = [
            {
                "id": "token_search_distinction",
                "text_ja": "【重要】検索対象ファイル数の削減率は、ファイル一覧取得時の探索負荷の削減率であり、AIエージェントのトークン消費の直接削減率ではありません。",
                "text_en": "[IMPORTANT] Search file reduction rate measures workspace indexing efficiency, NOT direct LLM token savings.",
            },
            {
                "id": "file_churn_influence",
                "text_ja": "数値変化には、ignore設定の追加だけでなく、ファイルの追加・削除、生成物のクリーンアップ、Gitコミット状態の変化が含まれます。",
                "text_en": "Metric changes reflect not only ignore rules, but also file additions/deletions, artifact cleanup, and git branch states.",
            },
        ]

        # 8. Filter improvements implemented between before and after
        matched_improvements: list[dict[str, Any]] = []
        if improvements:
            for imp in improvements:
                imp_time_str = imp.get("implemented_at", "")
                # If we have valid timestamps and order, associate improvements in range
                if not is_time_inverted and before_time_str and after_time_str:
                    try:
                        i_dt = datetime.fromisoformat(imp_time_str.replace("Z", "+00:00"))
                        if b_dt <= i_dt <= a_dt:
                            matched_improvements.append(imp)
                            continue
                    except Exception:
                        pass
                matched_improvements.append(imp)

        return {
            "project_id": before_proj,
            "before_scan": {
                "scan_id": before_id,
                "scanned_at": before_time_str,
                "comparison_method": before_method,
                "rg_available": before_rg,
                "rg_version": before_rg_ver,
            },
            "after_scan": {
                "scan_id": after_id,
                "scanned_at": after_time_str,
                "comparison_method": after_method,
                "rg_available": after_rg,
                "rg_version": after_rg_ver,
            },
            "comparability_level": comparability_level,
            "comparability_warnings": comparability_warnings,
            "is_time_inverted": is_time_inverted,
            "is_same_scan": is_same_scan,
            "metrics": metrics,
            "directory_diffs": directory_diffs[:20],  # top 20 significant changes
            "findings_diff": {
                "resolved": resolved_findings,
                "new": new_findings,
                "persisting": persisting_findings,
                "resolved_count": len(resolved_findings),
                "new_count": len(new_findings),
                "persisting_count": len(persisting_findings),
            },
            "highlights": highlights,
            "improvements": matched_improvements,
            "disclaimers": disclaimers,
        }
