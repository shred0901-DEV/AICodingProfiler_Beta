"""Rule identifying generated artifacts, build caches, and test asset distributions."""

from __future__ import annotations

from src.core.inspector.models import ArtifactCategory, InspectorFinding
from src.core.inspector.rules.base import BaseInspectorRule, InspectorContext
from src.core.models import DiagnosticConfidence, DiagnosticSeverity


class GeneratedArtifactsRule(BaseInspectorRule):
    """
    Analyzes generated artifacts, dependency trees, and build output distributions.
    Provides clear distinction between reproducible caches and essential verification assets.
    """

    rule_id = "GeneratedArtifactsRule"
    name_ja = "生成物・ビルド成果物・キャッシュ混在診断"
    name_en = "Generated Artifacts & Build Output Distribution"
    category = "artifacts"

    def evaluate(self, context: InspectorContext) -> list[InspectorFinding]:
        findings: list[InspectorFinding] = []
        summary = context.summary

        # Group artifact directories by category
        cat_counts: dict[str, int] = {}
        cat_sizes: dict[str, int] = {}
        large_artifact_dirs: list[str] = []

        for d in summary.top_directories:
            if d.is_artifact_candidate:
                cat_name = d.artifact_category.value if d.artifact_category else "OTHER"
                cat_counts[cat_name] = cat_counts.get(cat_name, 0) + d.file_count
                cat_sizes[cat_name] = cat_sizes.get(cat_name, 0) + d.total_size_bytes

                if d.file_count >= 500 or d.total_size_bytes >= 50 * 1024 * 1024:
                    mb = round(d.total_size_bytes / (1024 * 1024), 1)
                    large_artifact_dirs.append(f"{d.relative_path} ({d.file_count:,} files, {mb} MB)")

        if not large_artifact_dirs and summary.artifact_files < 100:
            return findings

        # Formulate finding based on severity
        is_high = summary.artifact_files >= 2_000 or summary.artifact_size_bytes >= 200 * 1024 * 1024
        severity = DiagnosticSeverity.HIGH if is_high else DiagnosticSeverity.WARNING

        total_mb = round(summary.artifact_size_bytes / (1024 * 1024), 1)
        findings.append(
            self.create_finding(
                context=context,
                severity=severity,
                confidence=DiagnosticConfidence.CONFIRMED,
                title="大量の生成物・キャッシュ・ビルド成果物が存在",
                description=(
                    f"プロジェクト配下に合計 {summary.artifact_files:,} 件 (約 {total_mb} MB) の"
                    "生成物・キャッシュ・依存関係ファイルが存在します。"
                    f"主な集中箇所: {', '.join(large_artifact_dirs[:3])}"
                    + (f" ほか計 {len(large_artifact_dirs)} ディレクトリ" if len(large_artifact_dirs) > 3 else "")
                    + "。これらがAIエージェントの走査対象に含まれると、トークン消費や検索タイムアウトの原因となります。"
                ),
                evidence={
                    "artifact_files": summary.artifact_files,
                    "artifact_size_bytes": summary.artifact_size_bytes,
                    "artifact_ratio_percent": summary.artifact_ratio_percent,
                    "categories_breakdown": {
                        k: {"files": cat_counts[k], "size_bytes": cat_sizes[k]}
                        for k in cat_counts
                    },
                    "concentrated_dirs": large_artifact_dirs[:5],
                },
                current_state=(
                    f"全ファイル中 {summary.artifact_ratio_percent}% が生成物・キャッシュ候補 "
                    f"({summary.artifact_files:,} / {summary.total_files:,} 件)"
                ),
                suggestion=(
                    "1. 成果物ディレクトリが `.rgignore` や `.gitignore` で除外されていることを確認してください。\n"
                    "2. AIエージェントにプロンプトで指示する際、`rg --files src/` のように探索スコープをソースツリーに限定することを推奨します。\n"
                    "3. 一時的なビルド中間ファイル（`obj/`, `bin/`, `__pycache__/`）は定期的にクリーンアップ可能です。"
                ),
                caveats=(
                    "【重要】ディレクトリ名だけで不要なファイルと即断して削除しないでください。"
                    "特に `artifacts/` やテストログには、後から再生成できないベンチマーク実測証拠、"
                    "シミュレーション記録、検証データが含まれている場合があります。"
                    "削除ではなく「AIの検索除外設定」による分離を最優先に検討してください。"
                ),
                related_log_rule_id="BroadFileSearchRule",
                key="artifacts_distribution",
            )
        )

        return findings
