"""Rule evaluating .gitignore and .rgignore coverage and ripgrep search efficiency."""

from __future__ import annotations

from typing import Any

from src.core.inspector.models import InspectorFinding
from src.core.inspector.rules.base import BaseInspectorRule, InspectorContext
from src.core.models import DiagnosticConfidence, DiagnosticSeverity


class SearchIgnoreCoverageRule(BaseInspectorRule):
    """
    Evaluates whether search ignore configuration (.rgignore / .gitignore)
    adequately protects AI coding agents from scanning massive build artifacts and caches.
    """

    rule_id = "SearchIgnoreCoverageRule"
    name_ja = "検索除外設定 (ignore) カバレッジ診断"
    name_en = "Search Ignore (.rgignore/.gitignore) Coverage"
    category = "search_ignore"

    def evaluate(self, context: InspectorContext) -> list[InspectorFinding]:
        findings: list[InspectorFinding] = []
        summary = context.summary
        cmp = summary.ignore_comparison

        has_rgignore = summary.has_rgignore
        has_gitignore = summary.has_gitignore
        artifact_files = summary.artifact_files
        artifact_bytes = summary.artifact_size_bytes
        total_files = summary.total_files

        # 1. Critical: .rgignore is missing while massive artifacts/cache directories exist
        if not has_rgignore and (artifact_files >= 500 or artifact_bytes >= 50 * 1024 * 1024):
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.HIGH,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="検索除外設定 (.rgignore) の不足による大量ファイル走査リスク",
                    description=(
                        f"プロジェクト内に {artifact_files:,} 件 (約 {round(artifact_bytes / (1024*1024), 1)} MB) の"
                        "生成物・キャッシュ・依存関係ディレクトリが検出されましたが、.rgignore が存在しません。"
                        "AIエージェントが `rg --files` 等を実行した際に大量の生成物を走査し、"
                        "出力の切り詰めやコンテキスト消費を招くリスクが極めて高い状態です。"
                    ),
                    evidence={
                        "has_rgignore": False,
                        "has_gitignore": has_gitignore,
                        "artifact_files": artifact_files,
                        "artifact_bytes": artifact_bytes,
                        "total_files": total_files,
                        "search_files_rg": cmp.search_files_rg,
                        "search_files_no_ignore": cmp.search_files_no_ignore,
                        "reduction_ratio_percent": cmp.reduction_ratio_percent,
                    },
                    current_state=(
                        f".rgignore 未設定 (通常検索対象: 約 {cmp.search_files_rg:,} ファイル、"
                        f"生成物混在: {artifact_files:,} 件)"
                    ),
                    suggestion=(
                        "プロジェクトルートに `.rgignore` を作成し、`artifacts/`, `node_modules/`, "
                        "`.cache/`, `dist/`, `build/`, `bin/`, `obj/` などの生成物ディレクトリを除外指定してください。"
                    ),
                    caveats=(
                        "生成物・検証データを削除する必要はありません。あくまでAIエージェントのテキスト検索 "
                        "(`rg --files`, `find`) の対象からのみ除外することを推奨します。"
                        "テスト実行スクリプトやビルドツールが直接指定してアクセスする動作には影響しません。"
                    ),
                    related_log_rule_id="BroadFileSearchRule",
                    key="missing_rgignore_high",
                )
            )
        # 2. Moderate: .rgignore is missing with moderate artifacts or no gitignore in git repo
        elif not has_rgignore and artifact_files >= 30:
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="生成物・キャッシュ除外用の .rgignore 設定を推奨",
                    description=(
                        f"プロジェクト内に {artifact_files:,} 件の生成物・キャッシュが検出されました。"
                        "ripgrepは .gitignore を参照しますが、Gitで追跡したい成果物や検証ログがある場合は "
                        "専用の `.rgignore` を設けることで、Git追跡を維持しながらAIの検索対象から安全に除外できます。"
                    ),
                    evidence={
                        "has_rgignore": False,
                        "has_gitignore": has_gitignore,
                        "artifact_files": artifact_files,
                        "artifact_bytes": artifact_bytes,
                        "total_files": total_files,
                    },
                    current_state=f".rgignore 未設定 (生成物候補: {artifact_files:,} 件)",
                    suggestion=(
                        "`.rgignore` を追加し、AIの探索に不要なログやキャッシュフォルダを明示的に除外してください。"
                    ),
                    caveats=(
                        "ビルド定義やソースコードを誤って除外しないよう、パターン指定には注意してください。"
                    ),
                    related_log_rule_id="BroadFileSearchRule",
                    key="missing_rgignore_warning",
                )
            )

        # 3. Warning: Neither .gitignore nor .rgignore in a repository with substantial files
        if not has_gitignore and not has_rgignore and total_files >= 50:
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="検索除外ファイル (.gitignore / .rgignore) が未設定",
                    description=(
                        "プロジェクトルートに `.gitignore` も `.rgignore` も見つかりません。"
                        "すべてのファイルがAIエージェントの全探索対象となるため、一時ファイルやビルド生成物が"
                        "検索結果に混入しやすくなります。"
                    ),
                    evidence={
                        "has_gitignore": False,
                        "has_rgignore": False,
                        "total_files": total_files,
                    },
                    current_state="除外ファイル未作成",
                    suggestion="標準的な `.gitignore` および `.rgignore` を配置することを推奨します。",
                    caveats="プロジェクトの種類（Python, Node, Rust, C#等）に応じた除外設定を選定してください。",
                    related_log_rule_id="BroadFileSearchRule",
                    key="no_ignore_files",
                )
            )

        # 4. Confirmation: .rgignore is present and successfully reducing search surface
        if has_rgignore and cmp.reduction_ratio_percent >= 30.0:
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.INFO,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="検索除外設定 (.rgignore) による探索対象の削減が有効",
                    description=(
                        f".rgignore により、検索対象ファイルが {cmp.search_files_no_ignore:,} 件から "
                        f"{cmp.search_files_rg:,} 件へと {cmp.reduction_ratio_percent}% 削減されています。"
                        "AIエージェントの無駄なファイル探索を効果的に防いでいます。"
                    ),
                    evidence={
                        "has_rgignore": True,
                        "search_files_rg": cmp.search_files_rg,
                        "search_files_no_ignore": cmp.search_files_no_ignore,
                        "reduction_ratio_percent": cmp.reduction_ratio_percent,
                        "reduction_file_count": cmp.reduction_file_count,
                    },
                    current_state=f"検索対象削減率: {cmp.reduction_ratio_percent}%",
                    suggestion="現在の `.rgignore` 設定を継続して維持してください。",
                    caveats=(
                        "※注意: この削減率はファイル検索件数の削減率であり、トークン消費削減率と完全に等しいわけではありません。"
                    ),
                    related_log_rule_id="BroadFileSearchRule",
                    key="rgignore_effective_info",
                )
            )

        return findings
