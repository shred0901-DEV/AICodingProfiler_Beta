"""Rule linking Project Inspector structural findings with historical session log diagnostics."""

from __future__ import annotations

from src.core.inspector.models import InspectorFinding
from src.core.inspector.rules.base import BaseInspectorRule, InspectorContext
from src.core.models import DiagnosticConfidence, DiagnosticSeverity


class ProjectScanScopeRule(BaseInspectorRule):
    """
    Correlates static project structure (large docs, unignored artifacts, file counts)
    with empirical session log diagnostics (BroadFileSearch, RepeatedFileRead, TruncatedOutput, ContextBloat).
    """

    rule_id = "ProjectScanScopeRule"
    name_ja = "セッションログ非効率診断との相関分析"
    name_en = "Session Log Diagnostics Scope Correlation"
    category = "log_correlation"

    def evaluate(self, context: InspectorContext) -> list[InspectorFinding]:
        findings: list[InspectorFinding] = []
        summary = context.summary
        linked_diags = context.linked_log_diagnostics
        session_count = context.session_count

        if not linked_diags:
            if session_count > 0:
                findings.append(
                    self.create_finding(
                        context=context,
                        severity=DiagnosticSeverity.INFO,
                        confidence=DiagnosticConfidence.CONFIRMED,
                        title="ログ診断との相関: 顕著な非効率所見は未検出",
                        description=(
                            f"本プロジェクトに関連付けられた {session_count} 件のセッションログにおいて、"
                            "重大な非効率パターン（広範囲探索や重複読み込み等）は検出されていません。"
                            "プロジェクト構造とエージェントの探索挙動はおおむね整合しています。"
                        ),
                        evidence={"session_count": session_count, "log_diagnostics_count": 0},
                        current_state=f"関連セッション {session_count} 件 (非効率所見: 0件)",
                        suggestion="現在の良好なプロジェクト構造と探索プラクティスを維持してください。",
                        caveats="今後のセッションで新たなログが記録された場合、自動的に再評価されます。",
                        key="log_clean_correlation",
                    )
                )
            return findings

        # Group linked diagnostics by rule_id
        diag_groups: dict[str, list] = {}
        for d in linked_diags:
            diag_groups.setdefault(d.rule_id, []).append(d)

        # 1. BroadFileSearchRule correlation
        if "BroadFileSearchRule" in diag_groups:
            count = len(diag_groups["BroadFileSearchRule"])
            has_unignored_artifacts = summary.artifact_files >= 100 or not summary.has_rgignore
            severity = DiagnosticSeverity.HIGH if has_unignored_artifacts else DiagnosticSeverity.WARNING

            findings.append(
                self.create_finding(
                    context=context,
                    severity=severity,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title=f"広範囲探索ログとプロジェクト構造の相関を確認 ({count}件の所見)",
                    description=(
                        f"このプロジェクトでは、過去のセッションログにおいて {count} 回の広範囲ファイル探索"
                        "（`BroadFileSearchRule`: `rg --files`, `Get-ChildItem -Recurse` 等）が記録されています。"
                        + (
                            f" プロジェクト内には {summary.artifact_files:,} 件の生成物・キャッシュが存在しており、"
                            "これらが探索対象に含まれていたことが探索非効率の直接要因と考えられます。"
                            if has_unignored_artifacts
                            else " 探索スコープの限定や除外設定により、今後のファイル走査を効率化できます。"
                        )
                    ),
                    evidence={
                        "broad_search_count": count,
                        "artifact_files": summary.artifact_files,
                        "has_rgignore": summary.has_rgignore,
                        "search_files_rg": summary.ignore_comparison.search_files_rg,
                        "sample_sessions": [d.raw_session_id for d in diag_groups["BroadFileSearchRule"][:3]],
                    },
                    current_state=(
                        f"ログ上の広範囲探索: {count} 件 / "
                        f"プロジェクト生成物: {summary.artifact_files:,} 件 (.rgignore: {'あり' if summary.has_rgignore else 'なし'})"
                    ),
                    suggestion=(
                        "`.rgignore` で生成物ディレクトリを除外し、エージェントに対しても "
                        "`rg --files src/` のようにサブディレクトリを指定した探索を促してください。"
                    ),
                    caveats=(
                        "ログ上の全ファイル検索が、初回セットアップ時の一括把握として意図的に行われたケースも考えられます。"
                        "直近の通常作業セッションでの発生頻度を確認してください。"
                    ),
                    related_log_rule_id="BroadFileSearchRule",
                    key="log_broad_search_correlation",
                )
            )

        # 2. RepeatedFileReadRule correlation
        if "RepeatedFileReadRule" in diag_groups:
            count = len(diag_groups["RepeatedFileReadRule"])
            large_docs = [d for d in summary.documentation_files if d.line_count >= 500]

            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title=f"未変更ファイルの重複読み込みログと文書構造の相関 ({count}件の所見)",
                    description=(
                        f"過去のセッションで同一ファイルの重複全文取得（`RepeatedFileReadRule`）が {count} 回記録されています。"
                        + (
                            f" プロジェクト内には {len(large_docs)} 個の500行以上のドキュメントが存在し、"
                            "これらが繰り返し読み込まれたことでコンテキストの急速な消費を招いていた可能性があります。"
                            if large_docs
                            else " 頻繁に参照される指示書の簡潔化や部分読み込みが有効です。"
                        )
                    ),
                    evidence={
                        "repeated_read_count": count,
                        "large_docs_count": len(large_docs),
                        "large_doc_paths": [d.relative_path for d in large_docs[:3]],
                    },
                    current_state=f"重複読み込み所見: {count} 件 / 500行超文書: {len(large_docs)} 件",
                    suggestion=(
                        "頻繁に読み込まれる開発指示書（AGENTS.md、README等）に目次を設け、"
                        "エージェントに必要な範囲のみを部分取得（行範囲指定）させるか、履歴を分割してください。"
                    ),
                    caveats=(
                        "コンテキスト圧縮後に仕様を再把握するために再度ドキュメントを読み直す挙動は正常な動作です。"
                        "圧縮を挟まない短時間での過剰な再取得を対象として対策してください。"
                    ),
                    related_log_rule_id="RepeatedFileReadRule",
                    key="log_repeated_read_correlation",
                )
            )

        # 3. TruncatedOutputRule correlation
        if "TruncatedOutputRule" in diag_groups:
            count = len(diag_groups["TruncatedOutputRule"])
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.SUSPECTED,
                    title=f"ツール出力切り詰めログとの相関 ({count}件の所見)",
                    description=(
                        f"過去のセッションでツール出力の切り詰め（`TruncatedOutputRule`）が {count} 回発生しています。"
                        "プロジェクト内の大量ファイル列挙や、巨大ログ・ビルド出力の全文表示が切り詰めの主原因となっている可能性があります。"
                    ),
                    evidence={
                        "truncated_output_count": count,
                        "total_files": summary.total_files,
                        "total_size_bytes": summary.total_size_bytes,
                    },
                    current_state=f"出力切り詰め所見: {count} 件 (総ファイル数: {summary.total_files:,})",
                    suggestion=(
                        "コマンド実行時に `--max-count` やパイプ (`head`, `Select-Object -First`) を併用し、"
                        "必要な情報のみをコンパクトに出力させるよう指示してください。"
                    ),
                    caveats="ビルドエラーのスタックトレースなど、長大な出力が不可避なケースもあります。",
                    related_log_rule_id="TruncatedOutputRule",
                    key="log_truncated_output_correlation",
                )
            )

        return findings
