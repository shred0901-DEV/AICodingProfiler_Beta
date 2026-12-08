"""Rule evaluating documentation file sizes and line counts for context efficiency."""

from __future__ import annotations

from src.core.inspector.models import DocumentInfo, InspectorFinding
from src.core.inspector.rules.base import BaseInspectorRule, InspectorContext
from src.core.models import DiagnosticConfidence, DiagnosticSeverity


class LargeDocumentationRule(BaseInspectorRule):
    """
    Evaluates documentation and AI instruction file lengths.
    Flags monolithic documents that may contribute to context bloat upon repeated reading.
    """

    rule_id = "LargeDocumentationRule"
    name_ja = "長大ドキュメント・開発指示書診断"
    name_en = "Large Documentation & Instruction Files"
    category = "documentation"

    def evaluate(self, context: InspectorContext) -> list[InspectorFinding]:
        findings: list[InspectorFinding] = []
        summary = context.summary

        large_docs: list[DocumentInfo] = []
        for doc in summary.documentation_files:
            # Threshold: >= 1,000 lines or >= 80 KB
            if doc.line_count >= 1_000 or doc.size_bytes >= 80 * 1024:
                large_docs.append(doc)

        if not large_docs:
            return findings

        for doc in large_docs:
            kb = round(doc.size_bytes / 1024, 1)
            is_very_large = doc.line_count >= 2_000 or doc.size_bytes >= 200 * 1024
            severity = DiagnosticSeverity.WARNING if not is_very_large else DiagnosticSeverity.HIGH

            findings.append(
                self.create_finding(
                    context=context,
                    severity=severity,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title=f"長大な開発文書を検出: {doc.filename} ({doc.line_count:,}行 / {kb} KB)",
                    description=(
                        f"`{doc.relative_path}` は {doc.line_count:,} 行 (約 {kb} KB, 見出し {doc.headings_count} 個) の"
                        "大規模なドキュメントです。AIエージェントがこのファイルを全文読み込む（`read_file`）たびに、"
                        f"約 {int(doc.line_count * 12):,} トークン規模のコンテキストが1回のツール呼出で消費されます。"
                    ),
                    evidence={
                        "relative_path": doc.relative_path,
                        "filename": doc.filename,
                        "line_count": doc.line_count,
                        "size_bytes": doc.size_bytes,
                        "headings_count": doc.headings_count,
                        "headings_sample": doc.headings_sample[:5],
                        "detected_references": doc.detected_references[:5],
                        "doc_type": doc.doc_type,
                    },
                    current_state=f"{doc.relative_path}: {doc.line_count:,} 行 / {kb} KB",
                    suggestion=(
                        "1. 目次・索引（Table of Contents）を先頭に設け、エージェントが特定セクションのみを "
                        "`StartLine` / `EndLine` で部分読み込みできるように構造化することを検討してください。\n"
                        "2. 過去の作業履歴や完了したフェーズの記録は `docs/archive/` など別ファイルへ分割退避し、"
                        "主文書を現在進行形の最新ステータスに絞ることを推奨します。"
                    ),
                    caveats=(
                        "【注意】文書が長大であること自体が無駄や誤りであることを意味するわけではありません。"
                        "詳細な仕様記述や設計判断の根拠は開発の整合性に不可欠です。"
                        "内容を安易に削除・要約して失わせるのではなく、索引化やファイル分割による参照性の向上を図ってください。"
                        "また、本ツールは静的メタデータのみを検査しており、文書内容の矛盾や新旧判定は行っていません。"
                    ),
                    related_log_rule_id="RepeatedFileReadRule",
                    key=f"large_doc_{doc.relative_path}",
                )
            )

        return findings
