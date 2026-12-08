"""Rule evaluating deep directory nesting and potential recursive traversal traps."""

from __future__ import annotations

from src.core.inspector.models import InspectorFinding
from src.core.inspector.rules.base import BaseInspectorRule, InspectorContext
from src.core.models import DiagnosticConfidence, DiagnosticSeverity


class DeepDirectoryRule(BaseInspectorRule):
    """
    Evaluates directory nesting levels.
    Deep directory trees (depth >= 8) increase file traversal overhead
    and can cause recursive command timeouts.
    """

    rule_id = "DeepDirectoryRule"
    name_ja = "深層ネストディレクトリ構造診断"
    name_en = "Deeply Nested Directory Structure"
    category = "structure"

    def evaluate(self, context: InspectorContext) -> list[InspectorFinding]:
        findings: list[InspectorFinding] = []
        summary = context.summary

        deep_dirs: list[tuple[str, int, int]] = []  # (rel_path, depth, file_count)

        for d in summary.top_directories:
            if d.depth >= 8:
                deep_dirs.append((d.relative_path, d.depth, d.file_count))

        if not deep_dirs:
            return findings

        deep_dirs.sort(key=lambda x: x[1], reverse=True)
        max_depth = deep_dirs[0][1]
        sample_paths = [f"`{item[0]}` (深さ: {item[1]})" for item in deep_dirs[:3]]

        severity = DiagnosticSeverity.WARNING if max_depth >= 10 else DiagnosticSeverity.INFO

        findings.append(
            self.create_finding(
                context=context,
                severity=severity,
                confidence=DiagnosticConfidence.CONFIRMED,
                title=f"深層ネストディレクトリを検出 (最大階層: {max_depth})",
                description=(
                    f"階層の深さが8以上のディレクトリが {len(deep_dirs)} 箇所検出されました。"
                    f"例: {', '.join(sample_paths)}。"
                    "深い階層の探索は、ファイル列挙コマンド (`find`, `dir /s`, `rg --files`) の処理時間を増大させ、"
                    "エージェントの探索ループを長引かせる要因になります。"
                ),
                evidence={
                    "max_depth": max_depth,
                    "deep_dirs_count": len(deep_dirs),
                    "sample_deep_dirs": [
                        {"path": item[0], "depth": item[1], "file_count": item[2]}
                        for item in deep_dirs[:5]
                    ],
                },
                current_state=f"最大ディレクトリ深度: {max_depth} 階層 ({len(deep_dirs)} 箇所)",
                suggestion=(
                    "1. パッケージやネストが深い中間生成物・キャッシュがある場合は、`.rgignore` に追加して探索から除外してください。\n"
                    "2. AIエージェントにコマンドを実行させる際は `--max-depth` や特定ディレクトリ指定を指示することを推奨します。"
                ),
                caveats=(
                    "Java/Kotlin のパッケージ構造やフレームワークの仕様により、深いディレクトリ階層が"
                    "正当に設計されている場合もあります。構造自体の変更が難しい場合は検索除外による対処を優先してください。"
                ),
                related_log_rule_id="BroadFileSearchRule",
                key="deep_directory_nesting",
            )
        )

        return findings
