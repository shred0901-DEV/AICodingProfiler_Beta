"""Diagnostic rule for detecting redundant or looping command executions without code changes."""

from __future__ import annotations

from typing import Any

from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
)


class RepeatedCommandRule(BaseDiagnosticRule):
    """
    Detects repeated identical command executions where no intervening edits or file changes
    occurred, especially failing commands repeated in a loop.
    Normal retries (1 retry) or tests following edits are safely tolerated.
    """

    rule_id = "RepeatedCommandRule"
    name_ja = "重複コマンド実行・無修正リトライループの検出"
    name_en = "Repeated Command Execution & Unmodified Retries"
    category = "tool"

    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        if not context.tool_events:
            return []

        # Track sequential commands without edits
        repeated_chains: list[dict[str, Any]] = []
        current_cmd: str | None = None
        current_count = 0
        error_count = 0

        for te in context.tool_events:
            tool = te.tool_name.lower()
            cmd = (te.target_summary or "").strip()

            if any(k in tool for k in ("edit_file", "write_file", "patch")):
                # File modification occurred: reset repetition tracking (subsequent test is legitimate)
                if current_count >= 3:
                    repeated_chains.append({
                        "command": current_cmd,
                        "count": current_count,
                        "error_count": error_count,
                    })
                current_cmd = None
                current_count = 0
                error_count = 0
                continue

            if te.tool_name in ("run_command", "bash", "exec_command", "powershell", "cmd"):
                if not cmd:
                    continue

                if cmd == current_cmd:
                    current_count += 1
                    if te.has_error:
                        error_count += 1
                else:
                    if current_count >= 3:
                        repeated_chains.append({
                            "command": current_cmd,
                            "count": current_count,
                            "error_count": error_count,
                        })
                    current_cmd = cmd
                    current_count = 1
                    error_count = 1 if te.has_error else 0

        # Check end of stream
        if current_count >= 3 and current_cmd:
            repeated_chains.append({
                "command": current_cmd,
                "count": current_count,
                "error_count": error_count,
            })

        if not repeated_chains:
            return []

        findings: list[DiagnosticFinding] = []
        worst_chain = max(repeated_chains, key=lambda x: x["count"])
        has_error_loop = any(c["error_count"] >= 2 for c in repeated_chains)

        evidence = {
            "repeated_chains_count": len(repeated_chains),
            "worst_repeated_command": worst_chain["command"][:120],
            "worst_repetition_count": worst_chain["count"],
            "error_occurrences": worst_chain["error_count"],
        }

        severity = DiagnosticSeverity.HIGH if has_error_loop else DiagnosticSeverity.WARNING

        description = (
            f"コードやファイルの編集を挟まずに、同一コマンド（`{worst_chain['command'][:80]}`）が "
            f"{worst_chain['count']} 回連続で実行されています。"
            + ("（エラー発生状態での無修正再試行が含まれます）" if worst_chain["error_count"] >= 2 else "")
        )

        findings.append(
            self.create_finding(
                context=context,
                severity=severity,
                confidence=DiagnosticConfidence.CONFIRMED,
                title="ファイル修正なしでの重複コマンド実行・リトライループ",
                description=description,
                evidence=evidence,
                suggestion=(
                    "エラーの原因コードを修正しないまま同一の検証コマンドを再実行しても結果は変わりません。"
                    "エラーメッセージやスタックトレースを精査し、該当ファイルを修正した上で再テストを実行してください。"
                ),
                caveats=(
                    "非同期ジョブの完了待ちポーリングや、ネットワーク不安定時の計画的リトライは正常な場合があります。"
                ),
                related_tool_info={"command": worst_chain["command"], "repeats": worst_chain["count"]},
                related_events_count=worst_chain["count"],
                sub_key=f"repeated_cmd_{worst_chain['command'][:30]}",
            )
        )

        return findings
