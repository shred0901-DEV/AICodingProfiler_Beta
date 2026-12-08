"""Diagnostic rule for detecting tool output truncation and post-truncation retries."""

from __future__ import annotations

from typing import Any

from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
)


class TruncatedOutputRule(BaseDiagnosticRule):
    """
    Detects when tool command output exceeds host limits and gets truncated,
    wasting tokens and potentially leading to blind re-executions.
    Distinguishes confirmed truncation flags from suspected length thresholds.
    """

    rule_id = "TruncatedOutputRule"
    name_ja = "ツール出力の切り詰め・長大ログ発生の検出"
    name_en = "Tool Output Truncation & Oversized Output"
    category = "tool"

    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        if not context.tool_events:
            return []

        confirmed_truncations: list[str] = []
        suspected_truncations: list[str] = []

        # Track if truncated command was immediately re-executed
        last_truncated_cmd: str | None = None
        retried_after_truncation = False

        for te in context.tool_events:
            cmd = te.target_summary or te.tool_name

            # Check if this command is immediately retrying the previously truncated command
            if last_truncated_cmd and cmd == last_truncated_cmd:
                retried_after_truncation = True

            if te.is_truncated:
                confirmed_truncations.append(cmd)
                last_truncated_cmd = cmd
            elif te.output_length and te.output_length >= 25000:
                suspected_truncations.append(cmd)
                last_truncated_cmd = cmd
            else:
                last_truncated_cmd = None

        total_confirmed = len(confirmed_truncations)
        total_suspected = len(suspected_truncations)

        if total_confirmed == 0 and total_suspected == 0:
            return []

        findings: list[DiagnosticFinding] = []

        # Decide confidence and severity
        is_confirmed = total_confirmed > 0
        confidence = DiagnosticConfidence.CONFIRMED if is_confirmed else DiagnosticConfidence.SUSPECTED
        count = total_confirmed if is_confirmed else total_suspected
        sample_cmd = confirmed_truncations[0] if is_confirmed else suspected_truncations[0]

        severity = DiagnosticSeverity.HIGH if retried_after_truncation else (
            DiagnosticSeverity.WARNING if count >= 2 else DiagnosticSeverity.INFO
        )

        evidence = {
            "confirmed_truncation_count": total_confirmed,
            "suspected_oversized_count": total_suspected,
            "immediate_retry_detected": retried_after_truncation,
            "sample_command": sample_cmd[:120],
        }

        description = (
            f"ツール実行の出力が上限を超えて切り詰められたイベントが {count} 回検出されました。"
            + ("（切り詰め直後に同一コマンドの再実行も発生しています）" if retried_after_truncation else "")
        )

        findings.append(
            self.create_finding(
                context=context,
                severity=severity,
                confidence=confidence,
                title="ツール出力の上限超過・切り詰めの発生",
                description=description,
                evidence=evidence,
                suggestion=(
                    "長大なテストログ、ビルド出力、全件ダンプはトークンを大量消費し、重要なエラー情報が"
                    "末尾や先頭で欠落する恐れがあります。コマンド出力にパイプ（例: `head -n 50`, `tail -n 50`, `grep`）"
                    "を接続して出力を絞り込むか、テストの冗長出力オプション（`-v` 等）を制限してください。"
                ),
                caveats=(
                    "詳細なデバッグログや大規模スタックトレースの全体調査時には、不可避的に出力制限に達することがあります。"
                ),
                related_tool_info={"sample_command": sample_cmd},
                related_events_count=count,
                sub_key="truncated_output",
            )
        )

        return findings
