"""Diagnostic rule for analyzing context compaction frequency and efficiency."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
)


class FrequentCompactionRule(BaseDiagnosticRule):
    """
    Analyzes compaction frequency and post-compaction context behavior.
    Normal compactions in long sessions are healthy; frequent compactions in short spans indicate churn.
    """

    rule_id = "FrequentCompactionRule"
    name_ja = "頻繁なコンテキスト圧縮・チャーンの検出"
    name_en = "Frequent Context Compaction & Thrashing"
    category = "context"

    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        compaction_events = [e for e in context.events if e.is_compaction_event]
        total_compaction_count = max(context.session.compaction_count, len(compaction_events))

        # Compaction count < 2 is generally normal operation (no false positives)
        if total_compaction_count < 2:
            return []

        # Analyze intervals between compaction events if multiple events are recorded
        intervals_minutes: list[float] = []
        if len(compaction_events) >= 2:
            sorted_comp = sorted(compaction_events, key=lambda x: x.timestamp)
            for i in range(1, len(sorted_comp)):
                diff_sec = (sorted_comp[i].timestamp - sorted_comp[i - 1].timestamp).total_seconds()
                intervals_minutes.append(round(diff_sec / 60.0, 1))

        # Check call density: total calls vs compactions
        total_calls = context.session.total_api_calls or context.session.total_usage_records or len(context.events)
        calls_per_compaction = total_calls / max(1, total_compaction_count)

        findings: list[DiagnosticFinding] = []

        # Pattern 1: Rapid repeated compactions (short intervals or high frequency per call)
        # e.g. Compaction every 6 calls or fewer, or interval under 15 minutes between compactions
        has_short_interval = any(m < 15.0 for m in intervals_minutes)
        is_high_churn = calls_per_compaction <= 8.0 and total_compaction_count >= 2

        if is_high_churn or (has_short_interval and total_compaction_count >= 3):
            evidence = {
                "total_compaction_count": total_compaction_count,
                "total_calls": total_calls,
                "calls_per_compaction": round(calls_per_compaction, 1),
                "intervals_minutes": intervals_minutes,
            }
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.HIGH if total_compaction_count >= 3 else DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="短期間での頻繁なコンテキスト圧縮（コンテキスト・スラッシング）",
                    description=(
                        f"セッション内で {total_compaction_count} 回のコンテキスト圧縮が記録されています。"
                        f"平均 {round(calls_per_compaction, 1)} 回の呼び出しごとに圧縮が発生しており、"
                        "コンテキストの維持と要約が過剰に繰り返されている状態です。"
                    ),
                    evidence=evidence,
                    suggestion=(
                        "短期間での連続圧縮は、初期の指示や変更履歴が失われ、エージェントが同じファイルを"
                        "再探索・再読み込みする原因になります。タスクの区切りで新規チャットに移行し、"
                        "必要最小限の前提条件を引き継ぐことを強く推奨します。"
                    ),
                    caveats=(
                        "数時間〜数日におよぶ非常に長大な開発セッションにおいて、適切な間隔で圧縮が"
                        "行われるのはメモリ管理上の正常な動作です。"
                    ),
                    related_events_count=len(compaction_events),
                    sub_key="frequent_compaction",
                )
            )

        return findings
