"""Diagnostic rule for detecting excessive context bloat and high context retention."""

from __future__ import annotations

import math
from typing import Any, Sequence

from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
)


def _calculate_percentile(values: Sequence[int | float], p: float) -> float:
    """Calculate p-th percentile (0 <= p <= 100) using linear interpolation."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    d0 = s[int(f)] * (c - k)
    d1 = s[int(c)] * (k - f)
    return float(d0 + d1)


class ContextBloatRule(BaseDiagnosticRule):
    """
    Evaluates whether context size has expanded excessively or stayed near window capacity.
    Distinguishes exact context measurements from input_tokens surrogates.
    """

    rule_id = "ContextBloatRule"
    name_ja = "コンテキスト肥大化・高維持率の検出"
    name_en = "Context Bloat & Capacity Saturation"
    category = "context"

    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        events = [e for e in context.events if e.input_tokens is not None or e.context_size_tokens is not None]
        if len(events) < 4:
            # Not enough calls to establish a trend
            return []

        # Determine metric values and whether exact context measurement is available
        has_exact = any(e.context_size_tokens is not None for e in events)
        confidence = DiagnosticConfidence.CONFIRMED if has_exact else DiagnosticConfidence.SUSPECTED

        # Value list for each call
        values: list[int] = []
        for e in events:
            if e.context_size_tokens is not None:
                values.append(e.context_size_tokens)
            elif e.input_tokens is not None:
                values.append(e.input_tokens)

        if not values or max(values) < 30000:
            # Negligible tokens, not bloated
            return []

        avg_val = sum(values) / len(values)
        max_val = max(values)
        p90_val = _calculate_percentile(values, 90.0)

        capacity = context.session.context_window_capacity or max(
            (e.context_window_capacity for e in events if e.context_window_capacity),
            default=None,
        )

        findings: list[DiagnosticFinding] = []

        # Condition 1: Context window saturation (known capacity)
        if capacity and capacity > 0:
            ratio_p90 = p90_val / capacity
            high_threshold = 0.85
            warn_threshold = 0.70

            # Count how many calls exceeded 70% of capacity
            high_calls = sum(1 for v in values if v >= capacity * warn_threshold)

            if ratio_p90 >= high_threshold and high_calls >= 3:
                evidence = {
                    "measurement_type": "exact_context" if has_exact else "input_tokens_estimate",
                    "window_capacity": capacity,
                    "p90_tokens": int(p90_val),
                    "max_tokens": max_val,
                    "average_tokens": int(avg_val),
                    "capacity_usage_ratio_p90": round(ratio_p90, 4),
                    "saturated_calls_count": high_calls,
                    "total_calls_analyzed": len(values),
                }
                findings.append(
                    self.create_finding(
                        context=context,
                        severity=DiagnosticSeverity.HIGH if (ratio_p90 >= 0.95 and high_calls >= 5) else DiagnosticSeverity.WARNING,
                        confidence=confidence,
                        title="コンテキストウィンドウの逼迫（容量上限付近での継続）",
                        description=(
                            f"コンテキスト使用量（P90: {int(p90_val):,} tokens）がモデル許容容量"
                            f"（{capacity:,} tokens）の {round(ratio_p90 * 100, 1)}% に達し、"
                            f"{high_calls} 回のモデル呼び出しにわたり高止まりしています。"
                        ),
                        evidence=evidence,
                        suggestion=(
                            "セッションが長期化し、コンテキスト保持量の上限付近で動作しています。"
                            "機能や作業の論理的な区切りで新規チャットへの引き継ぎを検討してください。"
                            "また、過去の大量の調査結果やツール出力が履歴に残っていないか確認し、"
                            "タスクを独立したサブタスクへ分割することを推奨します。"
                        ),
                        caveats=(
                            "大規模なリファクタリングや多数の参照ファイルが不可欠な複合タスクでは、"
                            "高コンテキスト状態の維持が正常かつ必要な場合があります。"
                            "セッションを過剰に分割すると、過去の前提再調査による初期トークン消費の増加や、"
                            "プロンプトキャッシュ再利用率の低下を招くトレードオフがある点に留意してください。"
                        ),
                        related_events_count=high_calls,
                        sub_key="capacity_saturation",
                    )
                )
                return findings

        # Condition 2: Continuous steep growth without capacity (or capacity is very large like 1M+)
        # Compare first 2 calls with last 3 calls
        first_calls = values[:2]
        last_calls = values[-3:]
        avg_first = sum(first_calls) / len(first_calls)
        avg_last = sum(last_calls) / len(last_calls)

        # Growth ratio
        growth_ratio = avg_last / max(1.0, avg_first)

        # If context grew to 3x+ and last calls average over 80,000 tokens for >= 4 calls
        if growth_ratio >= 3.0 and avg_last >= 80000 and len(values) >= 6:
            evidence = {
                "measurement_type": "exact_context" if has_exact else "input_tokens_estimate",
                "initial_average_tokens": int(avg_first),
                "recent_average_tokens": int(avg_last),
                "growth_factor": round(growth_ratio, 2),
                "p90_tokens": int(p90_val),
                "max_tokens": max_val,
                "total_calls_analyzed": len(values),
            }
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING,
                    confidence=confidence,
                    title="コンテキストの急激な肥大化傾向",
                    description=(
                        f"セッション進行に伴いコンテキストが初期平均 {int(avg_first):,} tokens から "
                        f"直近平均 {int(avg_last):,} tokens（{round(growth_ratio, 1)}倍）へ急増しています。"
                    ),
                    evidence=evidence,
                    suggestion=(
                        "セッション内に過去の不要な調査ログや巨大な中間データが蓄積している可能性があります。"
                        "タスクの区切りで新しいセッションを開始するか、関連性の薄い中間指示を整理することを検討してください。"
                    ),
                    caveats=(
                        "ファイル読込や編集作業が本格化した段階でコンテキストが増加すること自体は正常な開発推移です。"
                        "セッションを過剰に分割すると、過去コンテキストの再読み込みコストやキャッシュ再利用率の低下を"
                        "招く点に留意してください。"
                    ),
                    related_events_count=len(last_calls),
                    sub_key="rapid_growth",
                )
            )

        return findings
