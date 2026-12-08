"""Diagnostic rule for analyzing prompt cache efficiency and drop-offs."""

from __future__ import annotations

from typing import Any

from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
)


class CacheEfficiencyRule(BaseDiagnosticRule):
    """
    Analyzes prompt caching ratios and sudden cache invalidation drops.
    Allows low cache ratios at the start of a session or after major file updates.
    """

    rule_id = "CacheEfficiencyRule"
    name_ja = "キャッシュ効率・キャッシュヒット率低下の分析"
    name_en = "Prompt Cache Efficiency & Cache Miss"
    category = "cache"

    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        events = [e for e in context.events if e.input_tokens is not None and e.input_tokens > 0]
        if len(events) < 5:
            # Short sessions have naturally low cache rates due to warm-up
            return []

        total_input = sum(e.input_tokens for e in events if e.input_tokens is not None)
        total_cached = sum(e.cached_input_tokens for e in events if e.cached_input_tokens is not None)

        if total_input < 50000:
            # Small overall volume, caching overhead/savings are negligible
            return []

        overall_cache_ratio = total_cached / total_input

        # Track hit ratios excluding first 2 warm-up calls
        subsequent_events = events[2:]
        subsequent_input = sum(e.input_tokens for e in subsequent_events if e.input_tokens is not None)
        subsequent_cached = sum(e.cached_input_tokens for e in subsequent_events if e.cached_input_tokens is not None)

        if subsequent_input == 0:
            return []

        subsequent_ratio = subsequent_cached / subsequent_input

        findings: list[DiagnosticFinding] = []

        # Condition 1: Consistently poor caching in a substantial session
        # e.g. 5+ subsequent calls with caching under 25% despite large input volume
        if subsequent_ratio < 0.25 and len(subsequent_events) >= 4 and subsequent_input >= 80000:
            evidence = {
                "total_input_tokens": total_input,
                "total_cached_tokens": total_cached,
                "overall_cache_ratio": round(overall_cache_ratio, 4),
                "warm_session_cache_ratio": round(subsequent_ratio, 4),
                "uncached_input_tokens": total_input - total_cached,
                "evaluated_call_count": len(events),
            }
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="プロンプトキャッシュ効率の低迷",
                    description=(
                        f"ウォームアップ完了後のキャッシュヒット率が {round(subsequent_ratio * 100, 1)}% "
                        f"にとどまり、非キャッシュ入力として {total_input - total_cached:,} tokens が"
                        "毎回フル課金・処理されています。"
                    ),
                    evidence=evidence,
                    suggestion=(
                        "プロンプトの先頭部分に固定すべきシステム指示、ルールファイル、共通メタデータが"
                        "毎回動的に書き換えられている可能性があります。共通コンテキストをプロンプトの"
                        "先頭に固定配置し、頻繁に変わる指示や最新ファイルは末尾に配置することで"
                        "キャッシュヒット率の大幅な向上が期待できます。"
                    ),
                    caveats=(
                        "多数の異なるファイルを順次調査するタスクや、Gitブランチの頻繁な切り替えを"
                        "伴う開発では、キャッシュヒット率が低くなるのが自然な挙動です。"
                    ),
                    related_events_count=len(subsequent_events),
                    sub_key="low_cache_ratio",
                )
            )
            return findings

        # Condition 2: Sudden cache invalidation drop
        # E.g. Had good cache (>=75%) early on, but dropped to near zero (<10%) for 2+ consecutive calls
        early_calls = events[2:5] if len(events) >= 6 else []
        if early_calls:
            early_inp = sum(e.input_tokens for e in early_calls if e.input_tokens)
            early_cache = sum(e.cached_input_tokens for e in early_calls if e.cached_input_tokens)
            early_ratio = (early_cache / early_inp) if early_inp > 0 else 0.0

            if early_ratio >= 0.70:
                # Check if later calls dropped sharply
                late_calls = events[-3:]
                late_inp = sum(e.input_tokens for e in late_calls if e.input_tokens)
                late_cache = sum(e.cached_input_tokens for e in late_calls if e.cached_input_tokens)
                late_ratio = (late_cache / late_inp) if late_inp > 0 else 0.0

                if late_ratio <= 0.15 and late_inp >= 40000:
                    evidence = {
                        "early_cache_ratio": round(early_ratio, 4),
                        "late_cache_ratio": round(late_ratio, 4),
                        "late_uncached_tokens": late_inp - late_cache,
                    }
                    findings.append(
                        self.create_finding(
                            context=context,
                            severity=DiagnosticSeverity.INFO,
                            confidence=DiagnosticConfidence.CONFIRMED,
                            title="プロンプト先頭変更による突発的なキャッシュ無効化",
                            description=(
                                f"セッション前半では {round(early_ratio * 100, 1)}% の高いキャッシュ率を"
                                f"維持していましたが、直近の呼び出しで {round(late_ratio * 100, 1)}% へ急落しました。"
                            ),
                            evidence=evidence,
                            suggestion=(
                                "システムプロンプトや前提ファイルの先頭部分が編集された可能性があります。"
                                "不必要なプロンプト変更を控え、安定したプレフィックスを保つことでキャッシュを回復できます。"
                            ),
                            caveats=(
                                "タスクの目的が大きく変わった際や新規ファイルを大量に追加した直後は、"
                                "一時的なキャッシュ率低下は正常です。"
                            ),
                            related_events_count=len(late_calls),
                            sub_key="cache_drop",
                        )
                    )

        return findings
