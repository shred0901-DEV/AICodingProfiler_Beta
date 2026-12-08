"""Session usage delta comparison engine for AI Coding Profiler (Step 8C)."""

from __future__ import annotations

from datetime import datetime
import math
import statistics
from typing import Any, Optional

from src.core.database import Database
from src.core.inspector.delta import calc_metric_diff, safe_div_percent


def _calc_p90(values: list[int | float]) -> Optional[float]:
    """Calculate 90th percentile of numeric values."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * 0.90
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    d0 = s[int(f)] * (c - k)
    d1 = s[int(c)] * (k - f)
    return round(float(d0 + d1), 1)


class SessionUsageComparisonEngine:
    """Compares AI agent token consumption and cost across two time windows."""

    @classmethod
    def compare_periods(
        cls,
        db: Database,
        before_start: str | datetime,
        before_end: str | datetime,
        after_start: str | datetime,
        after_end: str | datetime,
        project_path: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        include_profiler_internal: bool = False,
    ) -> dict[str, Any]:
        """
        Aggregate and compare session stats across before and after periods.
        Respects is_profiler_internal to eliminate Profiler self-analysis by default.
        """
        b_s = before_start.isoformat() if isinstance(before_start, datetime) else str(before_start)
        b_e = before_end.isoformat() if isinstance(before_end, datetime) else str(before_end)
        a_s = after_start.isoformat() if isinstance(after_start, datetime) else str(after_start)
        a_e = after_end.isoformat() if isinstance(after_end, datetime) else str(after_end)

        # Parse datetimes for duration and order checks
        try:
            b_s_dt = datetime.fromisoformat(b_s.replace("Z", "+00:00"))
            b_e_dt = datetime.fromisoformat(b_e.replace("Z", "+00:00"))
            a_s_dt = datetime.fromisoformat(a_s.replace("Z", "+00:00"))
            a_e_dt = datetime.fromisoformat(a_e.replace("Z", "+00:00"))
        except Exception:
            b_s_dt = datetime.now()
            b_e_dt = datetime.now()
            a_s_dt = datetime.now()
            a_e_dt = datetime.now()

        # Compute period stats
        before_stats = cls._query_period_stats(
            db=db,
            start_iso=b_s,
            end_iso=b_e,
            start_dt=b_s_dt,
            end_dt=b_e_dt,
            project_path=project_path,
            provider=provider,
            model=model,
            include_profiler_internal=include_profiler_internal,
        )

        after_stats = cls._query_period_stats(
            db=db,
            start_iso=a_s,
            end_iso=a_e,
            start_dt=a_s_dt,
            end_dt=a_e_dt,
            project_path=project_path,
            provider=provider,
            model=model,
            include_profiler_internal=include_profiler_internal,
        )

        # Comparability Assessment
        warnings: list[dict[str, str]] = []
        comparability = "COMPARABLE"

        # Overlapping period check
        is_overlapping = not (b_e_dt < a_s_dt or a_e_dt < b_s_dt)
        if is_overlapping:
            warnings.append({
                "type": "PERIOD_OVERLAP",
                "message_ja": "Before期間とAfter期間が重複しています。同一セッションが両方に計上されている可能性があります。",
                "message_en": "Before and After periods overlap. Same sessions may be included in both.",
            })

        # Time inversion check
        is_time_inverted = a_s_dt < b_s_dt
        if is_time_inverted:
            warnings.append({
                "type": "TIME_INVERTED",
                "message_ja": "Before期間がAfter期間より新しい日時です。時系列が逆転しています。",
                "message_en": "Before period is newer than After period. Chronological order is inverted.",
            })

        # Insufficient data check
        if before_stats["session_count"] < 2 or after_stats["session_count"] < 2:
            comparability = "INSUFFICIENT_DATA"
            warnings.append({
                "type": "LOW_SAMPLE_SIZE",
                "message_ja": f"セッション数が十分ではありません（Before: {before_stats['session_count']}件, After: {after_stats['session_count']}件）。統計的傾向を確定的に評価することはできません。",
                "message_en": f"Low sample size (Before: {before_stats['session_count']}, After: {after_stats['session_count']}). Cannot reliably evaluate trend.",
            })

        # Provider mismatch check
        b_providers = set(before_stats["providers"].keys())
        a_providers = set(after_stats["providers"].keys())
        if b_providers and a_providers and b_providers != a_providers:
            if comparability != "INSUFFICIENT_DATA":
                comparability = "DIFFERING_CONDITIONS"
            warnings.append({
                "type": "PROVIDER_MISMATCH",
                "message_ja": f"使用されたProvider構成が異なります（Before: {', '.join(b_providers)} / After: {', '.join(a_providers)}）。",
                "message_en": f"Provider composition differs (Before: {', '.join(b_providers)} / After: {', '.join(a_providers)}).",
            })

        # Dominant model check
        b_models = sorted(before_stats["models"].items(), key=lambda x: x[1], reverse=True)
        a_models = sorted(after_stats["models"].items(), key=lambda x: x[1], reverse=True)
        b_top_model = b_models[0][0] if b_models else None
        a_top_model = a_models[0][0] if a_models else None
        if b_top_model and a_top_model and b_top_model != a_top_model:
            if comparability != "INSUFFICIENT_DATA":
                comparability = "DIFFERING_CONDITIONS"
            warnings.append({
                "type": "MODEL_MISMATCH",
                "message_ja": f"最頻出モデルが異なります（Before: {b_top_model} / After: {a_top_model}）。トークン消費や料金の差異にモデル能力の違いが含まれます。",
                "message_en": f"Dominant model differs (Before: {b_top_model} / After: {a_top_model}). Token consumption differences include model capacity variances.",
            })

        # Core Metrics Delta
        metrics: dict[str, Any] = {
            "session_count": calc_metric_diff(before_stats["session_count"], after_stats["session_count"]),
            "total_input_tokens": calc_metric_diff(before_stats["total_input_tokens"], after_stats["total_input_tokens"]),
            "total_cached_tokens": calc_metric_diff(before_stats["total_cached_tokens"], after_stats["total_cached_tokens"]),
            "total_output_tokens": calc_metric_diff(before_stats["total_output_tokens"], after_stats["total_output_tokens"]),
            "total_reasoning_tokens": calc_metric_diff(before_stats["total_reasoning_tokens"], after_stats["total_reasoning_tokens"]),
            "total_tokens": calc_metric_diff(before_stats["total_tokens"], after_stats["total_tokens"]),
            "total_cost_usd": calc_metric_diff(before_stats["total_cost_usd"], after_stats["total_cost_usd"]),
            "cache_hit_rate_percent": calc_metric_diff(
                before_stats["cache_hit_rate_percent"], after_stats["cache_hit_rate_percent"], is_ratio_points=True
            ),
            # Per-session averages
            "avg_input_tokens_per_session": calc_metric_diff(
                before_stats["avg_input_tokens"], after_stats["avg_input_tokens"]
            ),
            "avg_output_tokens_per_session": calc_metric_diff(
                before_stats["avg_output_tokens"], after_stats["avg_output_tokens"]
            ),
            "avg_total_tokens_per_session": calc_metric_diff(
                before_stats["avg_total_tokens"], after_stats["avg_total_tokens"]
            ),
            "median_total_tokens_per_session": calc_metric_diff(
                before_stats["median_total_tokens"], after_stats["median_total_tokens"]
            ),
            "avg_cost_usd_per_session": calc_metric_diff(
                before_stats["avg_cost_usd"], after_stats["avg_cost_usd"]
            ),
            # Context & Compaction
            "peak_context_max": calc_metric_diff(
                before_stats["peak_context_max"], after_stats["peak_context_max"]
            ),
            "peak_context_p90": calc_metric_diff(
                before_stats["peak_context_p90"], after_stats["peak_context_p90"]
            ),
            "compaction_count": calc_metric_diff(
                before_stats["compaction_count"], after_stats["compaction_count"]
            ),
            # Diagnostics detected
            "diagnostics_count": calc_metric_diff(
                before_stats["diagnostics_count"], after_stats["diagnostics_count"]
            ),
            "high_diagnostics_count": calc_metric_diff(
                before_stats["high_diagnostics_count"], after_stats["high_diagnostics_count"]
            ),
            # Normalized per-day
            "sessions_per_day": calc_metric_diff(before_stats["sessions_per_day"], after_stats["sessions_per_day"]),
            "tokens_per_day": calc_metric_diff(before_stats["tokens_per_day"], after_stats["tokens_per_day"]),
            "cost_per_day": calc_metric_diff(before_stats["cost_per_day"], after_stats["cost_per_day"]),
        }

        # Key Highlights synthesis
        highlights: list[dict[str, Any]] = []
        avg_tokens_diff = metrics["avg_total_tokens_per_session"]["delta"]
        if avg_tokens_diff < 0:
            pct = metrics["avg_total_tokens_per_session"]["change_percent"]
            pct_s = f" ({abs(pct):.1f}%)" if pct is not None else ""
            highlights.append({
                "type": "IMPROVEMENT",
                "title_ja": f"セッション平均トークン消費が {abs(int(avg_tokens_diff)):,} トークン減少{pct_s}",
                "title_en": f"Avg tokens per session decreased by {abs(int(avg_tokens_diff)):,}{pct_s}",
            })
        elif avg_tokens_diff > 0:
            highlights.append({
                "type": "INCREASE",
                "title_ja": f"セッション平均トークン消費が {int(avg_tokens_diff):,} トークン増加",
                "title_en": f"Avg tokens per session increased by {int(avg_tokens_diff):,}",
            })

        cache_pts = metrics["cache_hit_rate_percent"]["points_diff"]
        if cache_pts > 0:
            highlights.append({
                "type": "IMPROVEMENT",
                "title_ja": f"キャッシュ利用率が {cache_pts:+.1f} pt 向上",
                "title_en": f"Cache utilization improved by {cache_pts:+.1f} pt",
            })

        cost_diff = metrics["avg_cost_usd_per_session"]["delta"]
        if cost_diff < 0:
            highlights.append({
                "type": "IMPROVEMENT",
                "title_ja": f"セッションあたり換算コストが ${abs(cost_diff):.4f} 減少",
                "title_en": f"Avg cost per session decreased by ${abs(cost_diff):.4f}",
            })

        diag_diff = metrics["diagnostics_count"]["delta"]
        if diag_diff < 0:
            highlights.append({
                "type": "IMPROVEMENT",
                "title_ja": f"セッション非効率診断件数が {abs(diag_diff)} 件減少",
                "title_en": f"Session inefficiency diagnostics decreased by {abs(diag_diff)}",
            })

        # Disclaimers
        disclaimers = [
            {
                "id": "causality_disclaimer",
                "text_ja": "【因果関係の注記】セッション消費トークン数の変化は、プロンプトの長さ、開発タスクの難易度、使用モデルの性能差、キャッシュの有効性に大きく左右されます。プロジェクト構造改善単独の成果と断定することはできません。",
                "text_en": "[CAUSALITY NOTE] Token variances depend heavily on task complexity, prompt length, model differences, and caching. They cannot be definitively attributed to structural improvements alone.",
            },
            {
                "id": "profiler_internal_note",
                "text_ja": "AI Coding Profiler自身のAI診断機能（Step 7 AI Insights）によるCodex CLI使用量は、本集計から自動除外されています。",
                "text_en": "Codex CLI usage generated by AI Coding Profiler's own AI Insights feature is automatically excluded from this analysis.",
            },
        ]

        return {
            "comparability_level": comparability,
            "comparability_warnings": warnings,
            "is_overlapping": is_overlapping,
            "is_time_inverted": is_time_inverted,
            "exchange_rate": db.get_usd_jpy_rate(),
            "before_period": {
                "start": b_s,
                "end": b_e,
                "stats": before_stats,
            },
            "after_period": {
                "start": a_s,
                "end": a_e,
                "stats": after_stats,
            },
            "metrics": metrics,
            "highlights": highlights,
            "disclaimers": disclaimers,
        }

    @classmethod
    def _query_period_stats(
        cls,
        db: Database,
        start_iso: str,
        end_iso: str,
        start_dt: datetime,
        end_dt: datetime,
        project_path: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        include_profiler_internal: bool = False,
    ) -> dict[str, Any]:
        """Aggregate stats for a single time window."""
        conditions: list[str] = ["s.started_at >= ?", "s.started_at <= ?"]
        params: list[Any] = [start_iso, end_iso]

        if not include_profiler_internal:
            conditions.append("(s.is_profiler_internal = 0 OR s.is_profiler_internal IS NULL)")

        if provider and provider != "all":
            conditions.append("s.provider = ?")
            params.append(provider)

        if project_path:
            conditions.append("s.project_path LIKE ?")
            params.append(f"%{project_path}%")

        where_clause = " AND ".join(conditions)

        with db._get_connection() as conn:
            # 1. Fetch sessions in period
            query = f"""
                SELECT
                    s.internal_session_id, s.provider, s.total_input_tokens,
                    s.total_cached_tokens, s.total_output_tokens, s.total_reasoning_tokens,
                    s.estimated_cost_usd, s.compaction_count, s.peak_context_tokens,
                    s.total_api_calls
                FROM sessions s
                WHERE {where_clause}
            """
            cursor = conn.execute(query, params)
            rows = cursor.fetchall()

            session_count = len(rows)
            session_ids = [r["internal_session_id"] for r in rows]

            total_input = sum(r["total_input_tokens"] or 0 for r in rows if r["total_input_tokens"] is not None)
            total_cached = sum(r["total_cached_tokens"] or 0 for r in rows if r["total_cached_tokens"] is not None)
            total_output = sum(r["total_output_tokens"] or 0 for r in rows if r["total_output_tokens"] is not None)
            total_reasoning = sum(r["total_reasoning_tokens"] or 0 for r in rows if r["total_reasoning_tokens"] is not None)
            total_tokens = total_input + total_output
            total_cost = sum(r["estimated_cost_usd"] or 0.0 for r in rows if r["estimated_cost_usd"] is not None)
            compaction_count = sum(r["compaction_count"] or 0 for r in rows)
            api_calls = sum(r["total_api_calls"] or 0 for r in rows if r["total_api_calls"] is not None)

            # Providers count
            providers: dict[str, int] = {}
            for r in rows:
                p = r["provider"]
                providers[p] = providers.get(p, 0) + 1

            # Averages & Medians
            avg_input = round(total_input / session_count, 1) if session_count > 0 else 0.0
            avg_output = round(total_output / session_count, 1) if session_count > 0 else 0.0
            avg_total = round(total_tokens / session_count, 1) if session_count > 0 else 0.0
            avg_cost = round(total_cost / session_count, 4) if session_count > 0 else 0.0

            # Session token totals for median
            token_totals = [
                ((r["total_input_tokens"] or 0) + (r["total_output_tokens"] or 0))
                for r in rows
                if r["total_input_tokens"] is not None
            ]
            median_total = round(float(statistics.median(token_totals)), 1) if token_totals else 0.0

            # Peak contexts
            peak_contexts = [r["peak_context_tokens"] for r in rows if r["peak_context_tokens"] is not None and r["peak_context_tokens"] > 0]
            peak_max = max(peak_contexts) if peak_contexts else 0
            peak_p90 = _calc_p90(peak_contexts) or 0.0

            # Cache hit rate
            cache_rate = round((total_cached / total_input * 100.0), 2) if total_input > 0 else 0.0

            # Duration and daily normalization
            duration_days = max(1.0, round((end_dt - start_dt).total_seconds() / 86400.0, 1))
            sessions_per_day = round(session_count / duration_days, 2)
            tokens_per_day = round(total_tokens / duration_days, 1)
            cost_per_day = round(total_cost / duration_days, 4)

            # 2. Query Model breakdown from usage_events
            models: dict[str, int] = {}
            if session_ids:
                # Chunk session_ids if very large
                placeholders = ",".join("?" for _ in session_ids[:500])
                m_query = f"""
                    SELECT model_name, COUNT(*) as cnt
                    FROM usage_events
                    WHERE internal_session_id IN ({placeholders}) AND model_name IS NOT NULL
                    GROUP BY model_name
                    ORDER BY cnt DESC;
                """
                m_cursor = conn.execute(m_query, session_ids[:500])
                for mr in m_cursor.fetchall():
                    models[mr["model_name"]] = mr["cnt"]

            # 3. Query Diagnostics in period sessions
            diag_total = 0
            diag_high = 0
            if session_ids:
                d_placeholders = ",".join("?" for _ in session_ids[:500])
                d_query = f"""
                    SELECT severity, COUNT(*) as cnt
                    FROM diagnostics
                    WHERE internal_session_id IN ({d_placeholders})
                    GROUP BY severity;
                """
                d_cursor = conn.execute(d_query, session_ids[:500])
                for dr in d_cursor.fetchall():
                    cnt = dr["cnt"]
                    diag_total += cnt
                    if dr["severity"] == "HIGH":
                        diag_high += cnt

            return {
                "session_count": session_count,
                "duration_days": duration_days,
                "total_input_tokens": total_input,
                "total_cached_tokens": total_cached,
                "total_output_tokens": total_output,
                "total_reasoning_tokens": total_reasoning,
                "total_tokens": total_tokens,
                "total_cost_usd": round(total_cost, 4),
                "cache_hit_rate_percent": cache_rate,
                "compaction_count": compaction_count,
                "total_api_calls": api_calls,
                "avg_input_tokens": avg_input,
                "avg_output_tokens": avg_output,
                "avg_total_tokens": avg_total,
                "median_total_tokens": median_total,
                "avg_cost_usd": avg_cost,
                "peak_context_max": peak_max,
                "peak_context_p90": peak_p90,
                "sessions_per_day": sessions_per_day,
                "tokens_per_day": tokens_per_day,
                "cost_per_day": cost_per_day,
                "providers": providers,
                "models": models,
                "diagnostics_count": diag_total,
                "high_diagnostics_count": diag_high,
            }
