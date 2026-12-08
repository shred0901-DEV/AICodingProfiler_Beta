"""Diagnostic rule for detecting broad, unconstrained, or repeated file searches."""

from __future__ import annotations

import re
from typing import Any

from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
)

# Patterns that indicate broad or unconstrained searches
BROAD_SEARCH_PATTERNS = [
    (
        re.compile(
            r"(?:^|[;&\n])\s*rg\s+--files(?:\s+(?:\.|\./|\\|.\\))?\s*(?:\||[;&\n]|$)",
            re.IGNORECASE,
        ),
        "rg --files (unconstrained)",
    ),
    (
        re.compile(
            r"(?:^|[;&\n])\s*Get-ChildItem\b(?:(?!\s+-(?:Path|LiteralPath)\b|\s+[a-zA-Z0-9_\.\-]+[/\\]).)*?-Recurse(?:\s+(?:\.|\./|\\|.\\))?\s*(?:\||[;&\n]|$)",
            re.IGNORECASE,
        ),
        "Get-ChildItem -Recurse",
    ),
    (
        re.compile(r"(?:^|[;&\n])\s*find\s+(?:\.|\./)\s+(?:-type\s+[fd]\s+)?-print", re.IGNORECASE),
        "find . (recursive)",
    ),
    (re.compile(r"(?:^|[;&\n])\s*dir\s+/[sS]\b", re.IGNORECASE), "dir /s (recursive)"),
]

# Patterns showing lack of build/artifact directory exclusion
DIR_NO_EXCLUDE_PATTERN = re.compile(
    r"\b(?:rg|grep|find|Get-ChildItem)\b.*?(?:node_modules|\.git|__pycache__|venv|env|target|build|dist)\b",
    re.IGNORECASE,
)


class BroadFileSearchRule(BaseDiagnosticRule):
    """
    Detects excessive unconstrained file exploration or broad recursive searches
    that risk flooding context with file trees or cache directories.
    """

    rule_id = "BroadFileSearchRule"
    name_ja = "過剰なファイル探索・広範囲再帰検索の検出"
    name_en = "Broad & Unconstrained File Search"
    category = "tool"

    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        if not context.tool_events:
            return []

        broad_occurrences: list[tuple[str, str]] = []  # (pattern_name, command_summary)
        search_dirs: dict[str, int] = {}

        for te in context.tool_events:
            if te.tool_name in ("run_command", "bash", "exec_command", "powershell", "cmd"):
                cmd = te.target_summary or ""
                # Check for broad pattern
                for pat, pat_name in BROAD_SEARCH_PATTERNS:
                    if pat.search(cmd):
                        broad_occurrences.append((pat_name, cmd))
                        break

        if not broad_occurrences:
            return []

        findings: list[DiagnosticFinding] = []
        count = len(broad_occurrences)

        # Conservative logic:
        # If it happens only once in the first 2 tool calls of the session, it is likely initial workspace orientation (normal)
        if count == 1 and context.tool_events.index(
            next(t for t in context.tool_events if t.target_summary == broad_occurrences[0][1])
        ) <= 2:
            return []

        matching_events = [
            te for te in context.tool_events
            if any(pat.search(te.target_summary or "") for pat, _ in BROAD_SEARCH_PATTERNS)
        ]

        evidence: dict[str, Any] = {
            "broad_search_count": count,
            "detected_patterns": list({p[0] for p in broad_occurrences}),
            "sample_command": broad_occurrences[0][1][:120],
        }

        truncated_count = sum(1 for te in matching_events if te.is_truncated)
        if truncated_count > 0:
            evidence["truncated_occurrences"] = truncated_count
        max_len = max((te.output_length for te in matching_events if te.output_length), default=None)
        if max_len:
            evidence["max_output_length"] = max_len

        severity = DiagnosticSeverity.WARNING if count >= 2 or truncated_count >= 1 else DiagnosticSeverity.INFO

        findings.append(
            self.create_finding(
                context=context,
                severity=severity,
                confidence=DiagnosticConfidence.CONFIRMED,
                title="無制限のファイル列挙・広範囲な再帰探索の実行",
                description=(
                    f"セッション内で絞り込み条件のない広範囲なファイル列挙（{broad_occurrences[0][0]} 等）が "
                    f"{count} 回実行されています。"
                    + (f"（出力切り詰めが {truncated_count} 回発生）" if truncated_count > 0 else "")
                ),
                evidence=evidence,
                suggestion=(
                    "プロジェクト直下からの全件列挙は大量のツール出力を引き起こし、コンテキスト窓を急激に消費します。"
                    "対象サブディレクトリを指定して検索するか、`.rgignore` や `.gitignore` で "
                    "`node_modules`、`dist`、`.git`、キャッシュディレクトリを除外してください。"
                ),
                caveats=(
                    "未知のリポジトリ構造を最初に把握するために1回だけ実行される探索は正常な開発ステップです。"
                    "サブディレクトリ指定（例: `rg --files src/`）や除外条件（`-g '!...'`）を伴う検索は除外して判定しています。"
                ),
                related_tool_info={"sample_command": broad_occurrences[0][1]},
                related_events_count=count,
                sub_key="broad_search",
            )
        )

        return findings
