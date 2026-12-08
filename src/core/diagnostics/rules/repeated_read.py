"""Diagnostic rule for detecting excessive repeated reads of unmodified files."""

from __future__ import annotations

import re
from typing import Any

from src.core.diagnostics.base import BaseDiagnosticRule, DiagnosticContext
from src.core.models import (
    DiagnosticConfidence,
    DiagnosticFinding,
    DiagnosticSeverity,
)

FILE_READ_CMD_RE = re.compile(
    r'(?:Get-Content|cat|type)\s+(?:-(?:Path|LiteralPath)\s+)?["\']?([^"\'\s;,|]+)["\']?',
    re.IGNORECASE,
)
PARTIAL_READ_RE = re.compile(
    r'(?:-TotalCount|-Tail|-Head|\|\s*Select(?:-Object)?\s+-(?:First|Last)|StartLine|EndLine|ByteOffset)',
    re.IGNORECASE,
)


class RepeatedFileReadRule(BaseDiagnosticRule):
    """
    Detects when unchanged files (e.g. AGENTS.md, README.md, source code) are repeatedly read
    in full within the same session without any modifications between reads.
    Accounts for post-compaction context refreshes as legitimate recoveries.
    Distinguishes full reads from partial reads (e.g. line limits or StartLine/EndLine).
    """

    rule_id = "RepeatedFileReadRule"
    name_ja = "未変更ファイルの過剰な再読み込み検出"
    name_en = "Repeated Read of Unmodified Files"
    category = "tool"

    def evaluate(self, context: DiagnosticContext) -> list[DiagnosticFinding]:
        if not context.tool_events:
            return []

        # Track read operations and write operations per target file
        read_counts: dict[str, int] = {}
        writes_since_last_read: dict[str, int] = {}
        unmodified_repeated_reads: dict[str, int] = {}

        # Collect compaction timestamps to ignore 1 read per file after compaction
        compaction_times = sorted([e.timestamp for e in context.events if e.is_compaction_event])
        compactions_recovered_files: set[tuple[int, str]] = set()

        original_targets: dict[str, str] = {}

        for te in context.tool_events:
            raw_summary = (te.target_summary or "").strip().replace("\\", "/")
            if not raw_summary:
                continue

            tool = te.tool_name.lower()
            cmd = raw_summary

            # 1. Identify read operations (direct file tools or CLI read commands)
            targets_read: list[str] = []
            is_partial = bool(PARTIAL_READ_RE.search(cmd))

            if any(k in tool for k in ("read_file", "cat", "read")):
                target = raw_summary.strip(' "\'')
                if " " in target and not target.startswith(("http", "/")):
                    target = target.split()[-1]
                if not is_partial:
                    targets_read.append(target)
            elif any(k in tool for k in ("run_command", "bash", "exec_command", "powershell", "cmd")):
                for m in FILE_READ_CMD_RE.finditer(cmd):
                    t = m.group(1).strip(' "\'')
                    if t.startswith(("-", "$", "(")) or t.endswith((".exe", ".dll")):
                        continue
                    if not is_partial:
                        targets_read.append(t)

            for target in targets_read:
                target_key = target.lower()
                original_targets[target_key] = target

                # Check if this read is a legitimate refresh after a recent compaction
                is_recovery = False
                for c_idx, ct in enumerate(compaction_times):
                    if 0 <= (te.timestamp - ct).total_seconds() <= 300:
                        if (c_idx, target_key) not in compactions_recovered_files:
                            compactions_recovered_files.add((c_idx, target_key))
                            is_recovery = True
                            break

                if is_recovery:
                    continue

                if target_key in read_counts:
                    if writes_since_last_read.get(target_key, 0) == 0:
                        unmodified_repeated_reads[target_key] = (
                            unmodified_repeated_reads.get(target_key, 1) + 1
                        )
                    else:
                        writes_since_last_read[target_key] = 0

                read_counts[target_key] = read_counts.get(target_key, 0) + 1

            # 2. Identify write operations (direct file tools or CLI edit commands)
            is_write = any(k in tool for k in ("edit_file", "write_file", "edit", "write", "patch", "apply_patch"))
            if not is_write and any(k in tool for k in ("run_command", "bash", "exec_command", "powershell", "cmd")):
                if any(w in cmd.lower() for w in ("set-content", "out-file", "apply_patch", "add-content", "git checkout")):
                    is_write = True

            if is_write:
                # Target-specific or global write reset
                written_key = raw_summary.lower().split()[-1] if " " in raw_summary else raw_summary.lower()
                writes_since_last_read[written_key] = writes_since_last_read.get(written_key, 0) + 1
                # Also reset all reads if major patch/build occurred
                if "patch" in tool or "apply_patch" in cmd:
                    for k in writes_since_last_read:
                        writes_since_last_read[k] += 1

        # Check for files read 3 or more times without modifications
        findings: list[DiagnosticFinding] = []
        excessive_files = {k: v for k, v in unmodified_repeated_reads.items() if v >= 3}

        if excessive_files:
            total_redundant_reads = sum(excessive_files.values())
            worst_file, worst_count = max(excessive_files.items(), key=lambda x: x[1])
            display_name = original_targets.get(worst_file, worst_file)

            evidence = {
                "unmodified_repeated_files": excessive_files,
                "total_redundant_reads": total_redundant_reads,
                "most_frequent_target": display_name,
                "read_count": worst_count,
            }

            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING if worst_count >= 4 else DiagnosticSeverity.INFO,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="未変更ファイルの過剰な再取得・重複全文読み込み",
                    description=(
                        f"セッション内で編集・書き込みの形跡がないファイル（例: `{display_name}` など {len(excessive_files)} ファイル）が、"
                        f"合計 {total_redundant_reads} 回にわたり繰り返し全文読み込みされています。"
                    ),
                    evidence=evidence,
                    suggestion=(
                        "エージェントが過去のターンで取得した内容を見失っている可能性があります。"
                        "参照頻度の高いファイル（READMEや設計仕様書）の重要ポイントをタスク指示に要約して提示するか、"
                        "ファイル全体ではなく必要な行範囲（StartLine / EndLine / -TotalCount）を指定して取得させることで"
                        "無駄なコンテキスト消費を抑制できます。"
                    ),
                    caveats=(
                        "外部プロセスによってファイルが書き換えられた可能性がある場合や、テスト実行後の"
                        "結果検証のための再確認は正常な処理です。行数指定による部分読み込みは除外して判定しています。"
                    ),
                    related_tool_info={"target_file": worst_file, "repeated_reads": worst_count},
                    related_events_count=total_redundant_reads,
                    sub_key=f"repeated_read_{worst_file[:30]}",
                )
            )

        return findings
