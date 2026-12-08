"""Rule detecting duplicate or dispersed AI instruction and status management files."""

from __future__ import annotations

from src.core.inspector.models import DocumentInfo, InspectorFinding
from src.core.inspector.rules.base import BaseInspectorRule, InspectorContext
from src.core.models import DiagnosticConfidence, DiagnosticSeverity


class DuplicateInstructionFilesRule(BaseInspectorRule):
    """
    Detects dispersed or conflicting AI instruction files (AGENTS.md, CLAUDE.md, .cursorrules)
    and overlapping status tracking documents (STATUS.md, HANDOFF.md).
    """

    rule_id = "DuplicateInstructionFilesRule"
    name_ja = "AI指示書・状態管理文書の分散・重複診断"
    name_en = "Dispersed Instruction & Status Management Files"
    category = "documentation"

    def evaluate(self, context: InspectorContext) -> list[InspectorFinding]:
        findings: list[InspectorFinding] = []
        summary = context.summary

        instruction_files: list[DocumentInfo] = []
        status_files: list[DocumentInfo] = []

        for doc in summary.documentation_files:
            low = doc.filename.lower()
            if "agent" in low or "claude" in low or "cursorrules" in low or "copilot" in low:
                instruction_files.append(doc)
            elif "status" in low or "handoff" in low or "progress" in low:
                status_files.append(doc)

        # 1. Multiple AI instruction files
        if len(instruction_files) >= 2:
            paths = [d.relative_path for d in instruction_files]
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="複数のAI向け指示ファイルが存在",
                    description=(
                        f"プロジェクト内に {len(instruction_files)} 個のAI指示ファイルが検出されました: "
                        f"{', '.join(paths)}。異なるファイル間で指示内容の齟齬が生じたり、"
                        "各エージェントが複数の指示書を別個に読み込んでコンテキストを二重消費するリスクがあります。"
                    ),
                    evidence={
                        "instruction_files_count": len(instruction_files),
                        "files": paths,
                    },
                    current_state=f"検出指示書: {', '.join(paths)}",
                    suggestion=(
                        "1. AI向け指示書は原則としてプロジェクト共通の正本（例: AGENTS.md）に一元化することを検討してください。\n"
                        "2. ツール固有の設定（CLAUDE.md、.cursorrules 等）が必要な場合は、共通のAGENTS.mdへの参照（シンボリックリンクまたは記載）にとどめ、二重管理を防ぐことを推奨します。"
                    ),
                    caveats=(
                        "モノレポ構成やサブプロジェクトごとに独立した指示が必要な場合は、"
                        "サブディレクトリ単位での配置が妥当な場合もあります。"
                        "なお、本ツールはファイル内の命令文を自身への指示としては解釈・実行しません。"
                    ),
                    related_log_rule_id="RepeatedFileReadRule",
                    key="multiple_instruction_files",
                )
            )

        # 2. Multiple Status / Handoff files
        if len(status_files) >= 2:
            paths = [d.relative_path for d in status_files]
            findings.append(
                self.create_finding(
                    context=context,
                    severity=DiagnosticSeverity.INFO,
                    confidence=DiagnosticConfidence.CONFIRMED,
                    title="複数の開発状態・進捗管理文書を検出",
                    description=(
                        f"状態管理文書が複数検出されました: {', '.join(paths)}。"
                        "進捗や完了条件の記録が分散している場合、エージェントが古いステータスを参照して"
                        "既に完了したタスクを再実行したり、前提条件を見失う要因となることがあります。"
                    ),
                    evidence={
                        "status_files_count": len(status_files),
                        "files": paths,
                    },
                    current_state=f"検出状態文書: {', '.join(paths)}",
                    suggestion=(
                        "開発状態の正本（Single Source of Truth）を1つのファイル（例: HANDOFF.md または STATUS.md）に統一し、"
                        "他の文書からはそこへリンクすることを検討してください。"
                    ),
                    caveats=(
                        "リリースノートや過去の履歴アーカイブとして別ファイルに分けている場合は問題ありません。"
                    ),
                    related_log_rule_id="RepeatedFileReadRule",
                    key="multiple_status_files",
                )
            )

        return findings
