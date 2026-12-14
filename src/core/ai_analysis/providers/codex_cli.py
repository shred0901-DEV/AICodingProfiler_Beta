"""Codex CLI Provider Adapter."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable, Optional
from uuid import uuid4

from src.core.ai_analysis.cli_runner import SafeCliRunner, find_cli_executable
from src.core.ai_analysis.models import (
    AIProviderType,
    AnalysisContext,
    AnalysisResult,
    AnalysisRunRecord,
    ProviderAuthStatus,
    ProviderStatus,
)
from src.core.ai_analysis.prompts import (
    build_analysis_prompt,
    export_manual_prompt_markdown,
)
from src.core.ai_analysis.providers.base import BaseAIProvider
from src.core.ai_analysis.validator import AnalysisOutputValidator

logger = logging.getLogger(__name__)


class CodexCliProvider(BaseAIProvider):
    """Adapter for official Codex CLI (codex exec)."""

    DEFAULT_MODELS = [
        "gpt-6.2-sol",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-6-astra",
        "gpt-5.6-sol",
        "gpt-5.5",
        "gpt-4o",
    ]

    def __init__(self, cli_path: Optional[str] = None) -> None:
        self._cli_path = cli_path

    @property
    def provider_type(self) -> AIProviderType:
        return AIProviderType.CODEX_CLI

    @property
    def display_name(self) -> str:
        return "Codex CLI (Official)"

    def detect(self) -> ProviderStatus:
        """Detect installed Codex CLI, version, and auth status."""
        cli_path = self._cli_path or find_cli_executable("codex")

        if not cli_path:
            return ProviderStatus(
                provider_id=self.provider_type,
                display_name=self.display_name,
                is_available=False,
                is_configured=False,
                auth_status=ProviderAuthStatus.UNAUTHENTICATED,
                supports_execution=False,
                execution_disabled_reason="Codex CLI is not found in PATH or standard installation locations.",
                notes="Install Codex CLI using 'npm install -g @openai/codex' and run 'codex login'.",
            )

        # Check version
        ret_code, stdout, _ = SafeCliRunner.run_cli(
            cli_path, ["--version"], timeout_seconds=10
        )
        version_str = stdout.strip() if ret_code == 0 and stdout else None

        # Check supported execution flags via help
        ret_code, help_out, _ = SafeCliRunner.run_cli(
            cli_path, ["exec", "--help"], timeout_seconds=10
        )

        # Check authentication status
        # Official Codex CLI uses 'codex login status', with fallback to 'codex auth status'
        auth_status = ProviderAuthStatus.UNAUTHENTICATED
        ret_code_status, status_out, status_err = SafeCliRunner.run_cli(
            cli_path, ["login", "status"], timeout_seconds=10
        )
        if ret_code_status != 0 and ("unrecognized" in f"{status_out} {status_err}".lower()):
            # Fallback for older CLI versions
            ret_code_status, status_out, status_err = SafeCliRunner.run_cli(
                cli_path, ["auth", "status"], timeout_seconds=10
            )

        combined_status = f"{status_out} {status_err}".lower()

        if ret_code_status == 0 and ("logged in" in combined_status or "chatgpt" in combined_status):
            auth_status = ProviderAuthStatus.SUBSCRIPTION
        elif "api key" in combined_status or "openai_api_key" in combined_status:
            auth_status = ProviderAuthStatus.API_KEY
        elif "not logged in" in combined_status or ret_code_status != 0:
            auth_status = ProviderAuthStatus.UNAUTHENTICATED
        else:
            auth_status = ProviderAuthStatus.SUBSCRIPTION

        # Inspect help for security options
        help_lower = help_out.lower()
        has_sandbox = "--sandbox" in help_lower
        has_ignore_user_config = "--ignore-user-config" in help_lower
        has_ignore_rules = "--ignore-rules" in help_lower
        has_ephemeral = "--ephemeral" in help_lower

        # Determine safety level
        # Mandatory safety check: --sandbox MUST be supported
        if not has_sandbox:
            safety_level = "UNVERIFIED"
            supports_execution = False
            execution_disabled_reason = "Codex CLI lacks sandbox capability (--sandbox read-only). Execution refused for safety."
        elif has_ignore_user_config and has_ignore_rules and has_ephemeral:
            safety_level = "VERIFIED"
            is_configured = auth_status != ProviderAuthStatus.UNAUTHENTICATED
            supports_execution = is_configured
            execution_disabled_reason = None if is_configured else "Please run 'codex login' in your terminal first."
        else:
            safety_level = "PARTIAL"
            is_configured = auth_status != ProviderAuthStatus.UNAUTHENTICATED
            supports_execution = is_configured
            execution_disabled_reason = None if is_configured else "Please run 'codex login' in your terminal first."

        return ProviderStatus(
            provider_id=self.provider_type,
            display_name=self.display_name,
            is_available=True,
            is_configured=auth_status != ProviderAuthStatus.UNAUTHENTICATED,
            auth_status=auth_status,
            cli_version=version_str,
            cli_path=cli_path,
            supported_models=self.DEFAULT_MODELS,
            selected_model=self.DEFAULT_MODELS[0],
            supports_execution=supports_execution,
            execution_disabled_reason=execution_disabled_reason,
            notes="Executes non-interactively via 'codex exec' with isolated config and read-only sandbox.",
            is_local=False,
            safety_level=safety_level,
            isolated_config=has_ignore_user_config,
            mcp_disabled=True,
            tools_restricted=has_sandbox,
        )

    def execute_analysis(
        self,
        context: AnalysisContext,
        model_id: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[AnalysisResult, AnalysisRunRecord]:
        """Execute AI analysis through Codex CLI non-interactive execution."""
        status = self.detect()
        if not status.is_available or not status.cli_path:
            raise RuntimeError(status.execution_disabled_reason or "Codex CLI is not available.")

        target_model = model_id or (status.selected_model or self.DEFAULT_MODELS[0])
        run_id = f"run_{uuid4().hex[:12]}"

        # Prepare prompts
        sys_prompt, user_prompt = build_analysis_prompt(context, language="ja")
        full_input_prompt = f"{sys_prompt}\n\n{user_prompt}"

        # Build execution arguments
        # Base: codex exec
        args = ["exec"]

        # Check help capabilities for safe flags
        _, help_out, _ = SafeCliRunner.run_cli(
            status.cli_path, ["exec", "--help"], timeout_seconds=5
        )
        help_lower = help_out.lower()

        # Enforce sandbox and isolation flags
        if "--sandbox" in help_lower:
            args.extend(["--sandbox", "read-only"])
        else:
            raise RuntimeError("Codex CLI lacks '--sandbox' capability. Cannot safely execute.")

        if "--ignore-user-config" in help_lower:
            args.append("--ignore-user-config")
        if "--ignore-rules" in help_lower:
            args.append("--ignore-rules")
        if "--ephemeral" in help_lower:
            args.append("--ephemeral")
        if "--skip-git-repo-check" in help_lower:
            args.append("--skip-git-repo-check")
        if "-c" in help_out or "--config" in help_out:
            args.extend(["-c", "mcp_servers={}"])
        if "--model" in help_lower:
            args.extend(["--model", target_model])
        if "--json" in help_lower:
            args.append("--json")

        # Capture direct agent output via --output-last-message if supported
        temp_last_msg_file: Optional[Path] = None
        if "--output-last-message" in help_lower or "-o" in help_out:
            import tempfile
            from pathlib import Path
            temp_last_msg = tempfile.NamedTemporaryFile(
                prefix="codex_last_msg_", suffix=".txt", delete=False
            )
            temp_last_msg_file = Path(temp_last_msg.name)
            temp_last_msg.close()
            args.extend(["--output-last-message", str(temp_last_msg_file)])

        # Record start
        start_time = time.perf_counter()
        ret_code, stdout, stderr = SafeCliRunner.run_cli(
            status.cli_path,
            args,
            input_text=full_input_prompt,
            timeout_seconds=150,
            cancel_check=cancel_check,
        )
        duration_ms = int((time.perf_counter() - start_time) * 1000)

        # Read last message file if generated
        last_msg_content = ""
        if temp_last_msg_file and temp_last_msg_file.exists():
            try:
                last_msg_content = temp_last_msg_file.read_text(encoding="utf-8", errors="replace").strip()
            except Exception as e:
                logger.warning("Failed to read last_message file: %s", e)
            finally:
                try:
                    temp_last_msg_file.unlink(missing_ok=True)
                except Exception:
                    pass

        # Parse JSONL events, token usage, tool events, and session ID
        (
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
            total_tokens,
            cli_session_id,
            unexpected_tool_calls,
            extracted_text,
        ) = self._parse_jsonl_output(stdout, stderr)

        # Overhead calculation
        input_overhead = None
        if prompt_tokens is not None:
            input_overhead = prompt_tokens - context.estimated_input_tokens

        if ret_code != 0:
            error_msg = f"Codex CLI execution failed (exit code {ret_code}): {stderr or stdout}"
            logger.error(error_msg)
            run_record = AnalysisRunRecord(
                run_id=run_id,
                project_id=context.project_id,
                provider_id=self.provider_type,
                model_id=target_model,
                cli_version=status.cli_version,
                context_hash=context.context_hash,
                cache_key="",
                status="FAILED",
                error_message=error_msg[:1000],
                execution_time_ms=duration_ms,
                cli_session_id=cli_session_id,
                is_profiler_internal=True,
                estimated_prompt_tokens=context.estimated_input_tokens,
                reasoning_tokens=reasoning_tokens,
                input_overhead_tokens=input_overhead,
                unexpected_tool_calls_detected=unexpected_tool_calls,
            )
            raise RuntimeError(error_msg)

        # Validate structured output
        # Prefer direct last message file, then JSONL assembled text, fallback to stdout
        candidate_output = (
            last_msg_content.strip()
            if last_msg_content and last_msg_content.strip()
            else (extracted_text.strip() if extracted_text and extracted_text.strip() else stdout)
        )
        try:
            result = AnalysisOutputValidator.parse_and_validate(candidate_output, context, run_id)
        except Exception as e:
            error_msg = f"Output validation failed: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        run_record = AnalysisRunRecord(
            run_id=run_id,
            project_id=context.project_id,
            provider_id=self.provider_type,
            model_id=target_model,
            cli_version=status.cli_version,
            context_hash=context.context_hash,
            cache_key="",
            status="COMPLETED",
            prompt_tokens=prompt_tokens or context.estimated_input_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            estimated_prompt_tokens=context.estimated_input_tokens,
            input_overhead_tokens=input_overhead,
            unexpected_tool_calls_detected=unexpected_tool_calls,
            execution_time_ms=duration_ms,
            cli_session_id=cli_session_id,
            is_profiler_internal=True,
        )

        return result, run_record

    def export_prompt(
        self, context: AnalysisContext, model_id: Optional[str] = None
    ) -> str:
        """Export sanitized prompt markdown for manual codex CLI usage."""
        return export_manual_prompt_markdown(context, language="ja")

    def _parse_jsonl_output(
        self, stdout: str, stderr: str
    ) -> tuple[
        Optional[int],
        Optional[int],
        Optional[int],
        Optional[int],
        Optional[int],
        Optional[str],
        bool,
        str,
    ]:
        """
        Parse JSONL events from Codex CLI execution.
        Handles deduplication of multiple turn events, strict token accounting,
        tool call detection, session tracking, and assistant response assembly.
        """
        seen_turn_ids: set[str] = set()
        accumulated_prompt: Optional[int] = None
        accumulated_comp: Optional[int] = None
        accumulated_cached: Optional[int] = None
        accumulated_reasoning: Optional[int] = None
        accumulated_total: Optional[int] = None

        has_usage = False
        unexpected_tool_calls = False
        cli_session_id: Optional[str] = None
        message_parts: list[str] = []

        for line in stdout.splitlines():
            line_str = line.strip()
            if not (line_str.startswith("{") and line_str.endswith("}")):
                continue

            try:
                event = json.loads(line_str)
            except Exception:
                continue

            if not isinstance(event, dict):
                continue

            event_type = event.get("type") or ""

            # 1. Session tracking
            if event_type == "thread.started":
                cli_session_id = str(event.get("thread_id") or event.get("session_id") or cli_session_id)
            elif "session_id" in event and not cli_session_id:
                cli_session_id = str(event["session_id"])

            # 2. Turn completed & Usage measurement
            if event_type == "turn.completed" or "usage" in event:
                turn_id = event.get("turn_id")
                if turn_id and turn_id in seen_turn_ids:
                    # Duplicate event for the same turn; skip to prevent double counting
                    continue
                if turn_id:
                    seen_turn_ids.add(turn_id)

                usage = event.get("usage")
                if isinstance(usage, dict):
                    has_usage = True
                    # Prompt / Input tokens
                    p = usage.get("input_tokens")
                    if p is None:
                        p = usage.get("prompt_tokens")
                    if p is not None:
                        accumulated_prompt = (accumulated_prompt or 0) + int(p)

                    # Output / Completion tokens
                    c = usage.get("output_tokens")
                    if c is None:
                        c = usage.get("completion_tokens")
                    if c is not None:
                        accumulated_comp = (accumulated_comp or 0) + int(c)

                    # Cached input tokens (subset of input_tokens)
                    cache_tok = usage.get("cached_input_tokens")
                    if cache_tok is None:
                        cache_tok = usage.get("cached_tokens") or usage.get("prompt_tokens_details", {}).get("cached_tokens")
                    if cache_tok is not None:
                        accumulated_cached = (accumulated_cached or 0) + int(cache_tok)

                    # Reasoning tokens (subset of output_tokens)
                    reas_tok = usage.get("reasoning_output_tokens")
                    if reas_tok is None:
                        reas_tok = usage.get("reasoning_tokens") or usage.get("completion_tokens_details", {}).get("reasoning_tokens")
                    if reas_tok is not None:
                        accumulated_reasoning = (accumulated_reasoning or 0) + int(reas_tok)

                    # Explicit total if reported by CLI
                    tot = usage.get("total_tokens")
                    if tot is not None:
                        accumulated_total = (accumulated_total or 0) + int(tot)

            # 3. Tool execution event detection (defense in depth)
            item = event.get("item") if isinstance(event.get("item"), dict) else event
            item_type = str(item.get("type") or item.get("item_type") or event_type).lower()

            tool_indicators = [
                "command_execution",
                "exec_command",
                "tool_call",
                "mcp_tool_call",
                "file_change",
                "web_search",
            ]
            if any(ind in item_type for ind in tool_indicators):
                unexpected_tool_calls = True
                logger.warning(
                    "Unexpected tool invocation detected in AI analysis JSONL stream: %s (name: %s)",
                    item_type,
                    item.get("name") or item.get("cmd") or "",
                )

            # 4. Message content assembly
            if item_type in ("message", "agent_message") or item.get("role") == "assistant":
                # Primary for Codex CLI agent_message: item.text
                text_field = item.get("text")
                if isinstance(text_field, str) and text_field.strip():
                    message_parts.append(text_field)

                # Alternative/older schemas: item.content
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    message_parts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, str):
                            message_parts.append(part)
                        elif isinstance(part, dict) and "text" in part:
                            message_parts.append(str(part["text"]))

        # Fallback regex for session ID if not found in structured JSON
        if not cli_session_id:
            m = re.search(r"session(?:_id)?[:\s=]+([a-zA-Z0-9_\-]{8,})", f"{stdout} {stderr}", re.IGNORECASE)
            if m:
                cli_session_id = m.group(1)

        # Final total calculation: Avoid double counting cached or reasoning tokens
        final_total = None
        if accumulated_total is not None:
            final_total = accumulated_total
        elif accumulated_prompt is not None or accumulated_comp is not None:
            final_total = (accumulated_prompt or 0) + (accumulated_comp or 0)

        assembled_text = "\n".join(message_parts)

        return (
            accumulated_prompt if has_usage else None,
            accumulated_comp if has_usage else None,
            accumulated_cached,
            accumulated_reasoning,
            final_total,
            cli_session_id,
            unexpected_tool_calls,
            assembled_text,
        )

    def _extract_cli_metadata(
        self, stdout: str, stderr: str
    ) -> tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[str]]:
        """Backward compatible metadata extractor."""
        p, c, ca, _, tot, sess, _, _ = self._parse_jsonl_output(stdout, stderr)
        return p, c, ca, tot, sess
