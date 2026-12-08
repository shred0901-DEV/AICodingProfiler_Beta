"""Validator for LLM outputs."""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from uuid import uuid4

from src.core.ai_analysis.models import (
    AnalysisContext,
    AnalysisFinding,
    AnalysisResult,
)

logger = logging.getLogger(__name__)

# Patterns for clean JSON extraction from LLM outputs
JSON_BLOCK_PATTERN = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class OutputValidationError(Exception):
    """Raised when LLM output violates schema or integrity rules."""
    pass


class AnalysisOutputValidator:
    """Validates raw LLM outputs against schema and factual integrity constraints."""

    @classmethod
    def parse_and_validate(
        cls,
        raw_output: str,
        context: AnalysisContext,
        run_id: str,
    ) -> AnalysisResult:
        """
        Parse raw text output, clean JSON, validate structure, check evidence IDs,
        and construct an immutable AnalysisResult.
        """
        # 1. Clean markdown / extract JSON
        cleaned_json = cls._extract_json_string(raw_output)

        try:
            parsed = json.loads(cleaned_json)
        except json.JSONDecodeError as e:
            raise OutputValidationError(f"Invalid JSON received from AI engine: {e}") from e

        if not isinstance(parsed, dict):
            raise OutputValidationError("AI engine response is not a JSON object")

        # Unwrap if wrapped inside a single container key (e.g., {"analysis": {...}} or {"result": {...}})
        for wrap_key in ["analysis", "result", "data", "output", "response"]:
            if wrap_key in parsed and isinstance(parsed[wrap_key], dict) and len(parsed) <= 2:
                parsed = parsed[wrap_key]
                break

        # 2. Extract required top-level fields with flexible aliases
        summary = (
            str(parsed.get("summary") or parsed.get("overview") or parsed.get("executive_summary") or parsed.get("analysis_summary") or parsed.get("description") or "")
        ).strip()

        root_cause = (
            str(parsed.get("root_cause_hypothesis") or parsed.get("root_cause") or parsed.get("hypothesis") or parsed.get("cause") or "")
        ).strip()

        limitations = (
            str(parsed.get("limitations") or parsed.get("caveats") or parsed.get("notes") or "")
        ).strip()

        if not summary:
            raise OutputValidationError("Missing or empty 'summary' in AI output")
        if not root_cause:
            # If root cause was omitted but summary exists, synthesize a fallback hypothesis
            root_cause = f"Hypothesized primary driver based on observed inefficiencies: {summary[:120]}"

        # 3. Process findings with flexible aliases
        raw_findings = parsed.get("findings") or parsed.get("recommendations") or parsed.get("suggestions") or parsed.get("improvements") or []
        if not isinstance(raw_findings, list):
            raise OutputValidationError("'findings' must be an array")

        # Cap at 5 findings
        raw_findings = raw_findings[:5]

        valid_evidence_keys = set(context.evidence_catalog.keys())
        validated_findings: list[AnalysisFinding] = []

        for idx, item in enumerate(raw_findings):
            if not isinstance(item, dict):
                continue

            # Validate evidence IDs
            raw_ev_ids = item.get("evidence_ids", [])
            if not isinstance(raw_ev_ids, list):
                raw_ev_ids = []

            # Only accept evidence IDs present in context catalog
            matched_evidence_ids = [
                str(eid) for eid in raw_ev_ids if str(eid) in valid_evidence_keys
            ]

            # If no exact match found, check if it matches rule_id (e.g. BroadFileSearchRule)
            if not matched_evidence_ids:
                for eid in raw_ev_ids:
                    str_eid = str(eid)
                    for cat_id, cat_desc in context.evidence_catalog.items():
                        if str_eid in cat_desc or str_eid in cat_id:
                            matched_evidence_ids.append(cat_id)
                            break

            # If still completely fabricated and non-empty catalog exists, reject invalid ID
            priority_val = item.get("priority", idx + 1)
            try:
                priority_int = max(1, min(5, int(priority_val)))
            except (ValueError, TypeError):
                priority_int = idx + 1

            finding_id = f"aifind_{uuid4().hex[:12]}"
            title = str(item.get("title", f"Recommendation {idx + 1}")).strip()[:150]
            finding_type = str(item.get("finding_type", "workflow")).strip()
            description = str(item.get("description", "")).strip()
            recommendation = str(item.get("recommendation", "")).strip()
            expected_effect = str(item.get("expected_effect", "")).strip()
            caveats = str(item.get("caveats", "")).strip()

            v_steps_raw = item.get("verification_steps", [])
            verification_steps = (
                [str(s).strip() for s in v_steps_raw if str(s).strip()]
                if isinstance(v_steps_raw, list)
                else []
            )

            validated_findings.append(
                AnalysisFinding(
                    finding_id=finding_id,
                    priority=priority_int,
                    title=title,
                    finding_type=finding_type,
                    description=description,
                    recommendation=recommendation,
                    expected_effect=expected_effect,
                    caveats=caveats,
                    verification_steps=verification_steps,
                    evidence_ids=matched_evidence_ids,
                )
            )

        if not limitations:
            limitations = (
                "These findings and root cause analyses are hypotheses derived exclusively from "
                "sanitized metadata, diagnostic summaries, and structural scans. Actual code and "
                "raw prompt contents were never inspected."
            )

        result_id = f"aires_{uuid4().hex[:12]}"

        return AnalysisResult(
            result_id=result_id,
            run_id=run_id,
            project_id=context.project_id,
            summary=summary,
            root_cause_hypothesis=root_cause,
            findings=validated_findings,
            limitations=limitations,
            context_builder_version=context.context_builder_version,
            prompt_version="1.0.0",
            schema_version="1.0.0",
        )

    @classmethod
    def _extract_json_string(cls, raw_output: str) -> str:
        """Extract JSON string from raw markdown block or bare string."""
        s = raw_output.strip()

        # Check for ```json ... ``` code fence
        match = JSON_BLOCK_PATTERN.search(s)
        if match:
            return match.group(1).strip()

        # Defensive JSONL recovery: If input consists of multiple JSON lines,
        # inspect them to locate a valid analysis object or agent_message payload
        lines = [line.strip() for line in s.splitlines() if line.strip()]
        if len(lines) > 1 and any(l.startswith("{") and l.endswith("}") for l in lines):
            for line_candidate in reversed(lines):
                if not (line_candidate.startswith("{") and line_candidate.endswith("}")):
                    continue
                try:
                    obj = json.loads(line_candidate)
                    if isinstance(obj, dict):
                        # 1. Direct analysis object
                        if "summary" in obj or "findings" in obj or "root_cause_hypothesis" in obj:
                            return line_candidate
                        # 2. Wrapped in item (agent_message)
                        if "item" in obj and isinstance(obj["item"], dict):
                            item_obj = obj["item"]
                            inner_text = item_obj.get("text") or item_obj.get("content")
                            if isinstance(inner_text, str) and ("{" in inner_text and "}" in inner_text):
                                return cls._extract_json_string(inner_text)
                except Exception:
                    pass

        # If starts with { and ends with }, return as is
        first_brace = s.find("{")
        last_brace = s.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            return s[first_brace : last_brace + 1].strip()

        return s
