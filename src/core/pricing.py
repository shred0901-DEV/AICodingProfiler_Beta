"""API Pricing and Cost Calculation Engine for AI Coding Profiler.

Accurate, deterministic, and float-rounding-resistant cost calculations using Decimal.
Supports OpenAI, Google Gemini, and Anthropic pricing models, date ranges, tiered context,
and custom pricing rules.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import logging
import re
import sqlite3
from typing import Any, Optional

from src.core.models import (
    ConfidenceLevel,
    CostBreakdown,
    NormalizedUsageEvent,
    PricingRule,
    ToolProvider,
)

logger = logging.getLogger(__name__)

ONE_MILLION = Decimal("1000000")

# Provider alias mapping
PROVIDER_ALIASES: dict[str, set[str]] = {
    "codex": {"codex", "openai"},
    "openai": {"codex", "openai"},
    "antigravity": {"antigravity", "google", "gemini"},
    "google": {"antigravity", "google", "gemini"},
    "gemini": {"antigravity", "google", "gemini"},
    "claude_code": {"claude_code", "anthropic", "claude"},
    "anthropic": {"claude_code", "anthropic", "claude"},
}


def calculate_cost_decimal(
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    output_tokens: int = 0,
    input_rate: float = 0.0,
    cached_rate: float = 0.0,
    cache_write_rate: float = 0.0,
    output_rate: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """
    Calculate token costs using Decimal to eliminate floating-point rounding errors.

    Rules applied:
    - Cached input is an inner part of total input tokens: uncached = max(0, input - cached).
      No double-counting of cached input.
    - Reasoning tokens are already inside output_tokens, so output cost is based strictly
      on total output_tokens without duplicate reasoning charges.
    - Cache write charges apply separately per provider rule (e.g. Anthropic prompt caching).

    Returns:
    (uncached_input_cost, cached_input_cost, cache_write_cost, output_cost, total_cost)
    All in float rounded to 6 decimal places.
    """
    in_tok = max(0, int(input_tokens or 0))
    c_in_tok = min(in_tok, max(0, int(cached_input_tokens or 0)))
    uncached_tok = in_tok - c_in_tok
    c_wr_tok = max(0, int(cache_write_tokens or 0))
    out_tok = max(0, int(output_tokens or 0))

    dec_uncached_rate = Decimal(str(input_rate))
    dec_cached_rate = Decimal(str(cached_rate))
    dec_write_rate = Decimal(str(cache_write_rate))
    dec_out_rate = Decimal(str(output_rate))

    uncached_cost = (Decimal(uncached_tok) * dec_uncached_rate) / ONE_MILLION
    cached_cost = (Decimal(c_in_tok) * dec_cached_rate) / ONE_MILLION
    cache_write_cost = (Decimal(c_wr_tok) * dec_write_rate) / ONE_MILLION
    output_cost = (Decimal(out_tok) * dec_out_rate) / ONE_MILLION

    total_cost = uncached_cost + cached_cost + cache_write_cost + output_cost

    quantizer = Decimal("0.000001")
    return (
        float(uncached_cost.quantize(quantizer, rounding=ROUND_HALF_UP)),
        float(cached_cost.quantize(quantizer, rounding=ROUND_HALF_UP)),
        float(cache_write_cost.quantize(quantizer, rounding=ROUND_HALF_UP)),
        float(output_cost.quantize(quantizer, rounding=ROUND_HALF_UP)),
        float(total_cost.quantize(quantizer, rounding=ROUND_HALF_UP)),
    )


# --- Default Official Pricing Rules ---

OFFICIAL_DEFAULT_RULES: list[dict[str, Any]] = [
    # --- OpenAI (Codex / OpenAI API) ---
    # Source: https://openai.com/api/pricing/
    {
        "rule_id": "openai-gpt-4o",
        "provider": "openai",
        "model_id": "gpt-4o",
        "model_pattern": r"^gpt-4o(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 2.50,
        "cached_input_cost_per_1m": 1.25,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 10.00,
        "currency": "USD",
        "effective_date": "2024-10-02",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Oct 2024 price reduction)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-4o-legacy-202405",
        "provider": "openai",
        "model_id": "gpt-4o-2024-05-13",
        "model_pattern": r"^gpt-4o-2024-05-13$",
        "input_cost_per_1m": 5.00,
        "cached_input_cost_per_1m": 2.50,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 15.00,
        "currency": "USD",
        "effective_date": "2024-05-13",
        "effective_to": "2024-10-01",
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Launch price May 2024)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-4o-mini",
        "provider": "openai",
        "model_id": "gpt-4o-mini",
        "model_pattern": r"^gpt-4o-mini(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 0.15,
        "cached_input_cost_per_1m": 0.075,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.60,
        "currency": "USD",
        "effective_date": "2024-07-18",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (July 2024)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-o1",
        "provider": "openai",
        "model_id": "o1",
        "model_pattern": r"^o1(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 15.00,
        "cached_input_cost_per_1m": 7.50,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 60.00,
        "currency": "USD",
        "effective_date": "2024-12-17",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Dec 2024)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-o1-mini",
        "provider": "openai",
        "model_id": "o1-mini",
        "model_pattern": r"^o1-mini(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 1.10,
        "cached_input_cost_per_1m": 0.55,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 4.40,
        "currency": "USD",
        "effective_date": "2024-09-12",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Sep 2024)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-o3-mini",
        "provider": "openai",
        "model_id": "o3-mini",
        "model_pattern": r"^o3-mini(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 1.10,
        "cached_input_cost_per_1m": 0.55,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 4.40,
        "currency": "USD",
        "effective_date": "2025-01-31",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Jan 2025)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-4-turbo",
        "provider": "openai",
        "model_id": "gpt-4-turbo",
        "model_pattern": r"^gpt-4-turbo(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 10.00,
        "cached_input_cost_per_1m": 10.00,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 30.00,
        "currency": "USD",
        "effective_date": "2024-04-09",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Apr 2024)",
        "is_custom": False,
    },

    # --- OpenAI Flagship Models (gpt-6 / gpt-5 series) ---
    # Source: OpenAI Official Pricing (Flagship models)
    {
        "rule_id": "openai-gpt-6-astra",
        "provider": "openai",
        "model_id": "gpt-6-astra",
        "model_pattern": r"^gpt-6-astra.*$",
        "input_cost_per_1m": 10.00,
        "cached_input_cost_per_1m": 1.00,
        "cache_write_cost_per_1m": 12.50,
        "output_cost_per_1m": 50.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-6.1-sol",
        "provider": "openai",
        "model_id": "gpt-6.1-sol",
        "model_pattern": r"^gpt-6\.1-sol.*$",
        "input_cost_per_1m": 2.00,
        "cached_input_cost_per_1m": 0.10,
        "cache_write_cost_per_1m": 2.50,
        "output_cost_per_1m": 10.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "<=272k",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models Short Context <= 272k)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-6.1-sol-long",
        "provider": "openai",
        "model_id": "gpt-6.1-sol",
        "model_pattern": r"^gpt-6\.1-sol.*$",
        "input_cost_per_1m": 4.00,
        "cached_input_cost_per_1m": 0.20,
        "cache_write_cost_per_1m": 2.50,
        "output_cost_per_1m": 15.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": 272000,
        "tier_name": ">272k",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models Long Context > 272k)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-6.1-terra",
        "provider": "openai",
        "model_id": "gpt-6.1-terra",
        "model_pattern": r"^gpt-6\.1-terra.*$",
        "input_cost_per_1m": 1.00,
        "cached_input_cost_per_1m": 0.05,
        "cache_write_cost_per_1m": 1.25,
        "output_cost_per_1m": 5.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-6-luna",
        "provider": "openai",
        "model_id": "gpt-6-luna",
        "model_pattern": r"^gpt-6-luna.*$",
        "input_cost_per_1m": 0.10,
        "cached_input_cost_per_1m": 0.01,
        "cache_write_cost_per_1m": 0.125,
        "output_cost_per_1m": 0.50,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-6-sol",
        "provider": "openai",
        "model_id": "gpt-6-sol",
        "model_pattern": r"^gpt-6-sol.*$",
        "input_cost_per_1m": 2.00,
        "cached_input_cost_per_1m": 0.20,
        "cache_write_cost_per_1m": 2.50,
        "output_cost_per_1m": 10.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-5.6-sol",
        "provider": "openai",
        "model_id": "gpt-5.6-sol",
        "model_pattern": r"^gpt-5\.6-sol.*$",
        "input_cost_per_1m": 4.00,
        "cached_input_cost_per_1m": 0.40,
        "cache_write_cost_per_1m": 5.00,
        "output_cost_per_1m": 20.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-5.6-terra",
        "provider": "openai",
        "model_id": "gpt-5.6-terra",
        "model_pattern": r"^gpt-5\.6-terra.*$",
        "input_cost_per_1m": 2.00,
        "cached_input_cost_per_1m": 0.20,
        "cache_write_cost_per_1m": 2.50,
        "output_cost_per_1m": 12.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-5.6-luna",
        "provider": "openai",
        "model_id": "gpt-5.6-luna",
        "model_pattern": r"^gpt-5\.6-luna.*$",
        "input_cost_per_1m": 0.20,
        "cached_input_cost_per_1m": 0.02,
        "cache_write_cost_per_1m": 0.25,
        "output_cost_per_1m": 1.20,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-5.5",
        "provider": "openai",
        "model_id": "gpt-5.5",
        "model_pattern": r"^gpt-5\.5(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 5.00,
        "cached_input_cost_per_1m": 0.50,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 30.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-5.5-pro",
        "provider": "openai",
        "model_id": "gpt-5.5-pro",
        "model_pattern": r"^gpt-5\.5-pro.*$",
        "input_cost_per_1m": 30.00,
        "cached_input_cost_per_1m": 30.00,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 180.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-5.4",
        "provider": "openai",
        "model_id": "gpt-5.4",
        "model_pattern": r"^gpt-5\.4(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$",
        "input_cost_per_1m": 2.50,
        "cached_input_cost_per_1m": 0.25,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 15.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },
    {
        "rule_id": "openai-gpt-5.4-pro",
        "provider": "openai",
        "model_id": "gpt-5.4-pro",
        "model_pattern": r"^gpt-5\.4-pro.*$",
        "input_cost_per_1m": 30.00,
        "cached_input_cost_per_1m": 30.00,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 180.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "OpenAI Official Pricing (Flagship Models)",
        "is_custom": False,
    },

    # --- Google Gemini (Antigravity / Google AI Studio API) ---
    # Source: https://ai.google.dev/pricing
    {
        "rule_id": "google-gemini-1.5-flash-std",
        "provider": "google",
        "model_id": "gemini-1.5-flash",
        "model_pattern": r"^gemini-1\.5-flash.*$",
        "input_cost_per_1m": 0.075,
        "cached_input_cost_per_1m": 0.01875,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.30,
        "currency": "USD",
        "effective_date": "2024-05-14",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "<=128k",
        "source_url_or_note": "Google AI Studio Official Pricing (Prompt <= 128k)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-1.5-flash-long",
        "provider": "google",
        "model_id": "gemini-1.5-flash",
        "model_pattern": r"^gemini-1\.5-flash.*$",
        "input_cost_per_1m": 0.15,
        "cached_input_cost_per_1m": 0.0375,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.60,
        "currency": "USD",
        "effective_date": "2024-05-14",
        "effective_to": None,
        "context_threshold_tokens": 128000,
        "tier_name": ">128k",
        "source_url_or_note": "Google AI Studio Official Pricing (Prompt > 128k)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-1.5-pro-std",
        "provider": "google",
        "model_id": "gemini-1.5-pro",
        "model_pattern": r"^gemini-1\.5-pro.*$",
        "input_cost_per_1m": 1.25,
        "cached_input_cost_per_1m": 0.3125,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 5.00,
        "currency": "USD",
        "effective_date": "2024-05-14",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "<=128k",
        "source_url_or_note": "Google AI Studio Official Pricing (Prompt <= 128k)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-1.5-pro-long",
        "provider": "google",
        "model_id": "gemini-1.5-pro",
        "model_pattern": r"^gemini-1\.5-pro.*$",
        "input_cost_per_1m": 2.50,
        "cached_input_cost_per_1m": 0.625,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 10.00,
        "currency": "USD",
        "effective_date": "2024-05-14",
        "effective_to": None,
        "context_threshold_tokens": 128000,
        "tier_name": ">128k",
        "source_url_or_note": "Google AI Studio Official Pricing (Prompt > 128k)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-2.0-flash",
        "provider": "google",
        "model_id": "gemini-2.0-flash",
        "model_pattern": r"^gemini-2\.0-flash(-exp|-001)?$",
        "input_cost_per_1m": 0.10,
        "cached_input_cost_per_1m": 0.025,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.40,
        "currency": "USD",
        "effective_date": "2025-02-05",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Google AI Studio Official Pricing (Feb 2025)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-2.0-flash-lite",
        "provider": "google",
        "model_id": "gemini-2.0-flash-lite",
        "model_pattern": r"^gemini-2\.0-flash-lite.*$",
        "input_cost_per_1m": 0.075,
        "cached_input_cost_per_1m": 0.01875,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.30,
        "currency": "USD",
        "effective_date": "2025-02-05",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Google AI Studio Official Pricing (Feb 2025)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-2.5-flash",
        "provider": "google",
        "model_id": "gemini-2.5-flash",
        "model_pattern": r"^gemini-2\.5-flash.*$",
        "input_cost_per_1m": 0.15,
        "cached_input_cost_per_1m": 0.0375,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.60,
        "currency": "USD",
        "effective_date": "2025-03-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Google AI Studio Official Pricing (2025)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-2.5-pro",
        "provider": "google",
        "model_id": "gemini-2.5-pro",
        "model_pattern": r"^gemini-2\.5-pro.*$",
        "input_cost_per_1m": 1.25,
        "cached_input_cost_per_1m": 0.3125,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 5.00,
        "currency": "USD",
        "effective_date": "2025-03-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Google AI Studio Official Pricing (2025)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-3.8-flash-2026",
        "provider": "google",
        "model_id": "gemini-3.8-flash",
        "model_pattern": r"^(gemini-3\.8-flash.*|Gemini 3\.8 Flash.*)$",
        "input_cost_per_1m": 0.75,
        "cached_input_cost_per_1m": 0.075,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 3.75,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": "2026-12-31",
        "context_threshold_tokens": None,
        "tier_name": "through 2026-12-31",
        "source_url_or_note": "Google AI Studio Official Pricing (Standard Tier through Dec 31, 2026)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-3.8-flash-2027",
        "provider": "google",
        "model_id": "gemini-3.8-flash",
        "model_pattern": r"^(gemini-3\.8-flash.*|Gemini 3\.8 Flash.*)$",
        "input_cost_per_1m": 1.50,
        "cached_input_cost_per_1m": 0.15,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 7.50,
        "currency": "USD",
        "effective_date": "2027-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "starting 2027-01-01",
        "source_url_or_note": "Google AI Studio Official Pricing (Standard Tier starting Jan 1, 2027)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-4-argon-202611",
        "provider": "google",
        "model_id": "gemini-4-argon",
        "model_pattern": r"^(gemini-4-argon.*|Gemini 4 Argon.*)$",
        "input_cost_per_1m": 2.00,
        "cached_input_cost_per_1m": 0.10,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 10.00,
        "currency": "USD",
        "effective_date": "2024-01-01",
        "effective_to": "2026-11-30",
        "context_threshold_tokens": None,
        "tier_name": "through 2026-11-30",
        "source_url_or_note": "Google AI Studio Official Pricing (Standard Tier through Nov 30, 2026)",
        "is_custom": False,
    },
    {
        "rule_id": "google-gemini-4-argon-202612",
        "provider": "google",
        "model_id": "gemini-4-argon",
        "model_pattern": r"^(gemini-4-argon.*|Gemini 4 Argon.*)$",
        "input_cost_per_1m": 4.00,
        "cached_input_cost_per_1m": 0.20,
        "cache_write_cost_per_1m": 0.0,
        "output_cost_per_1m": 20.00,
        "currency": "USD",
        "effective_date": "2026-12-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "starting 2026-12-01",
        "source_url_or_note": "Google AI Studio Official Pricing (Standard Tier starting Dec 1, 2026)",
        "is_custom": False,
    },

    # --- Anthropic (Claude 3.5 / Future Claude Code Integration) ---
    # Source: https://docs.anthropic.com/en/docs/about-claude/models
    {
        "rule_id": "anthropic-claude-3-5-sonnet",
        "provider": "anthropic",
        "model_id": "claude-3-5-sonnet",
        "model_pattern": r"^claude-3-5-sonnet.*$",
        "input_cost_per_1m": 3.00,
        "cached_input_cost_per_1m": 0.30,
        "cache_write_cost_per_1m": 3.75,
        "output_cost_per_1m": 15.00,
        "currency": "USD",
        "effective_date": "2024-06-20",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (June 2024)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-3-5-haiku",
        "provider": "anthropic",
        "model_id": "claude-3-5-haiku",
        "model_pattern": r"^claude-3-5-haiku.*$",
        "input_cost_per_1m": 0.80,
        "cached_input_cost_per_1m": 0.08,
        "cache_write_cost_per_1m": 1.00,
        "output_cost_per_1m": 4.00,
        "currency": "USD",
        "effective_date": "2024-11-04",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (Nov 2024)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-3-opus",
        "provider": "anthropic",
        "model_id": "claude-3-opus",
        "model_pattern": r"^claude-3-opus.*$",
        "input_cost_per_1m": 15.00,
        "cached_input_cost_per_1m": 1.50,
        "cache_write_cost_per_1m": 18.75,
        "output_cost_per_1m": 75.00,
        "currency": "USD",
        "effective_date": "2024-03-04",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (Mar 2024)",
        "is_custom": False,
    },
    # --- Anthropic (Claude 4 / 5 Series for Claude Code) ---
    {
        "rule_id": "anthropic-claude-opus-5-5",
        "provider": "anthropic",
        "model_id": "claude-opus-5-5",
        "model_pattern": r"^claude-opus-5-5.*$",
        "input_cost_per_1m": 4.00,
        "cached_input_cost_per_1m": 0.20,
        "cache_write_cost_per_1m": 5.00,
        "output_cost_per_1m": 20.00,
        "currency": "USD",
        "effective_date": "2026-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (Claude Opus 5.5)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-sonnet-5-5",
        "provider": "anthropic",
        "model_id": "claude-sonnet-5-5",
        "model_pattern": r"^claude-sonnet-5-5.*$",
        "input_cost_per_1m": 2.00,
        "cached_input_cost_per_1m": 0.10,
        "cache_write_cost_per_1m": 2.50,
        "output_cost_per_1m": 10.00,
        "currency": "USD",
        "effective_date": "2026-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (Claude Sonnet 5.5)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-haiku-5-5",
        "provider": "anthropic",
        "model_id": "claude-haiku-5-5",
        "model_pattern": r"^claude-haiku-5-5.*$",
        "input_cost_per_1m": 0.10,
        "cached_input_cost_per_1m": 0.01,
        "cache_write_cost_per_1m": 0.125,
        "output_cost_per_1m": 0.50,
        "currency": "USD",
        "effective_date": "2026-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "<=100k",
        "source_url_or_note": "Anthropic Official Pricing (Claude Haiku 5.5 <= 100k)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-haiku-5-5-long",
        "provider": "anthropic",
        "model_id": "claude-haiku-5-5",
        "model_pattern": r"^claude-haiku-5-5.*$",
        "input_cost_per_1m": 0.50,
        "cached_input_cost_per_1m": 0.05,
        "cache_write_cost_per_1m": 0.625,
        "output_cost_per_1m": 2.50,
        "currency": "USD",
        "effective_date": "2026-01-01",
        "effective_to": None,
        "context_threshold_tokens": 100000,
        "tier_name": ">100k",
        "source_url_or_note": "Anthropic Official Pricing (Claude Haiku 5.5 > 100k)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-fable-5-2",
        "provider": "anthropic",
        "model_id": "claude-fable-5-2",
        "model_pattern": r"^claude-fable-5-2.*$",
        "input_cost_per_1m": 8.00,
        "cached_input_cost_per_1m": 0.20,
        "cache_write_cost_per_1m": 10.00,
        "output_cost_per_1m": 40.00,
        "currency": "USD",
        "effective_date": "2026-01-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (Claude Fable 5.2)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-sonnet-4",
        "provider": "anthropic",
        "model_id": "claude-sonnet-4",
        "model_pattern": r"^claude-sonnet-4(?:[.-]\d+)?.*$",
        "input_cost_per_1m": 3.00,
        "cached_input_cost_per_1m": 0.30,
        "cache_write_cost_per_1m": 3.75,
        "output_cost_per_1m": 15.00,
        "currency": "USD",
        "effective_date": "2025-05-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (Claude Sonnet 4 Series)",
        "is_custom": False,
    },
    {
        "rule_id": "anthropic-claude-opus-4",
        "provider": "anthropic",
        "model_id": "claude-opus-4",
        "model_pattern": r"^claude-opus-4(?:[.-][01])?.*$",
        "input_cost_per_1m": 15.00,
        "cached_input_cost_per_1m": 1.50,
        "cache_write_cost_per_1m": 18.75,
        "output_cost_per_1m": 75.00,
        "currency": "USD",
        "effective_date": "2025-05-01",
        "effective_to": None,
        "context_threshold_tokens": None,
        "tier_name": "standard",
        "source_url_or_note": "Anthropic Official Pricing (Claude Opus 4 Series)",
        "is_custom": False,
    },
]


class PricingEngine:
    """
    Core pricing engine for matching rules, calculating costs, and handling
    exchange rates and unpriced model telemetry.
    """

    def __init__(self, db: Any) -> None:
        self.db = db
        self._cached_rules: Optional[list[PricingRule]] = None

    def invalidate_cache(self) -> None:
        """Clear cached rules so newly added or edited rules take effect."""
        self._cached_rules = None

    def seed_default_rules(self, conn: sqlite3.Connection) -> int:
        """
        Seed or sync default official pricing rules.
        Inserts new official rules without overwriting user-customized rules (is_custom = 1).
        Returns count of rules inserted or updated.
        """
        inserted = 0
        for r in OFFICIAL_DEFAULT_RULES:
            cur = conn.execute(
                """
                INSERT INTO pricing_rules (
                    rule_id, provider, model_id, model_pattern,
                    input_cost_per_1m, cached_input_cost_per_1m, cache_write_cost_per_1m,
                    output_cost_per_1m, currency, effective_date, effective_to,
                    context_threshold_tokens, tier_name, source_url_or_note, is_custom
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    provider = excluded.provider,
                    model_id = excluded.model_id,
                    model_pattern = excluded.model_pattern,
                    input_cost_per_1m = excluded.input_cost_per_1m,
                    cached_input_cost_per_1m = excluded.cached_input_cost_per_1m,
                    cache_write_cost_per_1m = excluded.cache_write_cost_per_1m,
                    output_cost_per_1m = excluded.output_cost_per_1m,
                    currency = excluded.currency,
                    effective_date = excluded.effective_date,
                    effective_to = excluded.effective_to,
                    context_threshold_tokens = excluded.context_threshold_tokens,
                    tier_name = excluded.tier_name,
                    source_url_or_note = excluded.source_url_or_note
                WHERE pricing_rules.is_custom = 0
                """,
                (
                    r["rule_id"],
                    r["provider"],
                    r["model_id"],
                    r.get("model_pattern"),
                    r["input_cost_per_1m"],
                    r["cached_input_cost_per_1m"],
                    r.get("cache_write_cost_per_1m", 0.0),
                    r["output_cost_per_1m"],
                    r.get("currency", "USD"),
                    r["effective_date"],
                    r.get("effective_to"),
                    r.get("context_threshold_tokens"),
                    r.get("tier_name", "standard"),
                    r.get("source_url_or_note"),
                    1 if r.get("is_custom") else 0,
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
        return inserted

    def get_all_rules(self, conn: Optional[sqlite3.Connection] = None) -> list[PricingRule]:
        """Fetch all pricing rules ordered by provider, model, and effective date."""
        if self._cached_rules is not None and conn is None:
            return self._cached_rules

        def _fetch(c: sqlite3.Connection) -> list[PricingRule]:
            cursor = c.execute(
                """
                SELECT
                    rule_id, provider, model_id, model_pattern,
                    input_cost_per_1m, cached_input_cost_per_1m, cache_write_cost_per_1m,
                    output_cost_per_1m, currency, effective_date, effective_to,
                    context_threshold_tokens, tier_name, source_url_or_note, is_custom
                FROM pricing_rules
                ORDER BY provider ASC, model_id ASC, effective_date DESC
                """
            )
            rules: list[PricingRule] = []
            for row in cursor.fetchall():
                rules.append(
                    PricingRule(
                        rule_id=row["rule_id"],
                        provider=row["provider"],
                        model_id=row["model_id"],
                        model_pattern=row["model_pattern"],
                        input_cost_per_1m=row["input_cost_per_1m"],
                        cached_input_cost_per_1m=row["cached_input_cost_per_1m"],
                        cache_write_cost_per_1m=row["cache_write_cost_per_1m"] or 0.0,
                        output_cost_per_1m=row["output_cost_per_1m"],
                        currency=row["currency"] or "USD",
                        effective_date=row["effective_date"],
                        effective_to=row["effective_to"],
                        context_threshold_tokens=row["context_threshold_tokens"],
                        tier_name=row["tier_name"] or "standard",
                        source_url_or_note=row["source_url_or_note"],
                        is_custom=bool(row["is_custom"]),
                    )
                )
            return rules

        if conn is not None:
            return _fetch(conn)

        with self.db._get_connection() as c:
            rules = _fetch(c)
            self._cached_rules = rules
            return rules

    def find_matching_rule(
        self,
        provider: str | ToolProvider,
        model_name: Optional[str],
        timestamp: datetime,
        context_tokens: Optional[int] = None,
        conn: Optional[sqlite3.Connection] = None,
    ) -> Optional[PricingRule]:
        """
        Find the most specific valid pricing rule for a provider, model, and timestamp.
        Respects:
        - Date bounds: effective_date <= timestamp_date <= (effective_to or inf).
        - Provider aliases (codex <-> openai, antigravity <-> google).
        - Context thresholds (tiered pricing).
        - Returns None if model is unknown, unstated, or unmapped.
        """
        if not model_name:
            return None

        clean_model = model_name.strip()
        if not clean_model:
            return None

        p_str = provider.value.lower() if isinstance(provider, ToolProvider) else str(provider).lower()
        allowed_providers = PROVIDER_ALIASES.get(p_str, {p_str})

        date_str = timestamp.strftime("%Y-%m-%d") if timestamp else "9999-12-31"
        active_context = max(0, context_tokens or 0)

        rules = self.get_all_rules(conn)
        candidates: list[tuple[int, PricingRule]] = []

        for r in rules:
            r_prov = r.provider.lower()
            if r_prov not in allowed_providers:
                continue

            # 1. Effective date check
            if r.effective_date > date_str:
                continue
            if r.effective_to and r.effective_to < date_str:
                continue

            # 2. Model match: Exact, or Regex pattern
            match_score = 0
            if r.model_id.lower() == clean_model.lower():
                match_score = 100
            elif r.model_pattern:
                try:
                    if re.match(r.model_pattern, clean_model, re.IGNORECASE):
                        match_score = 50
                except re.error:
                    pass

            if match_score == 0:
                continue

            # 3. Context threshold check
            if r.context_threshold_tokens is not None:
                if active_context > r.context_threshold_tokens:
                    match_score += 20  # Prefer matched threshold
                else:
                    # Threshold not reached, this rule does not apply
                    continue
            else:
                match_score += 10

            candidates.append((match_score, r))

        if not candidates:
            return None

        # Sort descending by score, then by effective_date descending
        candidates.sort(key=lambda item: (item[0], item[1].effective_date), reverse=True)
        return candidates[0][1]

    def calculate_event_cost(
        self,
        event: NormalizedUsageEvent,
        conn: Optional[sqlite3.Connection] = None,
    ) -> Optional[CostBreakdown]:
        """
        Calculate cost breakdown for a NormalizedUsageEvent.
        Returns None if event has no tokens, no model, or no matching pricing rule.
        """
        # If no tokens recorded, cannot calculate cost
        if event.input_tokens is None and event.output_tokens is None:
            return None

        # Determine context/input size for tiered pricing evaluation:
        # For OpenAI and Gemini, tiered pricing applies based on request prompt/input tokens.
        ctx = event.input_tokens
        if ctx is None:
            ctx = event.context_size_tokens or event.estimated_context_tokens

        rule = self.find_matching_rule(
            provider=event.provider,
            model_name=event.model_name,
            timestamp=event.timestamp,
            context_tokens=ctx,
            conn=conn,
        )
        if not rule:
            return None

        in_tok = event.input_tokens or 0
        c_in_tok = event.cached_input_tokens or 0
        c_wr_tok = event.cache_write_tokens or 0
        out_tok = event.output_tokens or 0

        u_cost, c_cost, w_cost, o_cost, t_cost = calculate_cost_decimal(
            input_tokens=in_tok,
            cached_input_tokens=c_in_tok,
            cache_write_tokens=c_wr_tok,
            output_tokens=out_tok,
            input_rate=rule.input_cost_per_1m,
            cached_rate=rule.cached_input_cost_per_1m,
            cache_write_rate=rule.cache_write_cost_per_1m,
            output_rate=rule.output_cost_per_1m,
        )

        uncached_tok = max(0, in_tok - c_in_tok)

        return CostBreakdown(
            uncached_input_tokens=uncached_tok,
            cached_input_tokens=c_in_tok,
            cache_write_tokens=c_wr_tok,
            output_tokens=out_tok,
            input_cost_usd=u_cost,
            cached_input_cost_usd=c_cost,
            cache_write_cost_usd=w_cost,
            output_cost_usd=o_cost,
            total_cost_usd=t_cost,
            rule_id=rule.rule_id,
            rule_model_id=rule.model_id,
            confidence=event.model_confidence,
        )

    def recalculate_all_costs(self) -> dict[str, Any]:
        """
        Recalculate costs for all events and sessions across the database.
        Runs atomically inside a transaction.
        Returns summary of recalculation.
        """
        self.invalidate_cache()

        with self.db.transaction() as conn:
            # 1. Fetch all events that have tokens
            cursor = conn.execute(
                """
                SELECT
                    event_id, internal_session_id, provider,
                    source_file_path, timestamp, model_name, model_confidence,
                    input_tokens, cached_input_tokens, cache_write_tokens,
                    output_tokens, reasoning_output_tokens, context_window_capacity,
                    context_size_tokens, estimated_context_tokens, is_compaction_event,
                    actual_api_call_count, estimated_api_call_count, usage_record_count,
                    raw_event_type
                FROM usage_events
                WHERE input_tokens IS NOT NULL OR output_tokens IS NOT NULL
                """
            )
            rows = cursor.fetchall()

            updates: list[tuple[Optional[float], str]] = []
            priced_events_count = 0
            unpriced_events_count = 0

            for r in rows:
                raw_sid = r["internal_session_id"].split(":", 1)[1] if ":" in r["internal_session_id"] else r["internal_session_id"]
                event = NormalizedUsageEvent(
                    event_id=r["event_id"],
                    internal_session_id=r["internal_session_id"],
                    raw_session_id=raw_sid,
                    provider=ToolProvider(r["provider"]),
                    source_file_path=r["source_file_path"],
                    timestamp=datetime.fromisoformat(r["timestamp"]),
                    model_name=r["model_name"],
                    model_confidence=ConfidenceLevel(r["model_confidence"]),
                    input_tokens=r["input_tokens"],
                    cached_input_tokens=r["cached_input_tokens"],
                    cache_write_tokens=r["cache_write_tokens"],
                    output_tokens=r["output_tokens"],
                    reasoning_output_tokens=r["reasoning_output_tokens"],
                    context_window_capacity=r["context_window_capacity"],
                    context_size_tokens=r["context_size_tokens"],
                    estimated_context_tokens=r["estimated_context_tokens"],
                    is_compaction_event=bool(r["is_compaction_event"]),
                    actual_api_call_count=r["actual_api_call_count"],
                    estimated_api_call_count=r["estimated_api_call_count"],
                    usage_record_count=r["usage_record_count"] or 1,
                    raw_event_type=r["raw_event_type"],
                )

                cost_res = self.calculate_event_cost(event, conn=conn)
                if cost_res is not None:
                    updates.append((cost_res.total_cost_usd, event.event_id))
                    priced_events_count += 1
                else:
                    updates.append((None, event.event_id))
                    unpriced_events_count += 1

            # 2. Batch update usage_events
            if updates:
                conn.executemany(
                    "UPDATE usage_events SET estimated_cost_usd = ? WHERE event_id = ?",
                    updates,
                )

            # 3. Recalculate sessions
            sess_cursor = conn.execute(
                """
                SELECT
                    s.internal_session_id,
                    COUNT(e.event_id) as total_events,
                    COUNT(CASE WHEN e.input_tokens IS NOT NULL OR e.output_tokens IS NOT NULL THEN 1 END) as token_events,
                    COUNT(e.estimated_cost_usd) as priced_events,
                    SUM(e.estimated_cost_usd) as total_cost
                FROM sessions s
                LEFT JOIN usage_events e ON s.internal_session_id = e.internal_session_id
                GROUP BY s.internal_session_id
                """
            )
            sess_rows = sess_cursor.fetchall()

            sess_updates: list[tuple[Optional[float], str, Optional[float], str, str]] = []
            now_iso = datetime.now(timezone.utc).isoformat()

            calculated_sessions = 0
            partial_sessions = 0
            unpriced_sessions = 0

            for srow in sess_rows:
                sid = srow["internal_session_id"]
                token_events = srow["token_events"] or 0
                priced_events = srow["priced_events"] or 0
                sum_cost = srow["total_cost"]

                if token_events == 0:
                    status = "NO_TOKENS"
                    cost_val = None
                    coverage = None
                elif priced_events == 0:
                    status = "UNPRICED"
                    cost_val = None
                    coverage = 0.0
                    unpriced_sessions += 1
                elif priced_events == token_events:
                    status = "CALCULATED"
                    cost_val = round(float(sum_cost), 6) if sum_cost is not None else 0.0
                    coverage = 1.0
                    calculated_sessions += 1
                else:
                    status = "PARTIAL"
                    cost_val = round(float(sum_cost), 6) if sum_cost is not None else 0.0
                    coverage = round(priced_events / token_events, 4)
                    partial_sessions += 1

                sess_updates.append((cost_val, status, coverage, now_iso, sid))

            conn.executemany(
                """
                UPDATE sessions SET
                    estimated_cost_usd = ?,
                    cost_status = ?,
                    cost_coverage_ratio = ?,
                    updated_at = ?
                WHERE internal_session_id = ?
                """,
                sess_updates,
            )

        return {
            "total_events_processed": len(rows),
            "priced_events": priced_events_count,
            "unpriced_events": unpriced_events_count,
            "total_sessions": len(sess_rows),
            "calculated_sessions": calculated_sessions,
            "partial_sessions": partial_sessions,
            "unpriced_sessions": unpriced_sessions,
        }

    def get_unpriced_models_summary(
        self, conn: Optional[sqlite3.Connection] = None
    ) -> list[dict[str, Any]]:
        """
        Identify distinct models in usage_events that cannot be priced, with event counts
        and reasons.
        """
        def _fetch(c: sqlite3.Connection) -> list[dict[str, Any]]:
            cursor = c.execute(
                """
                SELECT
                    provider,
                    model_name,
                    model_confidence,
                    COUNT(*) as event_count,
                    SUM(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)) as total_tokens
                FROM usage_events
                WHERE estimated_cost_usd IS NULL
                  AND (input_tokens IS NOT NULL OR output_tokens IS NOT NULL)
                GROUP BY provider, model_name, model_confidence
                ORDER BY event_count DESC
                """
            )
            results: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                m_name = row["model_name"]
                provider = row["provider"]
                if not m_name:
                    reason = "モデル名未記録（ログ内にモデル情報が存在しません）"
                    en_reason = "Model name not recorded in log stream"
                elif m_name in ("gpt-6.1-sol", "codex-auto-review"):
                    reason = f"Codex内部プレビューモデル（公認API料金未定義・カスタム料金設定可能）"
                    en_reason = f"Internal Codex preview model (no official API price; custom rule can be set)"
                elif "Gemini 3.8" in m_name or "Gemini 4" in m_name:
                    reason = f"Antigravityプレビューモデル（公認API料金未定義・カスタム料金設定可能）"
                    en_reason = f"Antigravity preview model (no official API price; custom rule can be set)"
                else:
                    reason = "料金マスターに該当ルールがありません（設定画面から登録可能）"
                    en_reason = "No matching pricing rule found in master (can be added in Settings)"

                results.append({
                    "provider": provider,
                    "model_name": m_name or "—",
                    "model_confidence": row["model_confidence"],
                    "event_count": row["event_count"],
                    "total_tokens": row["total_tokens"] or 0,
                    "reason": reason,
                    "reason_en": en_reason,
                })
            return results

        if conn is not None:
            return _fetch(conn)
        with self.db._get_connection() as c:
            return _fetch(c)
