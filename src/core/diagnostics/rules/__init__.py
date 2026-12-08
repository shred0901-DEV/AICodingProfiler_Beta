"""Diagnostic rules collection."""

from src.core.diagnostics.rules.broad_search import BroadFileSearchRule
from src.core.diagnostics.rules.cache_efficiency import CacheEfficiencyRule
from src.core.diagnostics.rules.compaction import FrequentCompactionRule
from src.core.diagnostics.rules.context_bloat import ContextBloatRule
from src.core.diagnostics.rules.repeated_command import RepeatedCommandRule
from src.core.diagnostics.rules.repeated_read import RepeatedFileReadRule
from src.core.diagnostics.rules.truncated_output import TruncatedOutputRule

__all__ = [
    "ContextBloatRule",
    "FrequentCompactionRule",
    "CacheEfficiencyRule",
    "BroadFileSearchRule",
    "RepeatedFileReadRule",
    "TruncatedOutputRule",
    "RepeatedCommandRule",
]
