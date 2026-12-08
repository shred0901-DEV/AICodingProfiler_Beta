"""Project Inspector Diagnostic Rules."""

from src.core.inspector.rules.base import BaseInspectorRule, InspectorContext
from src.core.inspector.rules.search_ignore import SearchIgnoreCoverageRule
from src.core.inspector.rules.generated_artifacts import GeneratedArtifactsRule
from src.core.inspector.rules.large_docs import LargeDocumentationRule
from src.core.inspector.rules.duplicate_instructions import DuplicateInstructionFilesRule
from src.core.inspector.rules.deep_directory import DeepDirectoryRule
from src.core.inspector.rules.scope_link import ProjectScanScopeRule

__all__ = [
    "BaseInspectorRule",
    "InspectorContext",
    "SearchIgnoreCoverageRule",
    "GeneratedArtifactsRule",
    "LargeDocumentationRule",
    "DuplicateInstructionFilesRule",
    "DeepDirectoryRule",
    "ProjectScanScopeRule",
]
