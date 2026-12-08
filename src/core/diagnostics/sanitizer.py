"""Sanitization and privacy protection utilities for diagnostic rule engine."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

# Regex for common API keys and tokens
API_KEY_PATTERNS = [
    re.compile(r"sk-[a-zA-Z0-9_\-]{20,}"),                          # OpenAI / standard secret keys
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),                         # Google API keys
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{36,}"),                    # GitHub tokens
    re.compile(r"Bearer\s+[a-zA-Z0-9_\-\.]{16,}", re.IGNORECASE),   # Bearer tokens
    re.compile(r"(?:api[-_]?key|secret|password|token)\s*[:=]\s*['\"]?([a-zA-Z0-9_\-\.]{8,})['\"]?", re.IGNORECASE),
]

# Sensitive environment variables in command lines
SENSITIVE_ENV_PATTERN = re.compile(
    r"\b([A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH)[A-Z0-9_]*)=([^\s;&|]+)",
    re.IGNORECASE,
)

# User home directory paths pattern
USER_HOME_WINDOWS_PATTERN = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/]+[\\/]", re.IGNORECASE)
USER_HOME_POSIX_PATTERN = re.compile(r"/home/[^/]+/", re.IGNORECASE)


def sanitize_path(path_str: Optional[str]) -> Optional[str]:
    """
    Sanitize file path to remove personal user names while retaining project structure.
    E.g. 'C:\\Users\\john\\Dev\\Project\\file.py' -> '~/Dev/Project/file.py'
    """
    if not path_str:
        return None
    s = str(path_str).strip()
    if not s:
        return None

    # Replace user directory with ~
    s = USER_HOME_WINDOWS_PATTERN.sub("~/", s)
    s = USER_HOME_POSIX_PATTERN.sub("~/", s)
    # Normalize slashes
    s = s.replace("\\", "/")
    return s


def sanitize_command(command_str: Optional[str], max_length: int = 160) -> Optional[str]:
    """
    Sanitize shell command string:
    - Removes secrets, API keys, and sensitive environment variables
    - Replaces user home directories
    - Truncates excessively long command arguments to prevent saving bulky prompts/data
    """
    if not command_str:
        return None
    s = str(command_str).strip()
    if not s:
        return None

    # 1. Mask sensitive environment variables (KEY=xxxx -> KEY=***)
    s = SENSITIVE_ENV_PATTERN.sub(r"\1=***", s)

    # 2. Mask known API key patterns
    for pat in API_KEY_PATTERNS:
        s = pat.sub("[REDACTED_SECRET]", s)

    # 3. Sanitize personal user home paths
    s = USER_HOME_WINDOWS_PATTERN.sub("~/", s)
    s = USER_HOME_POSIX_PATTERN.sub("~/", s)

    # 4. Collapse multiple spaces / newlines
    s = re.sub(r"\s+", " ", s).strip()

    # 5. Truncate if too long (commands should be summaries, not full payload data)
    if len(s) > max_length:
        s = s[: max_length - 3] + "..."

    return s
