"""Safe CLI Execution Runner.

Provides process isolation, strict non-interactive execution, parameter array invocations,
stdin streaming, timeout/cancellation handling, output size capping, and secret sanitization.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Callable, Optional

from src.core.diagnostics.sanitizer import sanitize_command

logger = logging.getLogger(__name__)


def find_cli_executable(name: str) -> Optional[str]:
    """
    Locate an executable binary or command shim safely.
    Checks PATH and standard install locations on Windows.
    """
    # 1. Standard which lookup
    found = shutil.which(name)
    if found:
        return found

    # 2. Windows specific extensions check
    if os.name == "nt":
        for ext in [".exe", ".cmd", ".bat"]:
            full_name = f"{name}{ext}"
            found = shutil.which(full_name)
            if found:
                return found

        # 3. Check common paths (e.g. AppData/Roaming/npm, etc.)
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            programs_dir = Path(local_app_data) / "Programs"
            for ext in [".exe", ".cmd"]:
                candidates = list(programs_dir.glob(f"**/{name}{ext}"))
                if candidates and candidates[0].is_file():
                    return str(candidates[0])

        app_data = os.environ.get("APPDATA")
        if app_data:
            npm_dir = Path(app_data) / "npm"
            for ext in [".exe", ".cmd", ""]:
                candidate = npm_dir / f"{name}{ext}"
                if candidate.is_file():
                    return str(candidate)

    return None


BATCH_INJECTION_CHARS = set("&|<>\r\n")


def validate_safe_args(args: list[str], is_batch: bool = False) -> None:
    """Validate that CLI arguments do not contain dangerous shell injection characters."""
    for i, arg in enumerate(args):
        if "\r" in arg or "\n" in arg:
            raise ValueError(f"Newline detected in CLI argument {i}")
        if is_batch and any(c in BATCH_INJECTION_CHARS for c in arg):
            raise ValueError(f"Potentially unsafe shell character detected in batch argument {i}: {arg!r}")


class SafeCliRunner:
    """Safely executes external CLI tools with isolation and security guarantees."""

    DEFAULT_TIMEOUT_SECONDS = 120
    MAX_OUTPUT_BYTES = 5 * 1024 * 1024  # 5 MB cap

    @classmethod
    def run_cli(
        cls,
        executable_path: str,
        args: list[str],
        input_text: Optional[str] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        custom_cwd: Optional[Path] = None,
        env_vars: Optional[dict[str, str]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[int, str, str]:
        """
        Execute CLI binary without invoking shell.
        Returns: (return_code, stdout_str, stderr_str)
        """
        # Build command array safely (never pass arbitrary shell strings)
        is_windows_batch = os.name == "nt" and (
            executable_path.lower().endswith(".cmd") or executable_path.lower().endswith(".bat")
        )
        validate_safe_args(args, is_batch=is_windows_batch)

        if is_windows_batch:
            # On Windows, run batch shims via cmd.exe /c without shell=True
            cmd_list = ["cmd.exe", "/c", executable_path] + list(args)
        else:
            cmd_list = [executable_path] + list(args)

        # Prepare isolated working directory if not supplied
        isolated_dir_obj = None
        work_dir = custom_cwd
        if not work_dir:
            isolated_dir_obj = tempfile.TemporaryDirectory(prefix="aicodingprofiler_cli_")
            work_dir = Path(isolated_dir_obj.name)

        # Sanitize environment (inherit base env, apply custom overrides)
        current_env = os.environ.copy()
        if env_vars:
            current_env.update(env_vars)

        # Prevent interactive prompts
        current_env["CI"] = "1"
        current_env["NONINTERACTIVE"] = "1"

        proc = None
        stdout_data = b""
        stderr_data = b""
        return_code = -1

        try:
            logger.info("Starting safe CLI process: %s", cmd_list[0])
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            proc = subprocess.Popen(
                cmd_list,
                stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(work_dir),
                env=current_env,
                shell=False,
                creationflags=creationflags,
            )

            input_bytes = input_text.encode("utf-8") if input_text is not None else None

            # Threaded cancellation watcher
            cancel_timer: Optional[threading.Timer] = None
            if cancel_check:
                def _poll_cancel():
                    if cancel_check():
                        cls._terminate_process_tree(proc)
                # Poll every 500ms
                def _loop_check():
                    if proc.poll() is None:
                        _poll_cancel()
                        t = threading.Timer(0.5, _loop_check)
                        t.daemon = True
                        t.start()
                _loop_check()

            try:
                raw_stdout, raw_stderr = proc.communicate(
                    input=input_bytes, timeout=timeout_seconds
                )
                stdout_data = raw_stdout[: cls.MAX_OUTPUT_BYTES]
                stderr_data = raw_stderr[: cls.MAX_OUTPUT_BYTES]
                return_code = proc.returncode
            except subprocess.TimeoutExpired:
                cls._terminate_process_tree(proc)
                proc.communicate()
                return_code = -1
                stderr_data = f"Execution timed out after {timeout_seconds} seconds.".encode("utf-8")

        except Exception as e:
            logger.error("Exception during CLI execution: %s", e)
            return_code = -1
            stderr_data = str(e).encode("utf-8")

        finally:
            if isolated_dir_obj:
                for _ in range(3):
                    try:
                        isolated_dir_obj.cleanup()
                        break
                    except Exception:
                        import time
                        time.sleep(0.1)

        stdout_str = stdout_data.decode("utf-8", errors="replace")
        stderr_str = stderr_data.decode("utf-8", errors="replace")

        # Sanitize error messages (mask secrets)
        sanitized_stderr = sanitize_command(stderr_str, max_length=2000) or ""

        return return_code, stdout_str, sanitized_stderr

    @classmethod
    def _terminate_process_tree(cls, proc: subprocess.Popen) -> None:
        """Forcefully kill process and all descendants."""
        if proc.poll() is not None:
            return
        try:
            # First kill directly via OS signal/Win32 TerminateProcess
            proc.kill()
        except Exception:
            pass

        # On Windows, optionally clean up child subprocess tree if any was spawned
        if os.name == "nt" and proc.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=2,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                pass
