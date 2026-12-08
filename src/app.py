"""Main desktop application entry point for AI Coding Profiler using pywebview."""

from __future__ import annotations

import argparse
import ctypes
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import webview

from src.core.database import Database
from src.services.profiler_service import ProfilerService
from src.ui.bridge import ProfilerApiBridge

_APP_ROOT = Path(__file__).resolve().parent.parent
_LOG_FILE_PATH = _APP_ROOT / "data" / "app.log"


def _configure_logging() -> None:
    """Configure logging safely for both console (python) and windowless (pythonw) runs."""
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))

    try:
        _LOG_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                _LOG_FILE_PATH,
                maxBytes=2 * 1024 * 1024,
                backupCount=2,
                encoding="utf-8",
            )
        )
    except Exception:
        pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers if handlers else None,
    )


def _show_error_dialog(message: str) -> None:
    """Show a native Windows error dialog when running without a console."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.MessageBoxW(0, message, "AI Coding Profiler", 0x10)
    except Exception:
        pass


_configure_logging()
logger = logging.getLogger("ai_coding_profiler")


def get_ui_dist_path() -> Path:
    """Resolve path to local UI distribution index.html."""
    current_dir = Path(__file__).resolve().parent
    dist_html = current_dir / "ui" / "dist" / "index.html"
    if not dist_html.exists():
        # Fallback check relative to workspace
        workspace_dist = Path("src") / "ui" / "dist" / "index.html"
        if workspace_dist.exists():
            return workspace_dist.resolve()
    return dist_html


def run_app(
    db_path: str | None = None,
    sync_on_start: bool = True,
    sync_only: bool = False,
    debug: bool = False,
) -> int:
    """Launch Profiler desktop window or execute sync-only CLI."""
    db = Database(db_path)
    service = ProfilerService(db)

    if sync_only:
        logger.info("Executing synchronous log synchronization (--sync-only)...")
        results = service.sync_all_logs()
        logger.info(f"Sync completed: {results}")
        overview = service.get_overview_data()
        stats = overview["stats"]
        print("\n=== AI Coding Profiler Overview Summary ===")
        print(f"Total Sessions:   {stats['total_sessions']} ({stats['parsed_sessions']} parsed, {stats['unparsed_sessions']} unparsed)")
        print(f"Input Tokens:     {stats['total_input_tokens']:,}")
        print(f"Cached Input:     {stats['total_cached_tokens']:,}")
        print(f"Output Tokens:    {stats['total_output_tokens']:,}")
        print(f"Model Responses:  {stats['total_usage_records']:,}")
        print(f"Compactions:      {stats['total_compactions']}")
        return 0

    ui_html_path = get_ui_dist_path()
    if not ui_html_path.exists():
        logger.error(f"UI distribution file not found at: {ui_html_path}")
        return 1

    bridge = ProfilerApiBridge(service)

    # Launch initial sync in background if requested
    if sync_on_start:
        logger.info("Initiating background log sync...")
        service.start_background_sync()

    logger.info(f"Loading UI from {ui_html_path.as_uri()}")

    window = webview.create_window(
        title="AI Coding Profiler",
        url=ui_html_path.as_uri(),
        js_api=bridge,
        width=1366,
        height=850,
        min_size=(1024, 700),
        background_color="#020617",
    )

    # Configure portable WebView2 storage inside <app_root>/data/.webview
    app_root = Path(__file__).resolve().parent.parent
    webview_storage_dir = app_root / "data" / ".webview"
    webview_storage_dir.mkdir(parents=True, exist_ok=True)

    webview.start(
        debug=debug,
        storage_path=str(webview_storage_dir),
        private_mode=False,
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Coding Profiler Desktop Application")
    parser.add_argument("--db", type=str, default=None, help="Path to SQLite database file")
    parser.add_argument("--no-sync", action="store_true", help="Do not trigger auto-sync on launch")
    parser.add_argument("--sync-only", action="store_true", help="Run log synchronization in console and exit")
    parser.add_argument("--dev", action="store_true", help="Enable WebView developer tools")

    args = parser.parse_args()

    try:
        exit_code = run_app(
            db_path=args.db,
            sync_on_start=not args.no_sync,
            sync_only=args.sync_only,
            debug=args.dev,
        )
    except Exception as exc:
        logger.exception("Unhandled exception during application launch: %s", exc)
        if not args.sync_only and sys.stderr is None:
            _show_error_dialog(
                f"Failed to start AI Coding Profiler:\n{exc}\n\nSee log file for details:\n{_LOG_FILE_PATH}"
            )
        sys.exit(1)

    if exit_code != 0 and not args.sync_only and sys.stderr is None:
        _show_error_dialog(
            f"AI Coding Profiler exited with error code {exit_code}.\n\nSee log file for details:\n{_LOG_FILE_PATH}"
        )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
