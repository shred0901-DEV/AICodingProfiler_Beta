"""pywebview JavaScript-Python API Bridge."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from src.services.profiler_service import ProfilerService

logger = logging.getLogger(__name__)


def _to_json_safe(obj: Any) -> Any:
    """Ensure all nested values (especially datetime) are completely JSON serializable."""
    try:
        return json.loads(
            json.dumps(obj, default=lambda o: o.isoformat() if hasattr(o, "isoformat") else str(o))
        )
    except Exception:
        return obj


class ProfilerApiBridge:
    """
    Exposes Python backend methods to pywebview frontend via `window.pywebview.api`.
    Thread-safe and error-resilient.
    """

    def __init__(self, service: Optional[ProfilerService] = None) -> None:
        self.service = service or ProfilerService()

    def get_overview(self, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Fetch overview metrics, trends, and comparison data.
        params: { provider, date_from, date_to, project_path }
        """
        try:
            p = params or {}
            data = self.service.get_overview_data(
                provider=p.get("provider"),
                date_from=p.get("date_from"),
                date_to=p.get("date_to"),
                project_path=p.get("project_path"),
            )
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_overview")
            return {"success": False, "error": str(e)}

    def get_sessions(self, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Fetch paginated list of sessions.
        params: { provider, project_path, date_from, date_to, search_text, has_tokens_only, cost_status, sort_by, sort_desc, page, page_size }
        """
        try:
            p = params or {}
            data = self.service.get_sessions_page(
                provider=p.get("provider"),
                project_path=p.get("project_path"),
                date_from=p.get("date_from"),
                date_to=p.get("date_to"),
                search_text=p.get("search_text"),
                has_tokens_only=p.get("has_tokens_only"),
                cost_status=p.get("cost_status"),
                sort_by=p.get("sort_by", "started_at"),
                sort_desc=p.get("sort_desc", True),
                page=int(p.get("page", 1)),
                page_size=int(p.get("page_size", 20)),
            )
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_sessions")
            return {"success": False, "error": str(e)}

    def get_session_detail(self, internal_session_id: str) -> dict[str, Any]:
        """
        Fetch detailed view of a session including context timeline and confidence data.
        """
        try:
            data = self.service.get_session_detail(internal_session_id)
            if not data:
                return {"success": False, "error": f"Session not found: {internal_session_id}"}
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception(f"Error in get_session_detail for {internal_session_id}")
            return {"success": False, "error": str(e)}

    def get_settings(self) -> dict[str, Any]:
        """Fetch settings, directory detection, and catalog stats."""
        try:
            data = self.service.get_settings_data()
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_settings")
            return {"success": False, "error": str(e)}

    def get_pricing_rules(self) -> dict[str, Any]:
        """Fetch list of pricing rules."""
        try:
            rules = self.service.get_pricing_rules()
            return _to_json_safe({"success": True, "data": rules})
        except Exception as e:
            logger.exception("Error in get_pricing_rules")
            return {"success": False, "error": str(e)}

    def save_pricing_rule(self, rule_data: dict[str, Any]) -> dict[str, Any]:
        """Add or update a pricing rule."""
        try:
            self.service.save_pricing_rule(rule_data)
            return {"success": True}
        except Exception as e:
            logger.exception("Error in save_pricing_rule")
            return {"success": False, "error": str(e)}

    def delete_pricing_rule(self, rule_id: str) -> dict[str, Any]:
        """Delete a pricing rule."""
        try:
            deleted = self.service.delete_pricing_rule(rule_id)
            return {"success": True, "deleted": deleted}
        except Exception as e:
            logger.exception("Error in delete_pricing_rule")
            return {"success": False, "error": str(e)}

    def reset_pricing_rules(self) -> dict[str, Any]:
        """Reset pricing rules to defaults."""
        try:
            count = self.service.reset_pricing_rules()
            return {"success": True, "count": count}
        except Exception as e:
            logger.exception("Error in reset_pricing_rules")
            return {"success": False, "error": str(e)}

    def save_app_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Save settings dictionary (exchange rates, subscriptions)."""
        try:
            self.service.save_app_settings(settings)
            return {"success": True}
        except Exception as e:
            logger.exception("Error in save_app_settings")
            return {"success": False, "error": str(e)}

    def recalculate_costs(self) -> dict[str, Any]:
        """Recompute costs across all sessions and events."""
        try:
            summary = self.service.recalculate_all_costs()
            return _to_json_safe({"success": True, "data": summary})
        except Exception as e:
            logger.exception("Error in recalculate_costs")
            return {"success": False, "error": str(e)}

    def start_sync(self) -> dict[str, Any]:
        """Trigger background log scan and ingestion."""
        try:
            started = self.service.start_background_sync()
            return {"success": True, "started": started}
        except Exception as e:
            logger.exception("Error in start_sync")
            return {"success": False, "error": str(e)}

    def get_sync_status(self) -> dict[str, Any]:
        """Get live progress of background scan."""
        try:
            p = self.service.progress
            res = {
                "success": True,
                "data": {
                    "is_syncing": p.is_syncing,
                    "progress_percent": p.progress_percent,
                    "current_action": p.current_action,
                    "items_completed": p.items_completed,
                    "total_items": p.total_items,
                    "events_inserted": p.events_inserted,
                    "errors": p.errors,
                    "started_at": p.started_at.isoformat() if p.started_at else None,
                    "finished_at": p.finished_at.isoformat() if p.finished_at else None,
                },
            }
            return _to_json_safe(res)
        except Exception as e:
            logger.exception("Error in get_sync_status")
            return {"success": False, "error": str(e)}

    # --- Diagnostics API ---

    def get_diagnostics(self, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Fetch filtered and paginated diagnostic findings.
        params: { severity, confidence, provider, rule_id, project_path, limit, offset }
        """
        try:
            p = params or {}
            data = self.service.get_diagnostics(
                severity=p.get("severity"),
                confidence=p.get("confidence"),
                provider=p.get("provider"),
                rule_id=p.get("rule_id"),
                project_path=p.get("project_path"),
                session_query=p.get("session_query"),
                limit=int(p.get("limit", 50)),
                offset=int(p.get("offset", 0)),
            )
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_diagnostics")
            return {"success": False, "error": str(e)}

    def get_session_diagnostics(self, internal_session_id: str) -> dict[str, Any]:
        """Fetch all diagnostics for a specific session."""
        try:
            data = self.service.get_session_diagnostics(internal_session_id)
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception(f"Error in get_session_diagnostics for {internal_session_id}")
            return {"success": False, "error": str(e)}

    def get_diagnostic_stats(
        self, filters: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Fetch summary stats of diagnostic findings with optional filters."""
        try:
            f = filters or {}
            data = self.service.get_diagnostic_stats(
                severity=f.get("severity") or None,
                confidence=f.get("confidence") or None,
                provider=f.get("provider") or None,
                rule_id=f.get("rule_id") or None,
                project_path=f.get("project_path") or None,
                session_query=f.get("session_query") or None,
            )
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_diagnostic_stats")
            return {"success": False, "error": str(e)}

    def get_distinct_projects(self) -> dict[str, Any]:
        """Fetch unique non-empty project paths."""
        try:
            data = self.service.db.get_distinct_projects()
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_distinct_projects")
            return {"success": False, "error": str(e)}

    def run_diagnostics(self, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Manually trigger inefficiency diagnostic evaluation."""
        try:
            p = params or {}
            session_ids = p.get("session_ids")
            data = self.service.run_diagnostics(session_ids)
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in run_diagnostics")
            return {"success": False, "error": str(e)}

    # --- Project Inspector API ---

    def get_inspector_overview(self) -> dict[str, Any]:
        """Fetch registered projects and candidate projects."""
        try:
            data = self.service.get_inspector_overview()
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_inspector_overview")
            return {"success": False, "error": str(e)}

    def register_inspector_project(self, params: dict[str, Any]) -> dict[str, Any]:
        """Register a new directory path for inspection."""
        try:
            path = params.get("project_path") if isinstance(params, dict) else str(params)
            if not path:
                return {"success": False, "error": "No project path provided"}
            data = self.service.register_inspector_project(path)
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in register_inspector_project")
            return {"success": False, "error": str(e)}

    def unregister_inspector_project(self, project_id: str) -> dict[str, Any]:
        """Unregister a project and remove its diagnostic records."""
        try:
            deleted = self.service.unregister_inspector_project(project_id)
            return {"success": True, "deleted": deleted}
        except Exception as e:
            logger.exception(f"Error in unregister_inspector_project for {project_id}")
            return {"success": False, "error": str(e)}

    def start_inspector_scan(self, params: dict[str, Any]) -> dict[str, Any]:
        """Trigger asynchronous directory scan and static diagnosis."""
        try:
            project_id = params.get("project_id")
            options = params.get("options")
            if not project_id:
                return {"success": False, "error": "project_id is required"}
            res = self.service.start_inspector_scan(project_id, options)
            return _to_json_safe({"success": True, "data": res})
        except Exception as e:
            logger.exception(f"Error in start_inspector_scan for {params}")
            return {"success": False, "error": str(e)}

    def cancel_inspector_scan(self, project_id: str) -> dict[str, Any]:
        """Cancel an in-progress scan."""
        try:
            cancelled = self.service.cancel_inspector_scan(project_id)
            return {"success": True, "cancelled": cancelled}
        except Exception as e:
            logger.exception(f"Error in cancel_inspector_scan for {project_id}")
            return {"success": False, "error": str(e)}

    def get_inspector_scan_progress(self, project_id: str) -> dict[str, Any]:
        """Get live progress of ongoing scan."""
        try:
            prog = self.service.get_inspector_scan_progress(project_id)
            return _to_json_safe({"success": True, "data": prog})
        except Exception as e:
            logger.exception(f"Error in get_inspector_scan_progress for {project_id}")
            return {"success": False, "error": str(e)}

    def get_inspector_project_detail(self, project_id: str) -> dict[str, Any]:
        """Fetch project registration, latest scan summary, and findings."""
        try:
            data = self.service.get_inspector_project_detail(project_id)
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception(f"Error in get_inspector_project_detail for {project_id}")
            return {"success": False, "error": str(e)}

    def get_inspector_scans(self, project_id: str) -> dict[str, Any]:
        """Fetch historical scans for project."""
        try:
            data = self.service.get_inspector_scans(project_id)
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception(f"Error in get_inspector_scans for {project_id}")
            return {"success": False, "error": str(e)}

    def get_inspector_scan(self, scan_id: str) -> dict[str, Any]:
        """Fetch specific scan snapshot by scan_id."""
        try:
            data = self.service.get_inspector_scan(scan_id)
            if not data:
                return {"success": False, "error": f"Scan not found: {scan_id}"}
            findings = self.service.db.get_inspector_findings(data["project_id"], scan_id=scan_id)
            return _to_json_safe({"success": True, "data": {"scan": data, "findings": findings}})
        except Exception as e:
            logger.exception(f"Error in get_inspector_scan for {scan_id}")
            return {"success": False, "error": str(e)}

    def delete_inspector_scan(self, scan_id: str) -> dict[str, Any]:
        """Delete scan snapshot from SQLite without touching project files on disk."""
        try:
            deleted = self.service.delete_inspector_scan(scan_id)
            return {"success": True, "deleted": deleted}
        except Exception as e:
            logger.exception(f"Error in delete_inspector_scan for {scan_id}")
            return {"success": False, "error": str(e)}

    def compare_inspector_scans(self, params: dict[str, Any]) -> dict[str, Any]:
        """Compare two inspector scans."""
        try:
            project_id = params.get("project_id")
            before_scan_id = params.get("before_scan_id")
            after_scan_id = params.get("after_scan_id")
            if not project_id or not before_scan_id or not after_scan_id:
                return {"success": False, "error": "project_id, before_scan_id, and after_scan_id are required"}
            data = self.service.compare_inspector_scans(
                project_id=project_id,
                before_scan_id=before_scan_id,
                after_scan_id=after_scan_id,
            )
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in compare_inspector_scans")
            return {"success": False, "error": str(e)}

    def compare_session_usage(self, params: dict[str, Any]) -> dict[str, Any]:
        """Compare session usage metrics across two periods."""
        try:
            before_start = params.get("before_start")
            before_end = params.get("before_end")
            after_start = params.get("after_start")
            after_end = params.get("after_end")
            if not before_start or not before_end or not after_start or not after_end:
                return {"success": False, "error": "before_start, before_end, after_start, and after_end are required"}
            data = self.service.compare_session_usage(
                before_start=before_start,
                before_end=before_end,
                after_start=after_start,
                after_end=after_end,
                project_path=params.get("project_path"),
                provider=params.get("provider"),
                model=params.get("model"),
                include_profiler_internal=params.get("include_profiler_internal", False),
            )
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in compare_session_usage")
            return {"success": False, "error": str(e)}

    def record_inspector_improvement(self, params: dict[str, Any]) -> dict[str, Any]:
        """Record an optimization or improvement event for a project."""
        try:
            project_id = params.get("project_id")
            title = params.get("title")
            category = params.get("category", "OTHER")
            description = params.get("description")
            implemented_at = params.get("implemented_at")
            if not project_id or not title:
                return {"success": False, "error": "project_id and title are required"}
            record = self.service.record_inspector_improvement(
                project_id=project_id,
                title=title,
                category=category,
                description=description,
                implemented_at=implemented_at,
            )
            return _to_json_safe({"success": True, "data": record})
        except Exception as e:
            logger.exception("Error in record_inspector_improvement")
            return {"success": False, "error": str(e)}

    def get_inspector_improvements(self, project_id: str) -> dict[str, Any]:
        """Fetch recorded improvements for a project."""
        try:
            data = self.service.get_inspector_improvements(project_id)
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception(f"Error in get_inspector_improvements for {project_id}")
            return {"success": False, "error": str(e)}

    def delete_inspector_improvement(self, improvement_id: str) -> dict[str, Any]:
        """Delete an improvement record."""
        try:
            deleted = self.service.delete_inspector_improvement(improvement_id)
            return {"success": True, "deleted": deleted}
        except Exception as e:
            logger.exception(f"Error in delete_inspector_improvement for {improvement_id}")
            return {"success": False, "error": str(e)}

    def pick_project_directory(self) -> dict[str, Any]:
        """Trigger native pywebview folder selection dialog."""
        try:
            import webview
            if webview.windows and len(webview.windows) > 0:
                window = webview.windows[0]
                result = window.create_file_dialog(webview.FOLDER_DIALOG)
                if result and len(result) > 0:
                    return {"success": True, "path": result[0]}
                return {"success": True, "path": None, "cancelled": True}
            return {"success": False, "error": "No active window available for file dialog"}
        except Exception as e:
            logger.exception("Error in pick_project_directory")
            return {"success": False, "error": str(e)}

    # --- AI Analysis Engine APIs ---

    def get_ai_providers(self) -> dict[str, Any]:
        """Fetch list of supported AI providers with detection state and capability."""
        try:
            data = self.service.get_ai_providers()
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_ai_providers")
            return {"success": False, "error": str(e)}

    def get_ai_context_preview(self, params: dict[str, Any]) -> dict[str, Any]:
        """Fetch sanitized metadata preview and token budget estimation."""
        try:
            project_id = params.get("project_id")
            if not project_id:
                return {"success": False, "error": "project_id is required"}
            target_period = params.get("target_period")
            data = self.service.get_ai_context_preview(project_id, target_period)
            return _to_json_safe({"success": True, "data": data})
        except Exception as e:
            logger.exception("Error in get_ai_context_preview")
            return {"success": False, "error": str(e)}

    def start_ai_analysis(self, params: dict[str, Any]) -> dict[str, Any]:
        """Start asynchronous AI analysis run."""
        try:
            res = self.service.start_ai_analysis(params)
            return _to_json_safe({"success": True, "data": res})
        except Exception as e:
            logger.exception("Error in start_ai_analysis")
            return {"success": False, "error": str(e)}

    def cancel_ai_analysis(self, project_id: str) -> dict[str, Any]:
        """Cancel an in-progress AI analysis."""
        try:
            cancelled = self.service.cancel_ai_analysis(project_id)
            return {"success": True, "cancelled": cancelled}
        except Exception as e:
            logger.exception(f"Error in cancel_ai_analysis for {project_id}")
            return {"success": False, "error": str(e)}

    def get_ai_analysis_progress(self, project_id: str) -> dict[str, Any]:
        """Poll progress or result of AI analysis."""
        try:
            prog = self.service.get_ai_analysis_progress(project_id)
            return _to_json_safe({"success": True, "data": prog})
        except Exception as e:
            logger.exception(f"Error in get_ai_analysis_progress for {project_id}")
            return {"success": False, "error": str(e)}

    def export_ai_prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        """Export sanitized markdown prompt for manual execution."""
        try:
            project_id = params.get("project_id")
            provider_id = params.get("provider_id")
            model_id = params.get("model_id")
            if not project_id or not provider_id:
                return {"success": False, "error": "project_id and provider_id are required"}
            prompt_md = self.service.export_ai_prompt(project_id, provider_id, model_id)
            return {"success": True, "markdown": prompt_md}
        except Exception as e:
            logger.exception("Error in export_ai_prompt")
            return {"success": False, "error": str(e)}

    def get_ai_analysis_history(self, project_id: str) -> dict[str, Any]:
        """Fetch analysis history for a project."""
        try:
            history = self.service.get_ai_analysis_history(project_id)
            return _to_json_safe({"success": True, "data": history})
        except Exception as e:
            logger.exception(f"Error in get_ai_analysis_history for {project_id}")
            return {"success": False, "error": str(e)}


