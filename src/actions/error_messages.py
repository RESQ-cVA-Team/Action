from src.actions.i18n import translate
from src.executors.analytics_center.client import AnalyticsCenterError, lookup_failure_notice
from src.executors.orchestration.plan_executor import VisualizationExecutionError


def visualization_error_payload(
    exc: Exception,
    trace_id: str | None = None,
    language: str | None = None,
) -> dict[str, str | None]:
    code = "ACTION_VIS_UNKNOWN"
    reason = "unknown"
    message = friendly_visualization_error(exc, language=language)

    if isinstance(exc, VisualizationExecutionError):
        code = exc.code
        reason = exc.reason

    return {
        "code": code,
        "reason": reason,
        "message": message,
        "trace_id": trace_id,
    }


def friendly_visualization_error(exc: Exception, language: str | None = None) -> str:
    if isinstance(exc, VisualizationExecutionError):
        if exc.notice is not None:
            return translate(exc.notice.key, language=language, params=exc.notice.params)
        return exc.user_message
    if isinstance(exc, TimeoutError):
        return translate("action.errors.visualization_timeout", language=language)
    return translate("action.errors.visualization_generic", language=language)


def friendly_hospital_error(exc: Exception, language: str | None = None) -> str:
    if isinstance(exc, AnalyticsCenterError):
        notice = lookup_failure_notice(exc)
        return translate(notice.key, language=language, params=notice.params)
    return translate("action.errors.hospital_action_generic", language=language)
