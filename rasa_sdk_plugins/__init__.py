import asyncio
import os
import sys
from datetime import datetime, timezone
from typing import Optional

import pluggy
from sanic import Sanic, response
from sanic.response import HTTPResponse

from src.util.keycloak_introspection import IntrospectionUnavailable, introspect_token_sync, sender_sub

hookimpl = pluggy.HookimplMarker("rasa_sdk")

# Captured once, at plugin-module import time (which happens once per action
# server process, at startup) -- lets CVaLab tell whether few-shot
# examples/prompts on disk have been edited since this process started, since
# both are only ever read once at import time and won't take effect until a
# restart either way.
_STARTED_AT = datetime.now(timezone.utc).isoformat()


def _read_env(name: str) -> Optional[str]:
    value = os.getenv(name)
    if value is None:
        return None

    normalized = value.strip()
    return normalized or None


def init_hooks(manager: pluggy.PluginManager) -> None:
    manager.register(sys.modules[__name__], name="cva_action_version_endpoint")


# rasa_sdk 3.14.2's own /webhook route (registered in rasa_sdk.endpoint,
# outside this codebase) has no built-in authentication of any kind, so
# anything that can reach this port could otherwise trigger any action for
# any sender_id. This plugin hook is the only place this codebase can extend
# the Sanic app rasa_sdk builds, so the check is request middleware here.
# Rasa forwards the calling user's Keycloak access token; it is verified by
# introspection and must belong to the sender the action runs for.
@hookimpl
def attach_sanic_app_extensions(app: Sanic) -> None:
    # Sanic abandons a request after 60 s by default, while the decision and
    # plan alone may take far longer; an abandoned webhook leaves the user with
    # no reply at all. The margin covers the rest of the prework.
    from src.planners.langchain.request_orchestrator import PLANNING_TIME_BUDGET_SECONDS

    app.config.RESPONSE_TIMEOUT = PLANNING_TIME_BUDGET_SECONDS + 30

    @app.on_request
    async def _require_user_token(request) -> Optional[HTTPResponse]:
        # /health, /version and /actions stay open (container health checks,
        # tooling, no sensitive data).
        is_webhook = request.path == "/webhook"
        if not (is_webhook or request.path.startswith("/debug/")):
            return None

        auth_header = request.headers.get("Authorization", "")
        token = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""
        try:
            verified_sub = await asyncio.to_thread(introspect_token_sync, token) if token else None
        except IntrospectionUnavailable:
            return response.json({"error": "Token check unavailable"}, status=503)
        if not verified_sub:
            return response.json({"error": "Unauthorized"}, status=401)

        if is_webhook:
            body = request.json if isinstance(request.json, dict) else {}
            tracker = body.get("tracker")
            senders = [body.get("sender_id"), tracker.get("sender_id") if isinstance(tracker, dict) else None]
            if not isinstance(senders[0], str) or any(s is not None and not isinstance(s, str) for s in senders):
                return response.json({"error": "Missing sender_id"}, status=400)
            if any(s is not None and sender_sub(s) != verified_sub for s in senders):
                return response.json({"error": "Forbidden: token subject does not match the sender"}, status=403)
        return None

    @app.get("/version")
    async def version(_) -> HTTPResponse:
        body = {
            "service": "action",
            "version": _read_env("ACTION_VERSION"),
            "commitSha": _read_env("ACTION_COMMIT_SHA"),
            "imageTag": _read_env("ACTION_IMAGE_TAG"),
            "buildDate": _read_env("ACTION_BUILD_DATE"),
            "modelName": _read_env("LLM_MODEL"),
            "llmProvider": _read_env("LLM_PROVIDER"),
            "promptVersion": _read_env("ACTION_PROMPT_VERSION"),
            "ssotVersion": _read_env("ACTION_SSOT_VERSION") or _read_env("SSOT_VERSION"),
            "startedAt": _STARTED_AT,
        }
        return response.json(body, status=200)

    @app.post("/debug/fewshot-relevance")
    async def fewshot_relevance(request) -> HTTPResponse:
        # Imported here rather than at module level: this plugin module is
        # discovered by rasa_sdk's pluggy machinery separately from (and
        # potentially before) the custom-actions package, so importing the
        # heavier langchain pipeline eagerly at plugin-load time would couple
        # two independent loading orders together for no benefit.
        from src.planners.langchain.pipeline import score_few_shot_examples

        body = request.json or {}
        question = body.get("question")
        entities = body.get("entities")
        answer = body.get("answer", "chart")
        if not isinstance(question, str) or not isinstance(entities, dict) or answer not in ("chart", "number", "test"):
            return response.json({"error": "Body must include question (string) and entities (object); answer is chart, number or test."}, status=400)

        scored = score_few_shot_examples(question, entities, answer)
        return response.json({"scored": scored}, status=200)