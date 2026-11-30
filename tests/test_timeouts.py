import json
import time
from concurrent.futures import TimeoutError as FuturesTimeoutError
from unittest.mock import patch

import pytest

from src.planners.langchain.llm_errors import LLM_UNAVAILABLE, LLMTimeoutError
from src.planners.langchain.llm_factory import _with_client_timeout, create_chat_llm
from src.planners.langchain.request_orchestrator import orchestrate_visualization_request
from src.util.timeouts import call_with_timeout


def test_a_call_past_its_deadline_is_left_at_the_deadline() -> None:
    started = time.monotonic()
    with pytest.raises(FuturesTimeoutError):
        call_with_timeout(time.sleep, 2.0, timeout=0.1)
    assert time.monotonic() - started < 1.0
    assert call_with_timeout(lambda x: x + 1, 1, timeout=1.0) == 2


def test_a_decision_stage_timeout_says_the_llm_is_unreachable() -> None:
    # It used to come back as "I need a bit more detail before I can continue."
    with patch("src.planners.langchain.request_orchestrator._get_llm", return_value=lambda _payload: None), patch(
        "src.planners.langchain.request_orchestrator._invoke_chain", side_effect=LLMTimeoutError("no answer within 20.0s")
    ):
        outcome = orchestrate_visualization_request("Show me DTN", {"metric": "DTN"}, language="en", include_plan=False)
    assert (outcome.decision, outcome.reason) == ("reject", LLM_UNAVAILABLE)


def test_clients_end_requests_shortly_after_their_callers_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_KWARGS_JSON", raising=False)
    assert create_chat_llm(timeout=20).request_timeout == 25
    monkeypatch.setenv("LLM_KWARGS_JSON", json.dumps({"timeout": 90}))
    assert create_chat_llm(timeout=20).request_timeout == 90
    assert _with_client_timeout("ollama", {"client_kwargs": {"verify": False}}, 25) == {"client_kwargs": {"verify": False, "timeout": 25}}
