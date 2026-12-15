import asyncio
import os

os.environ.setdefault("RASA_PROXY_URL", "http://localhost")
os.environ.setdefault("RASA_PROXY_GRAPHQL_TARGET", "http://localhost/graphql")

from src.domain.dto.response import Notice
from src.domain.graphql.request import DataOrigin, GraphQLQueryRequest, TimePeriod
from src.domain.graphql.response import MetricsQueryResponse
from src.executors.orchestration.plan_executor import _to_execution_error
from src.executors.transport.request_runner import run_graphql_request


def _refusal(message: str) -> MetricsQueryResponse:
    return MetricsQueryResponse.model_validate({"data": {"getMetrics": None}, "errors": [{"message": message, "path": ["getMetrics"]}]})


NOT_SHARING = "Custom groups contain providers without permission (no data sharing). Invalid groups: scope (2, 4, 9)"
ANSWER = MetricsQueryResponse.model_validate({"data": {"getMetrics": {}}})


class _Client:
    def __init__(self, *responses: MetricsQueryResponse):
        self.responses = list(responses)
        self.queries: list[str] = []

    def query(self, **kwargs: object) -> MetricsQueryResponse:
        self.queries.append(str(kwargs["query_str"]))
        return self.responses.pop(0)


def _run(providers: list[int], client: _Client) -> tuple[list[str], list[Notice]]:
    failures: list[str] = []
    warnings: list[Notice] = []
    req = GraphQLQueryRequest(metrics=[], timePeriod=TimePeriod(startDate="2025-01-01", endDate="2025-12-31"), dataOrigin=DataOrigin(providerId=providers))
    asyncio.run(
        run_graphql_request(
            req=req,
            label_parts=["DTN"],
            include_metric_alias=False,
            group_by_field=None,
            add_time_period_labels=False,
            request_failures=failures,
            client=client,  # type: ignore[arg-type]
            user_sub="user-1",
            trace_id="trace-1",
            semaphore=asyncio.Semaphore(1),
            request_warnings=warnings,
            language="en",
        )
    )
    return failures, warnings


def test_a_refused_request_parses_with_its_errors() -> None:
    resp = _refusal(NOT_SHARING)
    assert resp.data is not None and resp.data.get_metrics is None
    assert resp.errors and "no data sharing" in resp.errors[0]["message"]


def test_providers_not_sharing_are_left_out_and_the_request_sent_again() -> None:
    client = _Client(_refusal(NOT_SHARING), ANSWER)
    failures, warnings = _run([1, 2, 3, 4], client)
    assert len(client.queries) == 2
    assert "providerIds: [1, 3]" in client.queries[1]
    assert failures == []
    assert warnings == [Notice(key="action.notes.hospitals_not_sharing", params={"left_out": "2", "total": "4"})]


def test_when_no_provider_shares_the_request_fails_with_that_reason() -> None:
    client = _Client(_refusal(NOT_SHARING))
    failures, warnings = _run([2, 4], client)
    assert len(client.queries) == 1
    assert failures == ["not_shared"]
    error = _to_execution_error(failures)
    assert error.notice == Notice(key="action.errors.no_hospital_shares_data")


def test_other_refusals_are_not_sent_again() -> None:
    client = _Client(_refusal("No permission to calculate KPIs for given data origin (provider: 2)"))
    failures, warnings = _run([1, 2], client)
    assert len(client.queries) == 1
    assert failures == ["graphql_error"]
    assert [w.key for w in warnings] == ["action.notes.request_rejected"]


def test_providers_named_outside_the_request_are_ignored() -> None:
    client = _Client(_refusal("Custom groups contain providers without permission (no data sharing). Invalid groups: scope (9)"))
    failures, _ = _run([1, 2], client)
    assert len(client.queries) == 1
    assert failures == ["graphql_error"]
