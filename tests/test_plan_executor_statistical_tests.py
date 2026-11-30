import asyncio
import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

os.environ.setdefault("RASA_PROXY_URL", "http://localhost")
os.environ.setdefault("RASA_PROXY_GRAPHQL_TARGET", "http://localhost/graphql")

from src.domain.dto.analytics.statistical_test import StatisticalTestResult
from src.domain.dto.charts.types import ChartPoint, ChartSeries
from src.domain.graphql.request import DataOrigin, GraphQLQueryRequest, TimePeriod
from src.domain.langchain.schema import (
    CohortSpec,
    AnalysisPlan,
    AnalysisSemanticsSpec,
    AndFilter,
    ChartSpec,
    DataOriginSpec,
    DateFilter,
    GroupBySex,
    MeasureSemanticsSpec,
    MetricSpec,
    OriginScopeSpec,
    SexFilter,
    SplitSpec,
    StatisticalTestSpec,
)
from src.executors.orchestration import plan_executor
from src.executors.planning.query_compiler import CompiledBatch, CompiledChartGrouping


class PlanExecutorStatisticalTestTests(unittest.TestCase):
    def test_sanitize_chart_semantics_drops_empty_canonical_split(self) -> None:
        split = SplitSpec.model_construct(  # type: ignore[arg-type]
            kind="CANONICAL",
            field=None,
            categories=None,
            buckets=None,
        )
        chart = ChartSpec(
            chart_type="LINE",
            metrics=[MetricSpec(metric="HOSPITALIZED_IN")],
            semantics=AnalysisSemanticsSpec(
                intent="DISTRIBUTION",
                measure=MeasureSemanticsSpec(type="DISTRIBUTION"),
                splits=None,
            ),
        )
        assert chart.semantics is not None
        chart.semantics.splits = [split]

        plan_executor._sanitize_chart_semantics_for_execution(chart, trace_id="trace-1")

        self.assertIsNone(chart.semantics.splits)

    def test_sanitize_chart_semantics_drops_unsupported_canonical_field(self) -> None:
        split = SplitSpec.model_construct(  # type: ignore[arg-type]
            kind="CANONICAL",
            field="FIRST_DAY_BED_TYPE",
            categories=None,
            buckets=None,
        )
        chart = ChartSpec(
            chart_type="LINE",
            metrics=[MetricSpec(metric="HOSPITALIZED_IN")],
            semantics=AnalysisSemanticsSpec(
                intent="DISTRIBUTION",
                measure=MeasureSemanticsSpec(type="DISTRIBUTION"),
                splits=None,
            ),
        )
        assert chart.semantics is not None
        chart.semantics.splits = [split]

        plan_executor._sanitize_chart_semantics_for_execution(chart, trace_id="trace-1")

        self.assertIsNone(chart.semantics.splits)

    def test_execute_plan_async_maps_invalid_split_semantics_to_structured_error(self) -> None:
        plan = AnalysisPlan(
            charts=[
                ChartSpec(
                    chart_type="LINE",
                    metrics=[MetricSpec(metric="STROKE_TYPE")],
                    semantics=AnalysisSemanticsSpec(
                        intent="DISTRIBUTION",
                        measure=MeasureSemanticsSpec(type="DISTRIBUTION"),
                        splits=[SplitSpec(kind="CANONICAL", field="STROKE_TYPE")],
                    ),
                )
            ]
        )

        with patch.object(plan_executor, "resolve_plan_metric_origins", return_value=plan):
            with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
                asyncio.run(
                    plan_executor.execute_plan_async(
                        plan=plan,
                        user_sub="user-1",
                        trace_id="trace-1",
                    )
                )

        self.assertEqual(err.exception.reason, "invalid_plan_semantics")
        self.assertEqual(err.exception.code, "EXEC_PLAN_INVALID_SEMANTICS")

    def test_execute_plan_async_sanitizes_empty_canonical_split_before_estimation(self) -> None:
        split = SplitSpec.model_construct(  # type: ignore[arg-type]
            kind="CANONICAL",
            field=None,
            categories=None,
            buckets=None,
        )
        plan = AnalysisPlan(
            charts=[
                ChartSpec(
                    chart_type="LINE",
                    metrics=[MetricSpec(metric="HOSPITALIZED_IN")],
                    semantics=AnalysisSemanticsSpec(
                        intent="DISTRIBUTION",
                        measure=MeasureSemanticsSpec(type="DISTRIBUTION"),
                        splits=None,
                    ),
                )
            ]
        )
        assert plan.charts[0].semantics is not None
        plan.charts[0].semantics.splits = [split]

        async def _fake_execute_specs_concurrent(**kwargs):
            return []

        def _assert_sanitized_before_estimate(current_plan):
            assert current_plan.charts[0].semantics is not None
            assert current_plan.charts[0].semantics.splits is None
            return 0

        with (
            patch.object(plan_executor, "resolve_plan_metric_origins", return_value=plan),
            patch.object(plan_executor, "estimate_query_count_for_plan", side_effect=_assert_sanitized_before_estimate),
            patch.object(
                plan_executor,
                "compile_chart_grouping",
                return_value=CompiledChartGrouping(
                    dimensions=[],
                    batches=[],
                ),
            ),
            patch.object(
                plan_executor,
                "_execute_specs_concurrent",
                side_effect=_fake_execute_specs_concurrent,
            ),
        ):
            response = asyncio.run(
                plan_executor.execute_plan_async(
                    plan=plan,
                    user_sub="user-1",
                    trace_id="trace-1",
                )
            )

        self.assertEqual(response.trace_id, "trace-1")
        self.assertIn(
            "One or more requested grouping fields were invalid and were ignored. The chart was rendered without those groupings.",
            response.warnings,
        )

    def test_to_execution_error_messages_include_actionable_guidance(self) -> None:
        graphql_error = plan_executor._to_execution_error(["graphql_error"], trace_id="trace-1")
        fallback_error = plan_executor._to_execution_error(["unexpected"], trace_id="trace-1")

        self.assertEqual(graphql_error.code, "EXEC_GRAPHQL_ERROR")
        self.assertIn("Please", graphql_error.user_message)
        self.assertIn("try again", graphql_error.user_message)

        self.assertEqual(fallback_error.code, "EXEC_DATA_FETCH_FAILED")
        self.assertIn("Please", fallback_error.user_message)
        self.assertIn("try again", fallback_error.user_message)

    def test_mann_whitney_missing_distinct_cohorts_message_is_actionable(self) -> None:
        test = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1]))],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2023-01-01"),
                    DateFilter(operator="LE", value="2023-12-31"),
                ]
            ),
        )

        with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
            plan_executor._execute_mann_whitney_test(
                test=test,
                user_sub="user-1",
                trace_id="trace-1",
            )

        self.assertEqual(err.exception.reason, "missing_statistical_cohorts")
        self.assertIn("Please provide", err.exception.user_message)
        self.assertIn("cohort A", err.exception.user_message)
        self.assertIn("cohort B", err.exception.user_message)

    def test_mann_whitney_needs_two_different_data_origins(self) -> None:
        origin = DataOriginSpec(providerId=[1])
        test = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=origin, origin_scope=OriginScopeSpec(scopeType="mine", label="Male")),
                CohortSpec(metric="DTN", data_origin=origin, origin_scope=OriginScopeSpec(scopeType="provider_name", value="Hospital 1", label="Female")),
            ],
            filters=AndFilter(and_=[DateFilter(operator="GE", value="2023-01-01"), DateFilter(operator="LE", value="2023-12-31")]),
        )

        with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
            plan_executor._execute_mann_whitney_test(test=test, user_sub="user-1", trace_id="trace-1")

        self.assertEqual(err.exception.reason, "missing_statistical_cohorts")

    def test_mann_whitney_compares_groups_of_patients_by_their_filters(self) -> None:
        origin = DataOriginSpec(providerId=[1])
        dates = [DateFilter(operator="GE", value="2025-01-01"), DateFilter(operator="LE", value="2025-12-31")]
        test = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=origin, origin_scope=OriginScopeSpec(scopeType="mine", label="My hospital"), filters=SexFilter(value="MALE")),
                CohortSpec(metric="DTN", data_origin=origin, origin_scope=OriginScopeSpec(scopeType="mine", label="My hospital"), filters=SexFilter(value="FEMALE")),
            ],
            filters=AndFilter(and_=dates),
        )
        result = StatisticalTestResult(test_type="MANN_WHITNEY_U_TEST", status="success", details={"cohort_a_size": 10, "cohort_b_size": 12})

        with (
            patch.object(plan_executor, "_translate_mann_whitney_metrics", return_value=["DTN"]),
            patch.object(plan_executor, "_execute_mann_whitney_query", return_value=[result]) as query,
        ):
            plan_executor._execute_mann_whitney_test(test=test, user_sub="user-1", trace_id="trace-1")

        sent = query.call_args.kwargs
        self.assertEqual((sent["label_a"], sent["label_b"]), ("My hospital, sex = male", "My hospital, sex = female"))
        for key, sex in (("cohort_filter_a", "MALE"), ("cohort_filter_b", "FEMALE")):
            children = plan_executor._serialize_case_filter_input(sent[key])["node"]["children"]
            leaves = [child["leaf"] for child in children if "leaf" in child] + [leaf["leaf"] for child in children if "node" in child for leaf in child["node"]["children"]]
            self.assertIn({"enumCaseFilter": {"sexType": {"values": [sex], "contains": True}}}, leaves)
            self.assertEqual(sum("dateCaseFilter" in leaf for leaf in leaves), 2)

    def test_mann_whitney_returns_clarification_when_no_cohort_rows_exist(self) -> None:
        test = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1])),
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[2])),
            ],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2023-01-01"),
                    DateFilter(operator="LE", value="2023-12-31"),
                ]
            ),
        )

        with (
            patch.object(
                plan_executor,
                "_translate_mann_whitney_metrics",
                return_value=["DTN"],
            ),
            patch.object(
                plan_executor,
                "_execute_mann_whitney_query",
                return_value=[],
            ),
        ):
            with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
                plan_executor._execute_mann_whitney_test(
                    test=test,
                    user_sub="user-1",
                    trace_id="trace-1",
                )

        self.assertEqual(err.exception.reason, "empty_statistical_cohort")
        self.assertEqual(err.exception.code, "EXEC_STATS_EMPTY_COHORT")
        self.assertIn("different cohorts or broaden the date range", err.exception.user_message)

    def test_mann_whitney_group_by_is_rejected_by_schema(self) -> None:
        with self.assertRaises(ValidationError) as err:
            StatisticalTestSpec(
                test_type="MANN_WHITNEY_U_TEST",
                metrics=[CohortSpec(metric="DTN")],
                group_by=[GroupBySex(categories=["MALE", "FEMALE"])],
            )

        self.assertIn("do not support group_by", str(err.exception))

    def test_execute_plan_async_fails_fast_when_statistical_cohorts_are_missing(self) -> None:
        plan = AnalysisPlan(
            statistical_tests=[
                StatisticalTestSpec(
                    test_type="MANN_WHITNEY_U_TEST",
                    metrics=[
                        CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1])),
                        CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1])),
                    ],
                )
            ]
        )

        with patch.object(plan_executor, "resolve_plan_metric_origins", return_value=plan):
            with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
                asyncio.run(
                    plan_executor.execute_plan_async(
                        plan=plan,
                        user_sub="user-1",
                        trace_id="trace-1",
                    )
                )

        self.assertEqual(err.exception.reason, "missing_statistical_cohorts")
        self.assertEqual(err.exception.code, "EXEC_STATS_MISSING_COHORTS")

    def test_execute_plan_async_fails_for_unsupported_statistical_test_type(self) -> None:
        plan = AnalysisPlan(
            statistical_tests=[
                StatisticalTestSpec(
                    test_type="MANN_WHITNEY_U_TEST",
                    metrics=[
                        CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1])),
                        CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[2])),
                    ],
                )
            ]
        )
        plan.statistical_tests[0].test_type = "UNSUPPORTED_TEST"

        with patch.object(plan_executor, "resolve_plan_metric_origins", return_value=plan):
            with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
                asyncio.run(
                    plan_executor.execute_plan_async(
                        plan=plan,
                        user_sub="user-1",
                        trace_id="trace-1",
                    )
                )

        self.assertEqual(err.exception.reason, "unsupported_statistical_test_type")
        self.assertEqual(err.exception.code, "EXEC_STATS_UNSUPPORTED_TEST_TYPE")

    def _run_with_scope_results(self, results):
        chart = AnalysisPlan(
            charts=[
                ChartSpec(
                    chart_type="LINE",
                    metrics=[
                        MetricSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1])),
                        MetricSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[2])),
                    ],
                    filters=AndFilter(
                        and_=[
                            DateFilter(operator="GE", value="2023-01-01"),
                            DateFilter(operator="LE", value="2023-12-31"),
                        ]
                    ),
                )
            ]
        )

        async def _fake_execute_specs_concurrent(**kwargs):
            return results

        with (
            patch.object(plan_executor, "resolve_plan_metric_origins", return_value=chart),
            patch.object(
                plan_executor,
                "build_metric_requests",
                return_value=([], None, [None], [None]),
            ),
            patch.object(
                plan_executor,
                "compile_chart_grouping",
                return_value=CompiledChartGrouping(
                    dimensions=[],
                    batches=[
                        CompiledBatch(
                            server_groupby=None,
                            filter_dims=[],
                            combos_list=[tuple()],
                            batched_time_enabled=False,
                            batched_time_periods=[],
                        )
                    ],
                ),
            ),
            patch.object(
                plan_executor,
                "build_primary_request_specs",
                return_value=[result.spec for result in results],
            ),
            patch.object(
                plan_executor,
                "_execute_specs_concurrent",
                side_effect=_fake_execute_specs_concurrent,
            ),
            patch.object(
                plan_executor,
                "estimate_query_count_for_plan",
                return_value=len(results),
            ),
        ):
            return asyncio.run(
                plan_executor.execute_plan_async(
                    plan=chart,
                    user_sub="user-1",
                    trace_id="trace-1",
                )
            )

    @staticmethod
    def _scope_result(provider_id, label, scope_label, series):
        return plan_executor.RequestExecutionResult(
            spec=plan_executor.RequestSpec(
                req=GraphQLQueryRequest(
                    metrics=[],
                    timePeriod=TimePeriod(startDate="2023-01-01", endDate="2023-12-31"),
                    dataOrigin=DataOrigin(providerId=[provider_id]),
                ),
                label_parts=[label],
                include_metric_alias=False,
                group_by_field=None,
                add_time_period_labels=False,
                scope_label=scope_label,
            ),
            series=series,
        )

    def test_execute_plan_async_drops_empty_scope_and_renders_the_rest(self) -> None:
        first = self._scope_result(1, "A", "Scope A", [ChartSeries(name="DTN", data=[ChartPoint(x="2023-01", y=1.0)])])
        second = self._scope_result(2, "B", "Scope B", [])

        response = self._run_with_scope_results([first, second])

        self.assertEqual(len(response.charts), 1)
        self.assertEqual(len(response.charts[0].series), 1)
        self.assertEqual(response.charts[0].series[0].name, "DTN")
        self.assertTrue(
            any("Scope B" in warning for warning in response.warnings),
            response.warnings,
        )

    def test_an_empty_category_of_a_scope_with_data_is_not_reported_as_a_missing_scope(self) -> None:
        # Live: "DTN split by sex" plotted man and woman for My Hospital, yet noted
        # "No data returned for: My Hospital" because one category came back empty.
        man = self._scope_result(1, "man", "My Hospital", [ChartSeries(name="man", data=[ChartPoint(x="value", y=68.0)])])
        other = self._scope_result(1, "other", "My Hospital", [])

        response = self._run_with_scope_results([man, other])

        self.assertEqual([series.name for series in response.charts[0].series], ["man"])
        self.assertFalse(any("No data returned" in warning for warning in response.warnings), response.warnings)

    def test_execute_plan_async_fails_when_every_scope_returns_no_data(self) -> None:
        chart = AnalysisPlan(
            charts=[
                ChartSpec(
                    chart_type="LINE",
                    metrics=[
                        MetricSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1])),
                        MetricSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[2])),
                    ],
                    filters=AndFilter(
                        and_=[
                            DateFilter(operator="GE", value="2023-01-01"),
                            DateFilter(operator="LE", value="2023-12-31"),
                        ]
                    ),
                )
            ]
        )

        first = plan_executor.RequestExecutionResult(
            spec=plan_executor.RequestSpec(
                req=GraphQLQueryRequest(
                    metrics=[],
                    timePeriod=TimePeriod(startDate="2023-01-01", endDate="2023-12-31"),
                    dataOrigin=DataOrigin(providerId=[1]),
                ),
                label_parts=["A"],
                include_metric_alias=False,
                group_by_field=None,
                add_time_period_labels=False,
                scope_label="Scope A",
            ),
            series=[],
        )
        second = plan_executor.RequestExecutionResult(
            spec=plan_executor.RequestSpec(
                req=GraphQLQueryRequest(
                    metrics=[],
                    timePeriod=TimePeriod(startDate="2023-01-01", endDate="2023-12-31"),
                    dataOrigin=DataOrigin(providerId=[2]),
                ),
                label_parts=["B"],
                include_metric_alias=False,
                group_by_field=None,
                add_time_period_labels=False,
                scope_label="Scope B",
            ),
            series=[],
        )

        async def _fake_execute_specs_concurrent(**kwargs):
            return [first, second]

        with (
            patch.object(plan_executor, "resolve_plan_metric_origins", return_value=chart),
            patch.object(
                plan_executor,
                "build_metric_requests",
                return_value=([], None, [None], [None]),
            ),
            patch.object(
                plan_executor,
                "compile_chart_grouping",
                return_value=CompiledChartGrouping(
                    dimensions=[],
                    batches=[
                        CompiledBatch(
                            server_groupby=None,
                            filter_dims=[],
                            combos_list=[tuple()],
                            batched_time_enabled=False,
                            batched_time_periods=[],
                        )
                    ],
                ),
            ),
            patch.object(
                plan_executor,
                "build_primary_request_specs",
                return_value=[first.spec, second.spec],
            ),
            patch.object(
                plan_executor,
                "_execute_specs_concurrent",
                side_effect=_fake_execute_specs_concurrent,
            ),
            patch.object(
                plan_executor,
                "estimate_query_count_for_plan",
                return_value=2,
            ),
        ):
            with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
                asyncio.run(
                    plan_executor.execute_plan_async(
                        plan=chart,
                        user_sub="user-1",
                        trace_id="trace-1",
                    )
                )

        self.assertEqual(err.exception.reason, "no_data")

    def test_execute_plan_async_skips_chart_when_trim_removes_all_points(self) -> None:
        plan = AnalysisPlan(
            charts=[
                ChartSpec(
                    chart_type="BAR",
                    metrics=[MetricSpec(metric="SYSTOLIC_PRESSURE", data_origin=DataOriginSpec(providerId=[1]))],
                ),
                ChartSpec(
                    chart_type="LINE",
                    metrics=[MetricSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[2]))],
                ),
            ]
        )

        zero_tail_result = plan_executor.RequestExecutionResult(
            spec=plan_executor.RequestSpec(
                req=GraphQLQueryRequest(metrics=[], dataOrigin=DataOrigin(providerId=[1])),
                label_parts=[],
                include_metric_alias=False,
                group_by_field=None,
                add_time_period_labels=False,
                scope_label="Scope Zero",
            ),
            series=[
                ChartSeries(
                    name="SYSTOLIC_PRESSURE",
                    data=[
                        ChartPoint(x=30, y=0.0),
                        ChartPoint(x=40, y=0.0),
                    ],
                )
            ],
        )
        non_empty_result = plan_executor.RequestExecutionResult(
            spec=plan_executor.RequestSpec(
                req=GraphQLQueryRequest(metrics=[], dataOrigin=DataOrigin(providerId=[2])),
                label_parts=[],
                include_metric_alias=False,
                group_by_field="DISCHARGE_DATE",
                add_time_period_labels=True,
                scope_label="Scope Trend",
            ),
            series=[
                ChartSeries(
                    name="DTN",
                    data=[
                        ChartPoint(x="2023-01", y=3.0),
                        ChartPoint(x="2023-02", y=5.0),
                    ],
                )
            ],
        )

        grouped = [
            CompiledBatch(
                server_groupby=None,
                filter_dims=[],
                combos_list=[tuple()],
                batched_time_enabled=False,
                batched_time_periods=[],
            ),
            CompiledBatch(
                server_groupby="DISCHARGE_DATE",
                filter_dims=[],
                combos_list=[tuple()],
                batched_time_enabled=True,
                batched_time_periods=[],
            ),
        ]

        spec_sets = [[zero_tail_result.spec], [non_empty_result.spec]]
        result_sets = [[zero_tail_result], [non_empty_result]]

        async def _fake_execute_specs_concurrent(**kwargs):
            return result_sets.pop(0)

        with (
            patch.object(plan_executor, "resolve_plan_metric_origins", return_value=plan),
            patch.object(
                plan_executor,
                "build_metric_requests",
                side_effect=[
                    ([], None, [None], [None]),
                    ([], None, [None], [None]),
                ],
            ),
            patch.object(
                plan_executor,
                "compile_chart_grouping",
                side_effect=[
                    CompiledChartGrouping(dimensions=[], batches=[grouped[0]]),
                    CompiledChartGrouping(dimensions=[], batches=[grouped[1]]),
                ],
            ),
            patch.object(
                plan_executor,
                "build_primary_request_specs",
                side_effect=spec_sets,
            ),
            patch.object(
                plan_executor,
                "_execute_specs_concurrent",
                side_effect=_fake_execute_specs_concurrent,
            ),
            patch.object(
                plan_executor,
                "estimate_query_count_for_plan",
                return_value=2,
            ),
        ):
            response = asyncio.run(
                plan_executor.execute_plan_async(
                    plan=plan,
                    user_sub="user-1",
                    trace_id="trace-1",
                )
            )

        self.assertEqual(len(response.charts), 1)
        self.assertEqual(response.charts[0].type.value, "LINE")
        self.assertTrue(any("chart was omitted" in warning for warning in response.warnings), response.warnings)

    def test_execute_temporal_pair_mann_whitney_returns_query_results(self) -> None:
        test_a = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
            ],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2023-01-01"),
                    DateFilter(operator="LE", value="2023-06-30"),
                ]
            ),
        )
        test_b = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
            ],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2023-07-01"),
                    DateFilter(operator="LE", value="2023-12-31"),
                ]
            ),
        )

        expected = [
            StatisticalTestResult(
                test_type="MANN_WHITNEY_U_TEST",
                status="success",
                details={"cohort_a_size": 10, "cohort_b_size": 12},
            )
        ]

        with (
            patch.object(
                plan_executor,
                "_translate_mann_whitney_metrics",
                return_value=["DTN"],
            ),
            patch.object(
                plan_executor,
                "_execute_mann_whitney_query",
                return_value=expected,
            ),
        ):
            results = plan_executor._execute_temporal_pair_mann_whitney(
                test_a=test_a,
                test_b=test_b,
                user_sub="user-1",
                trace_id="trace-1",
            )

        self.assertEqual(results, expected)

    def test_validate_statistical_tests_readiness_allows_temporal_pair(self) -> None:
        test_a = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
            ],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2025-10-01"),
                    DateFilter(operator="LE", value="2025-12-31"),
                ]
            ),
        )
        test_b = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
            ],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2026-01-01"),
                    DateFilter(operator="LE", value="2026-03-31"),
                ]
            ),
        )
        plan = AnalysisPlan(statistical_tests=[test_a, test_b])

        plan_executor._validate_statistical_tests_readiness(plan, trace_id="trace-1")

    def test_validate_statistical_tests_readiness_terminates_for_single_valid_test(self) -> None:
        # Regression test: a single valid two-cohort Mann-Whitney test must not hang.
        # The readiness loop previously never advanced its index on this path, spinning
        # forever instead of returning. Bound execution in a thread so a regression
        # fails the test instead of hanging the whole suite.
        import threading

        test = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[279])),
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1853])),
            ],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2025-01-01"),
                    DateFilter(operator="LE", value="2025-12-31"),
                ]
            ),
        )
        plan = AnalysisPlan(statistical_tests=[test])

        outcome: dict = {}

        def _run() -> None:
            try:
                plan_executor._validate_statistical_tests_readiness(plan, trace_id="trace-1")
                outcome["completed"] = True
            except Exception as exc:  # pragma: no cover - would indicate a different bug
                outcome["error"] = exc

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        thread.join(timeout=5)

        self.assertFalse(thread.is_alive(), "readiness validation hung on a single valid test")
        self.assertTrue(outcome.get("completed"), outcome.get("error"))

    def test_mann_whitney_fails_for_unauthorized_cohorts(self) -> None:
        test = StatisticalTestSpec(
            test_type="MANN_WHITNEY_U_TEST",
            metrics=[
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[1])),
                CohortSpec(metric="DTN", data_origin=DataOriginSpec(providerId=[2])),
            ],
            filters=AndFilter(
                and_=[
                    DateFilter(operator="GE", value="2023-01-01"),
                    DateFilter(operator="LE", value="2023-12-31"),
                ]
            ),
        )

        with (
            patch.object(
                plan_executor,
                "_translate_mann_whitney_metrics",
                return_value=["DTN"],
            ),
            patch.object(
                plan_executor,
                "_execute_mann_whitney_query",
                return_value=[
                    StatisticalTestResult(
                        test_type="MANN_WHITNEY_U_TEST",
                        status="error",
                        reason="No permission to calculate KPIs for given data origin",
                    )
                ],
            ),
        ):
            with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
                plan_executor._execute_mann_whitney_test(
                    test=test,
                    user_sub="user-1",
                    trace_id="trace-1",
                )

        self.assertEqual(err.exception.reason, "unauthorized_statistical_cohort")
        self.assertEqual(err.exception.code, "EXEC_STATS_UNAUTHORIZED_COHORT")


    def test_mann_whitney_reports_a_refusal_or_a_failure_not_an_empty_cohort(self) -> None:
        for reason, expected in (
            ("Mann-Whitney U test for this user is not allowed due to missing permissions for the following data origins: (providers: 25)", "unauthorized_statistical_cohort"),
            ("Internal server error", "statistical_query_failed"),
        ):
            result = StatisticalTestResult(test_type="MANN_WHITNEY_U_TEST", status="error", reason=reason)
            with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
                plan_executor._ensure_mann_whitney_cohort_viability([result], "trace-1")
            self.assertEqual(err.exception.reason, expected)
        empty = StatisticalTestResult(test_type="MANN_WHITNEY_U_TEST", status="success", details={"cohort_a_size": 12, "cohort_b_size": 0})
        with self.assertRaises(plan_executor.VisualizationExecutionError) as err:
            plan_executor._ensure_mann_whitney_cohort_viability([empty], "trace-1")
        self.assertEqual(err.exception.reason, "empty_statistical_cohort")

if __name__ == "__main__":
    unittest.main()
