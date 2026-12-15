from __future__ import annotations

from typing import Any, List, Optional

from src.domain.dto.execution_summary import ExecutionBatchSummary, ExecutionSummary


def make_execution_summary(
    trace_id: Optional[str],
    chart_count: int,
    stats_count: int,
    stats_skipped: int,
    stats_errors: int,
    estimated_queries: int,
    actual_queries: int,
    batches: List[ExecutionBatchSummary],
    normalization: Optional[Any] = None,
) -> ExecutionSummary:
    return ExecutionSummary(
        trace_id=trace_id,
        chart_count=chart_count,
        stats_count=stats_count,
        stats_skipped=stats_skipped,
        stats_errors=stats_errors,
        estimated_queries=estimated_queries,
        actual_queries=actual_queries,
        batches=batches,
        normalization=normalization,
    )
