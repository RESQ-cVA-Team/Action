from typing import Optional

from pydantic import BaseModel

from src.domain.dto.charts.types import ChartMetric


class ValueResult(BaseModel):
    """One number answering a question, with what it was computed over."""

    metric: ChartMetric
    # MEDIAN, MEAN, COUNT or RATE (a share of cases, in percent).
    statistic: str
    # None when the period has no cases.
    value: Optional[float] = None
    # The cases in the period with a recorded answer: what the number is computed over.
    patients: Optional[int] = None
    # The cases in the period without a recorded answer, left out of the number.
    unanswered: int = 0
    start_date: str
    end_date: str
    scope: Optional[str] = None
    filters: Optional[str] = None
