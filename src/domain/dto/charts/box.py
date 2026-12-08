from typing import List, Literal

from pydantic import BaseModel

from .types import ChartMetadata, ChartType


class BoxEntry(BaseModel):
    """One box: the quartiles and the median the data API gives. It gives no
    lowest or highest value, so a box has no whiskers."""

    name: str
    q1: float
    median: float
    q3: float


class BoxPlot(BaseModel):
    type: Literal[ChartType.BOX] = ChartType.BOX
    metadata: ChartMetadata
    data: List[BoxEntry]
