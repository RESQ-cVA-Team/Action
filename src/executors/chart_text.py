"""Text the executor writes into charts, series and notes, in the user's language."""

from __future__ import annotations

from typing import Any

from src.shared.i18n import translate


def chart_text(key: str, language: str, **params: Any) -> str:
    """action.chart.<key> in the user's language."""
    return translate(f"action.chart.{key}", language=language, params=params or None)


def unit_text(unit: str, language: str) -> str:
    """An SSOT unit in the user's language; symbols such as mmHg stay as they are."""
    return translate(f"action.chart.unit.{unit}", language=language, default=unit)


def range_text(start: str, end: str, language: str) -> str:
    return chart_text("range", language, start=start, end=end)
