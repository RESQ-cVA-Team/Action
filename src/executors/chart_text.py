"""Text the executor writes into charts, series and notes, in the user's language."""

from __future__ import annotations

from typing import Any, Optional

from src.shared.i18n import translate


def chart_text(key: str, language: str, **params: Any) -> str:
    """action.chart.<key> in the user's language."""
    return translate(f"action.chart.{key}", language=language, params=params or None)


def unit_text(unit: str, language: str) -> str:
    """An SSOT unit in the user's language; symbols such as mmHg stay as they are."""
    return translate(f"action.chart.unit.{unit}", language=language, default=unit)


def range_text(start: str, end: str, language: str) -> str:
    return chart_text("range", language, start=start, end=end)


def value_range_text(lower: Optional[float], upper: Optional[float], unit: Optional[str], language: str) -> str:
    """A value range with its unit ("0 to 60 min"); either side may be open ("from 60 min")."""
    if lower is not None and upper is not None:
        text = range_text(f"{lower:g}", f"{upper:g}", language)
    elif lower is not None:
        text = chart_text("from", language, start=f"{lower:g}")
    else:
        text = chart_text("up_to", language, end=f"{upper:g}")
    return f"{text} {unit_text(unit, language)}" if unit else text
