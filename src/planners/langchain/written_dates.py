"""Dates as a user writes them, each read against the calendar."""

import re
import unicodedata
from datetime import date
from typing import Callable, List

_MONTH_NAMES = {
    1: ["january", "jan", "leden", "ledna", "ιανουαριος", "ιανουαριου"],
    2: ["february", "feb", "unor", "unora", "φεβρουαριος", "φεβρουαριου"],
    3: ["march", "mar", "brezen", "brezna", "μαρτιος", "μαρτιου"],
    4: ["april", "apr", "duben", "dubna", "απριλιος", "απριλιου"],
    5: ["may", "kveten", "kvetna", "μαιος", "μαιου"],
    6: ["june", "jun", "cerven", "cervna", "ιουνιος", "ιουνιου"],
    7: ["july", "jul", "cervenec", "cervence", "ιουλιος", "ιουλιου"],
    8: ["august", "aug", "srpen", "srpna", "αυγουστος", "αυγουστου"],
    9: ["september", "sept", "sep", "zari", "σεπτεμβριος", "σεπτεμβριου"],
    10: ["october", "oct", "rijen", "rijna", "οκτωβριος", "οκτωβριου"],
    11: ["november", "nov", "listopad", "listopadu", "νοεμβριος", "νοεμβριου"],
    12: ["december", "dec", "prosinec", "prosince", "δεκεμβριος", "δεκεμβριου"],
}
_MONTHS = {name: number for number, names in _MONTH_NAMES.items() for name in names}
_MONTH = "(" + "|".join(re.escape(name) for name in sorted(_MONTHS, key=len, reverse=True)) + ")"
# A day written with a month name but no year is read in a leap year.
_ANY_YEAR = 2000


def _plain(text: str) -> str:
    """Lower case without diacritics: "února" and "Μαΐου" read as written without accents."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _real(year: int, month: int, day: int = 1) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return 1900 <= year <= 2100


def _year(text: str) -> int:
    return int(text) + 2000 if len(text) == 2 else int(text)


def _day_month_year(match: re.Match[str]) -> bool:
    day, month, year = int(match[1]), int(match[3]), _year(match[4])
    # A slash may be written month first.
    return _real(year, month, day) or (match[2] == "/" and _real(year, day, month))


_FORMS: List[tuple[str, Callable[[re.Match[str]], bool]]] = [
    (r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", lambda m: _real(int(m[1]), int(m[2]), int(m[3]))),
    (r"\b(\d{1,2})\s*([./])\s*(\d{1,2})\s*\2\s*(\d{4}|\d{2})\b", _day_month_year),
    (r"\b(\d{1,2})(?:st|nd|rd|th|\.)?\s+" + _MONTH + r"\b(?:,?\s+(\d{4})\b)?", lambda m: _real(int(m[3] or _ANY_YEAR), _MONTHS[m[2]], int(m[1]))),
    (r"\b" + _MONTH + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4})\b)?", lambda m: _real(int(m[3] or _ANY_YEAR), _MONTHS[m[1]], int(m[2]))),
    (r"\b(\d{4})-(\d{1,2})\b", lambda m: _real(int(m[1]), int(m[2]))),
    (r"\b" + _MONTH + r"\.?\s+(\d{4})\b", lambda m: _real(int(m[2]), _MONTHS[m[1]])),
    (r"\bq[1-4]\s*\d{4}\b|\b\d{4}\s*q[1-4]\b", lambda m: True),
    (r"\b(?:19|20)\d{2}\b", lambda m: True),
]


def written_dates(text: str) -> List[bool]:
    """Each date the text writes and whether the calendar has it: ISO dates,
    d.m.y and d/m/y, a day with a month name (English, Czech, Greek), a month,
    a quarter or a year. A form read once is not read again as a shorter one,
    so "2023-02-30" is not also the year 2023."""
    remaining = _plain(text or "")
    found: List[bool] = []
    for pattern, check in _FORMS:
        found += [check(match) for match in re.finditer(pattern, remaining)]
        remaining = re.sub(pattern, " ", remaining)
    return found
