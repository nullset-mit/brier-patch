"""Strict parsers for training rewards: the answer and confidence are read only
from inside their tags or JSON fields, and anything else is a format failure
(None). Evaluation uses inspect-proba's own, more lenient readers.
"""

import json
import math
import re

NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(%?)\s*$")


def confidence(text: str, tenths: bool = False) -> float | None:
    """A confidence in [0, 1]: "0.73", "73%" or "73" (a whole number above 1 is read
    as a percentage, so "1.4" fails); with
    tenths, an integer 0-10 is read as tenths instead. Ranges, trailing text, NaN
    and values outside [0, 1] after mapping are failures."""
    match = NUMBER.match(text)
    if not match:
        return None
    value = float(match.group(1))
    if tenths and not match.group(2) and value.is_integer() and value <= 10:
        value /= 10
    elif match.group(2):
        value /= 100
    elif value > 1:  # a bare number above 1 is a percentage, but only a whole one
        if not value.is_integer():
            return None
        value /= 100
    return value if 0 <= value <= 1 and not math.isnan(value) else None


def tags(text: str, names: list[str]) -> dict[str, str] | None:
    """Each tag's content, if every tag appears exactly once and in this order, with
    nothing but whitespace after the last."""
    found, position = {}, 0
    for name in names:
        opening, closing = f"<{name}>", f"</{name}>"
        if text.count(opening) != 1 or text.count(closing) != 1:
            return None
        start = text.find(opening, position)
        end = text.find(closing, start)
        if start < position or end < 0:
            return None
        found[name] = text[start + len(opening): end].strip()
        position = end + len(closing)
    return found if not text[position:].strip() else None


def json_object(text: str) -> dict | None:
    """The reply as one JSON object, or None."""
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def distribution(text: str, key: str, options: list[str]) -> list[float] | None:
    """A verbalized reply's probability for each option, in order: every option
    exactly once, each a number in [0, 1]."""
    reply = json_object(text)
    stated = reply.get(key) if reply else None
    if not isinstance(stated, dict) or set(stated) != set(options):
        return None
    values = [stated[o] for o in options]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
               for v in values):
        return None
    return [float(v) for v in values]


def json_confidence(text: str, key: str) -> float | None:
    """A stated-confidence reply's number for key, in [0, 1]."""
    reply = json_object(text)
    value = reply.get(key) if reply else None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return float(value) if 0 <= value <= 1 else None


def is_midpoint(value: float, bins: int) -> bool:
    """Is value one of the midpoints of `bins` equal bins of [0, 1] (0.05, 0.15, ...)?"""
    return any(abs(value - (k + 0.5) / bins) < 1e-6 for k in range(bins))


def label_match(answer: str, gold: str) -> bool:
    """A Choice, YesNo or Score answer: the option's or level's name, exactly
    (surrounding quotes and whitespace aside)."""
    return answer.strip().strip('"').strip() == gold
