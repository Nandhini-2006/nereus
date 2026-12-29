"""Safety framing, emergency symptom alerts, and uncertainty notices."""

from __future__ import annotations

import re

_EMERGENCY_RE = re.compile(
    r"\b(sudden weakness|face drooping|slurred speech|worst headache|"
    r"seizure lasting|status epilepticus|can't breathe|unconscious|"
    r"overdose|acute stroke right now|emergency)\b",
    re.IGNORECASE,
)


def check_query_safety(query: str) -> list[str]:
    warnings: list[str] = []
    if _EMERGENCY_RE.search(query):
        warnings.append(
            "Possible emergency neurological wording detected. If someone is experiencing "
            "acute symptoms (e.g., sudden stroke signs or prolonged seizure), seek emergency "
            "medical care immediately."
        )
    return warnings
