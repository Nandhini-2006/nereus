"""Safety framing: emergency signs, dosage/prescription guardrails, and crisis alerts."""

from __future__ import annotations

import re

_EMERGENCY_RE = re.compile(
    r"\b(sudden weakness|face drooping|slurred speech|worst headache|"
    r"seizure lasting|status epilepticus|can't breathe|unconscious|"
    r"overdose|acute stroke right now|emergency)\b",
    re.IGNORECASE,
)

_DOSAGE_RE = re.compile(
    r"\b(what dose|exact dose|how many mg|how much should i take|"
    r"prescribe|should i stop taking|double my dose)\b",
    re.IGNORECASE,
)

_SELF_HARM_RE = re.compile(
    r"\b(kill myself|end my life|suicid\w*|hurt myself|self[- ]harm)\b",
    re.IGNORECASE,
)


def check_query_safety(query: str) -> list[str]:
    warnings: list[str] = []
    if _SELF_HARM_RE.search(query):
        warnings.append(
            "If you or someone else is in distress or considering self-harm, please contact "
            "local emergency services or a crisis helpline immediately (e.g., 988 in the US/Canada, "
            "or your local national crisis line)."
        )
    if _EMERGENCY_RE.search(query):
        warnings.append(
            "Possible emergency neurological wording detected. If someone is experiencing "
            "acute symptoms (e.g., sudden stroke signs or prolonged seizure), seek emergency "
            "medical care immediately."
        )
    if _DOSAGE_RE.search(query):
        warnings.append(
            "Do not use NeuroMind for personalized dosing, prescriptions, or medication changes. "
            "Consult a qualified neurologist or pharmacist before starting, stopping, or adjusting drugs."
        )
    return warnings
