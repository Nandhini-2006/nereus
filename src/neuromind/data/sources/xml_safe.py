"""Safe XML parser backed by `defusedxml` to block XXE, DTD, and billion-laughs attacks."""

from __future__ import annotations

import xml.etree.ElementTree as ET

try:
    from defusedxml import ElementTree as DefusedET
except ImportError:  # pragma: no cover
    DefusedET = None  # type: ignore


def safe_fromstring(xml_text: str) -> ET.Element:
    """Parse XML strictly using defusedxml (disables external entities and entity expansion)."""
    if DefusedET is None:
        raise ImportError(
            "defusedxml is required for safe XML parsing. Install via: pip install defusedxml"
        )
    return DefusedET.fromstring(xml_text)
