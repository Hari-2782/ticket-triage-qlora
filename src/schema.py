"""Canonical schema & strict JSON validation (stdlib-first, optional Pydantic sync)."""

from __future__ import annotations

import json
import re
from typing import Any

CATEGORIES = ("billing", "bug", "feature_request", "account_access", "outage", "other")
SEVERITIES = ("low", "medium", "high", "critical")
PRODUCT_AREAS = ("auth", "payments", "api", "mobile_app", "dashboard", "unknown")

REQUIRED_KEYS = (
    "category",
    "severity",
    "product_area",
    "affected_entities",
    "requires_human_escalation",
    "missing_info",
)

JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": list(REQUIRED_KEYS),
    "additionalProperties": False,
    "properties": {
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "severity": {"type": "string", "enum": list(SEVERITIES)},
        "product_area": {"type": "string", "enum": list(PRODUCT_AREAS)},
        "affected_entities": {"type": "array", "items": {"type": "string"}},
        "requires_human_escalation": {"type": "boolean"},
        "missing_info": {"type": "array", "items": {"type": "string"}},
    },
}


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse raw model output into a dict. Strips optional markdown fences if present."""
    if not isinstance(raw_text, str):
        return None, "output_not_string"
    text = raw_text.strip()
    if not text:
        return None, "empty_output"

    # First try strict raw JSON parse (no fences)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "json_not_object"
    except json.JSONDecodeError:
        pass

    # Fallback: extract fenced ```json ... ``` or outermost {...}
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed, "had_markdown_fence"
        except json.JSONDecodeError:
            return None, "invalid_json_in_fence"

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed, "had_extra_text"
        except json.JSONDecodeError:
            return None, "invalid_json"

    return None, "no_json_found"


def validate_record(obj: dict[str, Any]) -> list[str]:
    """Return a list of schema validation errors (empty list == valid)."""
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["must_be_object"]

    for key in REQUIRED_KEYS:
        if key not in obj:
            errors.append(f"missing_key:{key}")
    extra = set(obj.keys()) - set(REQUIRED_KEYS)
    if extra:
        errors.append(f"unexpected_keys:{sorted(extra)}")

    if "category" in obj and obj["category"] not in CATEGORIES:
        errors.append(f"invalid_category:{obj['category']}")
    if "severity" in obj and obj["severity"] not in SEVERITIES:
        errors.append(f"invalid_severity:{obj['severity']}")
    if "product_area" in obj and obj["product_area"] not in PRODUCT_AREAS:
        errors.append(f"invalid_product_area:{obj['product_area']}")
    if "requires_human_escalation" in obj and not isinstance(obj["requires_human_escalation"], bool):
        errors.append(f"invalid_bool:requires_human_escalation={type(obj['requires_human_escalation']).__name__}")

    for list_key in ("affected_entities", "missing_info"):
        if list_key in obj:
            val = obj[list_key]
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                errors.append(f"invalid_string_list:{list_key}")

    return errors


def canonical_json(obj: dict[str, Any]) -> str:
    """Deterministic JSON serialization matching REQUIRED_KEYS order."""
    ordered = {k: obj[k] for k in REQUIRED_KEYS if k in obj}
    return json.dumps(ordered, ensure_ascii=False, separators=(", ", ": "))
