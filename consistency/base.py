from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LabelingInput:
    """Input data for one governance labeling request."""

    data_description: str
    metadata: dict[str, Any] = field(default_factory=dict)
    candidate_generation_audit: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConsistencyResult:
    """Standard result returned by every consistency module."""

    name: str
    score: float
    details: dict[str, Any] = field(default_factory=dict)


class ConsistencyModule(ABC):
    """Open/closed extension point for consistency calculation modules."""

    name: str

    @abstractmethod
    def compute(self, labeling_input: LabelingInput, context: dict[str, Any]) -> ConsistencyResult:
        """Compute one consistency score and optionally enrich the shared context."""


def clamp_score(value: Any, default: float = 0.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(0.0, min(1.0, score))


def compact_candidate_for_scoring(candidate: dict[str, Any]) -> dict[str, Any]:
    """Keep compact catalog evidence needed to discriminate a candidate."""

    classification = candidate.get("classification", {})
    grading = candidate.get("grading", {})
    label = candidate.get("data_category") or candidate.get("security_label")
    if not label and isinstance(classification, str):
        label = classification.strip()
    if not label and isinstance(classification, dict):
        label = "-".join(
            str(classification.get(key) or "").strip()
            for key in [
                "business_level_1",
                "business_level_2",
                "data_level_1",
                "data_level_2",
                "data_level_3",
            ]
            if str(classification.get(key) or "").strip()
        )
    level = candidate.get("security_level")
    if level is None and isinstance(grading, dict):
        level = grading.get("level")
    compact = {"label": str(label or "unknown"), "security_level": level}
    standard_definition = str(candidate.get("standard_definition") or "").strip()
    if standard_definition:
        compact["standard_definition"] = standard_definition[:240]
    return compact


def compact_data_description_for_scoring(data_description: str) -> str:
    """Remove masked values and boilerplate while retaining schema evidence."""

    try:
        payload = json.loads(data_description)
    except (TypeError, json.JSONDecodeError):
        return str(data_description)
    if not isinstance(payload, dict):
        return str(data_description)

    database_context = payload.get("database_context")
    if not isinstance(database_context, dict):
        return str(data_description)
    compact = {
        "table_name": database_context.get("table_name"),
        "table_comment": database_context.get("table_comment"),
        "fields": [
            {
                "field_name": field.get("field_name"),
                "field_comment": field.get("field_comment"),
            }
            for field in database_context.get("fields", [])
            if isinstance(field, dict)
        ],
    }
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
