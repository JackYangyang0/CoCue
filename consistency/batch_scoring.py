"""Strict batch alignment: malformed output must never become zero penalty."""
from __future__ import annotations

import math
from typing import Any


def valid_score(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def validate_batch(response: dict[str, Any], count: int) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    raw = response.get("scores", response.get("candidate_scores"))
    entries: dict[int, dict[str, Any]] = {}
    errors = []
    if not isinstance(raw, list):
        raw = []
        errors.append("scores_not_array")
    for entry in raw:
        if not isinstance(entry, dict):
            errors.append("entry_not_object")
            continue
        index = entry.get("candidate_index")
        if type(index) is not int or not 1 <= index <= count:
            errors.append("invalid_candidate_index")
            continue
        if index in entries:
            errors.append(f"duplicate_candidate_index:{index}")
        entries[index] = entry
        if "penalty_score" not in entry or (entry["penalty_score"] is not None and not valid_score(entry["penalty_score"])):
            errors.append(f"invalid_penalty_score:{index}")
    missing = sorted(set(range(1, count + 1)) - set(entries))
    if missing:
        errors.append("missing_candidates")
    scores = [e["penalty_score"] for e in entries.values() if valid_score(e.get("penalty_score"))]
    spread = max(scores) - min(scores) if scores else 0.0
    return entries, {
        "expected_count": count, "returned_count": len(entries),
        "missing_candidate_indices": missing, "validation_errors": errors,
        "valid_batch": not errors, "penalty_score_complete_count": len(scores),
        "score_min": min(scores) if scores else None, "score_max": max(scores) if scores else None,
        "score_spread": round(spread, 6), "unique_score_count": len(set(scores)),
        # Ties are a diagnostic, not a reason to discard genuine zero/high penalties.
        "degenerate": count > 1 and len(scores) == count and spread < 0.02,
    }
