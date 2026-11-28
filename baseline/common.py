from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from consistency.evidence_consistency import fill_schema_defaults


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def read_json_schema(path: str | Path) -> dict[str, Any]:
    return json.loads(read_text(path))


def render_template(path: str | Path, values: dict[str, Any]) -> str:
    text = read_text(path)
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def normalize_prediction(raw_output: dict[str, Any], output_schema: dict[str, Any]) -> dict[str, Any]:
    return fill_schema_defaults(raw_output, output_schema)


def extract_prediction(output: dict[str, Any]) -> dict[str, Any]:
    if "account_rating" in output:
        return {
            "account_rating": output.get("account_rating", {}),
            "factor_analysis": output.get("factor_analysis", {}),
            "positive_factors": output.get("positive_factors", []),
            "negative_factors": output.get("negative_factors", []),
            "risk_points": output.get("risk_points", []),
            "suggested_action": output.get("suggested_action", "unknown"),
            "explanation": output.get("explanation", "unknown"),
        }
    return {
        "classification": output.get("classification", {}),
        "grading": output.get("grading", {}),
        "processing_requirement": output.get("processing_requirement", "unknown"),
        "risk_points": output.get("risk_points", []),
        "explanation": output.get("explanation", "unknown"),
    }


def clamp_score(value: Any, default: float = 0.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(0.0, min(1.0, score))


def label_signature(prediction: dict[str, Any]) -> str:
    if "account_rating" in prediction:
        rating = prediction.get("account_rating", {})
        return str(rating.get("rating", "")).strip()
    classification = prediction.get("classification", {})
    grading = prediction.get("grading", {})
    parts = [
        classification.get("business_level_1"),
        classification.get("business_level_2"),
        classification.get("data_level_1"),
        classification.get("data_level_2"),
        classification.get("data_level_3"),
        grading.get("level"),
        grading.get("importance"),
    ]
    return "|".join(str(part).strip() for part in parts if part not in (None, ""))


def majority_vote(outputs: list[dict[str, Any]]) -> tuple[dict[str, Any], float, dict[str, Any]]:
    if not outputs:
        return {}, 0.0, {"votes": {}, "winning_signature": ""}
    signatures = [label_signature(output) for output in outputs]
    counts = Counter(signatures)
    winning_signature, winning_count = counts.most_common(1)[0]
    selected = outputs[signatures.index(winning_signature)]
    consistency = winning_count / len(outputs)
    return selected, round(consistency, 6), {
        "votes": dict(counts),
        "winning_signature": winning_signature,
        "winning_count": winning_count,
        "total": len(outputs),
    }


def mean_rag_score(evidence: list[dict[str, Any]]) -> float:
    scores = [clamp_score(item.get("score")) for item in evidence if item.get("score") is not None]
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 6)
