from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from baseline.base import BaselineResult, BaselineRunner
from consistency.record_retrieval import (
    ENGLISH_FIELD_TOKEN_HINTS,
    expand_english_identifier,
    infer_schema_semantics,
)


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CLASSIFICATION_JSONL = BASE_DIR / "data" / "classification_rag.jsonl"
GENERIC_TERMS = {
    "securities firm",
    "securities",
    "data",
    "information",
    "Other",
    "management",
    "business",
    "client",
    "institution",
    "investor",
}
TRIMMABLE_SUFFIXES = ("related information", "basic information", "information", "data", "management", "details")
DOMAIN_KEYWORDS = sorted(
    {
        word.lower()
        for hints in ENGLISH_FIELD_TOKEN_HINTS.values()
        for word in hints.split()
        if len(word) >= 2 and word not in GENERIC_TERMS
    }
    | {"balance", "exercise", "login", "registration", "fee", "side", "channel", "status", "condition", "opening", "closure", "restriction"},
    key=len,
    reverse=True,
)
EXTRA_IDENTIFIER_HINTS = {
    "status": "status condition",
    "state": "status condition",
    "cancel": "account closure",
    "close": "account closure",
    "limit": "restriction limit",
}


@dataclass(frozen=True)
class StandardRule:
    rule_id: str
    path: str
    level: int
    level_name: str
    description: str
    classification: dict[str, str]
    weighted_terms: tuple[tuple[str, float], ...]


class RuleBasedBaselineRunner(BaselineRunner):
    """Pure deterministic rule baseline with no LLM, embedding, or vector search."""

    name = "rule_based"

    def __init__(
        self,
        classification_jsonl_path: str | Path | None = None,
        top_k: int = 5,
        rules_path: str | Path | None = None,
    ):
        self.top_k = max(1, int(top_k))
        self.rules_path = Path(rules_path) if rules_path else None
        self.rules_config = load_yaml_rules(self.rules_path) if self.rules_path else None
        self.classification_jsonl_path = (
            Path(classification_jsonl_path) if classification_jsonl_path else DEFAULT_CLASSIFICATION_JSONL
        )
        self.standard_rules = [] if self.rules_config is not None else load_standard_rules(self.classification_jsonl_path)

    def run(self, data_description: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.rules_config is not None:
            return self._run_legacy_yaml(data_description, metadata)

        signal = build_rule_signal(data_description, metadata or {})
        ranked = rank_standard_rules(signal, self.standard_rules, self.top_k)
        if ranked:
            selected = ranked[0]
            prediction = candidate_to_prediction(selected)
            confidence = clamp_score(selected["score"] / 12.0)
        else:
            selected = {}
            prediction = default_prediction()
            confidence = 0.0

        result = BaselineResult(
            baseline=self.name,
            input={"data_description": data_description},
            prediction=extract_prediction(prediction),
            evidence=[
                {
                    "rule_id": item["rule_id"],
                    "classification_path": item["classification_path"],
                    "matched_terms": item["matched_terms"],
                    "score": item["score"],
                    "source": str(self.classification_jsonl_path),
                }
                for item in ranked
            ],
            confidence=round(confidence, 6),
            raw_output={
                "selected_rule": selected,
                "topk_summary": ranked,
                "abstained": not bool(ranked),
                "rule_count": len(self.standard_rules),
                "signal": signal,
                "uses_llm": False,
                "uses_embedding": False,
            },
            metadata=metadata or {},
        ).to_dict()
        result["topk_summary"] = ranked
        result["abstained"] = not bool(ranked)
        return result

    def _run_legacy_yaml(self, data_description: str, metadata: dict[str, Any] | None) -> dict[str, Any]:
        matched = []
        for rule in (self.rules_config or {}).get("rules", []):
            keywords = rule.get("keywords", [])
            hit_keywords = [keyword for keyword in keywords if keyword.lower() in data_description.lower()]
            if hit_keywords:
                item = dict(rule)
                item["hit_keywords"] = hit_keywords
                matched.append(item)
        selected = select_legacy_rule(matched, (self.rules_config or {}).get("default", {}))
        prediction = {
            "classification": selected.get("classification", {}),
            "grading": selected.get("grading", {}),
            "processing_requirement": selected.get("processing_requirement", "unknown"),
            "risk_points": selected.get("risk_points", []),
            "explanation": selected.get("grading", {}).get("grading_reason", "Rule match."),
        }
        return BaselineResult(
            baseline=self.name,
            input={"data_description": data_description},
            prediction=extract_prediction(prediction),
            evidence=[
                {
                    "rule_name": rule.get("name"),
                    "hit_keywords": rule.get("hit_keywords", []),
                    "confidence": rule.get("confidence", 0.0),
                }
                for rule in matched
            ],
            confidence=clamp_score(selected.get("confidence"), default=0.0),
            raw_output={"selected_rule": selected, "matched_rules": matched, "uses_llm": False},
            metadata=metadata or {},
        ).to_dict()


def load_standard_rules(path: Path) -> list[StandardRule]:
    if not path.exists():
        raise FileNotFoundError(f"Classification rule JSONL not found: {path}")
    rules = []
    with path.open("r", encoding="utf-8") as reader:
        for line_number, line in enumerate(reader, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("granularity") != "leaf":
                continue
            path_value = str(record.get("path") or "").strip()
            if not path_value:
                continue
            hierarchy = record.get("classification_hierarchy")
            if not isinstance(hierarchy, dict):
                hierarchy = {}
            classification = {
                "business_level_1": str(hierarchy.get("business_level_1") or record.get("business_line") or ""),
                "business_level_2": str(
                    hierarchy.get("business_level_2") or record.get("business_management") or ""
                ),
                "data_level_1": str(hierarchy.get("data_level_1") or record.get("data_primary_category") or ""),
                "data_level_2": str(hierarchy.get("data_level_2") or record.get("data_secondary_category") or ""),
                "data_level_3": "",
                "data_form": "Masked row",
            }
            rules.append(
                StandardRule(
                    rule_id=str(record.get("id") or f"standard_rule_{line_number:04d}"),
                    path=path_value,
                    level=safe_int(record.get("level")),
                    level_name=str(record.get("level_name") or record.get("importance") or ""),
                    description=str(record.get("description") or ""),
                    classification=classification,
                    weighted_terms=build_weighted_terms(record),
                )
            )
    return rules


def build_weighted_terms(record: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    weighted: dict[str, float] = {}
    add_term(weighted, record.get("data_secondary_category"), 6.0)
    add_term(weighted, record.get("data_primary_category"), 5.0)
    add_term(weighted, record.get("business_management"), 2.5)
    add_term(weighted, record.get("business_line"), 1.0)
    for part in str(record.get("path") or "").split("-"):
        add_term(weighted, part, 3.0)
    tags = record.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if not str(tag).startswith(("level_", "importance_", "GB/T", "Appendix")):
                add_term(weighted, tag, 2.0)
    for phrase in split_description_terms(str(record.get("description") or "")):
        add_term(weighted, phrase, 1.0)
    return tuple(sorted(weighted.items(), key=lambda item: (-item[1], -len(item[0]), item[0])))


def add_term(weighted: dict[str, float], value: Any, weight: float) -> None:
    term = normalize_term(value)
    if not term or term in GENERIC_TERMS:
        return
    weighted[term] = max(weighted.get(term, 0.0), weight)
    trimmed = trim_category_suffix(term)
    if trimmed and trimmed not in GENERIC_TERMS:
        weighted[trimmed] = max(weighted.get(trimmed, 0.0), max(1.0, weight - 1.5))
    for keyword in DOMAIN_KEYWORDS:
        if keyword != term and keyword in term:
            weighted[keyword] = max(weighted.get(keyword, 0.0), max(0.8, weight - 2.0))


def normalize_term(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip()).lower()


def trim_category_suffix(term: str) -> str:
    for suffix in TRIMMABLE_SUFFIXES:
        if term.endswith(normalize_term(suffix)) and len(term) - len(normalize_term(suffix)) >= 2:
            return term[: -len(normalize_term(suffix))]
    return ""


def split_description_terms(text: str) -> list[str]:
    terms = []
    for part in re.split(r"[\u3000-\u303f\uff00-\uffef,;/()\s]+|\b(?:including|and|or)\b", text):
        normalized = normalize_term(part)
        if normalized in DOMAIN_KEYWORDS and normalized not in GENERIC_TERMS:
            terms.append(normalized)
    normalized_text = normalize_term(text)
    terms.extend(keyword for keyword in DOMAIN_KEYWORDS if keyword in normalized_text)
    return terms


def build_rule_signal(data_description: str, metadata: dict[str, Any]) -> str:
    """Use structural metadata and field semantics; ignore masked field values."""

    parsed = parse_json_object(data_description)
    raw = metadata.get("raw") if isinstance(metadata.get("raw"), dict) else {}
    record = select_masked_record(metadata, raw, parsed)
    if not record and parsed:
        ignored = {"database_context", "field_comments", "table_comment", "desensitization_notice"}
        record = {key: value for key, value in parsed.items() if key not in ignored}
    table_name = first_text(
        metadata.get("table_name"),
        raw.get("table_name"),
        parsed.get("table_name"),
        parsed.get("database_context", {}).get("table_name")
        if isinstance(parsed.get("database_context"), dict)
        else None,
    )
    table_comment = first_text(
        metadata.get("table_comment"),
        raw.get("table_comment"),
        parsed.get("table_comment"),
        parsed.get("database_context", {}).get("table_comment")
        if isinstance(parsed.get("database_context"), dict)
        else None,
    )
    field_comments = collect_field_comments(metadata, raw, parsed)
    field_names = [str(key) for key in record.keys()]
    structural_parts = [table_name, table_comment, *field_names, *field_comments.values()]
    structural_parts.extend(expand_rule_identifier(item) for item in [table_name, *field_names])
    structural_parts.extend(infer_schema_semantics(table_name, table_comment, field_names, field_comments))
    if not parsed:
        structural_parts.append(data_description)
    return " ".join(part for part in structural_parts if part).lower()


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def select_masked_record(*sources: dict[str, Any]) -> dict[str, Any]:
    for source in sources:
        candidate = source.get("masked_record") if isinstance(source, dict) else None
        if isinstance(candidate, dict):
            return candidate
    return {}


def expand_rule_identifier(identifier: str) -> str:
    hints = [expand_english_identifier(identifier)]
    tokens = re.split(r"[^a-z0-9]+", str(identifier or "").lower())
    hints.extend(EXTRA_IDENTIFIER_HINTS[token] for token in tokens if token in EXTRA_IDENTIFIER_HINTS)
    return " ".join(hint for hint in hints if hint)


def collect_field_comments(*sources: dict[str, Any]) -> dict[str, str]:
    for source in sources:
        comments = source.get("field_comments") if isinstance(source, dict) else None
        if isinstance(comments, dict) and comments:
            return {str(key): str(value) for key, value in comments.items() if value not in (None, "")}
        context = source.get("database_context") if isinstance(source, dict) else None
        fields = context.get("fields") if isinstance(context, dict) else None
        if isinstance(fields, list):
            result = {
                str(item.get("field_name")): str(item.get("field_comment"))
                for item in fields
                if isinstance(item, dict) and item.get("field_name") and item.get("field_comment")
            }
            if result:
                return result
    return {}


def first_text(*values: Any) -> str:
    for value in values:
        if value not in (None, ""):
            return str(value)
    return ""


def rank_standard_rules(signal: str, rules: list[StandardRule], top_k: int) -> list[dict[str, Any]]:
    ranked = []
    compact_signal = normalize_term(signal)
    for rule in rules:
        matched = [(term, weight) for term, weight in rule.weighted_terms if term in compact_signal]
        if not matched:
            continue
        score = sum(weight for _, weight in matched)
        ranked.append(
            {
                "rule_id": rule.rule_id,
                "classification_path": rule.path,
                "level": rule.level,
                "level_name": rule.level_name,
                "score": round(score, 6),
                "matched_terms": [term for term, _ in matched[:12]],
                "classification": rule.classification,
                "description": rule.description,
            }
        )
    ranked.sort(
        key=lambda item: (item["score"], len(item["matched_terms"]), item["level"], item["classification_path"]),
        reverse=True,
    )
    return ranked[:top_k]


def candidate_to_prediction(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "classification": candidate.get("classification", {}),
        "grading": {
            "level": candidate.get("level", 0),
            "importance": candidate.get("level_name", ""),
            "impact_object": "unknown",
            "impact_scope": "unknown",
            "impact_degree": "unknown",
            "grading_reason": (
                f"Matched rule terms: {', '.join(candidate.get('matched_terms', []))}. "
                f"Mapped to catalog category {candidate.get('classification_path', 'unknown')}."
            ),
        },
        "processing_requirement": "Handle according to the classification standard and institutional policy.",
        "risk_points": [],
        "explanation": "This result uses structural metadata and catalog keyword rules.",
    }


def default_prediction() -> dict[str, Any]:
    return {
        "classification": {
            "business_level_1": "Other",
            "business_level_2": "unknown",
            "data_level_1": "unknown",
            "data_level_2": "",
            "data_level_3": "",
            "data_form": "Masked row",
        },
        "grading": {
            "level": 0,
            "importance": "unknown",
            "impact_object": "unknown",
            "impact_scope": "unknown",
            "impact_degree": "unknown",
            "grading_reason": "The rule baseline abstained because no rule matched.",
        },
        "processing_requirement": "Send for manual review.",
        "risk_points": [],
        "explanation": "No matching rule supported a label.",
    }


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def clamp_score(value: Any, default: float = 0.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(0.0, min(1.0, score))


def extract_prediction(output: dict[str, Any]) -> dict[str, Any]:
    return {
        "classification": output.get("classification", {}),
        "grading": output.get("grading", {}),
        "processing_requirement": output.get("processing_requirement", "unknown"),
        "risk_points": output.get("risk_points", []),
        "explanation": output.get("explanation", "unknown"),
    }


def load_yaml_rules(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Missing dependency: pip install pyyaml") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def select_legacy_rule(matched: list[dict[str, Any]], default_rule: dict[str, Any]) -> dict[str, Any]:
    if not matched:
        return dict(default_rule)
    return max(
        matched,
        key=lambda item: (
            int(item.get("grading", {}).get("level", 0)),
            float(item.get("confidence", 0.0)),
            len(item.get("hit_keywords", [])),
        ),
    )
