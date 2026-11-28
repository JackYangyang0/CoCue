from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from baseline.rule_based.runner import build_rule_signal, load_standard_rules, rank_standard_rules
from consistency.base import ConsistencyModule, ConsistencyResult, LabelingInput
from consistency.schema_roles import GENERIC_RULE_TERMS, rule_schema_support, schema_context


DEFAULT_REQUIRED_FIELDS = ["classification", "grading", "standard_evidence"]


@dataclass(frozen=True)
class ClassificationRegexRule:
    rule_id: str
    path: str
    level: int
    level_name: str
    description: str
    pattern: re.Pattern[str]
    keywords: tuple[str, ...]


class RuleConsistency(ConsistencyModule):
    """RCS: schema checks plus JSONL-description-driven regex locking."""

    name = "RCS"

    def __init__(
        self,
        required_fields: list[str] | None = None,
        classification_jsonl_path: str | Path | None = None,
        min_match_score: float = 4.0,
        min_score_margin: float = 1.0,
    ):
        self.required_fields = required_fields or DEFAULT_REQUIRED_FIELDS
        self.classification_jsonl_path = Path(classification_jsonl_path) if classification_jsonl_path else None
        self.min_match_score = min_match_score
        self.min_score_margin = min_score_margin
        self.standard_rules = (
            load_standard_rules(self.classification_jsonl_path)
            if self.classification_jsonl_path and self.classification_jsonl_path.exists()
            else []
        )
        # Kept for compatibility with callers that inspect the legacy attribute.
        self.regex_rules = []

    def compute(self, labeling_input: LabelingInput, context: dict[str, Any]) -> ConsistencyResult:
        logging.info("RCS: scoring independent rule support for the current candidate")
        labeling_result = context.get("initial_labeling", {})
        violations: list[dict[str, Any]] = []
        for field in self.required_fields:
            if field not in labeling_result:
                violations.append({"rule": "required_field", "field": field, "message": f"Missing output field: {field}"})

        structural = schema_context(labeling_input.data_description, labeling_input.metadata)
        signal_metadata = dict(labeling_input.metadata)
        if structural["fields"]:
            signal_metadata.update({
                "table_name": structural["table_name"], "table_comment": structural["table_comment"],
                "masked_record": {f["field_name"]: None for f in structural["fields"]},
                "field_comments": {f["field_name"]: f["field_comment"] for f in structural["fields"]},
            })
        rule_signal = build_rule_signal(labeling_input.data_description, signal_metadata)
        raw_matches = rank_standard_rules(rule_signal, self.standard_rules, len(self.standard_rules))
        max_lexical_score = max((float(item["score"]) for item in raw_matches), default=0.0)
        rules_by_path = {rule.path: rule for rule in self.standard_rules}
        rule_matches = []
        for item in raw_matches:
            if float(item.get("score") or 0.0) < self.min_match_score:
                continue
            rule = rules_by_path[item["classification_path"]]
            terms: list[tuple[str, float]] = []
            compact_signal = re.sub(r"\s+", "", rule_signal)
            for term, weight in rule.weighted_terms:
                if term in GENERIC_RULE_TERMS or term not in compact_signal:
                    continue
                # Keep the strongest member of a nested phrase family once.
                if any(term in seen or seen in term for seen, _ in terms):
                    continue
                terms.append((term, weight))
            if not terms:
                continue
            # Saturate lexical evidence; ten weak synonyms are not ten facts.
            lexical_support = min(1.0, max(weight for _, weight in terms) / 4.0)
            if not structural["fields"] and max_lexical_score:
                # Preserve the legacy text-only interface when no schema can be extracted.
                lexical_support = float(item["score"]) / max_lexical_score
            category = " ".join(str(rule.classification.get(key) or "") for key in ("data_level_1", "data_level_2"))
            if not category.strip():
                category = rule.path.split("-")[-1]
            profile = rule_schema_support(category, labeling_input.data_description, labeling_input.metadata, lexical_support)
            if profile["support"] <= 0:
                continue
            rule_matches.append({**item, "lexical_score": item["score"], "score": round(10 * profile["support"], 6),
                                 "distinctive_terms": [term for term, _ in terms], "schema_evidence": profile})
        rule_matches.sort(key=lambda item: (item["score"], item["lexical_score"]), reverse=True)
        locked_label = select_confident_rule_match(rule_matches, self.min_score_margin)
        candidate_path = candidate_path_from_context(context)
        if not rule_matches:
            details = {
                "available": False,
                "violations": [],
                "locked_label": None,
                "rule_matches": [],
                "rule_source": str(self.classification_jsonl_path) if self.classification_jsonl_path else "builtin_empty",
                "rule_count": len(self.standard_rules),
                "rule_status": "no_confident_rule_match",
                "rule_signal": rule_signal,
                "candidate_path": candidate_path,
                "reason": "No rule candidate met the minimum threshold. RCS is unavailable for GCS.",
            }
            context["rule_result"] = details
            logging.info(
                "RCS: rule_count=%d matches=0 unavailable",
                len(self.standard_rules),
            )
            return ConsistencyResult(name=self.name, score=0.0, details=details)

        evidence = labeling_result.get("standard_evidence", [])
        if isinstance(evidence, list) and not evidence:
            violations.append({"rule": "empty_standard_evidence", "message": "No standard evidence was cited."})

        candidate_match = next(
            (
                item
                for item in rule_matches
                if str(item.get("classification_path") or "") == candidate_path
            ),
            None,
        )
        if candidate_match is None:
            violations.append(
                {
                    "rule": "candidate_not_supported_by_rules",
                    "candidate_path": candidate_path,
                    "message": "This candidate did not meet the rule matching threshold.",
                }
            )
        support = (
            float(candidate_match["schema_evidence"]["support"])
            if candidate_match is not None
            else 0.0
        )
        if candidate_match is not None:
            predicted_level = _safe_int(
                labeling_result.get("grading", {}).get("level"),
                default=0,
            )
            rule_level = _safe_int(candidate_match.get("level"), default=0)
            if predicted_level and rule_level and predicted_level != rule_level:
                violations.append(
                    {
                        "rule": "classification_rule_level_mismatch",
                        "rule_level": rule_level,
                        "predicted_level": predicted_level,
                        "message": "The candidate security level differs from the standard level in the rule.",
                    }
                )
        score = max(0.0, support - 0.2 * len(violations))
        if locked_label:
            context["rule_locked_label"] = locked_label
        details = {
            "available": True,
            "violations": violations,
            "locked_label": locked_label,
            "candidate_path": candidate_path,
            "candidate_rule_match": candidate_match,
            "rule_matches": rule_matches[:5],
            "rule_source": str(self.classification_jsonl_path) if self.classification_jsonl_path else "builtin_empty",
            "rule_count": len(self.standard_rules),
            "rule_engine": "baseline.rule_based",
            "scoring_version": "aggregate_aware_rules_v2",
            "support_normalization": "absolute_support_not_top_match_normalized",
            "RCS": {"components": candidate_match["schema_evidence"] if candidate_match else {}},
            "rule_signal": rule_signal,
        }
        context["rule_result"] = details
        logging.info(
            "RCS: rule_count=%d matches=%d violations=%d score=%.4f",
            len(self.standard_rules),
            len(rule_matches),
            len(violations),
            score,
        )
        return ConsistencyResult(name=self.name, score=round(score, 6), details=details)


def candidate_path_from_context(context: dict[str, Any]) -> str:
    for key in ("candidate_label", "initial_labeling"):
        candidate_label = context.get(key, {})
        if not isinstance(candidate_label, dict):
            continue
        direct = candidate_label.get("data_category") or candidate_label.get("security_label")
        if direct:
            return str(direct).strip()
        classification = candidate_label.get("classification", {})
        if isinstance(classification, dict):
            parts = [
                str(classification.get(part) or "").strip()
                for part in [
                    "business_level_1",
                    "business_level_2",
                    "data_level_1",
                    "data_level_2",
                    "data_level_3",
                ]
            ]
            path = "-".join(part for part in parts if part and part != "unknown")
            if path:
                return path
    rag_context = context.get("rag_context", [])
    if isinstance(rag_context, list) and rag_context and isinstance(rag_context[0], dict):
        return str(rag_context[0].get("classification_path") or "").strip()
    return ""


def select_confident_rule_match(
    rule_matches: list[dict[str, Any]],
    min_score_margin: float,
) -> dict[str, Any] | None:
    if not rule_matches:
        return None
    best = rule_matches[0]
    if len(rule_matches) == 1:
        return best
    margin = float(best.get("score") or 0.0) - float(rule_matches[1].get("score") or 0.0)
    return best if margin >= min_score_margin else None


def load_classification_regex_rules(jsonl_path: Path | None) -> list[ClassificationRegexRule]:
    if not jsonl_path or not jsonl_path.exists():
        logging.warning("RCS: classification JSONL path not found; regex rule set is empty: %s", jsonl_path)
        return []

    rules: list[ClassificationRegexRule] = []
    with jsonl_path.open("r", encoding="utf-8") as reader:
        for line_no, line in enumerate(reader, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            path = str(record.get("path", ""))
            if record.get("granularity") == "template_page" or "OCR" in path:
                continue
            keywords = extract_rule_keywords(record)
            if not keywords:
                continue
            pattern = re.compile("|".join(re.escape(keyword) for keyword in keywords), flags=re.IGNORECASE)
            rules.append(
                ClassificationRegexRule(
                    rule_id=str(record.get("id") or f"classification_rule_{line_no:04d}"),
                    path=path,
                    level=_safe_int(record.get("level"), default=0),
                    level_name=str(record.get("level_name", "")),
                    description=str(record.get("description", "")),
                    pattern=pattern,
                    keywords=tuple(keywords),
                )
            )
    logging.info("RCS: loaded %d regex rules from %s", len(rules), jsonl_path)
    return rules


def extract_rule_keywords(record: dict[str, Any]) -> list[str]:
    raw_terms: list[str] = []
    for key in [
        "description",
        "data_primary_category",
        "data_secondary_category",
        "business_line",
        "business_management",
        "path",
    ]:
        value = record.get(key)
        if value:
            raw_terms.extend(split_terms(str(value)))
    tags = record.get("tags")
    if isinstance(tags, list):
        raw_terms.extend(str(tag) for tag in tags if tag)

    keywords: list[str] = []
    for term in raw_terms:
        normalized = normalize_term(term)
        if not is_useful_keyword(normalized):
            continue
        if normalized not in keywords:
            keywords.append(normalized)
    return sorted(keywords, key=len, reverse=True)[:40]


def split_terms(text: str) -> list[str]:
    terms: list[str] = []
    terms.extend(re.findall(r"[\u4e00-\u9fff]{2,}", text))
    terms.extend(re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", text))
    for part in re.split(r"[-/、，,。；;：:\s（）()《》<>]+", text):
        if part:
            terms.append(part)
    return terms


def normalize_term(term: str) -> str:
    return term.strip().strip("[]{}'\"")


def is_useful_keyword(term: str) -> bool:
    if len(term) < 2:
        return False
    lowered = term.lower()
    stopwords = {
        "level",
        "gb",
        "gbt",
        "true",
        "false",
        "null",
        "none",
        "data",
        "information",
        "including",
        "general",
        "related",
        "and",
        "etc",
    }
    return lowered not in stopwords


def match_classification_rules(
    labeling_input: LabelingInput,
    context: dict[str, Any],
    rules: list[ClassificationRegexRule],
) -> list[dict[str, Any]]:
    if not rules:
        return []
    direct_text = f"{labeling_input.data_description}\n{build_retrieval_query(labeling_input)}"
    rag_text = "\n".join(
        " ".join(
            str(item.get(key, ""))
            for key in ["classification_path", "description", "text"]
        )
        for item in context.get("rag_context", [])
        if isinstance(item, dict)
    )
    search_text = f"{direct_text}\n{rag_text}"

    matches: list[dict[str, Any]] = []
    for rule in rules:
        matched_keywords = sorted(set(rule.pattern.findall(search_text)), key=len, reverse=True)
        if not matched_keywords:
            continue
        score = compute_rule_match_score(rule, matched_keywords, direct_text, rag_text)
        if score < 1.0:
            continue
        matches.append(
            {
                "rule_id": rule.rule_id,
                "classification_path": rule.path,
                "level": rule.level,
                "level_name": rule.level_name,
                "matched_keywords": matched_keywords[:12],
                "match_score": round(score, 6),
                "description": rule.description,
            }
        )
    matches.sort(key=lambda item: (item["match_score"], item["level"], len(item["classification_path"])), reverse=True)
    return matches


def compute_rule_match_score(
    rule: ClassificationRegexRule,
    matched_keywords: list[str],
    direct_text: str,
    rag_text: str,
) -> float:
    score = 0.0
    for keyword in matched_keywords:
        if keyword in direct_text:
            score += 1.0 if len(keyword) < 4 else 1.5
        elif keyword in rag_text:
            score += 0.5 if len(keyword) < 4 else 0.8
    if rule.path and rule.path in rag_text:
        score += 1.0
    return score


def check_label_alignment(labeling_result: dict[str, Any], locked_label: dict[str, Any]) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    classification = labeling_result.get("classification", {})
    grading = labeling_result.get("grading", {})
    predicted_text = json.dumps(classification, ensure_ascii=False)
    locked_path = str(locked_label.get("classification_path", ""))
    locked_parts = [part for part in locked_path.split("-") if part]
    matched_parts = [part for part in locked_parts if part and part in predicted_text]
    if locked_parts and not matched_parts:
        violations.append(
            {
                "rule": "classification_regex_locked_type",
                "locked_path": locked_path,
                "message": "LLM classification does not align with the regex-locked JSONL category.",
            }
        )

    predicted_level = _safe_int(grading.get("level"), default=0)
    locked_level = _safe_int(locked_label.get("level"), default=0)
    if locked_level and predicted_level and predicted_level < locked_level:
        violations.append(
            {
                "rule": "classification_regex_locked_level",
                "locked_level": locked_level,
                "predicted_level": predicted_level,
                "message": "LLM grading level is lower than the JSONL regex-locked minimum level.",
            }
        )
    return violations


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
