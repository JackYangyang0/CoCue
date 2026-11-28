from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from baseline.base import BaselineResult, BaselineRunner
from baseline.rule_based.runner import (
    DEFAULT_CLASSIFICATION_JSONL,
    StandardRule,
    candidate_to_prediction,
    clamp_score,
    default_prediction,
    extract_prediction,
    first_text,
    load_standard_rules,
    parse_json_object,
    select_masked_record,
)


# Deliberately small, one-to-one aliases. Unlike the enhanced baseline, a token
# is not expanded into a collection of loosely related business descriptions.
CORE_TOKEN_ALIASES: dict[str, str] = {
    "acct": "account",
    "account": "account",
    "asset": "assets",
    "audit": "audit",
    "balance": "cash balance",
    "cash": "funds",
    "capital": "funds",
    "client": "investor",
    "compact": "contract",
    "commission": "order",
    "contract": "contract",
    "credit": "credit",
    "cust": "investor",
    "customer": "investor",
    "deal": "execution",
    "entrust": "order",
    "fund": "funds",
    "hold": "position",
    "investor": "investor",
    "log": "log",
    "market": "quote",
    "option": "contract",
    "order": "order",
    "position": "position",
    "prd": "product",
    "product": "product",
    "quota": "credit",
    "rating": "risk_control",
    "risk": "risk_control",
    "trade": "execution",
    "warn": "risk_control",
}
MIN_EVIDENCE_SCORE = 2
SIMPLE_SUFFIXES = ("relatedinformation", "basicinformation", "information", "data", "management")


class SimpleRuleBasedBaselineRunner(BaselineRunner):
    """Weak baseline using only exact table/field identifier tokens."""

    name = "simple_rule_based"

    def __init__(
        self,
        classification_jsonl_path: str | Path | None = None,
        top_k: int = 5,
        min_evidence_score: int = MIN_EVIDENCE_SCORE,
    ) -> None:
        self.top_k = max(1, int(top_k))
        self.min_evidence_score = max(1, int(min_evidence_score))
        self.classification_jsonl_path = (
            Path(classification_jsonl_path)
            if classification_jsonl_path
            else DEFAULT_CLASSIFICATION_JSONL
        )
        self.standard_rules = load_standard_rules(self.classification_jsonl_path)

    def run(
        self,
        data_description: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        identifiers = extract_identifiers(data_description, metadata or {})
        evidence = build_core_evidence(identifiers)
        ranked = rank_simple_rules(
            evidence,
            self.standard_rules,
            self.top_k,
            self.min_evidence_score,
        )
        if ranked:
            selected = ranked[0]
            prediction = candidate_to_prediction(selected)
            confidence = clamp_score(selected["score"] / 8.0)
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
                "identifiers": identifiers,
                "core_evidence": dict(sorted(evidence.items())),
                "min_evidence_score": self.min_evidence_score,
                "uses_comments": False,
                "uses_values": False,
                "uses_description_terms": False,
                "uses_llm": False,
                "uses_embedding": False,
            },
            metadata=metadata or {},
        ).to_dict()
        result["topk_summary"] = ranked
        result["abstained"] = not bool(ranked)
        return result


def extract_identifiers(data_description: str, metadata: dict[str, Any]) -> list[str]:
    """Extract only table and field identifiers, never comments or values."""

    parsed = parse_json_object(data_description)
    raw = metadata.get("raw") if isinstance(metadata.get("raw"), dict) else {}
    record = select_masked_record(metadata, raw, parsed)
    table_name = first_text(
        metadata.get("table_name"),
        raw.get("table_name"),
        parsed.get("table_name"),
        parsed.get("database_context", {}).get("table_name")
        if isinstance(parsed.get("database_context"), dict)
        else None,
    )
    field_names = [str(name) for name in record]
    if not field_names:
        context = parsed.get("database_context")
        fields = context.get("fields") if isinstance(context, dict) else None
        if isinstance(fields, list):
            field_names = [
                str(item.get("field_name"))
                for item in fields
                if isinstance(item, dict) and item.get("field_name")
            ]
    return [identifier for identifier in [table_name, *field_names] if identifier]


def split_identifier(identifier: str) -> list[str]:
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(identifier or ""))
    return [token for token in re.split(r"[^A-Za-z0-9\u4e00-\u9fff]+", normalized.lower()) if token]


def build_core_evidence(identifiers: list[str]) -> Counter[str]:
    evidence: Counter[str] = Counter()
    for identifier_index, identifier in enumerate(identifiers):
        token_weight = 2 if identifier_index == 0 else 1
        for token in split_identifier(identifier):
            alias = CORE_TOKEN_ALIASES.get(token)
            if alias:
                evidence[alias] += token_weight
            elif re.search(r"[\u4e00-\u9fff]", token):
                evidence[token] += token_weight
    return evidence


def simple_rule_terms(rule: StandardRule) -> tuple[str, ...]:
    terms: list[str] = []
    for key in ("data_level_1", "data_level_2"):
        term = normalize_simple_term(rule.classification.get(key, ""))
        if not term:
            continue
        terms.append(term)
        trimmed = trim_simple_suffix(term)
        if trimmed:
            terms.append(trimmed)
    return tuple(dict.fromkeys(terms))


def normalize_simple_term(value: Any) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", str(value or "").lower())


def trim_simple_suffix(term: str) -> str:
    for suffix in SIMPLE_SUFFIXES:
        if term.endswith(suffix) and len(term) - len(suffix) >= 2:
            return term[: -len(suffix)]
    return ""


def rank_simple_rules(
    evidence: Counter[str],
    rules: list[StandardRule],
    top_k: int,
    min_evidence_score: int,
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for rule in rules:
        rule_terms = simple_rule_terms(rule)
        matched = [
            (alias, count)
            for alias, count in evidence.items()
            if any(normalize_simple_term(alias) in term or term in normalize_simple_term(alias) for term in rule_terms)
        ]
        score = sum(count for _, count in matched)
        if score < min_evidence_score:
            continue
        ranked.append(
            {
                "rule_id": rule.rule_id,
                "classification_path": rule.path,
                "level": rule.level,
                "level_name": rule.level_name,
                "score": float(score),
                "matched_terms": [alias for alias, _ in sorted(matched)],
                "classification": rule.classification,
            }
        )
    ranked.sort(
        key=lambda item: (
            -item["score"],
            -len(item["matched_terms"]),
            item["classification_path"],
        )
    )
    return ranked[:top_k]
