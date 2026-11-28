from __future__ import annotations

import json
import logging
from typing import Any
from pathlib import Path

from consistency.batch_scoring import valid_score, validate_batch
from consistency.securities_domain import load_business_views, public_business_views
from consistency.schema_roles import describe_schema_roles

from consistency.base import (
    ConsistencyModule,
    ConsistencyResult,
    LabelingInput,
    clamp_score,
    compact_candidate_for_scoring,
    compact_data_description_for_scoring,
)
from llm.qwen_client import QwenOpenAIClient


MVCS_COMPONENT_KEYS = (
    "object_support",
    "field_bundle_support",
    "lifecycle_support",
    "definition_support",
    "view_conflict_risk",
)


SECURITIES_VIEWS = [
    {
        "name": "Coverage of the standard definition",
        "focus": "Check whether the fields directly cover the candidate definition, objects, and typical content in the securities standard.",
    },
    {
        "name": "Business hierarchy",
        "focus": "Check whether the table name, fields, and comments jointly support the business line, management category, and data subcategory.",
    },
    {
        "name": "Core data object",
        "focus": "Identify the core object: investor, account, product, contract, order, execution, position, funds, or risk event.",
    },
    {
        "name": "Business action and lifecycle stage",
        "focus": "Distinguish account opening, signing, order placement, execution, clearing, holding, transfer, risk control, and reporting.",
    },
    {
        "name": "Evidence from field combinations",
        "focus": "Prioritize field clusters that jointly identify a business object. Treat generic fields such as ACCOUNT, CODE, STATUS, and DATE as weak evidence.",
    },
    {
        "name": "Agreement between table name and fields",
        "focus": "Check whether the table name and field clusters corroborate each other. Prefer explicit business table names over masked values and isolated generic terms.",
    },
    {
        "name": "Distinguishing neighboring labels",
        "focus": "Compare candidates pairwise. Look for object identifiers, relationships, and lifecycle fields that distinguish between them.",
    },
    {
        "name": "Contradictory evidence",
        "focus": "Check expected distinguishing fields and conflicting evidence for product, account, contract, execution, or position candidates.",
    },
    {
        "name": "Record granularity",
        "focus": "Use identifiers, object relationships, and table names to distinguish entity master data, contract specifications, investor contracts, executions, and positions. Determine whether state, amount, or position attributes are incidental.",
    },
    {
        "name": "Catalog grade validation",
        "focus": "Use the security level to verify catalog membership. Base the classification on its business meaning.",
    },
]


class SecuritiesMultiViewConsistency(ConsistencyModule):
    """MVCS: estimate multi-view contradiction as a ranking penalty."""

    name = "MVCS"

    def __init__(self, llm_client: QwenOpenAIClient, views: list[dict[str, str]] | None = None, classification_jsonl_path: str | Path | None = None):
        self.llm_client = llm_client
        self.views = views or SECURITIES_VIEWS
        self.business_views = load_business_views(classification_jsonl_path)

    def compute(self, labeling_input: LabelingInput, context: dict[str, Any]) -> ConsistencyResult:
        candidate_label = context.get("candidate_label", {})
        logging.info("MVCS: building %d securities governance views", len(self.views))
        messages = build_multiview_messages(labeling_input.data_description, candidate_label, self.views, self.business_views)
        logging.info("MVCS: calling LLM for multi-view consistency")
        result = self.llm_client.chat_json(messages)
        components = extract_mvcs_components(result)
        available = valid_score(result.get("penalty_score"))
        score = extract_mvcs_entry_score(result) if available else 0.0
        details = dict(result)
        details.update(
            {
                "available": available,
                "MVCS": {
                    "score": score,
                    "score_semantics": "penalty_higher_is_worse",
                    "components": components,
                },
            }
        )
        if not available:
            details["reason"] = "The response is missing an MVCS penalty_score."
        logging.info("MVCS: penalty scoring available=%s score=%.4f", available, score)
        context["multiview_result"] = details
        return ConsistencyResult(name=self.name, score=score, details=details)

    def compute_batch(
        self,
        labeling_input: LabelingInput,
        contexts: list[dict[str, Any]],
    ) -> list[ConsistencyResult]:
        """Score all candidates in one compact LLM request."""

        if not contexts:
            return []
        candidates = [context.get("candidate_label", {}) for context in contexts]
        logging.info("MVCS: batch scoring %d candidates", len(candidates))
        response = self.llm_client.chat_json(
            build_multiview_batch_messages(
                labeling_input.data_description,
                candidates,
                self.views,
                self.business_views,
            )
        )
        entries, diagnostics = validate_batch(response, len(contexts))
        diagnostics.update(response_diagnostics(response))
        diagnostics["scoring_version"] = "aggregate_aware_views_v4"
        diagnostics["input_grain"] = describe_schema_roles(labeling_input.data_description)["aggregation"]["grain"]
        results: list[ConsistencyResult] = []
        for candidate_index, context in enumerate(contexts, 1):
            entry = entries.get(candidate_index)
            score_complete = entry is not None and valid_score(entry.get("penalty_score"))
            available = score_complete and diagnostics["valid_batch"]
            score = extract_mvcs_entry_score(entry or {}) if available else 0.0
            details = {
                "available": available,
                "batch_scoring": True,
                "scoring_version": "aggregate_aware_views_v4",
                "business_group_count": len(self.business_views),
                "catalog_label_count": sum(len(v["categories"]) for v in self.business_views),
                "candidate_index": candidate_index,
                "MVCS": {
                    "score": score,
                    "score_semantics": "penalty_higher_is_worse",
                    "components": extract_mvcs_components(entry or {}),
                    "aggregation": "validated_direct_penalty",
                },
                "batch_diagnostics": diagnostics,
            }
            if not score_complete:
                details["reason"] = "The batch response is missing an MVCS penalty_score."
            elif not diagnostics["valid_batch"]:
                details["reason"] = "Missing or invalid candidate indices or scores exclude the entire batch from GCS."
            elif not available:
                details["reason"] = "The batch response did not score this candidate. MVCS is unavailable for GCS."
            context["multiview_result"] = details
            results.append(ConsistencyResult(name=self.name, score=score, details=details))
        return results


def extract_mvcs_score(result: dict[str, Any], view_results: list[dict[str, Any]]) -> float:
    if result.get("penalty_score") is not None:
        return clamp_score(result.get("penalty_score"), default=0.0)
    if all(result.get(key) is not None for key in MVCS_COMPONENT_KEYS):
        return compute_mvcs_score(extract_mvcs_components(result))
    if result.get("score") is not None:
        return clamp_score(result.get("score"), default=0.0)
    if isinstance(result.get("MVCS"), dict) and "score" in result["MVCS"]:
        return clamp_score(result["MVCS"]["score"], default=0.0)
    if result.get("MVCS") is not None:
        return clamp_score(result.get("MVCS"), default=0.0)
    scores = [clamp_score(item.get("view_score"), default=0.0) for item in view_results if isinstance(item, dict)]
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 6)


def extract_mvcs_components(entry: dict[str, Any]) -> dict[str, float]:
    return {
        key: clamp_score(entry.get(key), default=0.0)
        for key in MVCS_COMPONENT_KEYS
        if entry.get(key) is not None
    }


def compute_mvcs_score(components: dict[str, float]) -> float:
    """Convert legacy support components into a higher-is-worse penalty."""

    if not all(key in components for key in MVCS_COMPONENT_KEYS):
        return 0.0
    support_keys = MVCS_COMPONENT_KEYS[:-1]
    supports = [components[key] for key in support_keys]
    positive_support = (
        0.35 * components["object_support"]
        + 0.30 * components["field_bundle_support"]
        + 0.15 * components["lifecycle_support"]
        + 0.20 * components["definition_support"]
    )
    view_spread = max(supports) - min(supports)
    consistency = positive_support - 0.30 * components["view_conflict_risk"] - 0.10 * view_spread
    return round(1.0 - clamp_score(consistency), 6)


def extract_mvcs_entry_score(entry: dict[str, Any]) -> float:
    if entry.get("penalty_score") is not None:
        return clamp_score(entry.get("penalty_score"), default=0.0)
    return extract_batch_module_score(entry, "MVCS")


def build_multiview_messages(
    data_description: str,
    candidate_label: dict[str, Any],
    views: list[dict[str, str]],
    business_views: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    output_schema = {"penalty_score": 0.0}
    system = (
        "Rank candidates using the securities and futures data classification and grading standard. "
        "Compare distinguishing evidence across candidates using the table name, field clusters, and standard definitions. "
        "Ignore masked field values. "
        "Return a single multi-view contradiction penalty with no label or explanation. "
        "Return valid JSON only, without Markdown, code fences, reasoning, or extra text."
    )
    compact_views = [{"name": view["name"], "focus": view["focus"]} for view in views]
    user = {
        "task": "Score the multi-view contradiction penalty for this candidate.",
        "schema_evidence": compact_data_description_for_scoring(data_description),
        "schema_role_evidence": describe_schema_roles(data_description),
        "candidate_label": compact_candidate_for_scoring(candidate_label),
        "views": compact_views,
        "business_views": public_business_views(business_views if business_views is not None else load_business_views()),
        "scoring_rubric": {
            "0.0": "Assessable with no contradiction or violation",
            "0.25": "Weak local contradiction", "0.5": "Clear but limited contradiction",
            "0.75": "Strong contradiction from independent sources", "1.0": "Direct and decisive conflict",
            "null": "Insufficient evidence or no applicable check",
        },
        "requirements": [
            *object_relation_requirements(),
            "Check the applicability of every catalog business view using the supplied facts. Exclude unrelated views, inapplicable checks, and missing information.",
            "Use the catalog security level. Keep it fixed under hypothetical sharing or increased risk. Require evidence before assuming information is public.",
            "Allow ties and all-zero batches. Score candidates independently without normalizing or inventing differences.",
            "Return null if evidence is insufficient and 0 only when an assessment finds no contradiction.",
            "Use a penalty_score between 0 and 1. Penalize weaker candidates more.",
            "Give a high penalty for clear mismatches in objects, field clusters, lifecycle, or standard definitions.",
            "Give a low penalty when the table and fields jointly support the candidate and distinguish it from neighboring categories.",
            "Follow the exact output_json_schema structure.",
            "Omit totals, labels, reasons, and explanations.",
        ],
        "output_json_schema": output_schema,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_multiview_batch_messages(
    data_description: str,
    candidate_labels: list[dict[str, Any]],
    views: list[dict[str, str]],
    business_views: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    system = (
        "Rank candidates using the securities and futures data classification and grading standard. "
        "Compare all candidates in the batch and score them using table names, field clusters, business objects, lifecycle stages, and standard definitions. "
        "Ignore masked field values. "
        "Return only the index and multi-view contradiction penalty per candidate. "
        "Return valid JSON only, without Markdown, code fences, reasoning, or extra text."
    )
    user = {
        "task": "Compute the MVCS contradiction penalty for every candidate.",
        "schema_evidence": compact_data_description_for_scoring(data_description),
        "schema_role_evidence": describe_schema_roles(data_description),
        "candidates": [
            {
                "candidate_index": index,
                **compact_candidate_for_scoring(candidate),
            }
            for index, candidate in enumerate(candidate_labels, 1)
        ],
        "views": [
            {"name": view["name"], "focus": view["focus"]}
            for view in views
        ],
        "business_views": public_business_views(business_views if business_views is not None else load_business_views()),
        "scoring_rubric": {
            "0.0": "Assessable with no contradiction or violation",
            "0.25": "Weak local contradiction", "0.5": "Clear but limited contradiction",
            "0.75": "Strong contradiction from independent sources", "1.0": "Direct and decisive conflict",
            "null": "Insufficient evidence or no applicable check",
        },
        "requirements": [
            *object_relation_requirements(),
            "Check the applicability of every catalog business view using the supplied facts. Exclude unrelated views, inapplicable checks, and missing information.",
            "Use the catalog security level. Keep it fixed under hypothetical sharing or increased risk. Require evidence before assuming information is public.",
            "Allow ties and all-zero batches. Score candidates independently without normalizing or inventing differences.",
            "Return null if evidence is insufficient and 0 only when an assessment finds no contradiction.",
            "Return exactly one penalty_score for each candidate_index.",
            "Identify the table's core business object and lifecycle stage before comparing candidates for mismatches.",
            "Prioritize object identifiers, relationships, and field combinations over generic amounts, dates, statuses, and identifiers.",
            "Use a penalty_score between 0 and 1. Higher scores indicate stronger contradiction and lower ranking.",
            "Treat generic fields as weak evidence. Require facts that conflict with the standard definition before penalizing a candidate.",
            "Give a low penalty when table names, field clusters, business objects, lifecycle, and the standard definition agree.",
            "Penalize a competing interpretation only if the object or stage is mutually exclusive and the input clearly supports the alternative.",
            "Follow the exact output_json_schema structure.",
            "Omit totals, labels, reasons, and explanations.",
        ],
        "output_json_schema": mvcs_batch_output_schema(len(candidate_labels)),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def object_relation_requirements() -> list[str]:
    return [
        "Identify detail records, grouped aggregates, or uncertain granularity. Use the grouping keys, counts, and measures in schema_role_evidence.aggregation as observations.",
        "Execution amounts, volume, or commissions grouped by institution, period, client type, or risk grade may still be execution data. Orders, positions, and funds can also be aggregated. Missing trade identifiers, individual accounts, or security codes alone carry no penalty.",
        "Check the source business activity, grouping dimensions, and purpose separately. SUM, TOTAL, and CLIENT_RISK_LEVEL alone cannot establish marketing analysis, credit, or risk control.",
        "Require credit-specific evidence such as credit ratings, limits, or repayment. For risk control, look for alerts, thresholds, risk indicators, or documented regulatory use.",
        "Select business analysis when the catalog and intended use support it. Aggregating customer counts or trade amounts is insufficient to establish marketing, credit, or alerting purposes.",
        "Check the table-level object, the combination of identifiers and relationships, and the distinction between core objects and incidental attributes before scoring. Avoid counting matched keywords or fields as votes.",
        "Use observed field roles as potentially ambiguous evidence. field_indices are zero-based positions in the original fields list.",
        "Evaluate which candidates explain the granularity of the full record, including whether amounts, balances, positions, or risk attributes are incidental.",
        "Distinguish standardized contract specifications, customer or account relationships to contracts, and positions grouped by customer, account, or instrument. Compare table identity, relationships, and measures without assuming any category wins. Apply the same approach to products and trades, customers and funds, and events and risk outputs.",
        "A position or balance table may include contract or customer IDs. Cross-check its name and these fields against the object relationships and record granularity.",
        "Increase the penalty only when evidence shows the candidate mistakes incidental attributes for the core object or conflicts with the object relationship or lifecycle. Allow ties for equally valid interpretations.",
        "Use continuous penalty scores from 0 to 1. Return null if none of the evidence views can be assessed.",
    ]


def indexed_batch_entries(value: Any) -> dict[int, dict[str, Any]]:
    if not isinstance(value, list):
        return {}
    entries: dict[int, dict[str, Any]] = {}
    for item in value:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("candidate_index"))
        except (TypeError, ValueError):
            continue
        entries[index] = item
    return entries


def extract_batch_module_score(entry: dict[str, Any], module_name: str) -> float:
    if entry.get("penalty_score") is not None:
        return clamp_score(entry.get("penalty_score"), default=0.0)
    value = entry.get(module_name)
    if isinstance(value, dict):
        value = value.get("score")
    if value is None:
        value = entry.get("score")
    return clamp_score(value, default=0.0)


def batch_score_diagnostics(
    entries: dict[int, dict[str, Any]],
    expected_count: int,
    module_name: str,
) -> dict[str, Any]:
    score_fn = extract_mvcs_entry_score if module_name == "MVCS" else extract_batch_module_score
    scores = [
        score_fn(entry) if module_name == "MVCS" else score_fn(entry, module_name)
        for entry in entries.values()
    ]
    spread = max(scores) - min(scores) if scores else 0.0
    return {
        "expected_count": expected_count,
        "returned_count": len(entries),
        "unique_score_count": len(set(scores)),
        "score_min": min(scores) if scores else None,
        "score_max": max(scores) if scores else None,
        "score_spread": round(spread, 6),
        "degenerate": expected_count > 1 and len(scores) == expected_count and spread < 0.02,
    }


def batch_output_schema(candidate_count: int) -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["scores"],
        "properties": {
            "scores": {
                "type": "array",
                "minItems": candidate_count,
                "maxItems": candidate_count,
                "items": {
                    "type": "object",
                    "required": ["candidate_index", "score"],
                    "properties": {
                        "candidate_index": {
                            "type": "integer",
                            "enum": list(range(1, candidate_count + 1)),
                        },
                        "score": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                    },
                },
            }
        },
    }


def mvcs_batch_output_schema(candidate_count: int) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "candidate_index": {
            "type": "integer",
            "enum": list(range(1, candidate_count + 1)),
        }
    }
    properties["penalty_score"] = {"type": ["number", "null"], "minimum": 0, "maximum": 1}
    return {
        "type": "object",
        "required": ["scores"],
        "properties": {
            "scores": {
                "type": "array",
                "minItems": candidate_count,
                "maxItems": candidate_count,
                "items": {
                    "type": "object",
                    "required": ["candidate_index", "penalty_score"],
                    "properties": properties,
                },
            }
        },
    }


def response_diagnostics(response: dict[str, Any]) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {"response_keys": sorted(response)}
    if response.get("raw_response") is not None:
        diagnostics["raw_response_preview"] = str(response["raw_response"])[:1000]
    return diagnostics
