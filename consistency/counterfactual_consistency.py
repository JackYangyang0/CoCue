from __future__ import annotations

import json
import logging
from typing import Any
from pathlib import Path

from consistency.batch_scoring import valid_score, validate_batch
from consistency.securities_domain import load_business_views, public_business_views, build_business_counterfactuals
from consistency.schema_roles import build_role_counterfactuals, build_aggregate_counterfactuals, describe_schema_roles

from consistency.base import (
    ConsistencyModule,
    ConsistencyResult,
    LabelingInput,
    clamp_score,
    compact_candidate_for_scoring,
    compact_data_description_for_scoring,
)
from llm.qwen_client import QwenOpenAIClient


CCS_COMPONENT_KEYS = (
    "original_support",
    "serialization_support",
    "generic_removed_support",
    "semantic_anchor_removed_support",
    "table_hidden_support",
    "fields_hidden_support",
)


DEFAULT_COUNTERFACTUALS = [
    {
        "name": "Serialization invariance",
        "instruction": "Reorder object keys while preserving table name, fields, and business meaning. Candidate support should remain stable.",
        "expected": "serialization_invariant",
    },
    {
        "name": "Remove generic fields",
        "instruction": "Remove generic technical fields and assess support from remaining business fields.",
        "expected": "discriminative_core_stable",
    },
    {
        "name": "Remove business anchors",
        "instruction": "Remove business fields. Support should drop only if the remaining name and fields lack independent evidence.",
        "expected": "semantic_anchor_sensitive",
    },
    {
        "name": "Hide table identity",
        "instruction": "Hide the table name and comment. Assess independent support from the remaining field clusters.",
        "expected": "field_bundle_support",
    },
    {
        "name": "Hide field clusters",
        "instruction": "Hide fields and masked values. Assess independent support from the table name alone.",
        "expected": "table_identifier_support",
    },
]


def build_counterfactual_cases(
    data_description: str,
    counterfactuals: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Materialize controlled context variants instead of only describing them."""

    variants: list[dict[str, Any]] = []
    for counterfactual in counterfactuals:
        name = str(counterfactual.get("name") or "").strip()
        instruction = str(counterfactual.get("instruction") or "").strip()
        expected = str(counterfactual.get("expected") or "").strip()
        if expected in {"stable", "serialization_invariant"}:
            perturbed_input = _materialize_variant(
                data_description,
                scenario="semantic_preserving_reorder",
                scenario_note="Reordered serialized keys while preserving field contents and business meaning.",
                reorder=True,
            )
        elif expected == "schema_only_stable":
            perturbed_input = _materialize_schema_variant(
                data_description,
                scenario="masked_values_removed",
                scenario_note="Removed masked values and retained the table name, field names, and field comments.",
                remove_masked_values=True,
            )
        elif expected == "discriminative_core_stable":
            perturbed_input = _materialize_schema_variant(
                data_description,
                scenario="generic_fields_removed",
                scenario_note="Removed generic technical fields and retained fields indicating business objects or actions.",
                remove_generic_fields=True,
            )
        elif expected == "semantic_anchor_sensitive":
            perturbed_input = _materialize_schema_variant(
                data_description,
                scenario="discriminative_fields_removed",
                scenario_note="Removed business fields and retained only generic technical fields.",
                retain_generic_fields=True,
            )
        elif expected == "field_bundle_support":
            perturbed_input = _materialize_schema_variant(
                data_description,
                scenario="table_identifier_hidden",
                scenario_note="Hid the table name and comment, leaving the field clusters.",
                hide_table_identity=True,
            )
        elif expected == "table_identifier_support":
            perturbed_input = _materialize_schema_variant(
                data_description,
                scenario="field_bundle_hidden",
                scenario_note="Hid the fields, comments, and masked values, leaving the table name.",
                hide_field_bundle=True,
            )
        elif expected == "risk_increase_or_stable_high":
            perturbed_input = _materialize_variant(
                data_description,
                scenario="batch_processing",
                scenario_note="Treat similar records as a batch of customer or transaction data.",
            )
        elif expected == "risk_increase_or_restrict":
            perturbed_input = _materialize_variant(
                data_description,
                scenario="cross_organization_circulation",
                scenario_note="Consider authorized sharing of the record across institutions.",
            )
        else:
            perturbed_input = _materialize_variant(
                data_description,
                scenario=name or "controlled_variant",
                scenario_note=instruction,
            )
        variants.append(
            {
                "name": name,
                "expected": expected,
                "perturbed_input": perturbed_input,
                "applicable": variant_is_applicable(data_description, perturbed_input),
            }
        )
    return variants


def variant_is_applicable(original: str, perturbed: str) -> bool:
    try:
        before, after = json.loads(original), json.loads(perturbed)
    except (TypeError, json.JSONDecodeError):
        return False
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    before.pop("counterfactual_context", None)
    after.pop("counterfactual_context", None)
    context = after.get("database_context", after)
    if not isinstance(context, dict):
        return False
    has_evidence = bool(context.get("fields")) or context.get("table_name") not in (None, "", "__HIDDEN__") or bool(context.get("table_comment"))
    return bool(has_evidence and json.dumps(before, ensure_ascii=False) != json.dumps(after, ensure_ascii=False))


def _materialize_schema_variant(
    data_description: str,
    scenario: str,
    scenario_note: str,
    remove_masked_values: bool = False,
    hide_table_identity: bool = False,
    hide_field_bundle: bool = False,
    remove_generic_fields: bool = False,
    retain_generic_fields: bool = False,
) -> str:
    """Materialize an evidence ablation over the serialized database input."""

    try:
        payload = json.loads(data_description)
    except (TypeError, json.JSONDecodeError):
        payload = None

    if not isinstance(payload, dict):
        return (
            f"[counterfactual_context scenario={scenario}] {scenario_note}\n"
            f"{data_description}"
        )

    database_context = payload.get("database_context")
    if not isinstance(database_context, dict):
        if any(key in payload for key in ("table_name", "table_comment", "fields")):
            database_context = payload
        else:
            database_context = {}
            payload["database_context"] = database_context

    if remove_masked_values or hide_field_bundle:
        payload.pop("masked_record", None)
    if hide_table_identity:
        database_context["table_name"] = "__HIDDEN__"
        database_context["table_comment"] = ""
    if hide_field_bundle:
        database_context["fields"] = []
    elif retain_generic_fields:
        database_context["fields"] = [
            field
            for field in database_context.get("fields", [])
            if _is_generic_field(field)
        ]
    elif remove_generic_fields:
        database_context["fields"] = [
            field
            for field in database_context.get("fields", [])
            if not _is_generic_field(field)
        ]

    payload["counterfactual_context"] = {
        "scenario": scenario,
        "note": scenario_note,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=False)


GENERIC_FIELD_TOKENS = {
    "ID",
    "NO",
    "CODE",
    "NAME",
    "TYPE",
    "STATUS",
    "FLAG",
    "DATE",
    "TIME",
    "SEQ",
    "REMARK",
    "MEMO",
    "CREATE",
    "UPDATE",
    "INSERT",
}


def _is_generic_field(field: Any) -> bool:
    if not isinstance(field, dict):
        return True
    name = str(field.get("field_name") or "").upper()
    comment = str(field.get("field_comment") or "").strip()
    if comment:
        return False
    tokens = [token for token in name.replace("-", "_").split("_") if token]
    return bool(tokens) and all(token in GENERIC_FIELD_TOKENS for token in tokens)


def _materialize_variant(
    data_description: str,
    scenario: str,
    scenario_note: str,
    reorder: bool = False,
) -> str:
    """Return an explicitly changed serialized input for a controlled case."""

    try:
        payload = json.loads(data_description)
    except (TypeError, json.JSONDecodeError):
        payload = None

    if isinstance(payload, dict):
        if reorder:
            payload = _reverse_mapping_order(payload)
        payload["counterfactual_context"] = {
            "scenario": scenario,
            "note": scenario_note,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=False)

    return (
        f"[counterfactual_context scenario={scenario}] {scenario_note}\n"
        f"{data_description}"
    )


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _reverse_mapping_order(item)
            for key, item in reversed(list(value.items()))
        }
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


class CounterfactualConsistency(ConsistencyModule):
    """CCS: estimate counterfactual contradiction as a ranking penalty."""

    name = "CCS"

    def __init__(
        self,
        llm_client: QwenOpenAIClient,
        counterfactuals: list[dict[str, str]] | None = None,
        classification_jsonl_path: str | Path | None = None,
    ):
        self.llm_client = llm_client
        self.counterfactuals = counterfactuals or DEFAULT_COUNTERFACTUALS
        self.business_views = load_business_views(classification_jsonl_path)

    def compute(self, labeling_input: LabelingInput, context: dict[str, Any]) -> ConsistencyResult:
        candidate_label = context.get("candidate_label", {})
        logging.info("CCS: building %d counterfactual checks", len(self.counterfactuals))
        messages = build_counterfactual_messages(
            labeling_input.data_description,
            candidate_label,
            self.counterfactuals,
            self.business_views,
        )
        logging.info("CCS: calling LLM for counterfactual consistency")
        result = self.llm_client.chat_json(messages)
        components = extract_ccs_components(result)
        available = valid_score(result.get("penalty_score"))
        score = extract_ccs_entry_score(result) if available else 0.0
        details = dict(result)
        details.update(
            {
                "available": available,
                "CCS": {
                    "score": score,
                    "score_semantics": "penalty_higher_is_worse",
                    "components": components,
                    "derived_metrics": derive_ccs_metrics(result),
                },
            }
        )
        if not available:
            details["reason"] = "The response is missing a CCS penalty_score."
        logging.info("CCS: penalty scoring available=%s score=%.4f", available, score)
        context["counterfactual_result"] = details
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
        logging.info("CCS: batch scoring %d candidates", len(candidates))
        response = self.llm_client.chat_json(
            build_counterfactual_batch_messages(
                labeling_input.data_description,
                candidates,
                self.counterfactuals,
                self.business_views,
            )
        )
        entries, diagnostics = validate_batch(response, len(contexts))
        diagnostics.update(response_diagnostics(response))
        diagnostics["scoring_version"] = "aggregate_aware_counterfactuals_v4"
        diagnostics["input_grain"] = describe_schema_roles(labeling_input.data_description)["aggregation"]["grain"]
        results: list[ConsistencyResult] = []
        for candidate_index, context in enumerate(contexts, 1):
            entry = entries.get(candidate_index)
            score_complete = entry is not None and valid_score(entry.get("penalty_score"))
            available = score_complete and diagnostics["valid_batch"]
            score = extract_ccs_entry_score(entry or {}) if available else 0.0
            details = {
                "available": available,
                "batch_scoring": True,
                "scoring_version": "aggregate_aware_counterfactuals_v4",
                "business_group_count": len(self.business_views),
                "catalog_label_count": sum(len(v["categories"]) for v in self.business_views),
                "candidate_index": candidate_index,
                "CCS": {
                    "score": score,
                    "score_semantics": "penalty_higher_is_worse",
                    "components": extract_ccs_components(entry or {}),
                    "derived_metrics": derive_ccs_metrics(entry or {}),
                    "aggregation": "validated_direct_penalty",
                },
                "batch_diagnostics": diagnostics,
            }
            if not score_complete:
                details["reason"] = "The batch response is missing a CCS penalty_score."
            elif not diagnostics["valid_batch"]:
                details["reason"] = "Missing or invalid candidate indices or scores exclude the entire batch from GCS."
            elif not available:
                details["reason"] = "The batch response did not score this candidate. CCS is unavailable for GCS."
            context["counterfactual_result"] = details
            results.append(ConsistencyResult(name=self.name, score=score, details=details))
        return results


def extract_ccs_score(result: dict[str, Any]) -> float:
    if result.get("penalty_score") is not None:
        return clamp_score(result.get("penalty_score"), default=0.0)
    if all(result.get(key) is not None for key in CCS_COMPONENT_KEYS):
        return compute_ccs_score(extract_ccs_components(result))
    if result.get("score") is not None:
        return clamp_score(result.get("score"), default=0.0)
    if isinstance(result.get("CCS"), dict) and "score" in result["CCS"]:
        return clamp_score(result["CCS"]["score"], default=0.0)
    if result.get("CCS") is not None:
        return clamp_score(result["CCS"], default=0.0)
    checks = result.get("counterfactual_checks", [])
    scores = [clamp_score(item.get("check_score"), default=0.0) for item in checks if isinstance(item, dict)]
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 6)


def extract_ccs_components(entry: dict[str, Any]) -> dict[str, float]:
    return {
        key: clamp_score(entry.get(key), default=0.0)
        for key in CCS_COMPONENT_KEYS
        if entry.get(key) is not None
    }


def derive_ccs_metrics(entry: dict[str, Any]) -> dict[str, float]:
    components = extract_ccs_components(entry)
    if len(components) != len(CCS_COMPONENT_KEYS):
        return {}
    original = components["original_support"]
    invariance = 1.0 - abs(original - components["serialization_support"])
    generic_stability = 1.0 - abs(original - components["generic_removed_support"])
    semantic_drop = max(0.0, original - components["semantic_anchor_removed_support"])
    semantic_sensitivity = min(1.0, semantic_drop / 0.40)
    remaining_evidence_support = max(
        components["table_hidden_support"],
        components["fields_hidden_support"],
    )
    return {
        "invariance": round(clamp_score(invariance), 6),
        "generic_stability": round(clamp_score(generic_stability), 6),
        "semantic_sensitivity": round(clamp_score(semantic_sensitivity), 6),
        "remaining_evidence_support": round(clamp_score(remaining_evidence_support), 6),
    }


def compute_ccs_score(components: dict[str, float]) -> float:
    """Convert legacy counterfactual consistency components into a penalty."""

    if not all(key in components for key in CCS_COMPONENT_KEYS):
        return 0.0
    metrics = derive_ccs_metrics(components)
    consistency = (
        0.15 * components["original_support"]
        + 0.25 * metrics["invariance"]
        + 0.20 * metrics["generic_stability"]
        + 0.30 * metrics["semantic_sensitivity"]
        + 0.10 * metrics["remaining_evidence_support"]
    )
    return round(1.0 - clamp_score(consistency), 6)


def extract_ccs_entry_score(entry: dict[str, Any]) -> float:
    if entry.get("penalty_score") is not None:
        return clamp_score(entry.get("penalty_score"), default=0.0)
    return extract_batch_module_score(entry, "CCS")


def build_counterfactual_messages(
    data_description: str,
    candidate_label: dict[str, Any],
    counterfactuals: list[dict[str, str]],
    business_views: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    output_schema = {"penalty_score": 0.0}
    system = (
        "Score candidate robustness under the securities and futures data classification and grading standard. "
        "Check support from table names, field clusters, and standard definitions, and check for dependence on masked values or a single generic field. "
        "Return a single counterfactual penalty without labels or explanations. "
        "Return valid JSON only, without Markdown, code fences, reasoning, or extra text."
    )
    schema_evidence = compact_data_description_for_scoring(data_description)
    cases = build_counterfactual_cases(schema_evidence, counterfactuals)
    domain_views = business_views if business_views is not None else load_business_views()
    user = {
        "task": "Compute the counterfactual CCS penalty for this candidate.",
        "original_input": schema_evidence,
        "schema_role_evidence": describe_schema_roles(schema_evidence),
        "role_counterfactual_cases": build_role_counterfactuals(schema_evidence),
        "aggregate_counterfactual_cases": build_aggregate_counterfactuals(schema_evidence),
        "candidate_label": compact_candidate_for_scoring(candidate_label),
        "counterfactual_cases": cases,
        "business_counterfactual_cases": build_business_counterfactuals(schema_evidence, domain_views),
        "business_views": public_business_views(business_views if business_views is not None else load_business_views()),
        "scoring_rubric": {
            "0.0": "Assessable with no contradiction or violation",
            "0.25": "Weak local contradiction", "0.5": "Clear but limited contradiction",
            "0.75": "Strong contradiction from independent sources", "1.0": "Direct and decisive conflict",
            "null": "Insufficient evidence or no applicable check",
        },
        "requirements": [
            *role_counterfactual_requirements(),
            "Check the applicability of every catalog business view using the supplied facts. Exclude unrelated views, inapplicable checks, and missing information.",
            "Use the catalog security level under hypothetical sharing or increased risk. Require evidence before assuming information is public.",
            "Allow ties and all-zero batches. Score candidates independently without normalizing or inventing differences.",
            "Return null if evidence is insufficient and 0 only when an assessment finds no contradiction.",
            "Use a penalty_score between 0 and 1. Higher scores indicate stronger counterfactual contradictions.",
            "Penalize unexplained instability under meaning-preserving edits or persistent strong support after distinguishing evidence is removed and no independent support remains.",
            "A business operation deletes fields at zero-based indices and hides table identity. Exclude applicable=false and average the violation severity across applicable checks.",
            "Use a low penalty when the original evidence matches and changes follow expected behavior.",
            "Follow the exact output_json_schema structure.",
            "Omit counterfactual samples, totals, labels, reasons, and explanations.",
        ],
        "output_json_schema": output_schema,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_counterfactual_batch_messages(
    data_description: str,
    candidate_labels: list[dict[str, Any]],
    counterfactuals: list[dict[str, str]],
    business_views: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    system = (
        "Score candidate robustness under the securities and futures data classification and grading standard. "
        "Compare all candidates for stability using table names, field clusters, standard definitions, and structural ablations. "
        "Return only the index and counterfactual penalty for each candidate. "
        "Return valid JSON only, without Markdown, code fences, reasoning, or extra text."
    )
    schema_evidence = compact_data_description_for_scoring(data_description)
    cases = build_counterfactual_cases(schema_evidence, counterfactuals)
    domain_views = business_views if business_views is not None else load_business_views()
    user = {
        "task": "Compute the CCS counterfactual penalty for every candidate.",
        "original_input": schema_evidence,
        "schema_role_evidence": describe_schema_roles(schema_evidence),
        "role_counterfactual_cases": build_role_counterfactuals(schema_evidence),
        "aggregate_counterfactual_cases": build_aggregate_counterfactuals(schema_evidence),
        "candidates": [
            {
                "candidate_index": index,
                **compact_candidate_for_scoring(candidate),
            }
            for index, candidate in enumerate(candidate_labels, 1)
        ],
        "counterfactual_cases": cases,
        "business_counterfactual_cases": build_business_counterfactuals(schema_evidence, domain_views),
        "business_views": public_business_views(business_views if business_views is not None else load_business_views()),
        "scoring_rubric": {
            "0.0": "Assessable with no contradiction or violation",
            "0.25": "Weak local contradiction", "0.5": "Clear but limited contradiction",
            "0.75": "Strong contradiction from independent sources", "1.0": "Direct and decisive conflict",
            "null": "Insufficient evidence or no applicable check",
        },
        "requirements": [
            *role_counterfactual_requirements(),
            "Check the applicability of every catalog business view using the supplied facts. Exclude unrelated views, inapplicable checks, and missing information.",
            "Use the catalog security level under hypothetical sharing or increased risk. Require evidence before assuming information is public.",
            "Allow ties and all-zero batches. Score candidates independently without normalizing or inventing differences.",
            "Return null if evidence is insufficient and 0 only when an assessment finds no contradiction.",
            "Return exactly one penalty_score for each candidate_index.",
            "Compare original_input with each perturbed_input. For a business counterfactual, apply operation by deleting fields at zero-based indices and hiding the table name and comment.",
            "Check every business counterfactual. Exclude applicable=false, edits that leave evidence unchanged, and empty inputs. Average applicable violations and avoid counting the same business mismatch again as a counterfactual violation.",
            "Expect stable support under meaning-preserving reordering and generic-field removals that preserve meaningful comments. When evidence is removed, judge what remains.",
            "After hiding the table identity or field clusters, score whether the remaining evidence provides independent support.",
            "Use a penalty_score between 0 and 1. Higher scores indicate lower robustness and lower ranking.",
            "Use high penalties for instability under equivalent inputs or dependence on generic fields or masked values.",
            "After deleting business anchors, penalize persistent strong support only when the remaining table or field evidence is insufficient on its own.",
            "Use the standard definition in each candidate to distinguish products, accounts, contracts, orders, executions, positions, and risk labels.",
            "Follow the exact output_json_schema structure.",
            "Omit counterfactual samples, totals, labels, reasons, and explanations.",
        ],
        "output_json_schema": ccs_batch_output_schema(len(candidate_labels)),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def role_counterfactual_requirements() -> list[str]:
    return [
        "Distinguish detail records and grouped aggregates. Missing individual identifiers alone carry no penalty. Aggregates of executions, orders, or positions can retain their category.",
        "aggregate_counterfactual_cases remove grouping dimensions and business measures separately. Removing customer risk grade, institution, or date can preserve support if execution measures remain. Removing the measures can legitimately reduce support.",
        "Grouping by CLIENT_RISK_LEVEL alone gives no credit evidence. Require category-specific evidence for credit and corroborating purpose evidence for marketing or risk control.",
        "Deduplicate role, business, and aggregate probes by their actual edits before scoring. Count each change in support once.",
        "Determine applicability separately for meaning-preserving changes, removal of core object or relationship evidence, and removal of incidental measures or states.",
        "In role_counterfactual_cases delete only the fields specified by operation. Preserve table identity if hide_table_identity=false.",
        "Assess original support, support after the edit, and remaining independent evidence. Consistently weak support gives no evidence of robustness. Return null if original support cannot be assessed.",
        "Compare identity and attributes ablations in pairs. Check whether measurements remain after removing object relationships, and whether relationships remain after removing measurements. Assess whether a candidate relies only on incidental attributes.",
        "A contract may remain supported after deleting position measures if contract attributes and customer relationships remain. A position-centered record should lose position support if no independent evidence remains. Apply the same principle in the other direction.",
        "Penalize applicable violations: instability despite equivalent meaning, dependence on generic fields or masked values, or persistent strong support after removal of all distinguishing evidence. Use 0 for no violation and null when evidence or applicable checks are unavailable.",
        "Count probes with the same field removals once. Average applicable, independent checks without diluting the result with unrelated business groups.",
        "Use continuous penalty scores. Return only candidate indices and penalties.",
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
    scores = [extract_ccs_entry_score(entry) for entry in entries.values()]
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


def ccs_batch_output_schema(candidate_count: int) -> dict[str, Any]:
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
