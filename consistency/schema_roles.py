"""Observed schema roles shared by rule checks and LLM evidence probes.

These are vocabulary/structure heuristics, not table-to-label assignments. No
record values, reference annotations or historical decisions enter this module.
"""
from __future__ import annotations

import json
import re
from typing import Any


ROLE_ANCHORS = {
    "subject": "CLIENT CUSTOMER CUST INVESTOR \u5ba2\u6237 \u6295\u8d44\u8005",
    "account": "ACCOUNT ACCT \u5f00\u6237 \u8d26\u6237 \u8d26\u53f7",
    "contract": "CONTRACT COMPACT AGREEMENT \u5408\u7ea6 \u5408\u540c \u5951\u7ea6 \u534f\u8bae",
    "product": "PRODUCT PRD INSTRUMENT \u4ea7\u54c1 \u6807\u7684",
    "order": "ORDER ENTRUST \u59d4\u6258 \u8ba2\u5355",
    "execution": "DEAL EXECUTION FILL TRADE \u6210\u4ea4 \u4ea4\u6613\u6d41\u6c34",
    "position": "POSITION HOLDING HOLD \u6301\u4ed3 \u6301\u6709",
    "funds": "CASH CAPITAL BALANCE \u8d44\u91d1 \u4f59\u989d",
    "risk": "RISK EXPOSURE ALERT AML \u98ce\u9669 \u98ce\u63a7 \u655e\u53e3 \u9884\u8b66 \u53cd\u6d17\u94b1",
    "credit": "CREDIT QUOTA \u6388\u4fe1 \u4fe1\u7528 \u5f81\u4fe1",
    "quote": "QUOTE TICK BID ASK DEPTH \u884c\u60c5 \u62a5\u4ef7 \u76d8\u53e3",
    "audit": "AUDIT INSPECTION RECTIFICATION \u5ba1\u8ba1 \u7a3d\u6838 \u6574\u6539",
    "report": "REGULATORY SUBMISSION RECEIPT \u62a5\u9001 \u56de\u6267",
}
IDENTITY_TOKENS = {"ID", "CODE", "NO", "NUMBER", "NAME", "ACCOUNT", "ACCT"}
GENERIC_RULE_TERMS = {
    "\u65e5\u671f", "\u65f6\u95f4", "\u6570\u91cf", "\u91d1\u989d", "\u72b6\u6001", "\u72b6\u51b5", "\u7b49\u7ea7", "\u7ea7\u522b", "\u540d\u79f0",
    "\u7f16\u7801", "\u4ee3\u7801", "\u7f16\u53f7", "\u6807\u8bc6", "\u7c7b\u578b", "\u7c7b\u522b", "\u65b9\u5411", "\u6e20\u9053", "\u5e02\u573a",
    "date", "time", "amount", "quantity", "status", "state", "level", "type",
    "code", "name", "id", "no", "number", "\u4fe1\u606f", "\u6570\u636e", "\u7ba1\u7406", "\u4e1a\u52a1",
}
AGGREGATE_ANCHORS = "SUM SUMMARY SUMMARIES AGG AGGREGATE AGGREGATED STAT STATS STATISTICS \u6c47\u603b \u7edf\u8ba1 \u5408\u8ba1 \u5206\u7ec4 \u603b\u8ba1"
MEASURE_ANCHORS = "AMOUNT AMT BALANCE QTY QUANTITY VOLUME VALUE PRICE RATE RATIO FEE COMMISSION PROFIT LOSS EXPOSURE TURNOVER \u91d1\u989d \u4f59\u989d \u6570\u91cf \u5e02\u503c \u4ef7\u683c \u6bd4\u7387 \u4f63\u91d1 \u8d39\u7528 \u76c8\u4e8f \u655e\u53e3 \u6210\u4ea4\u91cf"
DIMENSION_ANCHORS = "DATE PERIOD MONTH YEAR COMPANY ORG BRANCH DEP DEPT CHANNEL CURRENCY TYPE CATEGORY LEVEL GRADE \u65e5\u671f \u671f\u95f4 \u6708\u4efd \u5e74\u4efd \u673a\u6784 \u8425\u4e1a\u90e8 \u90e8\u95e8 \u6e20\u9053 \u5e01\u79cd \u7c7b\u522b \u7b49\u7ea7"
MEASURE_ROLES = {
    "execution": "DEAL EXECUTION FILL TRADE TURNOVER \u6210\u4ea4",
    "order": "ORDER ENTRUST \u59d4\u6258 \u8ba2\u5355",
    "position": "POSITION HOLDING HOLD \u6301\u4ed3 \u6301\u6709",
    "funds": "CASH CAPITAL FUND \u8d44\u91d1",
    "credit": "CREDIT QUOTA \u6388\u4fe1 \u4fe1\u7528 \u5f81\u4fe1",
    "risk": "EXPOSURE VAR BREACH ALERT \u98ce\u9669\u503c \u98ce\u9669\u8bc4\u5206 \u655e\u53e3 \u8fdd\u7ea6 \u9884\u8b66",
}


def anchor_matches(text: str, anchors: str) -> bool:
    for anchor in anchors.split():
        if anchor.isascii():
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(anchor) + r"(?![A-Za-z0-9])", text, re.I):
                return True
        elif anchor in text:
            return True
    return False


def schema_context(description: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read structural names/comments only, including plain JSON row inputs."""
    try:
        payload = json.loads(description)
    except (TypeError, json.JSONDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    metadata = metadata or {}
    raw = metadata.get("raw") if isinstance(metadata.get("raw"), dict) else {}
    context = payload.get("database_context", payload)
    context = context if isinstance(context, dict) else {}
    fields = context.get("fields")
    comments = metadata.get("field_comments") or raw.get("field_comments") or payload.get("field_comments") or {}
    if not isinstance(comments, dict):
        comments = {}
    if not isinstance(fields, list):
        record = metadata.get("masked_record") or raw.get("masked_record") or payload.get("masked_record")
        if not isinstance(record, dict):
            record = raw or payload
        ignored = {"table_name", "table_comment", "record_id", "database_context", "field_comments", "masked_record", "input_granularity", "desensitization_notice"}
        fields = [{"field_name": key, "field_comment": comments.get(key, "")} for key in record if key not in ignored]
    return {
        "table_name": metadata.get("table_name") or raw.get("table_name") or context.get("table_name") or "",
        "table_comment": metadata.get("table_comment") or raw.get("table_comment") or context.get("table_comment") or "",
        "fields": [
            {"field_name": str(f.get("field_name") or ""), "field_comment": str(f.get("field_comment") or "")}
            for f in fields if isinstance(f, dict) and f.get("field_name")
        ],
    }


def describe_aggregation(context: dict[str, Any]) -> dict[str, Any]:
    """Describe observed grain, dimensions and measures without choosing a label."""
    table = str(context.get("table_name", "")) + " " + str(context.get("table_comment", ""))
    dimensions, counts, measures, event_ids = [], [], [], []
    groups: dict[str, dict[str, list[int]]] = {}
    for i, field in enumerate(context["fields"]):
        text = field["field_name"] + " " + field["field_comment"]
        tokens = set(re.findall(r"[A-Z0-9]+", field["field_name"].upper()))
        is_measure = anchor_matches(text, MEASURE_ANCHORS)
        is_count = anchor_matches(text, "COUNT CNT \u4eba\u6570 \u6237\u6570 \u7b14\u6570 \u4e2a\u6570 \u5ba2\u6237\u6570 \u603b\u6570 \u8ba1\u6570") or (
            "TOTAL" in tokens and not is_measure
        )
        if is_count:
            counts.append(i)
        if is_measure or is_count:
            measures.append(i)
        elif anchor_matches(text, DIMENSION_ANCHORS) and not tokens & {"INSERT", "UPDATE", "CREATE"}:
            dimensions.append(i)
        if tokens & {"ID", "NO", "NUMBER"} and anchor_matches(text, "DEAL EXECUTION FILL TRADE ORDER ENTRUST \u6210\u4ea4\u7f16\u53f7 \u6210\u4ea4\u5e8f\u53f7 \u59d4\u6258\u7f16\u53f7"):
            event_ids.append(i)
        if is_measure or is_count:
            for role, anchors in MEASURE_ROLES.items():
                if anchor_matches(text, anchors):
                    groups.setdefault(role, {"direct_field_indices": [], "associated_field_indices": []})["direct_field_indices"].append(i)
    # Fees corroborate an observed execution measure; they cannot create one.
    if "execution" in groups:
        direct = groups["execution"]["direct_field_indices"]
        groups["execution"]["associated_field_indices"] = [
            i for i, field in enumerate(context["fields"])
            if i not in direct and anchor_matches(field["field_name"] + " " + field["field_comment"], "COMMISSION BROKERAGE \u4f63\u91d1 \u6210\u4ea4\u8d39\u7528")
        ]
    explicit_summary = anchor_matches(table, AGGREGATE_ANCHORS)
    grouped_measures = bool(counts and dimensions and groups)
    summary_evidence = bool(measures and (explicit_summary or grouped_measures))
    grain = "mixed_or_uncertain" if summary_evidence and event_ids else "aggregate" if summary_evidence else "detail" if event_ids else "unspecified"
    return {"grain": grain, "explicit_aggregate_hint": explicit_summary,
            "grouping_field_indices": dimensions, "count_field_indices": counts,
            "measure_field_indices": measures, "event_identity_field_indices": event_ids,
            "measure_groups": groups,
            "interpretation": "Aggregation describes granularity. Assess grouping dimensions, measures, and purpose independently. Missing detail identifiers alone carry no penalty."}


def describe_schema_roles(description: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    context = schema_context(description, metadata)
    aggregation = describe_aggregation(context)
    table = str(context["table_name"]) + " " + str(context["table_comment"])
    roles = {}
    for role, anchors in ROLE_ANCHORS.items():
        indices, identity, attributes = [], [], []
        for index, field in enumerate(context["fields"]):
            text = field["field_name"] + " " + field["field_comment"]
            # FUND_ACCOUNT is an account identifier, not evidence of a fund product.
            matches = anchor_matches(text, anchors)
            if role == "funds" and anchor_matches(text, "FUND") and not anchor_matches(text, "ACCOUNT ACCT \u4ea7\u54c1 \u57fa\u91d1"):
                matches = True
            if role == "funds" and anchor_matches(text, "BALANCE") and anchor_matches(text, "DEAL EXECUTION TRADE ORDER POSITION COMMISSION BROKERAGE \u6210\u4ea4 \u59d4\u6258 \u6301\u4ed3 \u4f63\u91d1") and not anchor_matches(text, "CASH CAPITAL FUND \u8d44\u91d1"):
                # A business-specific amount is not a cash-account balance merely
                # because its legacy identifier uses the suffix BALANCE.
                matches = False
            if not matches:
                continue
            indices.append(index)
            tokens = set(re.findall(r"[A-Z0-9]+", field["field_name"].upper()))
            is_identity = bool(tokens & IDENTITY_TOKENS) or any(t in text for t in ("\u7f16\u53f7", "\u4ee3\u7801", "\u540d\u79f0", "\u8d26\u53f7"))
            (identity if is_identity else attributes).append(index)
        if indices or anchor_matches(table, anchors):
            roles[role] = {"table_match": anchor_matches(table, anchors), "field_indices": indices,
                           "identity_field_indices": identity, "attribute_field_indices": attributes}
    relations = [
        {"roles": [left, right], "meaning": "The record contains two object types. Determine their relationship from fields and catalog definitions."}
        for left, right in (("subject", "account"), ("subject", "contract"), ("account", "contract"),
                            ("account", "position"), ("account", "funds"), ("order", "execution"))
        if roles.get(left, {}).get("field_indices") and roles.get(right, {}).get("field_indices")
    ]
    return {"table_roles": [role for role, evidence in roles.items() if evidence["table_match"]],
            "roles": roles, "observed_relations": relations, "aggregation": aggregation,
            "interpretation": "Roles describe observed semantics. Determine the core object and relationships from evidence rather than counting attributes."}


def category_role(category: str) -> str | None:
    # The category is read from the catalog, never from a known table name.
    aliases = {
        "contract": "CONTRACT COMPACT AGREEMENT \u5408\u7ea6 \u5408\u540c \u5951\u7ea6 \u534f\u8bae",
        "account": "ACCOUNT ACCT \u5f00\u6237 \u8d26\u6237",
        "position": "POSITION HOLDING \u6301\u4ed3",
        "funds": "CASH BALANCE \u8d44\u91d1\u72b6\u51b5 \u8d44\u91d1\u5212\u8f6c \u94f6\u884c\u8d26\u52a1",
        "execution": "DEAL EXECUTION TRADE \u6210\u4ea4",
        "order": "ORDER ENTRUST \u59d4\u6258",
        "product": "PRODUCT PRD \u4ea7\u54c1",
        "credit": "CREDIT QUOTA \u4fe1\u7528 \u6388\u4fe1",
        "risk": "RISK AML \u98ce\u63a7 \u98ce\u9669 \u53cd\u6d17\u94b1",
        "quote": "QUOTE TICK \u884c\u60c5 \u62a5\u4ef7",
        "audit": "AUDIT \u5ba1\u8ba1 \u7a3d\u6838",
        "report": "SUBMISSION \u62a5\u9001",
    }
    return next((role for role, anchors in aliases.items() if anchor_matches(category, anchors)), None)


def rule_schema_support(category: str, description: str, metadata: dict[str, Any], lexical_support: float) -> dict[str, Any]:
    """Bounded absolute support; repeated synonyms cannot create more evidence."""
    observed = describe_schema_roles(description, metadata)
    role = category_role(category)
    if role is None or not schema_context(description, metadata)["fields"]:
        return {"support": lexical_support, "mode": "distinctive_lexical", "role": role}
    evidence = observed["roles"].get(role, {})
    fields = evidence.get("field_indices", [])
    identities = evidence.get("identity_field_indices", [])
    attributes = evidence.get("attribute_field_indices", [])
    subject = observed["roles"].get("subject", {})
    # A subject-named schema provides weaker account/contract context, not a lock.
    subject_context = role in {"account", "contract"} and subject.get("table_match")
    if role == "credit" and not fields and not evidence.get("table_match"):
        return {"support": 0.0, "mode": "object_and_relation", "role": role,
                "reason": "no_credit_specific_evidence", "field_indices": []}
    table_support = 0.35 if evidence.get("table_match") else 0.20 if subject_context else 0.0
    field_support = 0.35 * min(len(fields) / 2.0, 1.0)
    identity_support = 0.15 if identities else 0.0
    related = any(role in item["roles"] for item in observed["observed_relations"])
    bundle_support = 0.15 if (identities and attributes) or related else 0.0
    aggregate = observed["aggregation"]
    metric_group = aggregate["measure_groups"].get(role, {})
    aggregate_fields = metric_group.get("direct_field_indices", []) + metric_group.get("associated_field_indices", [])
    aggregate_support = 0.0
    if aggregate["grain"] == "aggregate" and metric_group.get("direct_field_indices"):
        field_support = max(field_support, 0.35 * min(len(aggregate_fields) / 2.0, 1.0))
        # A group key plus business measures can identify an aggregate record;
        # transaction IDs are neither necessary nor expected in this grain.
        aggregate_support = 0.15 if aggregate["grouping_field_indices"] or aggregate["count_field_indices"] else 0.0
        if len(aggregate_fields) >= 2 or aggregate["count_field_indices"]:
            bundle_support = max(bundle_support, 0.15)
    structural = table_support + field_support + max(identity_support, aggregate_support) + bundle_support
    support = min(1.0, 0.85 * structural + 0.15 * lexical_support) if structural else 0.0
    return {"support": round(support, 6), "mode": "object_and_relation", "role": role,
            "table_support": table_support, "field_support": field_support,
            "identity_support": identity_support, "bundle_support": bundle_support,
            "lexical_support": round(lexical_support, 6), "field_indices": fields,
            "aggregate_support": aggregate_support, "grain": aggregate["grain"],
            "aggregate_measure_field_indices": aggregate_fields,
            "identity_field_indices": identities, "attribute_field_indices": attributes}


def build_role_counterfactuals(description: str) -> list[dict[str, Any]]:
    """Separate identity/relationship removal from state/measure removal."""
    try:
        payload = json.loads(description)
    except (TypeError, json.JSONDecodeError):
        return []
    source = payload.get("database_context", payload) if isinstance(payload, dict) else None
    if not isinstance(source, dict) or not isinstance(source.get("fields"), list):
        # Operations refer to actual source field indices, not reconstructed columns.
        return []
    if any(not isinstance(field, dict) or not field.get("field_name") for field in source["fields"]):
        return []
    context = schema_context(description)
    observed = describe_schema_roles(description)
    cases = []
    for role, evidence in observed["roles"].items():
        for kind, key in (("identity", "identity_field_indices"), ("attributes", "attribute_field_indices")):
            removed = evidence[key]
            if not removed or len(removed) == len(context["fields"]):
                continue
            cases.append({
                "name": f"{role}_{kind}_removed", "role": role, "evidence_kind": kind,
                "applicable": True,
                "operation": {"remove_field_indices": removed, "hide_table_identity": False},
                "removed_fields": [context["fields"][i]["field_name"] for i in removed],
                "remaining_field_count": len(context["fields"]) - len(removed),
                "expected": "Remove this field group and retain the table name and other fields. Assess core object and incidental state evidence independently. Remaining independent evidence can preserve support.",
            })
    return cases


def build_aggregate_counterfactuals(description: str) -> list[dict[str, Any]]:
    """Contrast grouping removal with business-measure removal on real fields."""
    try:
        payload = json.loads(description)
    except (TypeError, json.JSONDecodeError):
        return []
    source = payload.get("database_context", payload) if isinstance(payload, dict) else None
    if not isinstance(source, dict) or not isinstance(source.get("fields"), list):
        return []
    if any(not isinstance(f, dict) or not f.get("field_name") for f in source["fields"]):
        return []
    context = schema_context(description)
    aggregation = describe_aggregation(context)
    if aggregation["grain"] != "aggregate":
        return []
    edits = [("grouping_dimensions_removed", aggregation["grouping_field_indices"], "grouping")]
    edits.extend((f"{role}_measures_removed", group["direct_field_indices"] + group["associated_field_indices"], role)
                 for role, group in aggregation["measure_groups"].items())
    cases, seen = [], set()
    for name, indices, role in edits:
        removed = sorted(set(indices))
        signature = tuple(removed)
        if not removed or len(removed) >= len(context["fields"]) or signature in seen:
            continue
        seen.add(signature)
        cases.append({"name": name, "role": role, "applicable": True,
                      "operation": {"remove_field_indices": removed, "hide_table_identity": False},
                      "removed_fields": [context["fields"][i]["field_name"] for i in removed],
                      "remaining_field_count": len(context["fields"]) - len(removed),
                      "expected": "Removing grouping keys can preserve the category. Removing measures can reduce support legitimately. Keep the table name and penalize sustained strong support only without independent evidence."})
    return cases
