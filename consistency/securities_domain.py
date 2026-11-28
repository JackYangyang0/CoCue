"""Catalog-grounded business views and executable evidence-removal probes.

The JSONL catalog is the source of labels/levels; indicators below guide evidence
checks, not new regulatory rules. Unknown catalog groups still get a view.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "data/classification_rag.jsonl"

# group: (business distinctions, field anchors). English anchors match whole tokens.
BUSINESS_INDICATORS = {
    "Trading-Investor Management": ("Individual and institutional identities, account opening and relationships, investor codes, authentication credentials, suitability, credit, and investor agreements. Distinguish securities contract specifications and employee data.", "INVESTOR CLIENT CUSTOMER ACCOUNT OPEN CANCEL KYC AUTH PASSWORD CREDIT SUITABILITY CONTRACT IDENTITY DOCUMENT \u8eab\u4efd \u8bc1\u4ef6 \u5ba2\u6237 \u6295\u8d44\u8005 \u5f00\u6237 \u8d26\u6237 \u9274\u522b \u4fe1\u7528 \u9002\u5f53\u6027 \u7b7e\u7ea6"),
    "Trading-Trade Management": ("Orders, executions, bank securities transfers, logins, and profile changes. Distinguish order status, fills, and settlement records.", "ORDER ENTRUST TRADE DEAL EXECUTION TRANSFER LOGIN REGISTRATION \u59d4\u6258 \u6210\u4ea4 \u94f6\u8bc1 \u8f6c\u8d26 \u767b\u5f55 \u4fe1\u606f\u53d8\u66f4"),
    "Trading-Settlement Management": ("Positions, fund transfers, bank accounts, cash balances, settlement ledgers, and logs. Distinguish outstanding balances and individual trades.", "POSITION HOLDING BALANCE CLEAR SETTLEMENT BANK FUND CASH LEDGER \u6301\u4ed3 \u7ed3\u7b97 \u6e05\u7b97 \u94f6\u884c \u4f59\u989d \u8d44\u91d1 \u53f0\u8d26"),
    "Trading-Market Data and News": ("Standard, detailed, high frequency, and indicative market data and news. Check granularity, frequency, depth, and source. Distinguish customer orders and market quotes.", "QUOTE MARKET TICK BID ASK DEPTH FREQUENCY NEWS \u884c\u60c5 \u62a5\u4ef7 \u76d8\u53e3 \u9010\u7b14 \u9ad8\u9891 \u610f\u5411 \u8d44\u8baf"),
    "Trading-Product Management": ("Securities attributes, standard contract specifications, and other products. Distinguish product master data, investor agreements, and positions.", "PRODUCT INSTRUMENT SECURITY SYMBOL OPTION FUTURE MATURITY STRIKE UNDERLYING \u4ea7\u54c1 \u8bc1\u5238 \u5408\u7ea6 \u6807\u7684 \u884c\u6743 \u5230\u671f"),
    "Regulation-Regulatory Reporting": ("Regulatory authority, reporting scope, reporting periods, submissions, and acknowledgments. Distinguish raw business data and formal reports.", "REGULATOR REGULATORY REPORT SUBMISSION RECEIPT \u76d1\u7ba1 \u62a5\u9001 \u62a5\u8868 \u56de\u6267 \u62a5\u544a\u671f"),
    "Regulation-Compliance and Risk Control": ("Compliance review, anti-money laundering, abnormal trading, risk indicators, limits, exposures, and alerts. Distinguish underlying transactions and risk calculations.", "COMPLIANCE AML RISK EXPOSURE LIMIT ALERT MARGIN \u5408\u89c4 \u53cd\u6d17\u94b1 \u98ce\u9669 \u98ce\u63a7 \u655e\u53e3 \u9650\u989d \u9884\u8b66 \u4fdd\u8bc1\u91d1 \u5904\u7f6e"),
    "Regulation-Audit": ("Audit plans, workpapers, findings, corrective actions, and conclusions. Distinguish ordinary operational logs.", "AUDIT INSPECTION FINDING RECTIFICATION \u7a3d\u6838 \u5ba1\u8ba1 \u5e95\u7a3f \u6574\u6539"),
    "Disclosure-Disclosure Management": ("Issuance, product status, announcements, and statistics. Verify publication status, timing, and audience from evidence.", "DISCLOSURE ANNOUNCEMENT PUBLIC PUBLISH RELEASE ISSUE \u53d1\u884c \u62ab\u9732 \u516c\u544a \u516c\u793a \u516c\u5f00 \u53d1\u5e03"),
    "Disclosure-Research Reports": ("Research reports, analysts, ratings, forecasts, findings, release, and authorization. Distinguish published research, unpublished research, and market news.", "RESEARCH ANALYST RATING FORECAST REPORT PUBLISH \u7814\u62a5 \u7814\u7a76 \u5206\u6790\u5e08 \u9884\u6d4b \u8bc4\u7ea7 \u53d1\u5e03"),
    "Other-Marketing and Services": ("Customer relationships, service, business analysis, channels, promotion, service providers, and staff. Distinguish these from account-opening identity records.", "CRM SERVICE CHANNEL MARKETING CAMPAIGN CONTACT COMPLAINT \u5ba2\u670d \u8425\u9500 \u6e20\u9053 \u63a8\u5e7f \u670d\u52a1 \u5173\u7cfb \u6295\u8bc9"),
    "Other-Business Management": ("Business statistics, aggregate metrics, and general business management. Distinguish individual executions, regulatory reporting, and public statistics.", "STATISTICS SUMMARY AGGREGATE BUSINESS \u7edf\u8ba1 \u6c47\u603b \u4e1a\u52a1\u7ba1\u7406"),
    "Other-Technology Management": ("Planning, quality, development, testing, security, and operations. Distinguish configuration, information assets, dictionaries, operations logs, and trading logs.", "SYSTEM CONFIG ASSET DICTIONARY LOG TEST DEV SECURITY HOST \u6280\u672f \u5f00\u53d1 \u6d4b\u8bd5 \u914d\u7f6e \u4fe1\u606f\u8d44\u4ea7 \u6570\u636e\u5b57\u5178 \u8fd0\u7ef4 \u5b89\u5168\u7ba1\u7406"),
    "Other-Corporate Administration": ("Public and nonpublic personnel information, records, compensation, assessment, finance, party affairs, official correspondence, operations, contracts, suppliers, projects, strategy, product development, and policies. Distinguish employees from investors and corporate procurement from investor agreements.", "EMPLOYEE STAFF SALARY HR FINANCE OFFICE MAIL SUPPLIER PROJECT STRATEGY POLICY CONTRACT \u5458\u5de5 \u4eba\u5458 \u85aa\u916c \u8003\u6838 \u6863\u6848 \u8d22\u52a1 \u515a\u52a1 \u7eaa\u68c0 \u516c\u6587 \u90ae\u4ef6 \u7ecf\u8425 \u5408\u540c \u4f9b\u5e94\u5546 \u9879\u76ee \u6218\u7565 \u7814\u53d1 \u7ae0\u7a0b \u5236\u5ea6"),
}


def load_business_views(path: str | Path | None = None) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    with Path(path or DEFAULT_CATALOG).open(encoding="utf-8") as reader:
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("granularity") != "leaf":
                continue
            label = row["path"]
            group = "-".join(label.split("-")[:2])
            focus, anchors = BUSINESS_INDICATORS.get(group, ("Distinguish business objects, lifecycle stages, field combinations, and neighboring categories using the catalog.", ""))
            view = groups.setdefault(group, {"name": group, "focus": focus, "anchors": anchors.split(), "categories": []})
            view["categories"].append({"label": label, "security_level": row.get("level"), "definition": row.get("description", "")})
    if not groups:
        raise ValueError("The securities catalog contains no leaf classifications.")
    return list(groups.values())


def public_business_views(views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in view.items() if k != "anchors"} for view in views]


def field_matches(field: dict[str, Any], anchors: list[str]) -> bool:
    text = str(field.get("field_name", "")) + " " + str(field.get("field_comment", ""))
    for anchor in anchors:
        if anchor.isascii():
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(anchor) + r"(?![A-Za-z0-9])", text, re.I):
                return True
        elif anchor in text:
            return True
    return False


def build_business_counterfactuals(description: str, views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove observed domain anchors, recording exact edits without inventing facts.

    Cases are compact patches over original_input so 74 labels do not cause 74
    copies of the full schema. A no-op or empty remaining schema is unavailable.
    """
    try:
        payload = json.loads(description)
    except (TypeError, json.JSONDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    context = payload.get("database_context", payload)
    if not isinstance(context, dict):
        context = {}
    fields = context.get("fields", [])
    if not isinstance(fields, list):
        fields = []
    cases = []
    for view in views:
        removed = [i for i, f in enumerate(fields) if isinstance(f, dict) and field_matches(f, view["anchors"])]
        remaining = [f for i, f in enumerate(fields) if i not in removed]
        applicable = bool(removed and remaining)
        cases.append({
            "name": view["name"] + " business evidence ablation",
            "business_group": view["name"],
            "applicable": applicable,
            "operation": {"remove_field_indices": removed, "hide_table_identity": True},
            "removed_fields": [fields[i] for i in removed],
            "remaining_field_count": len(remaining),
            "expected": "Support should drop only if the removed fields distinguished the candidate and the remaining evidence cannot support it independently. Independent evidence can preserve support. Weak original support may remain weak.",
            "reason": "observed_domain_anchors_removed" if applicable else "no_anchor_or_empty_remaining_schema",
        })
    return cases


def materialize_business_case(description: str, case: dict[str, Any]) -> dict[str, Any]:
    """Apply a recorded case for audits/tests; prompts use the equivalent patch."""
    payload = deepcopy(json.loads(description))
    context = payload.get("database_context", payload)
    removed = set(case["operation"]["remove_field_indices"])
    context["fields"] = [f for i, f in enumerate(context.get("fields", [])) if i not in removed]
    if case["operation"].get("hide_table_identity", True):
        context["table_name"] = "__HIDDEN__"
        context["table_comment"] = ""
    payload.pop("masked_record", None)
    return payload
