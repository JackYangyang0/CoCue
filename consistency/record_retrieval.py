from __future__ import annotations

import ast
import json
import re
from typing import Any

from consistency.base import LabelingInput


# Unicode input aliases retain support for existing database metadata.
FIELD_NAME_KEYS = ["field_name", "column_name", "col_name", "field", "column", "name", "\u5b57\u6bb5\u540d", "\u5b57\u6bb5\u540d\u79f0", "\u5217\u540d"]
FIELD_DESCRIPTION_KEYS = [
    "field_description",
    "column_comment",
    "comment",
    "description",
    "remark",
    "\u5b57\u6bb5\u4e2d\u6587\u540d",
    "\u5b57\u6bb5\u4e2d\u6587\u5907\u6ce8",
    "\u5b57\u6bb5\u5907\u6ce8",
    "\u5b57\u6bb5\u63cf\u8ff0",
]
TABLE_KEYS = ["table_name", "table", "source_table", "\u8868\u540d", "\u6570\u636e\u8868", "\u6765\u6e90\u8868"]
BUSINESS_KEYS = ["business_scenario", "scenario", "business", "\u4e1a\u52a1\u573a\u666f", "\u4e1a\u52a1\u542b\u4e49", "\u6570\u636e\u6765\u6e90"]
RECORD_CONTAINER_KEYS = ["masked_record", "\u8131\u654f\u8bb0\u5f55", "\u6837\u672c\u8bb0\u5f55", "record", "row", "data"]

ENGLISH_FIELD_TOKEN_HINTS = {
    "acct": "account",
    "account": "account",
    "fund": "funds fund cash account",
    "capital": "funds capital",
    "cash": "funds cash",
    "asset": "assets",
    "client": "client investor",
    "cust": "client investor",
    "customer": "client investor",
    "investor": "investor client",
    "single": "single client",
    "identity": "identity identification same client",
    "id": "number identifier identification",
    "no": "number",
    "code": "code",
    "name": "name",
    "mobile": "mobile contact",
    "phone": "phone contact",
    "tel": "phone contact",
    "contact": "contact",
    "cert": "identification certificate",
    "credit": "credit credit history credit grant",
    "quota": "limit credit limit",
    "level": "grade level",
    "trade": "trading execution trade",
    "deal": "execution trading",
    "order": "order",
    "entrust": "order",
    "commission": "commission order",
    "position": "position holding",
    "hold": "position holding",
    "balance": "balance amount",
    "amount": "amount quantity",
    "amt": "amount",
    "qty": "quantity",
    "quantity": "quantity",
    "price": "price quote",
    "market": "market quote market value",
    "value": "value market value",
    "stock": "securities stock",
    "secu": "securities",
    "security": "securities",
    "bond": "bond",
    "option": "option",
    "future": "future",
    "prd": "product instrument",
    "product": "product instrument",
    "contract": "contract",
    "compact": "contract",
    "repo": "repo",
    "repurchase": "repo",
    "margin": "margin financing margin",
    "mortgage": "guarantee collateral",
    "risk": "risk risk control",
    "rating": "rating",
    "warn": "alert risk alert",
    "exposure": "exposure",
    "report": "submission report",
    "audit": "audit inspection",
    "log": "log",
    "ip": "ip network address",
    "password": "password authentication",
    "pwd": "password authentication",
    "token": "token authentication",
    "auth": "authentication",
    "org": "institution",
    "branch": "branch",
    "dep": "department",
    "currency": "currency",
    "date": "date time",
    "time": "time date",
}


def build_retrieval_query(labeling_input: LabelingInput) -> str:
    metadata = extract_input_metadata(labeling_input)
    raw = metadata.get("raw") if isinstance(metadata.get("raw"), dict) else {}
    parsed_record = parse_record_like_text(labeling_input.data_description)
    record = select_record_payload(metadata, raw, parsed_record)
    if record and is_record_level_input(record, metadata):
        return build_record_level_retrieval_query(labeling_input, metadata, record)
    return build_field_level_retrieval_query(labeling_input, metadata, raw)


def extract_input_metadata(labeling_input: LabelingInput) -> dict[str, Any]:
    metadata = dict(labeling_input.metadata or {})
    raw = metadata.get("raw")
    if isinstance(raw, dict):
        for key, value in raw.items():
            metadata.setdefault(key, value)
    parsed = parse_labeled_metadata_text(labeling_input.data_description)
    metadata.update({key: value for key, value in parsed.items() if key not in metadata})
    parsed_record = parse_record_like_text(labeling_input.data_description)
    if parsed_record and "record" not in metadata:
        metadata["record"] = parsed_record
    return metadata


def build_field_level_retrieval_query(
    labeling_input: LabelingInput,
    metadata: dict[str, Any],
    raw: dict[str, Any],
) -> str:
    field_name = first_non_empty(metadata, FIELD_NAME_KEYS) or first_non_empty(raw, FIELD_NAME_KEYS)
    field_description = first_non_empty(metadata, FIELD_DESCRIPTION_KEYS) or first_non_empty(raw, FIELD_DESCRIPTION_KEYS)
    table_name = first_non_empty(metadata, TABLE_KEYS) or first_non_empty(raw, TABLE_KEYS)
    business_scenario = first_non_empty(metadata, BUSINESS_KEYS) or first_non_empty(raw, BUSINESS_KEYS)
    schema_semantics = infer_schema_semantics(
        table_name,
        "",
        [field_name] if field_name else [],
        {field_name: field_description} if field_name and field_description else {},
    )
    parts = [
        "Securities classification and grading for a field",
        f"Field: {field_name}" if field_name else "",
        f"Field comment: {field_description}" if field_description else "",
        f"Table: {table_name}" if table_name else "",
        f"Business context: {business_scenario}" if business_scenario else "",
        f"Schema semantics: {' '.join(schema_semantics)}" if schema_semantics else "",
        f"Field name hints: {expand_english_identifier(field_name)}" if field_name else "",
        f"Table name hints: {expand_english_identifier(table_name)}" if table_name else "",
    ]
    return "; ".join(part for part in parts if part)


def build_record_level_retrieval_query(
    labeling_input: LabelingInput,
    metadata: dict[str, Any],
    record: dict[str, Any],
) -> str:
    table_name = first_non_empty(metadata, TABLE_KEYS) or first_non_empty(record, TABLE_KEYS)
    table_comment = extract_table_comment(metadata, record)
    business_scenario = first_non_empty(metadata, BUSINESS_KEYS) or first_non_empty(record, BUSINESS_KEYS)
    field_comments = extract_field_comments(metadata, record)
    ignored_keys = {"raw", "record_id", "table_comment", "database_context", "field_comments", "masked_record"}
    items = [(str(key), value) for key, value in record.items() if value not in (None, "") and key not in ignored_keys]
    field_names = [key for key, _ in items]
    field_hints = [expand_english_identifier(key) for key in field_names]
    schema_semantics = infer_schema_semantics(table_name, table_comment, field_names, field_comments)
    comment_hints = [
        f"{field_name}={field_comments[field_name]}"
        for field_name in field_names
        if field_name in field_comments and field_comments[field_name]
    ]
    parts = [
        f"Field comments: {'; '.join(comment_hints)}" if comment_hints else "",
        "Securities classification and grading for a masked row",
        f"Table: {table_name}" if table_name else "",
        f"Table comment: {table_comment}" if table_comment else "",
        f"Business context: {business_scenario}" if business_scenario else "",
        f"Fields: {' '.join(field_names)}" if field_names else "",
        f"Schema semantics: {' '.join(schema_semantics)}" if schema_semantics else "",
        f"Field name hints: {dedupe_words(' '.join(field_hints))}" if field_hints else "",
        f"Table name hints: {expand_english_identifier(table_name)}" if table_name else "",
    ]
    return "; ".join(part for part in parts if part)


def extract_table_comment(metadata: dict[str, Any], record: dict[str, Any]) -> str:
    for source in (metadata, record):
        value = source.get("table_comment")
        if value:
            return str(value).strip()
        database_context = source.get("database_context")
        if isinstance(database_context, dict) and database_context.get("table_comment"):
            return str(database_context["table_comment"]).strip()
    raw = metadata.get("raw")
    if isinstance(raw, dict):
        return extract_table_comment(raw, {})
    return ""


def extract_field_comments(metadata: dict[str, Any], record: dict[str, Any]) -> dict[str, str]:
    candidates = [metadata.get("field_comments"), record.get("field_comments")]
    raw = metadata.get("raw")
    if isinstance(raw, dict):
        candidates.append(raw.get("field_comments"))
    for source in (metadata, record, raw if isinstance(raw, dict) else {}):
        database_context = source.get("database_context") if isinstance(source, dict) else None
        if isinstance(database_context, dict) and isinstance(database_context.get("fields"), list):
            comments = {}
            for item in database_context["fields"]:
                if not isinstance(item, dict):
                    continue
                field_name = str(item.get("field_name") or "").strip()
                field_comment = str(item.get("field_comment") or "").strip()
                if field_name and field_comment:
                    comments[field_name] = field_comment
            if comments:
                candidates.append(comments)
    for candidate in candidates:
        if isinstance(candidate, dict):
            return {str(key): str(value).strip() for key, value in candidate.items() if str(value).strip()}
    return {}


def select_record_payload(
    metadata: dict[str, Any],
    raw: dict[str, Any],
    parsed_record: dict[str, Any],
) -> dict[str, Any]:
    for key in RECORD_CONTAINER_KEYS:
        value = metadata.get(key)
        if isinstance(value, dict):
            return value
    if parsed_record:
        return parsed_record
    if raw and count_business_fields(raw) >= 3:
        return raw
    if count_business_fields(metadata) >= 3 and not first_non_empty(metadata, FIELD_NAME_KEYS):
        return metadata
    return {}


def is_record_level_input(record: dict[str, Any], metadata: dict[str, Any]) -> bool:
    if str(metadata.get("input_granularity", "")).lower() in {"record", "row", "masked_record"}:
        return True
    if first_non_empty(metadata, FIELD_NAME_KEYS) and count_business_fields(record) <= 3:
        return False
    return count_business_fields(record) >= 3


def count_business_fields(record: dict[str, Any]) -> int:
    ignored = {"id", "record_id", "table_name", "table", "source_table", "business_scenario"}
    return sum(1 for key, value in record.items() if key not in ignored and value not in (None, ""))


def parse_labeled_metadata_text(text: str) -> dict[str, str]:
    if not text:
        return {}
    label_map = {
        "table_name": "table_name",
        "table": "table_name",
        "table comment": "table_comment",
        "table_comment": "table_comment",
        "\u8868\u540d": "table_name",
        "field_name": "field_name",
        "field": "field_name",
        "column_name": "field_name",
        "column": "field_name",
        "\u5b57\u6bb5\u540d": "field_name",
        "field_description": "field_description",
        "field comment": "field_description",
        "column_comment": "field_description",
        "comment": "field_description",
        "description": "field_description",
        "\u5b57\u6bb5\u4e2d\u6587\u5907\u6ce8": "field_description",
        "business_scenario": "business_scenario",
        "business context": "business_scenario",
        "scenario": "business_scenario",
        "business": "business_scenario",
        "\u4e1a\u52a1\u573a\u666f": "business_scenario",
    }
    result: dict[str, str] = {}
    for part in re.split(r"[；;\n]+", text):
        if ":" in part:
            label, value = part.split(":", 1)
        elif "：" in part:
            label, value = part.split("：", 1)
        else:
            continue
        key = label_map.get(label.strip().lower())
        if key and value.strip():
            result[key] = value.strip()
    return result


def parse_record_like_text(text: str) -> dict[str, Any]:
    if not text:
        return {}
    stripped = text.strip()
    candidates = [stripped]
    match = re.search(r"(\{.*\})", stripped, flags=re.S)
    if match:
        candidates.append(match.group(1))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        try:
            value = ast.literal_eval(candidate)
            if isinstance(value, dict):
                return value
        except (ValueError, SyntaxError):
            pass
        loose = parse_loose_dict(candidate)
        if loose:
            return loose

    result: dict[str, Any] = {}
    for part in re.split(r"[；;\n]+", text):
        if ":" in part:
            key, value = part.split(":", 1)
        elif "：" in part:
            key, value = part.split("：", 1)
        elif "=" in part:
            key, value = part.split("=", 1)
        else:
            continue
        key = key.strip().strip("\"'")
        value = value.strip().strip(",")
        if key and value:
            result[key] = value
    return result


def parse_loose_dict(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        stripped = stripped[1:-1]
    if ":" not in stripped:
        return {}
    result: dict[str, Any] = {}
    for part in re.split(r",(?=(?:[^\"']|\"[^\"]*\"|'[^']*')*$)", stripped):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = key.strip().strip("\"'")
        value = value.strip().strip("\"'")
        if key and value:
            result[key] = value
    return result if len(result) >= 2 else {}


def first_non_empty(data: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def split_english_identifier(identifier: str) -> list[str]:
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(identifier or ""))
    return [token for token in re.split(r"[^A-Za-z0-9]+", normalized.lower()) if token]


def expand_english_identifier(identifier: str) -> str:
    tokens = split_english_identifier(identifier)
    hints: list[str] = []
    for token in tokens:
        if token in ENGLISH_FIELD_TOKEN_HINTS:
            hints.append(ENGLISH_FIELD_TOKEN_HINTS[token])
    if ("product" in tokens or "prd" in tokens) and "risk" in tokens:
        hints.append("product risk grade product information")
    if "risk" in tokens and ("level" in tokens or "rating" in tokens):
        hints.append("risk grade")
    if "client" in tokens and "risk" in tokens:
        hints.append("client risk suitability")
    return dedupe_words(" ".join(hints))


def infer_schema_semantics(
    table_name: str,
    table_comment: str,
    field_names: list[str],
    field_comments: dict[str, str],
) -> list[str]:
    """Return high-precision category phrases supported by schema metadata."""

    table_tokens = set(split_english_identifier(table_name))
    field_token_sets = [set(split_english_identifier(name)) for name in field_names]
    comments_text = re.sub(r"\s+", "", " ".join([table_comment, *field_comments.values()])).lower()
    product_field_count = sum(bool(tokens & {"product", "prd"}) for tokens in field_token_sets)
    trade_field_count = sum(bool(tokens & {"trade", "deal", "entrust", "order", "commission"}) for tokens in field_token_sets)

    semantics: list[str] = []
    product_table = (
        ({"product", "info"} <= table_tokens)
        or ({"prd", "info"} <= table_tokens)
        or "\u4ea7\u54c1\u4fe1\u606f" in comments_text
        or product_field_count >= 3
    )
    if product_table:
        semantics.append("product management product information securities product attributes")

    explicit_trade_text = any(word in comments_text for word in ("\u6210\u4ea4", "\u4e70\u5356", "\u59d4\u6258", "\u4ea4\u6613\u6d41\u6c34"))
    trade_table = bool(table_tokens & {"trade", "deal"}) or explicit_trade_text or trade_field_count >= 2
    if trade_table and not product_table:
        semantics.append("trade management trade executions securities executions")

    return semantics


def infer_value_semantics(key: str, value: Any) -> str:
    key_lower = key.lower()
    value_text = str(value).strip()
    hints: list[str] = []
    if "*" in value_text or value_text.lower() in {"masked", "null_masked", "\u8131\u654f"}:
        hints.append("masked value potentially sensitive")
    if any(token in key_lower for token in ["id", "cert", "identity", "mobile", "phone", "tel", "contact"]):
        hints.append("identity contact personal information")
    if any(token in key_lower for token in ["account", "acct", "fund", "stock_account"]):
        hints.append("account information cash account securities account")
    if any(token in key_lower for token in ["deal", "trade", "entrust", "order", "commission"]):
        hints.append("trading executions orders")
    if any(token in key_lower for token in ["position", "balance", "asset", "market_value", "amount"]):
        hints.append("assets positions cash balances")
    if any(token in key_lower for token in ["risk", "rating", "credit", "quota"]):
        hints.append("risk control investor credit")
    if any(token in key_lower for token in ["contract", "compact", "option", "future", "bond", "repo"]):
        hints.append("contracts derivatives bonds repo")
    if any(token in key_lower for token in ["log", "ip", "auth", "token", "password", "pwd"]):
        hints.append("logs authentication technology security")
    return " ".join(hints)


def dedupe_words(text: str) -> str:
    words = []
    for word in text.split():
        if word and word not in words:
            words.append(word)
    return " ".join(words)
