from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_JSONL = DATA_DIR / "classification_rag.jsonl"
LEVEL_MAPPING_JSON = DATA_DIR / "classification_level_mapping.json"
AUDIT_JSON = OUTPUT_DIR / "gbt42775_reextract_audit.json"

SOURCE_SECTION = "Appendix A.5 Typical Data Classification and Grading Template for Securities Firms"
INSTITUTION_TYPE = "Securities firm"
LEVEL_MAPPING_PAYLOAD = json.loads(LEVEL_MAPPING_JSON.read_text(encoding="utf-8"))
SOURCE_PDF = LEVEL_MAPPING_PAYLOAD["source_pdf"]
STANDARD_NAME = LEVEL_MAPPING_PAYLOAD["standard"]
LEVEL_MAPPING = {int(level): definition for level, definition in LEVEL_MAPPING_PAYLOAD["level_scale"].items()}


def main() -> None:
    source_path = OUTPUT_JSONL
    records = load_leaf_records(source_path)
    enriched_records = [enrich_record(index, record) for index, record in enumerate(records, 1)]
    validate_records(enriched_records)

    with OUTPUT_JSONL.open("w", encoding="utf-8", newline="\n") as writer:
        for record in enriched_records:
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
    LEVEL_MAPPING_JSON.write_text(
        json.dumps(LEVEL_MAPPING_PAYLOAD, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(
        json.dumps(build_audit_payload(source_path, enriched_records), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(build_summary(enriched_records), ensure_ascii=False, indent=2))


def load_leaf_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as reader:
        for line_no, line in enumerate(reader, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("granularity") != "leaf":
                continue
            records.append(record)
    if not records:
        raise ValueError(f"No leaf classification records found in {path}")
    return records


def enrich_record(index: int, record: dict[str, Any]) -> dict[str, Any]:
    level = int(record["level"])
    level_info = LEVEL_MAPPING[level]
    path = str(record["path"])
    path_parts = [part for part in path.split("-") if part]
    pdf_page = first_page(record.get("source_pages"))
    standard_page = pdf_page - 4 if pdf_page else None
    business_line = record.get("business_line") or (path_parts[0] if len(path_parts) > 0 else "")
    business_management = record.get("business_management") or (path_parts[1] if len(path_parts) > 1 else "")
    primary = record.get("data_primary_category") or (path_parts[2] if len(path_parts) > 2 else "")
    secondary = record.get("data_secondary_category") or "-".join(path_parts[3:])
    description = str(record.get("description", "")).strip()
    tags = build_tags(record, level_info)
    retrieval_text = build_retrieval_text(
        path=path,
        institution_type=INSTITUTION_TYPE,
        business_line=business_line,
        business_management=business_management,
        primary=primary,
        secondary=secondary,
        description=description,
        level=level,
        level_info=level_info,
    )
    return {
        "granularity": "leaf",
        "id": f"gbt42775_securities_{index:03d}",
        "standard": STANDARD_NAME,
        "institution_type": INSTITUTION_TYPE,
        "path": path,
        "business_line": business_line,
        "business_management": business_management,
        "data_primary_category": primary,
        "data_secondary_category": secondary,
        "description": description,
        "level": level,
        "level_name": level_info["level_name"],
        "importance": level_info["importance"],
        "level_feature": level_info["feature"],
        "level_rule_summary": level_info["rule_summary"],
        "source": f"{STANDARD_NAME}, {SOURCE_SECTION}",
        "source_pdf": SOURCE_PDF,
        "source_section": SOURCE_SECTION,
        "source_pages": [pdf_page] if pdf_page else [],
        "source_standard_pages": [standard_page] if standard_page else [],
        "standard_clause_refs": ["7.3.2.1", "7.3.2.2", "7.3.2.4", "7.3.4", "Appendix A.5"],
        "classification_hierarchy": {
            "business_level_1": business_line,
            "business_level_2": business_management,
            "data_level_1": primary,
            "data_level_2": secondary,
        },
        "retrieval_text": retrieval_text,
        "tags": tags,
    }


def build_retrieval_text(
    path: str,
    institution_type: str,
    business_line: str,
    business_management: str,
    primary: str,
    secondary: str,
    description: str,
    level: int,
    level_info: dict[str, str],
) -> str:
    hierarchy = ". ".join(
        part
        for part in [
            f"Institution type: {institution_type}",
            f"Business line: {business_line}",
            f"Business management: {business_management}",
            f"Primary data category: {primary}",
            f"Secondary data category: {secondary}" if secondary else "",
        ]
        if part
    )
    level_feature = strip_sentence_end(level_info["feature"])
    level_rule_summary = strip_sentence_end(level_info["rule_summary"])
    return (
        f"{path}. {description}. {hierarchy}. "
        f"Minimum reference level: {level} ({level_info['level_name']}). "
        f""
        f"Level characteristics: {level_feature}. "
        f"Grading rules: {level_rule_summary}."
    )


def strip_sentence_end(text: str) -> str:
    return text.rstrip(".; ")


def build_tags(record: dict[str, Any], level_info: dict[str, str]) -> list[str]:
    tags = [
        str(record.get("business_line", "")),
        str(record.get("business_management", "")),
        str(record.get("data_primary_category", "")),
        str(record.get("data_secondary_category", "")),
        f"level_{record.get('level')}",
        f"importance_{level_info['level_name'].lower().replace(' ', '_')}",
        "Securities firm",
        "GB/T 42775-2023",
        "Appendix A.5",
        "minimum reference level",
        "level mapping",
    ]
    existing = record.get("tags")
    if isinstance(existing, list):
        tags.extend(str(tag) for tag in existing if tag)
    deduped = []
    for tag in tags:
        tag = tag.strip()
        if tag and tag not in deduped:
            deduped.append(tag)
    return deduped


def first_page(value: Any) -> int | None:
    if isinstance(value, list) and value:
        return int(value[0])
    if value not in (None, ""):
        return int(value)
    return None


def validate_records(records: list[dict[str, Any]]) -> None:
    if len(records) != 74:
        raise ValueError(f"Expected 74 securities leaf records from Appendix A.5, got {len(records)}")
    bad_paths = [record["path"] for record in records if "OCR" in record["path"] or "\u9875" in record["path"]]
    if bad_paths:
        raise ValueError(f"Invalid OCR/template paths found: {bad_paths[:5]}")
    bad_levels = [record for record in records if record["level"] not in LEVEL_MAPPING]
    if bad_levels:
        raise ValueError(f"Invalid levels found: {[record['id'] for record in bad_levels]}")
    duplicate_paths = [path for path, count in Counter(record["path"] for record in records).items() if count > 1]
    if duplicate_paths:
        raise ValueError(f"Duplicate classification paths found: {duplicate_paths}")


def build_audit_payload(source_path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_pdf": SOURCE_PDF,
        "source_jsonl_seed": str(source_path),
        "extraction_scope": "Security grades in Section 7.3 and the securities firm classification template in Appendix A.5",
        "pdf_text_layer_note": (
            "The source PDF uses custom glyph encodings and direct text extraction can produce unreadable glyph identifiers. "
            "The original structured entries were checked against the rendered pages."
        ),
        "visual_page_checks": {
            "level_mapping_pdf_pages": [14, 15, 16, 17, 18],
            "securities_template_pdf_pages": list(range(57, 70)),
            "securities_template_standard_pages": list(range(53, 66)),
        },
        "record_count": len(records),
        "granularity": "leaf",
        "institution_type": INSTITUTION_TYPE,
        "level_counts": dict(sorted(Counter(str(record["level"]) for record in records).items())),
        "outputs": {
            "classification_rag_jsonl": str(OUTPUT_JSONL),
            "classification_level_mapping_json": str(LEVEL_MAPPING_JSON),
        },
    }


def build_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "ok",
        "records": len(records),
        "level_counts": dict(sorted(Counter(str(record["level"]) for record in records).items())),
        "output_jsonl": str(OUTPUT_JSONL),
        "level_mapping": str(LEVEL_MAPPING_JSON),
        "audit": str(AUDIT_JSON),
    }


if __name__ == "__main__":
    main()
