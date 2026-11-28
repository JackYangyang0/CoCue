"""Export table candidates using Excel scope and classification RAG truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_label_accuracy import (
    FieldGold,
    clean_text,
    normalize_level,
    normalize_path,
    read_excel_gold,
)


def read_classification_catalog(
    classification_rag_path: Path,
) -> dict[str, dict[str, object]]:
    """Load canonical leaf paths and levels from classification_rag.jsonl."""

    catalog: dict[str, dict[str, object]] = {}
    with classification_rag_path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid catalog JSON at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict) or record.get("granularity") != "leaf":
                continue
            canonical_path = clean_text(record.get("path"))
            normalized_path = normalize_path(canonical_path)
            level = normalize_level(record.get("level"))
            level_name = clean_text(record.get("level_name"))
            if not normalized_path or level is None:
                raise ValueError(
                    f"Catalog leaf at line {line_number} is missing a path or valid level"
                )
            if normalized_path in catalog:
                raise ValueError(f"Duplicate catalog leaf path: {canonical_path}")
            catalog[normalized_path] = {
                "label": canonical_path,
                "security_level": level,
                "level_name": level_name,
            }
    if not catalog:
        raise ValueError(f"No leaf labels in the catalog: {classification_rag_path}")
    return catalog


def build_standardized_candidates(
    gold_by_table: dict[str, list[FieldGold]],
    classification_catalog: dict[str, dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Build Excel-derived candidates; explicit table GT may extend this scope."""

    output: dict[str, list[dict[str, object]]] = {}
    unresolved: list[str] = []
    for table_name, fields in sorted(gold_by_table.items()):
        table_candidates: dict[tuple[str, int], dict[str, object]] = {}
        for field in fields:
            standard = classification_catalog.get(normalize_path(field.label))
            if standard is None:
                unresolved.append(f"{table_name}.{field.field_name}: {field.label}")
                continue
            key = (str(standard["label"]), int(standard["security_level"]))
            table_candidates[key] = dict(standard)
        output[table_name] = [
            table_candidates[key]
            for key in sorted(table_candidates, key=lambda item: (item[0], item[1]))
        ]
    if unresolved:
        details = "\n".join(f"- {item}" for item in sorted(set(unresolved)))
        raise ValueError(f"These workbook labels have no match in classification_rag.jsonl:\n{details}")
    return output


def apply_target_overrides(
    catalog: dict[str, list[dict[str, object]]],
    classification_catalog: dict[str, dict[str, object]],
    overrides_path: Path | None,
) -> dict[str, list[dict[str, object]]]:
    if overrides_path is None or not overrides_path.exists():
        return catalog
    payload = json.loads(overrides_path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Overrides must be an object keyed by table name")
    updated = {table: list(candidates) for table, candidates in catalog.items()}
    for raw_table, raw_labels in payload.items():
        table = str(raw_table).strip().lower()
        if not table:
            raise ValueError("Table names in overrides must be nonempty")
        if not isinstance(raw_labels, list) or not raw_labels:
            raise ValueError(f"Overrides for table {raw_table!r} must be a nonempty array")
        candidates: list[dict[str, object]] = []
        for raw_label in raw_labels:
            normalized_label = normalize_path(raw_label)
            standard = classification_catalog.get(normalized_label)
            if standard is None:
                raise ValueError(
                    f"Override for table {raw_table!r} is missing from classification_rag.jsonl: "
                    f"{raw_label}"
                )
            candidates.append(dict(standard))
        updated[table] = candidates
    return updated


def export_candidates(
    excel_path: Path,
    output_path: Path,
    classification_rag_path: Path,
    sheet_name: str | None = None,
    overrides_path: Path | None = None,
) -> dict[str, list[dict[str, object]]]:
    gold = read_excel_gold(excel_path, sheet_name=sheet_name)
    classification_catalog = read_classification_catalog(classification_rag_path)
    catalog = build_standardized_candidates(gold, classification_catalog)
    catalog = apply_target_overrides(catalog, classification_catalog, overrides_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return catalog


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export table-level labels and security levels from a field-level workbook"
    )
    parser.add_argument("--excel", required=True, type=Path, help="Field-level reference workbook")
    parser.add_argument(
        "--classification-rag",
        type=Path,
        default=Path("data/classification_rag.jsonl"),
        help="Catalog of canonical paths and security levels",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=Path("config/table_target_label_overrides.json"),
        help="Manually confirmed target overrides per table",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/excel_table_label_candidates.json"),
        help="Output JSON file",
    )
    parser.add_argument("--sheet", help="Worksheet name (default: first worksheet)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = export_candidates(
        args.excel,
        args.output,
        args.classification_rag,
        args.sheet,
        args.overrides,
    )
    candidate_count = sum(len(candidates) for candidates in catalog.values())
    print(
        f"Exported {candidate_count} unique label and level candidates across {len(catalog)} tables: "
        f"{args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
