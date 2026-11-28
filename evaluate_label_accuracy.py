"""Compare row-level MCC labels with Excel or JSON reference candidates.

The workbook used by this project stores several database tables in one sheet.
Each table starts with a row whose first cell is the table name, followed by a
field-name header row.  A database row contains all fields of its table, so a
row-level prediction is considered covered when its classification path occurs
on at least one field of the matching Excel table.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from openpyxl import load_workbook


from consistency.classification_paths import (
    LEVEL_NAMES, UNFINISHED_LABELS, canonical_path, security_level,
)

TOP_K_VALUES = (1, 3, 5)
FIELD_HEADERS = {"field_name", "field name", "\u5b57\u6bb5\u540d"}


@dataclass(frozen=True)
class FieldGold:
    table_name: str
    field_name: str
    field_comment: str
    label: str
    level: int | None
    level_name: str | None
    excel_row: int


def clean_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def normalize_table_name(value: Any) -> str:
    return clean_text(value).lower()


def normalize_level(value: Any) -> int | None:
    return security_level(value)


def normalize_path(value: Any) -> str:
    """Normalize legacy and current paths to the catalog spelling."""
    return canonical_path(value)


def build_label(parts: Iterable[Any]) -> str:
    return normalize_path("-".join(clean_text(part) for part in parts if clean_text(part)))


def is_table_header(row: Sequence[Any], next_row: Sequence[Any] | None) -> bool:
    first = clean_text(row[0]) if row else ""
    next_first = clean_text(next_row[0]) if next_row else ""
    return bool(first and next_first.casefold() in FIELD_HEADERS)


def read_excel_gold(
    excel_path: Path,
    sheet_name: str | None = None,
) -> dict[str, list[FieldGold]]:
    """Parse all table blocks from the field-level labeling workbook."""

    workbook = load_workbook(excel_path, read_only=True, data_only=True)
    try:
        sheet = workbook[sheet_name] if sheet_name else workbook[workbook.sheetnames[0]]
        rows = list(sheet.iter_rows(values_only=True))
    finally:
        workbook.close()

    gold: dict[str, list[FieldGold]] = defaultdict(list)
    current_table: str | None = None

    for index, row in enumerate(rows):
        next_row = rows[index + 1] if index + 1 < len(rows) else None
        if is_table_header(row, next_row):
            current_table = normalize_table_name(row[0])
            continue

        if not current_table or clean_text(row[0]).casefold() in FIELD_HEADERS | {""}:
            continue

        # Project workbook columns (1-based): A field, G comment, H/I business
        # hierarchy, K/L data hierarchy, Q importance name, R security level.
        padded = tuple(row) + (None,) * max(0, 19 - len(row))
        label = build_label((padded[7], padded[8], padded[10], padded[11]))
        if not label:
            continue
        level = normalize_level(padded[17])
        level_name = clean_text(padded[16]) or LEVEL_NAMES.get(level)
        gold[current_table].append(
            FieldGold(
                table_name=current_table,
                field_name=clean_text(padded[0]),
                field_comment=clean_text(padded[6]),
                label=label,
                level=level,
                level_name=level_name or None,
                excel_row=index + 1,
            )
        )

    if not gold:
        raise ValueError(f"No field-level labels found in the workbook: {excel_path}")
    return dict(gold)


def read_candidate_gold(candidate_path: Path) -> dict[str, list[FieldGold]]:
    """Load a ``table -> label/security-level candidates`` JSON reference."""

    try:
        payload = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid candidate JSON: {candidate_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Candidate JSON must be an object keyed by table name")

    gold: dict[str, list[FieldGold]] = {}
    for raw_table_name, raw_candidates in payload.items():
        table_name = normalize_table_name(raw_table_name)
        if not table_name or not isinstance(raw_candidates, list):
            raise ValueError(f"Candidates for table {raw_table_name!r} must be an array")
        candidates: list[FieldGold] = []
        seen: set[tuple[str, int | None]] = set()
        for index, raw_candidate in enumerate(raw_candidates, start=1):
            if not isinstance(raw_candidate, dict):
                raise ValueError(f"Candidate {index} for table {raw_table_name!r} is not an object")
            label = normalize_path(raw_candidate.get("label"))
            level = normalize_level(raw_candidate.get("security_level"))
            if not label:
                raise ValueError(f"Candidate {index} for table {raw_table_name!r} is missing its label")
            key = (label, level)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                FieldGold(
                    table_name=table_name,
                    field_name="",
                    field_comment="",
                    label=label,
                    level=level,
                    level_name=clean_text(raw_candidate.get("level_name"))
                    or LEVEL_NAMES.get(level),
                    excel_row=0,
                )
            )
        gold[table_name] = candidates
    if not gold:
        raise ValueError(f"No evaluable tables in candidate JSON: {candidate_path}")
    return gold


def read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_number} is not an object")
            yield line_number, value


def unique_gold_options(fields: Sequence[FieldGold]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int | None], list[FieldGold]] = defaultdict(list)
    for field in fields:
        grouped[(field.label, field.level)].append(field)
    options = []
    for (label, level), matches in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        options.append(
            {
                "label": label,
                "security_level": level,
                "level_name": LEVEL_NAMES.get(level),
                "fields": [field.field_name for field in matches if field.field_name],
                "field_comments": [
                    field.field_comment for field in matches if field.field_comment
                ],
            }
        )
    return options


def build_table_candidate_catalog(
    gold_by_table: Mapping[str, Sequence[FieldGold]],
) -> dict[str, list[dict[str, Any]]]:
    """Return unique label/security-level candidates for every Excel table."""

    catalog: dict[str, list[dict[str, Any]]] = {}
    for table_name, fields in sorted(gold_by_table.items()):
        candidates = {
            (field.label, field.level, field.level_name or LEVEL_NAMES.get(field.level))
            for field in fields
        }
        catalog[table_name] = [
            {
                "label": label,
                "security_level": level,
                "level_name": level_name,
            }
            for label, level, level_name in sorted(
                candidates, key=lambda item: (item[0], item[1] or 0, item[2] or "")
            )
        ]
    return catalog


def ranked_predictions(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return normalized MCC candidates ordered by ``mcc_rank``."""

    raw_candidates = record.get("topk_summary")
    candidates: list[tuple[int, int, dict[str, Any]]] = []
    if isinstance(raw_candidates, list):
        for index, raw_candidate in enumerate(raw_candidates, start=1):
            if not isinstance(raw_candidate, dict):
                continue
            # mcc_rank can be larger than the 1-4 security-level range, so parse
            # it independently instead of relying on normalize_level.
            try:
                rank = int(raw_candidate.get("mcc_rank", index))
            except (TypeError, ValueError):
                rank = index
            label = normalize_path(raw_candidate.get("label"))
            if not label:
                continue
            candidates.append(
                (
                    rank,
                    index,
                    {
                        "rank": rank,
                        "label": label,
                        "security_level": normalize_level(raw_candidate.get("level")),
                    },
                )
            )
    candidates.sort(key=lambda item: (item[0], item[1]))
    if candidates:
        return [item[2] for item in candidates]

    fallback_label = normalize_path(record.get("security_label"))
    if not fallback_label:
        return []
    return [
        {
            "rank": 1,
            "label": fallback_label,
            "security_level": normalize_level(record.get("security_level")),
        }
    ]


def evaluate_record(
    record: Mapping[str, Any],
    line_number: int,
    gold_by_table: Mapping[str, Sequence[FieldGold]],
) -> dict[str, Any]:
    table_name = normalize_table_name(record.get("table_name"))
    predicted_label_raw = clean_text(record.get("security_label"))
    predicted_label = normalize_path(predicted_label_raw)
    predicted_level = normalize_level(record.get("security_level"))
    status = clean_text(record.get("status")).lower()
    fields = list(gold_by_table.get(table_name, ()))

    unfinished = (
        status != "ok"
        or predicted_label.lower() in UNFINISHED_LABELS
        or not predicted_label
    )
    matching_fields = [field for field in fields if field.label == predicted_label]
    classification_correct = bool(fields and matching_fields and not unfinished)
    strict_matching_fields = [
        field for field in matching_fields if field.level == predicted_level
    ]
    strict_correct = bool(classification_correct and strict_matching_fields)
    ranked = ranked_predictions(record)
    topk_classification_correct: dict[str, bool] = {}
    topk_strict_correct: dict[str, bool] = {}
    topk_matches: dict[str, list[dict[str, Any]]] = {}
    for top_k in TOP_K_VALUES:
        selected = ranked[:top_k]
        classification_matches = [
            candidate
            for candidate in selected
            if any(field.label == candidate["label"] for field in fields)
        ]
        strict_matches = [
            candidate
            for candidate in selected
            if any(
                field.label == candidate["label"]
                and field.level == candidate["security_level"]
                for field in fields
            )
        ]
        key = str(top_k)
        topk_classification_correct[key] = bool(
            fields and classification_matches and not unfinished
        )
        topk_strict_correct[key] = bool(fields and strict_matches and not unfinished)
        topk_matches[key] = strict_matches

    if not table_name:
        result_type = "missing_table_name"
    elif not fields:
        result_type = "table_not_in_excel"
    elif unfinished:
        result_type = "unfinished"
    elif not classification_correct:
        result_type = "classification_conflict"
    elif not strict_correct:
        result_type = "level_conflict"
    else:
        result_type = "correct"

    return {
        "jsonl_line": line_number,
        "record_id": record.get("record_id"),
        "table_name": table_name,
        "status": record.get("status"),
        "result_type": result_type,
        "classification_correct": classification_correct,
        "strict_correct": strict_correct,
        "topk_classification_correct": topk_classification_correct,
        "topk_strict_correct": topk_strict_correct,
        "topk_strict_matches": topk_matches,
        "predicted_label": predicted_label_raw,
        "normalized_predicted_label": predicted_label,
        "predicted_security_level": predicted_level,
        "predicted_level_name": record.get("level_name"),
        "matched_fields": [field.field_name for field in matching_fields],
        "strict_matched_fields": [field.field_name for field in strict_matching_fields],
        "expected_options": unique_gold_options(fields),
        "source_error": record.get("error"),
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def build_topk_summary(
    rows: Sequence[Mapping[str, Any]],
    completed_denominator: int,
    total_denominator: int,
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for top_k in TOP_K_VALUES:
        key = str(top_k)
        classification_correct = sum(
            bool(row["topk_classification_correct"][key]) for row in rows
        )
        strict_correct = sum(bool(row["topk_strict_correct"][key]) for row in rows)
        summary[key] = {
            "classification_correct": classification_correct,
            "classification_accuracy_completed": safe_ratio(
                classification_correct, completed_denominator
            ),
            "classification_accuracy_end_to_end": safe_ratio(
                classification_correct, total_denominator
            ),
            "strict_correct": strict_correct,
            "strict_accuracy_completed": safe_ratio(
                strict_correct, completed_denominator
            ),
            "strict_accuracy_end_to_end": safe_ratio(
                strict_correct, total_denominator
            ),
        }
    return summary


def build_summary(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(results)
    evaluable = [
        row
        for row in results
        if row["result_type"]
        not in {"unfinished", "missing_table_name", "table_not_in_excel"}
    ]
    classification_correct = sum(bool(row["classification_correct"]) for row in results)
    strict_correct = sum(bool(row["strict_correct"]) for row in results)
    result_counts = Counter(str(row["result_type"]) for row in results)

    by_table: dict[str, dict[str, Any]] = {}
    table_names = sorted({str(row["table_name"]) for row in results})
    for table_name in table_names:
        table_rows = [row for row in results if row["table_name"] == table_name]
        table_evaluable = [
            row
            for row in table_rows
            if row["result_type"]
            not in {"unfinished", "missing_table_name", "table_not_in_excel"}
        ]
        table_class_correct = sum(
            bool(row["classification_correct"]) for row in table_rows
        )
        table_strict_correct = sum(bool(row["strict_correct"]) for row in table_rows)
        by_table[table_name or "<missing>"] = {
            "total_records": len(table_rows),
            "evaluable_records": len(table_evaluable),
            "classification_correct": table_class_correct,
            "classification_accuracy_completed": safe_ratio(
                table_class_correct, len(table_evaluable)
            ),
            "classification_accuracy_end_to_end": safe_ratio(
                table_class_correct, len(table_rows)
            ),
            "strict_correct": table_strict_correct,
            "strict_accuracy_completed": safe_ratio(
                table_strict_correct, len(table_evaluable)
            ),
            "strict_accuracy_end_to_end": safe_ratio(
                table_strict_correct, len(table_rows)
            ),
            "result_counts": dict(
                sorted(Counter(str(row["result_type"]) for row in table_rows).items())
            ),
            "topk": build_topk_summary(
                table_rows, len(table_evaluable), len(table_rows)
            ),
        }

    return {
        "metric_definition": {
            "classification_correct": "The prediction matches a reference path for the same table.",
            "strict_correct": "The prediction matches both the reference path and level for the same table.",
            "accuracy_completed": "Correct predictions divided by evaluable completed records.",
            "accuracy_end_to_end": "Correct predictions divided by all JSONL records, including incomplete records.",
            "topk_correct": "A candidate in the top K by mcc_rank matches a reference path and level.",
        },
        "total_records": total,
        "evaluable_records": len(evaluable),
        "classification_correct": classification_correct,
        "classification_accuracy_completed": safe_ratio(
            classification_correct, len(evaluable)
        ),
        "classification_accuracy_end_to_end": safe_ratio(classification_correct, total),
        "strict_correct": strict_correct,
        "strict_accuracy_completed": safe_ratio(strict_correct, len(evaluable)),
        "strict_accuracy_end_to_end": safe_ratio(strict_correct, total),
        "result_counts": dict(sorted(result_counts.items())),
        "topk": build_topk_summary(results, len(evaluable), total),
        "by_table": by_table,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate(
    excel_path: Path,
    predictions_path: Path,
    output_dir: Path,
    sheet_name: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gold = read_excel_gold(excel_path, sheet_name=sheet_name)
    return evaluate_with_gold(
        gold=gold,
        predictions_path=predictions_path,
        output_dir=output_dir,
        input_metadata={
            "excel": str(excel_path.resolve()),
            "predictions": str(predictions_path.resolve()),
            "sheet": sheet_name,
        },
    )


def evaluate_candidates(
    candidate_path: Path,
    predictions_path: Path,
    output_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gold = read_candidate_gold(candidate_path)
    return evaluate_with_gold(
        gold=gold,
        predictions_path=predictions_path,
        output_dir=output_dir,
        input_metadata={
            "candidates_json": str(candidate_path.resolve()),
            "predictions": str(predictions_path.resolve()),
        },
    )


def evaluate_with_gold(
    gold: Mapping[str, Sequence[FieldGold]],
    predictions_path: Path,
    output_dir: Path,
    input_metadata: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results = [
        evaluate_record(record, line_number, gold)
        for line_number, record in read_jsonl(predictions_path)
    ]
    summary = build_summary(results)
    summary["inputs"] = dict(input_metadata)
    summary["reference_tables"] = {
        table: len(fields) for table, fields in sorted(gold.items())
    }

    conflicts = [row for row in results if row["result_type"] != "correct"]
    write_json(output_dir / "accuracy_summary.json", summary)
    write_jsonl(output_dir / "accuracy_records.jsonl", results)
    write_jsonl(output_dir / "accuracy_conflicts.jsonl", conflicts)
    return summary, results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate row-level predictions against an Excel workbook or candidate JSON"
    )
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--excel", type=Path, help="Field-level reference workbook")
    reference.add_argument(
        "--candidates-json", type=Path, help="JSON mapping tables to reference labels and levels"
    )
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Row-level predictions in JSONL format"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/accuracy_evaluation"),
        help="Evaluation output directory",
    )
    parser.add_argument("--sheet", help="Worksheet name (default: first worksheet)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.candidates_json:
        if args.sheet:
            raise ValueError("--sheet requires --excel")
        summary, _ = evaluate_candidates(
            candidate_path=args.candidates_json,
            predictions_path=args.predictions,
            output_dir=args.output_dir,
        )
    else:
        summary, _ = evaluate(
            excel_path=args.excel,
            predictions_path=args.predictions,
            output_dir=args.output_dir,
            sheet_name=args.sheet,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nEvaluation results written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
