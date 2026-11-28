"""Rebuild HCS history from each table's majority target label."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from consistency.classification_paths import canonical_path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path} line {line_number} is not a JSON object")
            records.append(record)
    return records


def read_targets(path: Path) -> dict[str, list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Targets must be an object keyed by table name")
    targets: dict[str, list[dict[str, Any]]] = {}
    for raw_table, raw_candidates in payload.items():
        table = str(raw_table).strip().lower()
        if not table or not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError(f"Table {raw_table!r} is missing a target label")
        if len(raw_candidates) != 1:
            raise ValueError(
                f"Table {raw_table!r} requires exactly one majority target. "
                f"Received {len(raw_candidates)}."
            )
        candidates: list[dict[str, Any]] = []
        for candidate in raw_candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"Table {raw_table!r} has a candidate that is not a JSON object")
            label = canonical_path(candidate.get("label"))
            if not label:
                raise ValueError(f"Table {raw_table!r} contains an empty label: {candidate}")
            candidates.append({"label": label})
        targets[table] = candidates
    return targets


def canonicalize_targets_from_classification_rag(
    targets: Mapping[str, list[dict[str, Any]]],
    classification_rag_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Replace every target level/name with the canonical RAG definition."""

    rag_labels: dict[str, dict[str, Any]] = {}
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
            if isinstance(record, dict) and record.get("granularity") == "leaf":
                label = str(record.get("path") or "").strip()
                level = record.get("level")
                level_name = str(record.get("level_name") or "").strip()
                if label and isinstance(level, int) and level in {1, 2, 3, 4}:
                    if label in rag_labels:
                        raise ValueError(f"Duplicate leaf label in classification_rag.jsonl: {label}")
                    rag_labels[label] = {
                        "label": label,
                        "security_label": label,
                        "security_level": level,
                        "level": level,
                        "level_name": level_name,
                    }
    canonical: dict[str, list[dict[str, Any]]] = {}
    invalid: list[str] = []
    for table, candidates in targets.items():
        table_candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for candidate in candidates:
            label = str(candidate["label"])
            standard = rag_labels.get(label)
            if standard is None:
                invalid.append(f"{table}: {label}")
                continue
            if label not in seen:
                seen.add(label)
                table_candidates.append(dict(standard))
        canonical[table] = table_candidates
    if invalid:
        raise ValueError(
            "The following targets are missing from the catalog leaves:\n"
            + "\n".join(f"- {item}" for item in invalid)
        )
    return canonical


def classification_from_label(label: str) -> dict[str, str]:
    parts = [part.strip() for part in label.split("-") if part.strip()]
    padded = parts + [""] * max(0, 5 - len(parts))
    return {
        "business_level_1": padded[0],
        "business_level_2": padded[1],
        "classification_path": label,
        "data_level_1": padded[2],
        "data_level_2": padded[3],
        "data_level_3": padded[4],
    }


def build_history_record(
    table: str,
    candidates: list[dict[str, Any]],
    existing: Mapping[str, Any] | None,
    target_path: Path,
    classification_rag_path: Path,
) -> dict[str, Any]:
    record = dict(existing or {})
    primary = candidates[0]
    classification = classification_from_label(str(primary["label"]))
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {"table_name": table}
    raw = dict(raw)
    raw["table_name"] = table
    sample_value = record.get("sample_value") or json.dumps(
        raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    data_description = record.get("data_description") or sample_value
    candidate_text = "；".join(
        f"{item['label']} (Level {item['security_level']}, {item.get('level_name') or ''})"
        for item in candidates
    )

    record.update(
        {
            "history_schema_version": 2,
            "record_id": f"target_history_{table}",
            "table_name": table,
            "data_source": "mysql_target_reference",
            "business_scenario": "mysql_record_level_security_classification",
            "data_description": data_description,
            "sample_value": sample_value,
            "raw": raw,
            "allowed_labels": candidates,
            "classification": classification,
            "business_level_1": classification["business_level_1"],
            "business_level_2": classification["business_level_2"],
            "data_level_1": classification["data_level_1"],
            "data_level_2": classification["data_level_2"],
            "data_level_3": classification["data_level_3"],
            "data_category": primary["label"],
            "security_label": primary["label"],
            "security_level": primary["security_level"],
            "level": primary["security_level"],
            "level_name": primary.get("level_name"),
            "grading": {
                "importance": primary.get("level_name"),
                "level": primary["security_level"],
            },
            "decision": "target_reference",
            "gcs": 1.0,
            "label_source": "table_majority_target",
            "history_source": "excel_table_majority_label_targets + classification_rag",
            "reason": f"Current table-level majority target: {candidate_text}",
            "source_files": {
                "target_candidates": str(target_path),
                "classification_rag": str(classification_rag_path),
            },
            "topk_summary": [
                {
                    "mcc_rank": index,
                    "label": candidate["label"],
                    "level": candidate["security_level"],
                    "level_name": candidate.get("level_name"),
                    "decision": "target_reference",
                    "gcs": 1.0,
                }
                for index, candidate in enumerate(candidates, start=1)
            ],
        }
    )
    return record


def write_jsonl_atomic(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def create_backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}.before_target_rewrite_{timestamp}{path.suffix}")
    shutil.copy2(path, backup)
    return backup


def rebuild_history(
    history_path: Path,
    target_path: Path,
    classification_rag_path: Path,
    make_backup: bool = True,
) -> dict[str, Any]:
    old_records = read_jsonl(history_path)
    existing_by_table = {
        str(record.get("table_name") or "").strip().lower(): record
        for record in old_records
        if record.get("table_name")
    }
    targets = canonicalize_targets_from_classification_rag(
        read_targets(target_path), classification_rag_path
    )
    new_records = [
        build_history_record(
            table,
            candidates,
            existing_by_table.get(table),
            target_path,
            classification_rag_path,
        )
        for table, candidates in sorted(targets.items())
    ]
    backup = create_backup(history_path) if make_backup else None
    write_jsonl_atomic(history_path, new_records)
    return {
        "history_file": str(history_path),
        "backup_file": str(backup) if backup else None,
        "old_record_count": len(old_records),
        "new_record_count": len(new_records),
        "table_count": len(targets),
        "allowed_label_count": sum(len(items) for items in targets.values()),
        "preserved_sample_tables": sum(table in existing_by_table for table in targets),
        "synthetic_sample_tables": sum(table not in existing_by_table for table in targets),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild HCS history from the majority target of each table")
    parser.add_argument("--history", type=Path, default=Path("data/history_labels.jsonl"))
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path("outputs/excel_table_majority_label_targets.json"),
    )
    parser.add_argument(
        "--classification-rag",
        type=Path,
        default=Path("data/classification_rag.jsonl"),
    )
    parser.add_argument("--no-backup", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = rebuild_history(
        history_path=args.history,
        target_path=args.targets,
        classification_rag_path=args.classification_rag,
        make_backup=not args.no_backup,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
