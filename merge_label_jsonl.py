"""Merge MCC label JSONL files and remove duplicate records."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


RecordKey = tuple[str, str]


def record_key(record: Mapping[str, Any], source: Path, line_number: int) -> RecordKey:
    table_name = str(record.get("table_name") or "").strip().lower()
    record_id = str(record.get("record_id") or "").strip()
    if not table_name or not record_id:
        raise ValueError(
            f"{source} line {line_number} is missing table_name or record_id"
        )
    return table_name, record_id


def read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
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
            yield line_number, record


def choose_record(
    existing: Mapping[str, Any],
    incoming: Mapping[str, Any],
    policy: str,
) -> tuple[Mapping[str, Any], str]:
    if policy == "first":
        return existing, "kept_first"
    if policy == "latest":
        return incoming, "kept_latest"

    existing_ok = str(existing.get("status") or "").strip().lower() == "ok"
    incoming_ok = str(incoming.get("status") or "").strip().lower() == "ok"
    if existing_ok and not incoming_ok:
        return existing, "kept_existing_ok"
    if incoming_ok and not existing_ok:
        return incoming, "replaced_with_incoming_ok"
    return incoming, "kept_latest_same_status"


def write_jsonl_atomic(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def merge_jsonl_files(
    input_paths: Sequence[Path],
    output_path: Path,
    duplicate_policy: str = "prefer-ok",
) -> dict[str, Any]:
    if len(input_paths) < 2:
        raise ValueError("At least two input JSONL files are required")
    if duplicate_policy not in {"prefer-ok", "latest", "first"}:
        raise ValueError(f"Unsupported duplicate policy: {duplicate_policy}")

    resolved_output = output_path.resolve()
    for input_path in input_paths:
        if input_path.resolve() == resolved_output:
            raise ValueError("Choose an output file distinct from the inputs")

    merged: dict[RecordKey, dict[str, Any]] = {}
    total_input_records = 0
    duplicate_records = 0
    exact_duplicates = 0
    differing_duplicates = 0
    decisions: Counter[str] = Counter()
    input_counts: dict[str, int] = {}

    for input_path in input_paths:
        current_count = 0
        for line_number, record in read_jsonl(input_path):
            current_count += 1
            total_input_records += 1
            key = record_key(record, input_path, line_number)
            existing = merged.get(key)
            if existing is None:
                merged[key] = record
                continue

            duplicate_records += 1
            if existing == record:
                exact_duplicates += 1
            else:
                differing_duplicates += 1
            selected, decision = choose_record(existing, record, duplicate_policy)
            decisions[decision] += 1
            merged[key] = dict(selected)
        input_counts[str(input_path)] = current_count

    write_jsonl_atomic(output_path, merged.values())
    return {
        "inputs": input_counts,
        "output": str(output_path),
        "duplicate_policy": duplicate_policy,
        "total_input_records": total_input_records,
        "unique_output_records": len(merged),
        "duplicates_removed": duplicate_records,
        "exact_duplicates": exact_duplicates,
        "differing_duplicates": differing_duplicates,
        "duplicate_decisions": dict(sorted(decisions.items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge MCC prediction files and remove duplicates")
    parser.add_argument("inputs", nargs="+", type=Path, help="Input files ordered from oldest to newest")
    parser.add_argument("--output", required=True, type=Path, help="Merged JSONL file")
    parser.add_argument(
        "--duplicate-policy",
        choices=("prefer-ok", "latest", "first"),
        default="prefer-ok",
        help="Duplicate policy: prefer successful and newer records (default), always keep latest, or keep first",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = merge_jsonl_files(
        input_paths=args.inputs,
        output_path=args.output,
        duplicate_policy=args.duplicate_policy,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
