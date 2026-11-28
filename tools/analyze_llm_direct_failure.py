"""Audit whether an LLM Direct run failed at serving, generation, or validation."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from baseline.llm_direct.runner import load_classification_catalog, render_catalog


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("outputs/baseline_llm_direct.json"))
    parser.add_argument("--catalog", type=Path, default=Path("data/classification_rag.jsonl"))
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def analyze(input_path: Path, catalog_path: Path) -> dict[str, Any]:
    payload = json.loads(input_path.read_text(encoding="utf-8-sig"))
    records = payload.get("results", [])
    statuses: Counter[str] = Counter()
    paths: Counter[str] = Counter()
    levels: Counter[str] = Counter()
    diagnostics: Counter[str] = Counter()
    keys: set[tuple[str, str]] = set()
    input_lengths: list[int] = []
    retained_model_outputs = 0

    for record in records:
        statuses[str(record.get("status") or "missing")] += 1
        keys.add((str(record.get("table_name") or ""), str(record.get("record_id") or "")))
        baseline_result = record.get("baseline_result") or {}
        prediction = baseline_result.get("prediction") or {}
        classification = prediction.get("classification") or {}
        grading = prediction.get("grading") or {}
        paths[str(classification.get("classification_path") or "missing")] += 1
        levels[str(grading.get("level") or "missing")] += 1
        input_lengths.append(len(str((baseline_result.get("input") or {}).get("data_description") or "")))

        raw_output = baseline_result.get("raw_output") or {}
        if "model_output" in raw_output:
            retained_model_outputs += 1
        for key, value in (raw_output.get("normalization_diagnostics") or {}).items():
            if isinstance(value, int):
                diagnostics[key] += value

    catalog = load_classification_catalog(catalog_path)
    catalog_text = render_catalog(catalog)
    unknown_count = paths.get("unknown", 0) + paths.get("\u672a\u77e5", 0)
    valid_count = len(records) - unknown_count - paths.get("missing", 0)
    old_run_is_attributable = retained_model_outputs == len(records) and len(records) > 0

    return {
        "source": str(input_path),
        "top_level_metadata": {
            key: payload.get(key)
            for key in (
                "record_count",
                "processed_count",
                "resumed_count",
                "max_workers",
                "success_count",
                "error_count",
            )
        },
        "observed": {
            "result_records": len(records),
            "unique_record_keys": len(keys),
            "status_counts": dict(statuses),
            "valid_prediction_count": valid_count,
            "unknown_prediction_count": unknown_count,
            "valid_output_rate": valid_count / len(records) if records else None,
            "level_counts": dict(levels),
            "original_model_output_retained_count": retained_model_outputs,
            "normalization_diagnostics": dict(diagnostics),
        },
        "prompt_scale": {
            "catalog_label_count": len(catalog),
            "catalog_characters": len(catalog_text),
            "catalog_utf8_bytes": len(catalog_text.encode("utf-8")),
            "record_input_characters": {
                "minimum": min(input_lengths) if input_lengths else None,
                "median": statistics.median(input_lengths) if input_lengths else None,
                "mean": statistics.mean(input_lengths) if input_lengths else None,
                "maximum": max(input_lengths) if input_lengths else None,
            },
        },
        "attribution": {
            "root_cause_identifiable_from_this_artifact": old_run_is_attributable,
            "supported_claim": (
                "The archived LLM Direct configuration produced no evaluable predictions."
            ),
            "unsupported_claims": [
                "All archived requests timed out.",
                "The 74-label catalog exceeded the model context window.",
                "Direct LLM labeling is generally infeasible.",
            ],
            "reason": (
                "The archived runner stored only normalized candidates and discarded the original "
                "model response, so model abstention cannot be separated from closed-set rejection."
                if not old_run_is_attributable
                else "Original responses and normalization diagnostics are available."
            ),
        },
    }


def main() -> None:
    args = parse_args()
    result = analyze(args.input, args.catalog)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
