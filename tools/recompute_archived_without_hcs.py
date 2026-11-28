from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


ALL_WEIGHTS = {
    "ECS": 0.25,
    "MVCS": 0.20,
    "RCS": 0.25,
    "HCS": 0.15,
    "CCS": 0.15,
}

DEFAULT_WEIGHTS = {
    name: weight for name, weight in ALL_WEIGHTS.items() if name != "HCS"
}
VALID_MODULES = frozenset(ALL_WEIGHTS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-rank archived MCC candidates after removing HCS from GCS."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--exclude-module",
        choices=sorted(VALID_MODULES),
        default="HCS",
        help="Module to exclude from GCS before reranking (default: HCS).",
    )
    return parser.parse_args()


def recompute_gcs_excluding(
    module_scores: dict[str, Any],
    excluded_modules: frozenset[str],
    module_score_semantics: dict[str, str] | None = None,
) -> tuple[float, dict[str, float]]:
    module_score_semantics = module_score_semantics or {}
    weighted_sum = 0.0
    weight_sum = 0.0
    effective: dict[str, float] = {}
    for name, weight in ALL_WEIGHTS.items():
        if name in excluded_modules:
            continue
        if name not in module_scores or module_scores[name] is None:
            continue
        try:
            score = min(1.0, max(0.0, float(module_scores[name])))
        except (TypeError, ValueError):
            continue
        if module_score_semantics.get(name) == "penalty_higher_is_worse":
            score = 1.0 - score
        weighted_sum += weight * score
        weight_sum += weight
        effective[name] = weight
    if weight_sum <= 0:
        return 0.0, {}
    effective = {name: round(weight / weight_sum, 8) for name, weight in effective.items()}
    return round(weighted_sum / weight_sum, 6), effective


def recompute_gcs(module_scores: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Backward-compatible HCS-free score used by the original audit."""
    return recompute_gcs_excluding(module_scores, frozenset({"HCS"}))


def rerank_record(
    record: dict[str, Any],
    top_k: int,
    excluded_modules: frozenset[str] = frozenset({"HCS"}),
) -> tuple[dict[str, Any], Counter[str]]:
    unknown_modules = excluded_modules - VALID_MODULES
    if unknown_modules:
        raise ValueError(f"Unknown modules: {sorted(unknown_modules)}")
    candidates = []
    audit: Counter[str] = Counter()
    for archived_rank, raw in enumerate(record.get("topk_summary") or [], 1):
        if not isinstance(raw, dict):
            audit["non_object_candidates"] += 1
            continue
        candidate = dict(raw)
        module_scores = candidate.get("module_scores") or {}
        module_score_semantics = candidate.get("module_score_semantics") or {}
        gcs, effective_weights = recompute_gcs_excluding(
            module_scores,
            excluded_modules,
            module_score_semantics=module_score_semantics,
        )
        candidate["archived_mcc_rank"] = candidate.get("mcc_rank", archived_rank)
        candidate["gcs"] = gcs
        if excluded_modules == frozenset({"HCS"}):
            candidate["effective_weights_without_hcs"] = effective_weights
        else:
            candidate["effective_weights_after_ablation"] = effective_weights
        candidates.append(candidate)
        for name in ALL_WEIGHTS:
            if name in excluded_modules:
                continue
            if name not in module_scores or module_scores[name] is None:
                audit[f"missing_{name}"] += 1

    candidates.sort(
        key=lambda item: (
            float(item.get("gcs") or 0.0),
            float((item.get("module_scores") or {}).get("RCS") or 0.0),
            float(item.get("rag_score") or 0.0),
            -int(item.get("archived_mcc_rank") or 0),
        ),
        reverse=True,
    )
    selected = candidates[: max(1, top_k)]
    for rank, candidate in enumerate(selected, 1):
        candidate["mcc_rank"] = rank

    output = dict(record)
    ablation_name = "-".join(sorted(name.lower() for name in excluded_modules))
    output["pipeline_version"] = f"archived-offline-rerank-without-{ablation_name}-v1"
    if excluded_modules != frozenset({"HCS"}):
        output["offline_ablation"] = sorted(excluded_modules)
    output["topk_summary"] = selected
    if selected:
        best = selected[0]
        output.update(
            {
                "status": "ok",
                "security_label": best.get("label"),
                "security_level": best.get("level"),
                "level_name": best.get("level_name"),
                "label_source": "offline_gcs_without_hcs",
                "gcs": best.get("gcs"),
                "decision": "audit_only",
                "error": None,
            }
        )
    else:
        output.update(
            {
                "status": "error",
                "security_label": "incomplete",
                "security_level": None,
                "level_name": None,
                "label_source": None,
                "gcs": None,
                "decision": None,
                "error": "No archived candidates available for HCS-free reranking",
            }
        )
        audit["records_without_candidates"] += 1
    audit["records"] += 1
    audit["archived_candidates"] += len(candidates)
    audit[f"candidate_count_{len(candidates)}"] += 1
    return output, audit


def main() -> None:
    args = parse_args()
    excluded_modules = frozenset({args.exclude_module})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    duplicate_keys = 0
    with args.input.open("r", encoding="utf-8") as reader, args.output.open(
        "w", encoding="utf-8"
    ) as writer:
        for line in reader:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (str(record.get("table_name") or ""), str(record.get("record_id") or ""))
            if key in seen:
                duplicate_keys += 1
            seen.add(key)
            output, audit = rerank_record(
                record, args.top_k, excluded_modules=excluded_modules
            )
            total.update(audit)
            writer.write(json.dumps(output, ensure_ascii=False) + "\n")

    report = {
        "input": str(args.input),
        "output": str(args.output),
        "method": "Offline reranking of archived candidates with selected module excluded",
        "excluded_modules": sorted(excluded_modules),
        "base_weights": ALL_WEIGHTS,
        "top_k": args.top_k,
        "unique_record_keys": len(seen),
        "duplicate_record_keys": duplicate_keys,
        "counts": dict(sorted(total.items())),
        "limitations": [
            "The calculation can only rerank candidates retained in the archived topk_summary.",
            "It does not regenerate missing MVCS, CCS, ECS, or RCS scores.",
            "This is an offline ranking ablation on a fixed archived candidate pool, not a fresh pipeline run.",
            "Archived non-ablated module scores retain their original provenance and missingness patterns.",
        ],
    }
    audit_path = args.audit_output or args.output.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
