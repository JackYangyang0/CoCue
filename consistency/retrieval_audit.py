"""Per-request candidate recall traces; contains no row values or prompts."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from consistency.base import LabelingInput, compact_data_description_for_scoring


def candidate_snapshots(rows: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    catalog = {r.get("classification_path"): r for r in chunks}
    output = []
    for rank, row in enumerate(rows, 1):
        label = row.get("classification_path")
        canonical = catalog.get(label, row)
        output.append({
            "rank": rank, "label": label,
            "level": canonical.get("level", row.get("level")),
            **{key: row.get(key) for key in (
                "score", "rag_rank", "rag_score", "rule_rank", "rule_score",
                "vector_score", "lexical_score", "candidate_generation_score", "candidate_sources",
            )},
        })
    return output


def start_retrieval_audit(labeling_input: LabelingInput, chunks: list[dict[str, Any]],
                          budgets: dict[str, Any], enabled: dict[str, bool]) -> dict[str, Any]:
    labels = sorted((str(r.get("classification_path")), str(r.get("level"))) for r in chunks)
    trace = {
        "schema_version": 1, "complete": False, "enabled": enabled, "budgets": budgets,
        "schema_sha256": hashlib.sha256(compact_data_description_for_scoring(
            labeling_input.data_description).encode("utf-8")).hexdigest(),
        "catalog_label_level_sha256": hashlib.sha256(json.dumps(labels, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "ecs_candidates": [], "rcs_candidates": [], "rcs_selected": [],
        "union_candidates": [], "fused_candidates": [], "stage_seconds": {},
        "ecs_completed": not enabled["ECS"], "rcs_completed": not enabled["RCS"],
    }
    labeling_input.candidate_generation_audit = trace
    return trace


def finish_retrieval_audit(trace: dict[str, Any], selected: list[dict[str, Any]],
                           union: list[dict[str, Any]], fused: list[dict[str, Any]],
                           chunks: list[dict[str, Any]], fallback: str | None = None) -> None:
    trace.update(rcs_selected=candidate_snapshots(selected, chunks),
                 union_candidates=candidate_snapshots(union, chunks),
                 fused_candidates=candidate_snapshots(fused, chunks), fallback=fallback, complete=True)
    raw_ranks = {r["label"]: r["rank"] for r in trace["rcs_candidates"]}
    for candidate in trace["rcs_selected"]:
        candidate["raw_rank"] = raw_ranks.get(candidate["label"])
    kept = {r.get("classification_path") for r in fused}
    trace["truncated_candidates"] = candidate_snapshots(
        [r for r in union if r.get("classification_path") not in kept], chunks)
    trace["counts"] = {name: len(trace[name]) for name in (
        "ecs_candidates", "rcs_candidates", "rcs_selected", "union_candidates",
        "fused_candidates", "truncated_candidates",
    )}
    trace["counts"]["cross_source_overlap"] = len(
        {r.get("classification_path") for r in selected} &
        {r.get("label") for r in trace["ecs_candidates"]})
