"""Offline, fixed-pool analysis of a full MCC run; never calls MySQL or an LLM."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from consistency.pipeline import compute_gcs
from evaluate_label_accuracy import (
    FieldGold, normalize_level, normalize_path, normalize_table_name,
    read_candidate_gold, read_jsonl,
)

BASE_DIR = Path(__file__).resolve().parent
MODULES = ("ECS", "RCS", "MVCS", "CCS", "HCS")
EPSILON = 1e-6


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_pool(record: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Refuse truncated or ablated caches instead of silently changing the estimand."""
    audit = record.get("candidate_pool_audit")
    pool = record.get("full_candidate_pool")
    if not isinstance(audit, dict) or audit.get("schema_version") != 1 or audit.get("complete") is not True:
        raise ValueError("Full candidate-pool data is missing. Rerun with v18 or later to capture the complete pool")
    if audit.get("disabled_modules"):
        raise ValueError("This analysis requires a full run with all modules enabled")
    if not isinstance(pool, list) or not pool or len(pool) != audit.get("pool_size"):
        raise ValueError("The candidate pool is empty or inconsistent with pool_size")
    weights = audit.get("weights")
    if not isinstance(weights, dict) or any(not finite(v) or v < 0 for v in weights.values()):
        raise ValueError("Runtime weights are missing or invalid")
    if weights.get("ECS", 0) + weights.get("RCS", 0) <= 0:
        raise ValueError("The ECS and RCS base-ranking weights must sum to a positive value")
    if audit.get("ranking_policy", {}).get("name") != "gcs_descending":
        raise ValueError("Full-run candidates must be sorted by descending GCS")
    ordered = sorted(pool, key=lambda c: c.get("gcs_rank", 0))
    if [c.get("gcs_rank") for c in ordered] != list(range(1, len(pool) + 1)):
        raise ValueError("GCS ranks must be complete and unique")
    pool_ranks = [c.get("candidate_pool_rank") for c in ordered]
    if any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in pool_ranks) or len(set(pool_ranks)) != len(pool):
        raise ValueError("candidate_pool_rank is missing, invalid, or duplicated")
    for c in ordered:
        if not normalize_path(c.get("label")) or normalize_level(c.get("level")) is None:
            raise ValueError("A candidate lacks a path or security level")
        scores = c.get("module_scores", {})
        if any(m not in scores for m in MODULES):
            raise ValueError("A candidate is missing module scores. Store unavailable scores as null")
        if any(s is not None and (not finite(s) or not 0 <= s <= 1) for s in scores.values()):
            raise ValueError("Module scores must be in [0, 1] or null")
        terms = c.get("module_contributions")
        if not isinstance(terms, dict) or any(not finite(v) for v in terms.values()):
            raise ValueError("GCS contributions are missing or invalid")
        if not finite(c.get("gcs")) or abs(sum(terms.values()) - c["gcs"]) > 2e-6:
            raise ValueError("Stored contributions do not sum to GCS")
        if any(v == "ablation_fusion_one" for v in c.get("module_score_semantics", {}).values()):
            raise ValueError("Full-run candidates must omit ablation placeholders")
    if any(a["gcs"] < b["gcs"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Stored ranks differ from the descending GCS order")
    return ordered, audit


def baseline_score(candidate: dict[str, Any], weights: dict[str, float]) -> float:
    # Same missing-value policy as production: unavailable core scores are
    # excluded from this candidate's denominator. Never borrow MVCS/CCS/HCS.
    return compute_gcs(candidate["module_scores"], {m: weights.get(m, 0) for m in ("ECS", "RCS")})


def baseline_ranking(pool: list[dict[str, Any]], weights: dict[str, float]) -> list[dict[str, Any]]:
    return sorted(pool, key=lambda c: (
        baseline_score(c, weights), c.get("rule_score_normalized") or 0.0,
        c.get("rag_score") or 0.0, -c["candidate_pool_rank"],
    ), reverse=True)


def is_correct(candidate: dict[str, Any], options: set[tuple[str, int | None]]) -> bool:
    return (normalize_path(candidate.get("label")), normalize_level(candidate.get("level"))) in options


def ranking_metrics(pool: list[dict[str, Any]], options: set[tuple[str, int | None]]) -> dict[str, Any]:
    rank = next((i for i, c in enumerate(pool, 1) if is_correct(c, options)), None)
    return {"top1": int(rank == 1), "rr": 1 / rank if rank else 0.0,
            "rr5": 1 / rank if rank and rank <= 5 else 0.0,
            "hit5": int(rank is not None and rank <= 5), "first_correct_rank": rank}


def recall_record(trace: Any, options: set[tuple[str, int | None]]) -> dict[str, Any] | None:
    if not trace:
        return None  # v18 has no pre-fusion cache; never infer it from Top-5.
    if trace.get("schema_version") != 1:
        raise ValueError("Unsupported candidate collection protocol")
    definitions = {
        "ECS": ("ecs_candidates", trace.get("ecs_completed") and trace["enabled"]["ECS"]),
        "RCS_raw": ("rcs_candidates", trace.get("rcs_completed") and trace["enabled"]["RCS"]),
        "RCS": ("rcs_selected", trace.get("complete") and trace["enabled"]["RCS"]),
        "UNION": ("union_candidates", trace.get("complete")),
        "FUSED": ("fused_candidates", trace.get("complete")),
    }
    stages = {}
    for name, (key, available) in definitions.items():
        candidates = trace.get(key, [])
        if not isinstance(candidates, list):
            raise ValueError(f"Invalid raw candidate list {key}")
        for c in candidates:
            if not normalize_path(c.get("label")) or normalize_level(c.get("level")) is None:
                raise ValueError(f"Raw candidate {key} lacks a path or catalog level")
        stages[name] = {"available": bool(available), "count": len(candidates),
                        "hit": int(any(is_correct(c, options) for c in candidates)) if available else None}
    curves = {}
    if stages["ECS"]["available"] and stages["RCS"]["available"] and stages["FUSED"]["available"]:
        budgets = trace["budgets"]
        limit = min(budgets["ecs_top_k"], budgets["rcs_top_k"], budgets["pool_size"])
        for k in (1, 3, 5, 8):
            if k <= limit:
                curves[str(k)] = {name: int(any(is_correct(c, options) for c in trace[key][:k]))
                                  for name, key in (("ECS", "ecs_candidates"), ("RCS", "rcs_selected"), ("FUSED", "fused_candidates"))}
    ecs_correct = {(normalize_path(c["label"]), normalize_level(c["level"])) for c in trace.get("ecs_candidates", []) if is_correct(c, options)}
    rcs_correct = {(normalize_path(c["label"]), normalize_level(c["level"])) for c in trace.get("rcs_selected", []) if is_correct(c, options)}
    return {"complete": bool(trace.get("complete")), "stages": stages, "common_budget_curve": curves,
            "ecs_unique_correct_labels": len(ecs_correct - rcs_correct),
            "rcs_unique_correct_labels": len(rcs_correct - ecs_correct),
            "schema_sha256": trace.get("schema_sha256"), "stage_seconds": trace.get("stage_seconds", {}),
            "protocol": {key: trace.get(key) for key in ("enabled", "budgets", "catalog_label_level_sha256")}}


def recall_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    traces = [r["retrieval"] for r in rows if r.get("retrieval") is not None]
    n = len(rows)
    stages = {}
    for name in ("ECS", "RCS_raw", "RCS", "UNION", "FUSED"):
        available = [t["stages"][name] for t in traces if t["stages"][name]["available"]]
        hits = sum(t["hit"] for t in available)
        stages[name] = {"collected_records": len(available), "hit_records": hits,
                        "recall_collected": hits / len(available) if available else None,
                        "recall_all_records": hits / n if n and available else None,
                        "mean_returned_candidates": sum(t["count"] for t in available) / len(available) if available else None}
    paired = [t for t in traces if t["stages"]["ECS"]["available"] and t["stages"]["RCS"]["available"]]
    curve = {}
    for k in ("1", "3", "5", "8"):
        eligible = [t["common_budget_curve"][k] for t in traces if k in t["common_budget_curve"]]
        if eligible:
            curve[k] = {"paired_records": len(eligible), **{
                name: sum(t[name] for t in eligible) / len(eligible) for name in ("ECS", "RCS", "FUSED")}}
    return {"audit_records": len(traces), "complete_records": sum(t["complete"] for t in traces),
            "missing_audit_records": n - len(traces), "stages": stages,
            "paired_source_records": len(paired),
            "ecs_only_hit_records": sum(t["stages"]["ECS"]["hit"] and not t["stages"]["RCS"]["hit"] for t in paired),
            "rcs_only_hit_records": sum(t["stages"]["RCS"]["hit"] and not t["stages"]["ECS"]["hit"] for t in paired),
            "ecs_unique_correct_labels": sum(t["ecs_unique_correct_labels"] for t in paired),
            "rcs_unique_correct_labels": sum(t["rcs_unique_correct_labels"] for t in paired),
            "truncation_lost_hit_records": sum(t["stages"]["UNION"]["hit"] and not t["stages"]["FUSED"]["hit"] for t in traces if t["complete"]),
            "common_budget_curve": curve,
            "unique_schema_fingerprints": len({t["schema_sha256"] for t in traces if t["schema_sha256"]}),
            "note": "Report raw recall and the scoring pool separately. Common budgets truncate cached lists to their first k items. Treat missing capture as unavailable evidence."}


def analyze_record(record: dict[str, Any], gold: dict[str, list[FieldGold]]) -> dict[str, Any]:
    table = normalize_table_name(record.get("table_name"))
    if table not in gold or not gold[table]:
        raise ValueError(f"Add a reference label for table {table!r} before analysis")
    result = {"table_name": table, "record_id": record.get("record_id"),
              "status": record.get("status"), "error": record.get("error"),
              "candidate_count": 0, "pool_hit": 0, "contribution_deltas": None}
    options = {(f.label, f.level) for f in gold[table]}
    result["retrieval"] = recall_record(record.get("candidate_generation_audit"), options)
    result["execution_audit"] = record.get("execution_audit")
    if record.get("status") != "ok":
        result.update(full=ranking_metrics([], set()), baseline=ranking_metrics([], set()),
                      contribution_skip_reason="labeling_failed")
        return result
    pool, audit = validate_pool(record)
    trace = record.get("candidate_generation_audit")
    if trace and trace.get("complete"):
        cached = Counter((normalize_path(c["label"]), normalize_level(c["level"])) for c in pool)
        recalled = Counter((normalize_path(c["label"]), normalize_level(c["level"])) for c in trace["fused_candidates"])
        if cached != recalled:
            raise ValueError("Fused candidates and the scoring pool differ. Check for mixed request data")
    baseline = baseline_ranking(pool, audit["weights"])
    result.update(candidate_count=len(pool), audit=audit,
                  full=ranking_metrics(pool, options), baseline=ranking_metrics(baseline, options),
                  full_label=pool[0]["label"], full_level=pool[0]["level"],
                  baseline_label=baseline[0]["label"], baseline_level=baseline[0]["level"],
                  ecs_missing_count=sum(c["module_scores"]["ECS"] is None for c in pool))
    positives = [c for c in pool if is_correct(c, options)]
    negatives = [c for c in pool if not is_correct(c, options)]
    result["pool_hit"] = int(bool(positives))
    if positives and negatives:
        # Both lists retain full GCS order. Include failed rankings as well as
        # successful rankings; do not cherry-pick records with correct Top-1.
        positive, negative = positives[0], negatives[0]
        result["contribution_deltas"] = {
            m: positive["module_contributions"].get(m, 0.0) - negative["module_contributions"].get(m, 0.0)
            for m in MODULES
        }
        result.update(positive_label=positive["label"], positive_level=positive["level"],
                      negative_label=negative["label"], negative_level=negative["level"],
                      full_margin=positive["gcs"] - negative["gcs"])
    else:
        result["contribution_skip_reason"] = "no_correct_candidate" if not positives else "no_wrong_candidate"
    return result


def contribution_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [r for r in rows if r["contribution_deltas"] is not None]
    n = len(eligible)
    output = {}
    for m in MODULES:
        deltas = [r["contribution_deltas"][m] for r in eligible]
        counts = Counter("positive" if d > EPSILON else "negative" if d < -EPSILON else "neutral" for d in deltas)
        output[m] = {"paired_records": n,
                     **{k: counts[k] for k in ("positive", "negative", "neutral")},
                     **{k + "_ratio": counts[k] / n if n else None for k in ("positive", "negative", "neutral")},
                     "mean_margin_contribution": sum(deltas) / n if n else None,
                     "mean_absolute_margin_contribution": sum(abs(d) for d in deltas) / n if n else None}
    return {"modules": output, "skip_reasons": dict(Counter(r["contribution_skip_reason"] for r in rows if r["contribution_deltas"] is None))}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    elapsed = [(r.get("execution_audit") or {}).get("elapsed_seconds") for r in rows]
    elapsed = [v for v in elapsed if finite(v)]
    def metrics(method: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        size = len(subset)
        return {"records": size, "top1_correct": sum(r[method]["top1"] for r in subset),
                "top1_accuracy": sum(r[method]["top1"] for r in subset) / size if size else None,
                "mrr_full_pool": sum(r[method]["rr"] for r in subset) / size if size else None,
                "mrr_at_5": sum(r[method]["rr5"] for r in subset) / size if size else None,
                "top5_accuracy": sum(r[method]["hit5"] for r in subset) / size if size else None}
    full, baseline = metrics("full", rows), metrics("baseline", rows)
    corrections = sum(r["full"]["top1"] and not r["baseline"]["top1"] for r in rows)
    harms = sum(r["baseline"]["top1"] and not r["full"]["top1"] for r in rows)
    return {"total_records": n, "failed_records": sum(r["status"] != "ok" for r in rows),
            "pool_hit_records": sum(r["pool_hit"] for r in rows),
            "candidate_recall": sum(r["pool_hit"] for r in rows) / n if n else None,
            "full": full, "ecs_rcs_baseline": baseline,
            "conditional_on_pool_hit": {m: metrics(m, [r for r in rows if r["pool_hit"]]) for m in ("full", "baseline")},
            "corrections": corrections, "harms": harms, "net_corrections": corrections - harms,
            "both_correct": sum(r["baseline"]["top1"] and r["full"]["top1"] for r in rows),
            "both_wrong": sum(not r["baseline"]["top1"] and not r["full"]["top1"] for r in rows),
            "delta_mrr": full["mrr_full_pool"] - baseline["mrr_full_pool"] if n else None,
            "contributions": contribution_summary(rows), "retrieval": recall_summary(rows),
            "execution": {"timed_records": len(elapsed),
                          "mean_record_seconds": sum(elapsed) / len(elapsed) if elapsed else None,
                          "note": "Per-record wall time includes request waiting. Measure concurrent run duration separately."}}


def analyze_file(path: Path, gold: dict[str, list[FieldGold]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    latest = {}
    lines = 0
    for line, original in read_jsonl(path):
        lines += 1
        # Accept both compact labels and detailed batch results without retaining
        # raw records, repeated prompts, or every full pipeline result in RAM.
        labeling = original.get("labeling") if isinstance(original.get("labeling"), dict) else original
        record = {key: original.get(key) for key in ("record_id", "table_name", "status", "error")}
        record.update({key: labeling.get(key) for key in ("candidate_pool_audit", "full_candidate_pool")})
        record["candidate_generation_audit"] = labeling.get("candidate_generation_audit") or original.get("candidate_generation_audit")
        record["execution_audit"] = original.get("execution_audit")
        if not str(record.get("record_id") or "").strip():
            raise ValueError(f"Line {line} is missing record_id")
        latest[(normalize_table_name(record["table_name"]), str(record["record_id"]))] = (line, record)
    if not latest:
        raise ValueError("The input contains no records")
    rows = []
    signatures = set()
    retrieval_signatures = set()
    for line, record in latest.values():
        try:
            result = analyze_record(record, gold)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Line {line}, record_id={record['record_id']}: {exc}") from exc
        if "audit" in result:
            signature = {k: v for k, v in result.pop("audit").items() if k != "pool_size"}
            signatures.add(json.dumps(signature, sort_keys=True, ensure_ascii=False))
        if result["retrieval"]:
            retrieval_signatures.add(json.dumps(result["retrieval"]["protocol"], sort_keys=True, ensure_ascii=False))
        rows.append(result)
    if len(signatures) > 1:
        raise ValueError("Input mixes weight configurations or scoring protocols")
    if len(retrieval_signatures) > 1:
        raise ValueError("Input mixes candidate budgets, retrieval switches, or catalog versions")
    summary = summarize(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["table_name"]].append(r)
    summary.update(by_table={t: summarize(rs) for t, rs in sorted(groups.items())},
                   input_lines=lines, unique_records=len(rows), duplicate_lines=lines - len(rows),
                   scoring_audit=json.loads(next(iter(signatures))) if signatures else None,
                   retrieval_protocol=json.loads(next(iter(retrieval_signatures))) if retrieval_signatures else None)
    return summary, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gold", type=Path, default=BASE_DIR / "outputs/excel_table_label_candidates.json")
    parser.add_argument("--extra-gold", nargs=3, action="append", default=[], metavar=("TABLE", "LABEL", "LEVEL"),
                        help="Explicit additional accepted target; repeatable; does not modify gold file")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        gold = read_candidate_gold(args.gold)
        for table, label, level in args.extra_gold:
            table, label, normalized_level = normalize_table_name(table), normalize_path(label), normalize_level(level)
            if not table or not label or normalized_level is None:
                raise ValueError("extra-gold requires a table, classification path, and security level from 1 through 4")
            gold.setdefault(table, []).append(FieldGold(table, "", "", label, normalized_level, None, 0))
        summary, rows = analyze_file(args.input, gold)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    summary["protocol"] = {
        "input": str(args.input.resolve()), "gold": str(args.gold.resolve()),
        "gold_sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(), "extra_gold": args.extra_gold,
        "correctness": "Match any reference path and level for the table. Evaluate manual-review labels using the same rule.",
        "denominator": "Use the latest row per (table_name, record_id). Include failures as zero.",
        "baseline": "Reweight available ECS and RCS scores using cached weights. Break ties with rule score, RAG score, and original order.",
        "full": "Use the stored GCS and complete ranking, including actual HCS penalties, without rerunning the LLM or secondary checks.",
        "contribution": "Contrast actual contributions for the highest-scoring correct and incorrect candidates. Interpret as descriptive contributions.",
        "mrr": "Report full-pool MRR and MRR@5. Missing correct candidates and failed records contribute zero.",
        "recall": "ECS is raw retrieval. RCS_raw is raw rule output. RCS applies rule_top_k and the threshold. UNION is the untruncated deduplicated union. FUSED is the scoring pool.",
    }
    output = args.output_dir or args.input.parent / "full_candidate_analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    record_rows = []
    for r in rows:
        flat = {k: v for k, v in r.items() if k not in {"full", "baseline", "contribution_deltas", "retrieval", "execution_audit"}}
        flat.update({"retrieval_complete": (r["retrieval"] or {}).get("complete"),
                     "elapsed_seconds": (r.get("execution_audit") or {}).get("elapsed_seconds"),
                     "prediction_valid": (r.get("execution_audit") or {}).get("prediction_valid")})
        flat.update({f"{method}_{k}": v for method in ("full", "baseline") for k, v in r[method].items()})
        flat.update({"corrected": bool(r["full"]["top1"] and not r["baseline"]["top1"]),
                     "harmed": bool(r["baseline"]["top1"] and not r["full"]["top1"])})
        flat.update({f"margin_{m}": (r["contribution_deltas"] or {}).get(m) for m in MODULES})
        record_rows.append(flat)
    write_csv(output / "record_comparison.csv", record_rows)
    write_csv(output / "table_comparison.csv", [{
        "table_name": t, "records": s["total_records"],
        "full_top1": s["full"]["top1_accuracy"], "baseline_top1": s["ecs_rcs_baseline"]["top1_accuracy"],
        "full_mrr": s["full"]["mrr_full_pool"], "baseline_mrr": s["ecs_rcs_baseline"]["mrr_full_pool"],
        "corrections": s["corrections"], "harms": s["harms"], "net_corrections": s["net_corrections"],
    } for t, s in summary["by_table"].items()])
    write_csv(output / "module_contributions.csv", [
        {"scope": scope, "module": m, **v}
        for scope, s in [("ALL", summary), *summary["by_table"].items()]
        for m, v in s["contributions"]["modules"].items()
    ])
    write_csv(output / "candidate_recall.csv", [
        {"scope": scope, "stage": name, **v}
        for scope, s in [("ALL", summary), *summary["by_table"].items()]
        for name, v in s["retrieval"]["stages"].items()
    ])
    write_csv(output / "candidate_recall_records.csv", [
        {"table_name": r["table_name"], "record_id": r["record_id"], "status": r["status"],
         "collected": r["retrieval"] is not None,
         **{f"{name}_{key}": value for name, stage in (r["retrieval"] or {}).get("stages", {}).items() for key, value in stage.items()}}
        for r in rows
    ])
    print(json.dumps({k: summary[k] for k in (
        "total_records", "failed_records", "candidate_recall", "full", "ecs_rcs_baseline",
        "corrections", "harms", "net_corrections", "delta_mrr", "contributions", "retrieval",
    )}, ensure_ascii=False, indent=2))
    print(f"Analysis results saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
