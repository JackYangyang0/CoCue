"""Align the archived baseline key set with the archived MCC key set.

The four archived baseline files (simple_rule_based, rule_based, rag,
llm_direct) share an identical 13,131-record key set. The archived MCC merge
chain retained 13,120 of these keys. This script records the 11 excluded keys
with their archived status, then recomputes every paper metric on the aligned
13,120-key intersection so that all methods are scored on identical records.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_paper_metrics import (  # noqa: E402
    baseline_predictions,
    first_relevant_rank,
    load_targets,
    normalize_label,
    normalize_level,
)

BASELINE_FILES = {
    "simple_rule_based": "outputs/baseline_simple_rule_based.json",
    "rule_based": "outputs/baseline_rule_based.json",
    "rag": "outputs/baseline_rag.json",
    "llm_direct": "outputs/baseline_llm_direct.json",
}
MCC_FILE = "outputs/mysql_mcc_security_labels_merged.jsonl"
MCC_WITHOUT_HCS_FILE = "outputs/mysql_mcc_security_labels_without_hcs.jsonl"
ORIGINAL_MCC_FILE = "outputs/mysql_mcc_security_labels.jsonl"


def load_jsonl_keys(path: Path) -> dict[tuple[str, str], dict]:
    records: dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (str(record.get("table_name") or "").lower(), str(record.get("record_id") or ""))
            records[key] = record
    return records


def load_baseline(path: Path) -> dict[tuple[str, str], dict]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return {
        (str(record.get("table_name") or "").lower(), str(record.get("record_id") or "")): record
        for record in payload.get("results", [])
    }


def mcc_predictions(record: dict) -> list[tuple[str, int | None]]:
    return [
        (normalize_label(item.get("label")), normalize_level(item.get("level")))
        for item in record.get("topk_summary") or []
        if isinstance(item, dict)
    ]


def evaluate(keys, records, pred_fn, seed=20260915, samples=10000) -> dict:
    top_hits: Counter = Counter()
    reciprocal_ranks: list[float] = []
    ndcg_values: list[float] = []
    rank_distribution: Counter = Counter()
    per_table_hits: dict[str, list[int]] = defaultdict(list)
    completed = 0
    for key in sorted(keys):
        predictions = pred_fn(records[key])
        gold = target_lookup[key[0]]
        completed += int(bool(predictions) and predictions[0][0] not in {"", "unknown", "\u672a\u77e5"})
        rank = first_relevant_rank(predictions, gold)
        rank_distribution[str(rank or 0)] += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        for cutoff in (1, 3, 5):
            top_hits[str(cutoff)] += int(rank is not None and rank <= cutoff)
        per_table_hits[key[0]].append(int(rank == 1))
        dcg = sum(
            1.0 / math.log2(index + 1)
            for index, prediction in enumerate(predictions[:5], start=1)
            if prediction in gold
        )
        ideal_relevant = min(len(gold), 5)
        ideal_dcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_relevant + 1))
        ndcg_values.append(dcg / ideal_dcg if ideal_dcg else 0.0)
    total = len(keys)
    table_scores = [sum(values) / len(values) for values in per_table_hits.values()]
    rng = random.Random(seed)
    distribution = sorted(
        sum(rng.choice(table_scores) for _ in table_scores) / len(table_scores)
        for _ in range(samples)
    )
    lower = distribution[int(0.025 * samples)]
    upper = distribution[min(samples - 1, int(0.975 * samples))]
    return {
        "records": total,
        "tables": len(per_table_hits),
        "completion_rate": completed / total,
        "top1": 100 * top_hits["1"] / total,
        "top3": 100 * top_hits["3"] / total,
        "top5": 100 * top_hits["5"] / total,
        "mrr_at_5": 100 * sum(reciprocal_ranks) / total,
        "ndcg_at_5": 100 * sum(ndcg_values) / total,
        "macro_top1": 100 * sum(table_scores) / len(table_scores),
        "macro_top1_cluster_bootstrap_95ci": [100 * lower, 100 * upper],
        "first_relevant_rank_distribution": dict(sorted(rank_distribution.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, default=Path("outputs/excel_table_label_candidates.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/paper_metrics_aligned.json"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/alignment_manifest.json"))
    args = parser.parse_args()

    global target_lookup
    target_lookup = load_targets(args.targets)

    baselines = {name: load_baseline(Path(path)) for name, path in BASELINE_FILES.items()}
    mcc = load_jsonl_keys(Path(MCC_FILE))
    mcc_without_hcs = load_jsonl_keys(Path(MCC_WITHOUT_HCS_FILE))
    original = load_jsonl_keys(Path(ORIGINAL_MCC_FILE))

    baseline_key_sets = [set(records) for records in baselines.values()]
    assert all(keys == baseline_key_sets[0] for keys in baseline_key_sets), (
        "archived baseline key sets are expected to be identical"
    )
    baseline_keys = baseline_key_sets[0]
    excluded_keys = sorted(baseline_keys - set(mcc))
    manifest = {
        "alignment": {
            "baseline_unique_keys": len(baseline_keys),
            "mcc_unique_keys": len(mcc),
            "aligned_common_keys": len(baseline_keys & set(mcc)),
            "excluded_keys": [
                {
                    "table_name": table,
                    "record_id": record_id,
                    "archived_status": original.get((table, record_id), {}).get("status", "absent_from_original_run"),
                    "archived_error": original.get((table, record_id), {}).get("error"),
                }
                for table, record_id in excluded_keys
            ],
            "note": (
                "11 keys present in every baseline file are absent from the archived MCC output: "
                "10 bd_agency_option_trade records that failed with connection errors and were never "
                "successfully retried, and 1 bd_agency_client record lost during a later merge step. "
                "All methods are scored on the aligned 13,120-key intersection."
            ),
        }
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    common_keys = set(mcc)
    for records in baselines.values():
        common_keys &= set(records)
    common_keys = {key for key in common_keys if key[0] in target_lookup}
    without_hcs_keys = common_keys & set(mcc_without_hcs)

    results = {
        "simple_rule_based": evaluate(common_keys, baselines["simple_rule_based"], lambda r: baseline_predictions("simple_rule_based", r)),
        "rule_based": evaluate(common_keys, baselines["rule_based"], lambda r: baseline_predictions("rule_based", r)),
        "rag": evaluate(common_keys, baselines["rag"], lambda r: baseline_predictions("rag", r)),
        "mcc": evaluate(common_keys, mcc, mcc_predictions),
        "mcc_without_hcs": evaluate(without_hcs_keys, mcc_without_hcs, mcc_predictions),
        "llm_direct": evaluate(common_keys, baselines["llm_direct"], lambda r: baseline_predictions("llm_direct", r)),
    }

    flips: Counter = Counter()
    for key in common_keys:
        gold = target_lookup[key[0]]
        rag_rank = first_relevant_rank(baseline_predictions("rag", baselines["rag"][key]), gold)
        mcc_rank = first_relevant_rank(mcc_predictions(mcc[key]), gold)
        flips["rag_wrong_mcc_correct"] += int(rag_rank != 1 and mcc_rank == 1)
        flips["rag_correct_mcc_wrong"] += int(rag_rank == 1 and mcc_rank != 1)

    payload = {
        "protocol": {
            "record_intersection": len(common_keys),
            "table_count": 14,
            "excluded_keys": len(excluded_keys),
            "excluded_note": manifest["alignment"]["note"],
            "unfinished_records_count_as_incorrect": True,
            "bootstrap_unit": "table",
            "bootstrap_samples": 10000,
            "seed": 20260915,
        },
        "methods": results,
        "reranking_flips": dict(flips),
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, metrics in results.items():
        print(
            f"{name}: top1={metrics['top1']:.2f} top3={metrics['top3']:.2f} "
            f"mrr={metrics['mrr_at_5']:.2f} macro={metrics['macro_top1']:.2f}"
        )
    print("flips:", dict(flips))


if __name__ == "__main__":
    main()
