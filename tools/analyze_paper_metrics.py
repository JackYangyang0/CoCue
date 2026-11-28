"""Compute paper-facing ranking, coverage, and review-routing metrics.

The table is the resampling unit because records from the same database table
share a schema and are not independent observations.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from consistency.classification_paths import canonical_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, default=Path("outputs/excel_table_label_candidates.json"))
    parser.add_argument("--mcc", type=Path, default=Path("outputs/mysql_mcc_security_labels_merged.jsonl"))
    parser.add_argument("--rag", type=Path, default=Path("outputs/baseline_rag.json"))
    parser.add_argument("--rule", type=Path, default=Path("outputs/baseline_rule_based.json"))
    parser.add_argument("--simple-rule", type=Path, default=Path("outputs/baseline_simple_rule_based.json"))
    parser.add_argument("--llm-direct", type=Path, default=Path("outputs/baseline_llm_direct.json"))
    parser.add_argument(
        "--mcc-provenance",
        choices=("contaminated", "without-hcs", "clean"),
        default="contaminated",
        help="Validity status of the supplied MCC file.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def normalize_label(value: Any) -> str:
    return canonical_path(value)


def normalize_level(value: Any) -> int | None:
    try:
        level = int(value)
    except (TypeError, ValueError):
        return None
    return level if 1 <= level <= 4 else None


def load_targets(path: Path) -> dict[str, set[tuple[str, int | None]]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return {
        str(table).strip().lower(): {
            (normalize_label(item.get("label")), normalize_level(item.get("security_level")))
            for item in candidates
            if isinstance(item, dict)
        }
        for table, candidates in payload.items()
    }


def load_mcc(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (str(record.get("table_name") or "").lower(), str(record.get("record_id") or ""))
            records[key] = record
    return records


def load_baseline(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return {
        (str(record.get("table_name") or "").lower(), str(record.get("record_id") or "")): record
        for record in payload.get("results", [])
    }


def mcc_predictions(record: Mapping[str, Any]) -> list[tuple[str, int | None]]:
    if str(record.get("status") or "").lower() != "ok":
        return []
    candidates = sorted(
        (item for item in record.get("topk_summary", []) if isinstance(item, dict)),
        key=lambda item: int(item.get("mcc_rank") or 999),
    )
    return [(normalize_label(item.get("label")), normalize_level(item.get("level"))) for item in candidates]


def baseline_predictions(name: str, record: Mapping[str, Any]) -> list[tuple[str, int | None]]:
    result = record.get("baseline_result", {})
    if result.get("error"):
        return []
    if name in {"rag", "llm_direct"}:
        candidates = result.get("prediction", {}).get("top_k", [])
        return [
            (normalize_label(item.get("classification_path")), normalize_level(item.get("security_level")))
            for item in candidates
            if isinstance(item, dict)
        ]
    candidates = result.get("raw_output", {}).get("topk_summary", [])
    return [
        (normalize_label(item.get("classification_path")), normalize_level(item.get("level")))
        for item in candidates
        if isinstance(item, dict)
    ]


def first_relevant_rank(
    predictions: Iterable[tuple[str, int | None]],
    targets: set[tuple[str, int | None]],
    cutoff: int = 5,
) -> int | None:
    for rank, prediction in enumerate(predictions, start=1):
        if rank > cutoff:
            break
        if prediction in targets:
            return rank
    return None


def cluster_bootstrap_interval(
    table_scores: list[float],
    samples: int,
    seed: int,
) -> list[float]:
    rng = random.Random(seed)
    distribution = sorted(
        sum(rng.choice(table_scores) for _ in table_scores) / len(table_scores)
        for _ in range(samples)
    )
    lower = distribution[int(0.025 * samples)]
    upper = distribution[min(samples - 1, int(0.975 * samples))]
    return [lower, upper]


def evaluate_method(
    keys: set[tuple[str, str]],
    targets: Mapping[str, set[tuple[str, int | None]]],
    records: Mapping[tuple[str, str], Mapping[str, Any]],
    prediction_fn,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    top_hits = Counter()
    reciprocal_ranks: list[float] = []
    ndcg_values: list[float] = []
    rank_distribution = Counter()
    per_table_hits: dict[str, list[int]] = defaultdict(list)
    completed = 0

    for table, record_id in sorted(keys):
        predictions = prediction_fn(records[(table, record_id)])
        completed += int(bool(predictions) and predictions[0][0] not in {"", "unknown", "incomplete", "\u672a\u77e5", "\u672a\u5b8c\u6210"})
        gold = targets[table]
        rank = first_relevant_rank(predictions, gold)
        rank_distribution[str(rank or 0)] += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        for cutoff in (1, 3, 5):
            top_hits[str(cutoff)] += int(rank is not None and rank <= cutoff)
        per_table_hits[table].append(int(rank == 1))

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
    return {
        "records": total,
        "tables": len(per_table_hits),
        "completion_rate": completed / total,
        "top1": top_hits["1"] / total,
        "top3": top_hits["3"] / total,
        "top5": top_hits["5"] / total,
        "mrr_at_5": sum(reciprocal_ranks) / total,
        "ndcg_at_5": sum(ndcg_values) / total,
        "macro_top1": sum(table_scores) / len(table_scores),
        "macro_top1_cluster_bootstrap_95ci": cluster_bootstrap_interval(
            table_scores, bootstrap_samples, seed
        ),
        "first_relevant_rank_distribution": dict(sorted(rank_distribution.items())),
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    targets = load_targets(args.targets)
    mcc = load_mcc(args.mcc)
    baselines = {
        "rag": load_baseline(args.rag),
        "rule_based": load_baseline(args.rule),
        "simple_rule_based": load_baseline(args.simple_rule),
        "llm_direct": load_baseline(args.llm_direct),
    }
    common_keys = set(mcc)
    for records in baselines.values():
        common_keys &= set(records)
    common_keys = {key for key in common_keys if key[0] in targets}

    methods = {
        "simple_rule_based": evaluate_method(
            common_keys, targets, baselines["simple_rule_based"],
            lambda record: baseline_predictions("simple_rule_based", record),
            args.bootstrap_samples, args.seed,
        ),
        "rule_based": evaluate_method(
            common_keys, targets, baselines["rule_based"],
            lambda record: baseline_predictions("rule_based", record),
            args.bootstrap_samples, args.seed,
        ),
        "rag": evaluate_method(
            common_keys, targets, baselines["rag"],
            lambda record: baseline_predictions("rag", record),
            args.bootstrap_samples, args.seed,
        ),
        "mcc": evaluate_method(
            common_keys, targets, mcc, mcc_predictions,
            args.bootstrap_samples, args.seed,
        ),
        "llm_direct": evaluate_method(
            common_keys, targets, baselines["llm_direct"],
            lambda record: baseline_predictions("llm_direct", record),
            args.bootstrap_samples, args.seed,
        ),
    }

    flips = Counter()
    decisions: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    target_size_strata: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for key in common_keys:
        table = key[0]
        gold = targets[table]
        rag_rank = first_relevant_rank(baseline_predictions("rag", baselines["rag"][key]), gold)
        mcc_rank = first_relevant_rank(mcc_predictions(mcc[key]), gold)
        flips["rag_wrong_mcc_correct"] += int(rag_rank != 1 and mcc_rank == 1)
        flips["rag_correct_mcc_wrong"] += int(rag_rank == 1 and mcc_rank != 1)

        decision = str(mcc[key].get("decision") or "missing")
        decisions[decision][0] += int(mcc_rank == 1)
        decisions[decision][1] += 1
        target_size_strata[len(gold)][0] += int(mcc_rank == 1)
        target_size_strata[len(gold)][1] += 1

    provenance_notes = {
        "contaminated": "The supplied MCC file contains history-derived target leakage; its MCC metrics are diagnostic only.",
        "without-hcs": "The supplied MCC file was reranked offline with HCS excluded; metrics apply only to retained archived candidates and available non-HCS scores.",
        "clean": "The supplied MCC file is declared table-isolated by the caller; provenance must still be verified from its experiment manifest.",
    }
    return {
        "protocol": {
            "record_intersection": len(common_keys),
            "table_count": len({key[0] for key in common_keys}),
            "unfinished_records_count_as_incorrect": True,
            "bootstrap_unit": "table",
            "bootstrap_samples": args.bootstrap_samples,
            "seed": args.seed,
            "mcc_provenance": args.mcc_provenance,
            "provenance_note": provenance_notes[args.mcc_provenance],
        },
        "methods": methods,
        "reranking_flips": dict(flips),
        "mcc_review_routing": {
            name: {
                "records": count,
                "coverage": count / len(common_keys),
                "top1_correct": correct,
                "top1_precision": correct / count if count else None,
            }
            for name, (correct, count) in sorted(decisions.items())
        },
        "mcc_target_set_size_strata": {
            str(size): {
                "records": count,
                "top1_correct": correct,
                "top1_accuracy": correct / count if count else None,
            }
            for size, (correct, count) in sorted(target_size_strata.items())
        },
        "llm_direct_valid_output_count": int(
            methods["llm_direct"]["completion_rate"] * len(common_keys)
        ),
    }


def main() -> None:
    args = parse_args()
    result = analyze(args)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
