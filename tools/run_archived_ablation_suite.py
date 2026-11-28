"""Run fixed-pool leave-one-cue-out ablations on archived MCC candidates.

This suite performs no database, retrieval, or LLM calls.  Each variant keeps
the same archived records and candidate pool, excludes one cue from GCS, and
renormalizes the weights of the remaining scores that are available for each
candidate.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    from .analyze_paper_metrics import (
        evaluate_method,
        first_relevant_rank,
        load_mcc,
        load_targets,
        mcc_predictions,
    )
    from .recompute_archived_without_hcs import ALL_WEIGHTS, rerank_record
except ImportError:
    from analyze_paper_metrics import (
        evaluate_method,
        first_relevant_rank,
        load_mcc,
        load_targets,
        mcc_predictions,
    )
    from recompute_archived_without_hcs import ALL_WEIGHTS, rerank_record


MODULES = ("ECS", "MVCS", "RCS", "HCS", "CCS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all archived leave-one-cue-out MCC ranking ablations."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/mysql_mcc_security_labels_merged.jsonl"),
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path("outputs/excel_table_label_candidates.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/offline_ablation_suite"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260918)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records


def record_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(record.get("table_name") or "").strip().lower(),
        str(record.get("record_id") or ""),
    )


def table_breakdown(
    keys: Iterable[tuple[str, str]],
    targets: Mapping[str, set[tuple[str, int | None]]],
    records: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    accumulators: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "records": 0,
            "completed": 0,
            "top1_correct": 0,
            "top3_correct": 0,
            "top5_correct": 0,
            "reciprocal_rank_sum": 0.0,
        }
    )
    for key in sorted(keys):
        table = key[0]
        predictions = mcc_predictions(records[key])
        rank = first_relevant_rank(predictions, targets[table])
        item = accumulators[table]
        item["records"] += 1
        item["completed"] += int(bool(predictions))
        item["top1_correct"] += int(rank == 1)
        item["top3_correct"] += int(rank is not None and rank <= 3)
        item["top5_correct"] += int(rank is not None and rank <= 5)
        item["reciprocal_rank_sum"] += 1.0 / rank if rank else 0.0

    result: dict[str, dict[str, Any]] = {}
    for table, item in sorted(accumulators.items()):
        total = item["records"]
        result[table] = {
            **item,
            "completion_rate": item["completed"] / total,
            "top1": item["top1_correct"] / total,
            "top3": item["top3_correct"] / total,
            "top5": item["top5_correct"] / total,
            "mrr_at_5": item["reciprocal_rank_sum"] / total,
        }
    return result


def write_variant(
    archived_records: list[dict[str, Any]],
    module: str,
    output_path: Path,
    top_k: int,
) -> dict[str, int]:
    audit: Counter[str] = Counter()
    excluded = frozenset({module})
    with output_path.open("w", encoding="utf-8") as writer:
        for record in archived_records:
            reranked, record_audit = rerank_record(
                record,
                top_k=top_k,
                excluded_modules=excluded,
            )
            audit.update(record_audit)
            writer.write(json.dumps(reranked, ensure_ascii=False) + "\n")
    return dict(sorted(audit.items()))


def render_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Archived MCC Offline Ablation Results",
        "",
        "All variants use the same archived record keys and retained candidate pool. ",
        "The ablated cue is excluded from both the GCS numerator and denominator; ",
        "remaining available cue weights are renormalized per candidate.",
        "",
        "| Variant | Top-1 | Top-3 | Top-5 | MRR@5 | NDCG@5 | Macro Top-1 | Δ Top-1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    full_top1 = summary["full_mcc"]["metrics"]["top1"]
    rows = [("Full MCC", summary["full_mcc"])] + [
        (f"w/o {module}", summary["ablations"][module]) for module in MODULES
    ]
    for name, result in rows:
        metrics = result["metrics"]
        delta = metrics["top1"] - full_top1
        lines.append(
            f"| {name} | {metrics['top1']:.2%} | {metrics['top3']:.2%} | "
            f"{metrics['top5']:.2%} | {metrics['mrr_at_5']:.2%} | "
            f"{metrics['ndcg_at_5']:.2%} | {metrics['macro_top1']:.2%} | "
            f"{delta:+.2%} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "These are fixed-pool offline ranking ablations, not fresh end-to-end runs. ",
            "They do not regenerate missing module scores or candidates. Full MCC retains ",
            "the archived HCS provenance and is included only as the numerical reference.",
            "",
            f"Targets: `{summary['protocol']['targets']}`",
            "",
        ]
    )
    return "\n".join(lines)


def create_figure(summary: Mapping[str, Any], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = ["Full"] + [f"w/o {module}" for module in MODULES]
    values = [summary["full_mcc"]["metrics"]["top1"] * 100] + [
        summary["ablations"][module]["metrics"]["top1"] * 100
        for module in MODULES
    ]
    colors = ["#178A8A"] + ["#E8894A"] * len(MODULES)
    figure, axis = plt.subplots(figsize=(9.5, 5.2))
    bars = axis.bar(labels, values, color=colors)
    axis.set_ylabel("Top-1 accuracy (%)")
    axis.set_ylim(max(0.0, min(values) - 5.0), 101.0)
    axis.set_title("Fixed-pool archived MCC leave-one-cue-out ablations")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    archived_records = load_jsonl(args.input)
    archived_keys = [record_key(record) for record in archived_records]
    if len(archived_keys) != len(set(archived_keys)):
        raise ValueError("Input contains duplicate (table_name, record_id) keys")

    targets = load_targets(args.targets)
    full_records = load_mcc(args.input)
    common_keys = {key for key in full_records if key[0] in targets}
    full_metrics = evaluate_method(
        common_keys,
        targets,
        full_records,
        mcc_predictions,
        args.bootstrap_samples,
        args.seed,
    )
    summary: dict[str, Any] = {
        "protocol": {
            "input": str(args.input),
            "targets": str(args.targets),
            "records": len(common_keys),
            "tables": len({key[0] for key in common_keys}),
            "top_k": args.top_k,
            "bootstrap_unit": "table",
            "bootstrap_samples": args.bootstrap_samples,
            "seed": args.seed,
            "base_weights": ALL_WEIGHTS,
            "ablation_rule": (
                "Exclude the selected cue and renormalize the remaining available "
                "cue weights independently for every retained candidate."
            ),
        },
        "full_mcc": {
            "metrics": full_metrics,
            "per_table": table_breakdown(common_keys, targets, full_records),
        },
        "ablations": {},
    }

    for module in MODULES:
        variant_path = args.output_dir / f"mcc_without_{module.lower()}.jsonl"
        audit_counts = write_variant(
            archived_records, module, variant_path, args.top_k
        )
        variant_records = load_mcc(variant_path)
        variant_keys = common_keys & set(variant_records)
        if variant_keys != common_keys:
            raise ValueError(f"{module} ablation changed the evaluation key set")
        metrics = evaluate_method(
            variant_keys,
            targets,
            variant_records,
            mcc_predictions,
            args.bootstrap_samples,
            args.seed,
        )
        per_table = table_breakdown(
            variant_keys, targets, variant_records
        )
        variant_audit = {
            "excluded_module": module,
            "input": str(args.input),
            "output": str(variant_path),
            "records": len(variant_keys),
            "candidate_audit": audit_counts,
            "limitations": [
                "Fixed archived candidate pool; candidate generation is not rerun.",
                "Missing scores in non-ablated cues are not regenerated.",
                "Full MCC history provenance remains unsuitable for a causal HCS claim.",
            ],
        }
        (args.output_dir / f"mcc_without_{module.lower()}.audit.json").write_text(
            json.dumps(variant_audit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["ablations"][module] = {
            "output": str(variant_path),
            "metrics": metrics,
            "per_table": per_table,
            "candidate_audit": audit_counts,
        }

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = render_markdown(summary)
    (args.output_dir / "analysis-report.md").write_text(
        report + "\n", encoding="utf-8"
    )
    (args.output_dir / "stats-appendix.md").write_text(
        "# Statistical Appendix\n\n"
        "The table is the bootstrap cluster. Metrics are deterministic for the archived "
        "candidate pool; no seed-level model runs are available, so no paired model-run "
        "significance test is claimed. The JSON summary contains per-table results and "
        "table-cluster bootstrap intervals.\n",
        encoding="utf-8",
    )
    figure_path = figures_dir / "figure-01-top1-ablation.png"
    create_figure(summary, figure_path)
    (args.output_dir / "figure-catalog.md").write_text(
        "# Figure Catalog\n\n"
        "## figure-01-top1-ablation.png\n\n"
        "- Purpose: compare fixed-pool Top-1 accuracy after excluding each cue.\n"
        "- Data source: summary.json generated from the five reranked JSONL files.\n"
        "- Notice: differences describe archived ranking sensitivity, not fresh-run causal effects.\n",
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
