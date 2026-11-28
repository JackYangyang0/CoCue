from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from run_mysql_batch import MODULE_ORDER, parse_disabled_modules


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config" / "llm_conf.yaml"
DEFAULT_OUTPUT_ROOT = BASE_DIR / "outputs" / "ablations"
BASELINE_METHODS = (
    "llm_direct",
    "rag",
    "rule_based",
    "simple_rule_based",
    "llm_rag",
    "self_consistency",
)


@dataclass(frozen=True)
class Experiment:
    name: str
    method: str
    disabled_modules: frozenset[str] = frozenset()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MCC ablations or labeling baselines with isolated outputs",
    )
    parser.add_argument(
        "--method",
        default="mcc",
        choices=("mcc", *BASELINE_METHODS),
        help="Experiment method; mcc enables consistency-module ablation",
    )
    ablation_group = parser.add_mutually_exclusive_group()
    ablation_group.add_argument(
        "--ablate",
        default="",
        help="Completely remove MCC modules including their candidate recall; fill fusion scores with 1: ECS,MVCS,RCS,HCS,CCS",
    )
    ablation_group.add_argument(
        "--all-single-ablation",
        action="store_true",
        help="Run full MCC and five leave-one-module-out experiments",
    )
    parser.add_argument("--name", help="Custom name for one experiment")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config YAML path")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Experiment output root")
    parser.add_argument("--tables", help="Comma-separated MySQL tables")
    parser.add_argument("--sample-per-table", type=int, help="Rows sampled per MySQL table")
    parser.add_argument("--max-workers", type=int, help="Concurrent worker count")
    parser.add_argument("--top-k", type=int, default=5, help="Number of final candidates")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild the RAG index")
    parser.add_argument("--restart", action="store_true", help="Archive prior outputs and rerun")
    parser.add_argument("--verbose", action="store_true", help="Enable detailed logs")
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--query", help="Single query; supported by baseline methods")
    input_group.add_argument("--input-jsonl", help="Input JSONL; supported by baseline methods")
    input_group.add_argument(
        "--from-postgres",
        action="store_true",
        help="Use PostgreSQL; supported by baseline methods",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue the all-single suite after an experiment fails",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.top_k <= 0:
        parser.error("--top-k must be greater than 0")
    if args.sample_per_table is not None and args.sample_per_table <= 0:
        parser.error("--sample-per-table must be greater than 0")
    if args.max_workers is not None and args.max_workers <= 0:
        parser.error("--max-workers must be greater than 0")
    if args.method != "mcc" and (args.ablate or args.all_single_ablation):
        parser.error("--ablate and --all-single-ablation are only valid with --method mcc")
    if args.method == "mcc" and (args.query or args.input_jsonl or args.from_postgres):
        parser.error("MCC ablation currently uses MySQL; query/file/PostgreSQL inputs are baseline-only")
    if args.all_single_ablation and args.name:
        parser.error("--name cannot be used with --all-single-ablation")
    if args.name:
        validate_experiment_name(args.name, parser)
    try:
        args.disabled_modules = parse_disabled_modules(args.ablate)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def validate_experiment_name(name: str, parser: argparse.ArgumentParser) -> None:
    if name in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        parser.error("--name may contain only letters, numbers, dot, underscore, and hyphen")


def build_experiments(args: argparse.Namespace) -> list[Experiment]:
    if args.method != "mcc":
        return [Experiment(name=args.name or f"baseline_{args.method}", method=args.method)]
    if args.all_single_ablation:
        experiments = [Experiment(name="mcc_full", method="mcc")]
        experiments.extend(
            Experiment(
                name=f"mcc_without_{module.lower()}",
                method="mcc",
                disabled_modules=frozenset({module}),
            )
            for module in MODULE_ORDER
        )
        return experiments
    disabled = frozenset(args.disabled_modules)
    default_name = (
        "mcc_full"
        if not disabled
        else "mcc_without_" + "_".join(module.lower() for module in MODULE_ORDER if module in disabled)
    )
    return [Experiment(name=args.name or default_name, method="mcc", disabled_modules=disabled)]


def build_command(
    experiment: Experiment,
    args: argparse.Namespace,
    experiment_dir: Path,
) -> list[str]:
    if experiment.method == "mcc":
        command = [
            sys.executable,
            str(BASE_DIR / "run_mysql_batch.py"),
            "--config",
            str(Path(args.config).resolve()),
            "--top-k",
            str(args.top_k),
            "--output-jsonl",
            str(experiment_dir / "mysql_mcc_labeling_results.jsonl"),
            "--output-labels-jsonl",
            str(experiment_dir / "mysql_mcc_security_labels.jsonl"),
            "--output-summary",
            str(experiment_dir / "mysql_mcc_labeling_summary.json"),
        ]
        if experiment.disabled_modules:
            command.extend(
                [
                    "--disable-modules",
                    ",".join(module for module in MODULE_ORDER if module in experiment.disabled_modules),
                ]
            )
    else:
        command = [
            sys.executable,
            str(BASE_DIR / "baseline" / "run_baseline.py"),
            "--baseline",
            experiment.method,
            "--config",
            str(Path(args.config).resolve()),
            "--top-k",
            str(args.top_k),
            "--output",
            str(experiment_dir / f"baseline_{experiment.method}.json"),
        ]
        if args.query:
            command.extend(["--query", args.query])
        elif args.input_jsonl:
            command.extend(["--input-jsonl", str(Path(args.input_jsonl).resolve())])
        elif args.from_postgres:
            command.append("--from-postgres")

    append_common_options(command, args)
    return command


def append_common_options(command: list[str], args: argparse.Namespace) -> None:
    if args.tables:
        command.extend(["--tables", args.tables])
    if args.sample_per_table is not None:
        command.extend(["--sample-per-table", str(args.sample_per_table)])
    if args.max_workers is not None:
        command.extend(["--max-workers", str(args.max_workers)])
    if args.rebuild_index:
        command.append("--rebuild-index")
    if args.restart:
        command.append("--restart")
    if args.verbose:
        command.append("--verbose")


def run_experiment(experiment: Experiment, args: argparse.Namespace) -> int:
    output_root = Path(args.output_root).resolve()
    experiment_dir = output_root / experiment.name
    command = build_command(experiment, args, experiment_dir)
    plan = {
        "name": experiment.name,
        "method": experiment.method,
        "disabled_modules": sorted(experiment.disabled_modules),
        "ablation_mode": "full_module_removal_neutral_one" if experiment.method == "mcc" else None,
        "output_dir": str(experiment_dir),
        "command": command,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.dry_run:
        print(f"DRY RUN: {shlex.join(command)}")
        return 0

    experiment_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = experiment_dir / "experiment.json"
    manifest = {
        **plan,
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
    }
    write_manifest(manifest_path, manifest)
    completed = subprocess.run(command, cwd=BASE_DIR, check=False)
    manifest["status"] = "completed" if completed.returncode == 0 else "failed"
    manifest["return_code"] = completed.returncode
    manifest["finished_at"] = datetime.now().astimezone().isoformat()
    write_manifest(manifest_path, manifest)
    return completed.returncode


def write_manifest(path: Path, value: dict) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    experiments = build_experiments(args)
    failed = []
    for experiment in experiments:
        return_code = run_experiment(experiment, args)
        if return_code != 0:
            failed.append(experiment.name)
            if not args.continue_on_error:
                break
    if failed:
        print(json.dumps({"status": "failed", "experiments": failed}, ensure_ascii=False))
        return 1
    print(json.dumps({"status": "completed", "experiments": [item.name for item in experiments]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
