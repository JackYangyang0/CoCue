from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from consistency.classification_paths import UNFINISHED_LABELS
from consistency.counterfactual_consistency import CounterfactualConsistency
from consistency.candidate_pool import CatalogCandidateProvider
from consistency.evidence_consistency import RAGEvidenceConsistency
from consistency.history_consistency import HistoryConsistency, HistoryLabelStore, build_history_retriever
from consistency.multiview_consistency import SecuritiesMultiViewConsistency
from consistency.pipeline import (
    CONSISTENCY_MODULE_NAMES,
    DEFAULT_OUTPUT_TOP_K,
    MultiCueConsistencyPipeline,
)
from consistency.rule_consistency import RuleConsistency
from consistency.secondary_review import LLMSecondaryReviewer
from data_sources.mysql_source import MySQLRecord, MySQLSampleSource
from llm.qwen_client import QwenOpenAIClient
from rag.embedding_model import create_embedding_model
from rag.vector_store import RAGVectorStore
from utils.config import load_config


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config" / "llm_conf.yaml"
LABELING_PIPELINE_VERSION = "rag-rule-candidate-fusion-v22-accept080-review060-en"
MODULE_ORDER = ("ECS", "MVCS", "RCS", "HCS", "CCS")
AUXILIARY_DIAGNOSTIC_MODULES = frozenset({"MVCS", "CCS"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch MCC-Label row-level labeling from MySQL")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config YAML path")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild structured RAG index")
    parser.add_argument("--sample-per-table", type=int, help="Override mysql.sample_per_table")
    parser.add_argument("--max-workers", type=int, help="Override mysql.max_workers")
    parser.add_argument("--tables", help="Comma-separated table names to override mysql.tables")
    parser.add_argument("--top-k", type=int, help="Override rag.output_top_k")
    parser.add_argument(
        "--disable-modules",
        default="",
        help="Completely remove modules/recall and fill fusion values with 1: ECS,MVCS,RCS,HCS,CCS",
    )
    parser.add_argument("--output-jsonl", help="Override mysql.output_jsonl")
    parser.add_argument("--output-labels-jsonl", help="Override mysql.output_labels_jsonl")
    parser.add_argument("--output-summary", help="Override mysql.output_summary")
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore existing output and start from scratch instead of resuming",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)
    cfg = load_config(args.config)
    try:
        disabled_modules = parse_disabled_modules(args.disable_modules)
    except ValueError as exc:
        parser.error(str(exc))
    if args.top_k is not None:
        if args.top_k <= 0:
            parser.error("--top-k must be greater than 0")
        cfg.setdefault("rag", {})["output_top_k"] = args.top_k
    output_top_k = int(cfg.get("rag", {}).get("output_top_k", DEFAULT_OUTPUT_TOP_K))
    pipeline_version = build_pipeline_version(
        disabled_modules,
        output_top_k=output_top_k,
    )
    mysql_cfg = dict(cfg.get("mysql", {}))
    apply_cli_overrides(mysql_cfg, args)

    if not mysql_cfg.get("user") or mysql_cfg.get("user") == "your_user":
        raise ValueError("Please set mysql.user in config/llm_conf.yaml before running MySQL batch labeling.")
    if mysql_cfg.get("password") == "your_password":
        raise ValueError("Please set mysql.password in config/llm_conf.yaml before running MySQL batch labeling.")

    source = MySQLSampleSource(mysql_cfg)
    logging.info(
        "Sampling MySQL database=%s host=%s port=%s tables=%d rows_per_table=%d",
        source.database,
        source.host,
        source.port,
        len(source.tables),
        source.sample_per_table,
    )
    records = source.fetch_all()

    output_jsonl = resolve_project_path(mysql_cfg.get("output_jsonl", "outputs/mysql_mcc_labeling_results.jsonl"))
    output_labels_jsonl = resolve_project_path(mysql_cfg.get("output_labels_jsonl", "outputs/mysql_mcc_security_labels.jsonl"))
    output_summary = resolve_project_path(mysql_cfg.get("output_summary", "outputs/mysql_mcc_labeling_summary.json"))
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_labels_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_summary.parent.mkdir(parents=True, exist_ok=True)

    max_workers = max(1, int(mysql_cfg.get("max_workers", 4)))
    had_existing_output = output_jsonl.exists()
    fresh_run = should_start_fresh(
        output_jsonl,
        restart=args.restart,
        pipeline_version=pipeline_version,
    )
    existing_results = {} if fresh_run else load_latest_results(output_jsonl)
    incomplete_label_keys = set() if fresh_run else load_incomplete_label_keys(output_labels_jsonl)
    pending_records, resumed_results = split_records_for_resume(
        records,
        existing_results,
        force_retry_keys=incomplete_label_keys,
    )
    resumed_count = len(resumed_results)
    if fresh_run:
        if had_existing_output:
            archived = archive_stale_output_files(
                output_jsonl,
                output_labels_jsonl,
                pipeline_metadata_path(output_jsonl),
                pipeline_version=pipeline_version,
            )
            logging.info("Archived stale pipeline outputs: %s", archived)
        # Create the new-version files before marking the sidecar current.
        output_jsonl.write_text("", encoding="utf-8")
        output_labels_jsonl.write_text("", encoding="utf-8")
        write_pipeline_metadata(output_jsonl, pipeline_version=pipeline_version)
    if args.restart:
        logging.info("Restart requested; existing output will be overwritten")
    elif fresh_run and had_existing_output:
        logging.info("Labeling pipeline version changed; existing output will be overwritten")
    else:
        logging.info(
            "Resume scan: existing_results=%d incomplete_labels=%d resumed_success=%d pending=%d",
            len(existing_results),
            len(incomplete_label_keys),
            resumed_count,
            len(pending_records),
        )

    latest_results = dict(existing_results)
    success_count = resumed_count
    error_count = 0
    table_counter: Counter[str] = Counter()
    for result in resumed_results:
        table_counter[result.get("table_name", "unknown")] += 1

    if pending_records:
        logging.info("Building MCC-Label pipeline")
        pipeline = build_pipeline(
            cfg,
            rebuild_index=args.rebuild_index,
            disabled_modules=disabled_modules,
        )
        file_mode = "w" if fresh_run else "a"
        if file_mode == "a":
            ensure_trailing_newline(output_jsonl)
            ensure_trailing_newline(output_labels_jsonl)
        logging.info(
            "Start labeling total=%d resumed=%d pending=%d max_workers=%d",
            len(records),
            resumed_count,
            len(pending_records),
            max_workers,
        )
        with output_jsonl.open(file_mode, encoding="utf-8", newline="\n") as writer, output_labels_jsonl.open(
            file_mode, encoding="utf-8", newline="\n"
        ) as label_writer:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(label_one_record, pipeline, record) for record in pending_records]
                for done_count, future in enumerate(as_completed(futures), 1):
                    result = future.result()
                    writer.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
                    writer.flush()
                    label_writer.write(json.dumps(to_label_line(result), ensure_ascii=False, default=str) + "\n")
                    label_writer.flush()
                    latest_results[result_recovery_id(result)] = result
                    table_counter[result.get("table_name", "unknown")] += 1
                    if result.get("status") == "ok":
                        success_count += 1
                    else:
                        error_count += 1
                    completed_count = resumed_count + done_count
                    if done_count % 10 == 0 or done_count == len(pending_records):
                        logging.info(
                            "Progress %d/%d resumed=%d success=%d error=%d",
                            completed_count,
                            len(records),
                            resumed_count,
                            success_count,
                            error_count,
                        )
    else:
        logging.info("All %d current records already completed successfully; no LLM calls needed", len(records))

    current_results = collect_current_results(records, latest_results)
    rewrite_label_snapshot(output_labels_jsonl, current_results)
    success_count = sum(result.get("status") == "ok" for result in current_results)
    error_count = len(current_results) - success_count
    table_counter = Counter(result.get("table_name", "unknown") for result in current_results)

    summary = {
        "source": "mysql",
        "host": source.host,
        "port": source.port,
        "database": source.database,
        "tables": source.tables,
        "sample_per_table": source.sample_per_table,
        "max_workers": max_workers,
        "pipeline_version": pipeline_version,
        "disabled_modules": sorted(disabled_modules),
        "active_score_modules": sorted(CONSISTENCY_MODULE_NAMES - disabled_modules),
        "candidate_generation": {"rag": "ECS" not in disabled_modules, "rule": "RCS" not in disabled_modules, "no_ecs_empty_rule_fallback": "no_candidates"},
        "ablation_mode": "full_module_removal_neutral_one",
        "output_top_k": output_top_k,
        "total_records": len(records),
        "resumed_count": resumed_count,
        "processed_count": len(pending_records),
        "success_count": success_count,
        "error_count": error_count,
        "per_table_written": dict(sorted(table_counter.items())),
        "output_jsonl": str(output_jsonl),
        "output_labels_jsonl": str(output_labels_jsonl),
        "output_summary": str(output_summary),
    }
    output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_pipeline(
    cfg: dict[str, Any],
    rebuild_index: bool = False,
    disabled_modules: set[str] | None = None,
) -> MultiCueConsistencyPipeline:
    disabled = {str(name).upper() for name in (disabled_modules or set())}
    unknown_modules = disabled - CONSISTENCY_MODULE_NAMES
    if unknown_modules:
        raise ValueError(f"Unknown consistency modules: {sorted(unknown_modules)}")
    rag_cfg = cfg["rag"]
    classification_jsonl = resolve_project_path(rag_cfg.get("classification_jsonl", "data/classification_rag.jsonl"))
    if not classification_jsonl.exists():
        raise FileNotFoundError(f"Structured classification catalog not found: {classification_jsonl}")
    modules = []
    candidate_provider = None
    compact_scoring_client = None
    if "ECS" not in disabled:
        emb_cfg = cfg["embedding"]
        embedding_model = create_embedding_model(emb_cfg)
        vector_store = RAGVectorStore(resolve_project_path(rag_cfg.get("index_dir", "data/rag_index")))
        if rebuild_index or not vector_store.is_built_from_jsonl(classification_jsonl):
            vector_store.build_from_jsonl(jsonl_path=classification_jsonl, embedding_model=embedding_model,
                                         batch_size=int(emb_cfg.get("batch_size", 8)))
        else:
            vector_store.load()
        modules.append(RAGEvidenceConsistency(
            vector_store=vector_store, embedding_model=embedding_model,
            llm_client=QwenOpenAIClient(cfg["qwen_local"]),
            top_k=int(rag_cfg.get("top_k", 6)),
            rule_top_k=int(rag_cfg.get("rule_top_k", 3)),
            candidate_pool_size=int(rag_cfg.get("candidate_pool_size", 8)),
            rule_min_score=float(rag_cfg.get("rule_min_score", 4.0)),
            rule_enabled="RCS" not in disabled,
            system_prompt_path=resolve_project_path(rag_cfg.get("system_prompt_path", "prompts/rag_evidence_system_prompt.txt")),
            user_prompt_path=resolve_project_path(rag_cfg.get("user_prompt_path", "prompts/rag_evidence_user_prompt.txt")),
            output_schema_path=resolve_project_path(rag_cfg.get("output_schema_path", "prompts/rag_evidence_output_schema.txt")),
            classification_jsonl_path=classification_jsonl,
        ))
    else:
        candidate_provider = CatalogCandidateProvider(
            classification_jsonl, rule_enabled="RCS" not in disabled,
            rule_top_k=int(rag_cfg.get("rule_top_k", 3)),
            rule_min_score=float(rag_cfg.get("rule_min_score", 4.0)),
            pool_size=int(rag_cfg.get("candidate_pool_size", 8)),
        )
    if {"MVCS", "CCS"} - disabled:
        compact_cfg = build_compact_scoring_config(cfg["qwen_local"])
        if candidate_provider is not None:
            max_candidates = min(candidate_provider.rule_top_k, candidate_provider.pool_size) if candidate_provider.rule_runner is not None else 0
        else:
            max_candidates = max(int(rag_cfg.get("top_k", 6)), int(rag_cfg.get("candidate_pool_size", 8)))
        compact_cfg["max_tokens"] = max(compact_cfg["max_tokens"], 128 + 40 * max_candidates)
        compact_scoring_client = QwenOpenAIClient(compact_cfg)
    if "MVCS" not in disabled:
        modules.append(SecuritiesMultiViewConsistency(llm_client=compact_scoring_client, classification_jsonl_path=classification_jsonl))
    if "RCS" not in disabled:
        modules.append(RuleConsistency(classification_jsonl_path=classification_jsonl))
    if "HCS" not in disabled:
        history_cfg = cfg.get("history", {})
        history_path = history_cfg.get("history_file")
        history_store = HistoryLabelStore(
            history_path=resolve_project_path(history_path) if history_path else None,
            retriever=build_history_retriever(
                method=history_cfg.get("similarity_method", "tfidf"),
                bert_model_name=history_cfg.get("bert_model_name"),
            ),
        )
        modules.append(
            HistoryConsistency(
                history_store=history_store,
                top_k=int(history_cfg.get("top_k", 5)),
                min_retrieval_score=float(history_cfg.get("min_retrieval_score", 0.05)),
                exclude_current_table=bool(history_cfg.get("exclude_current_table", True)),
            )
        )
    if "CCS" not in disabled:
        modules.append(CounterfactualConsistency(llm_client=compact_scoring_client, classification_jsonl_path=classification_jsonl))
    reranking_cfg = cfg.get("auxiliary_reranking", {})
    return MultiCueConsistencyPipeline(
        modules=modules,
        weights=cfg.get("consistency_weights"),
        output_top_k=int(rag_cfg.get("output_top_k", 5)),
        disabled_modules=disabled,
        candidate_provider=candidate_provider,
        hcs_tie_margin=float(reranking_cfg.get("hcs_tie_margin", 0.03)),
        hcs_max_adjustment=float(reranking_cfg.get("hcs_max_adjustment", 0.02)),
        secondary_reviewer=LLMSecondaryReviewer(config=cfg.get("qwen_local", {})),
    )


def build_compact_scoring_config(qwen_cfg: dict[str, Any]) -> dict[str, Any]:
    compact_cfg = dict(qwen_cfg)
    compact_cfg["max_tokens"] = int(qwen_cfg.get("consistency_max_tokens", 1024))
    compact_cfg["disable_thinking"] = bool(qwen_cfg.get("consistency_disable_thinking", True))
    return compact_cfg


def label_one_record(pipeline: MultiCueConsistencyPipeline, record: MySQLRecord) -> dict[str, Any]:
    recovery_id = record_recovery_id(record)
    started = perf_counter()
    try:
        labeling = pipeline.run(
            record.data_description,
            metadata={
                "record_id": record.record_id,
                "table_name": record.table_name,
                "table_comment": record.table_comment,
                "field_comments": record.field_comments,
                "raw": record.raw,
                "input_granularity": "record",
            },
        )
        label = extract_security_label(labeling)
        return {
            "status": "ok",
            "record_id": record.record_id,
            "recovery_id": recovery_id,
            "table_name": record.table_name,
            "table_comment": record.table_comment,
            "field_comments": record.field_comments,
            "raw": record.raw,
            "security_label": label,
            "execution_audit": {
                "pipeline_version": LABELING_PIPELINE_VERSION,
                "elapsed_seconds": perf_counter() - started,
                "prediction_valid": label.get("label") not in UNFINISHED_LABELS | {None}
                and label.get("level") in {1, 2, 3, 4},
            },
            "labeling": labeling,
        }
    except Exception as exc:
        logging.exception("Failed to label record_id=%s table=%s", record.record_id, record.table_name)
        return {
            "status": "error",
            "record_id": record.record_id,
            "recovery_id": recovery_id,
            "table_name": record.table_name,
            "table_comment": record.table_comment,
            "field_comments": record.field_comments,
            "raw": record.raw,
            "security_label": {"status": "error", "label": "incomplete", "reason": f"{type(exc).__name__}: {exc}"},
            "candidate_generation_audit": getattr(exc, "candidate_generation_audit", None),
            "execution_audit": {"pipeline_version": LABELING_PIPELINE_VERSION,
                                "elapsed_seconds": perf_counter() - started, "prediction_valid": False},
            "error": f"{type(exc).__name__}: {exc}",
        }


def extract_security_label(labeling: dict[str, Any]) -> dict[str, Any]:
    topk_summary = select_output_topk(labeling.get("topk_summary", []))
    if topk_summary:
        rank1 = topk_summary[0]
        return {
            "label": rank1.get("label", "unknown"),
            "level": rank1.get("level", 0),
            "level_name": rank1.get("level_name", ""),
            "source": "MCC_rank1_candidate",
            "gcs": rank1.get("gcs", labeling.get("GCS", {}).get("score")),
            "decision": rank1.get("decision", labeling.get("final_decision", {}).get("action")),
        }

    # The single-pass compatibility flow has no MCC Top-k ranking.  Only this
    # legacy path may use an RCS lock as the exported label.
    rcs = find_consistency_result(labeling, "RCS")
    locked_label = rcs.get("details", {}).get("locked_label") if rcs else None
    candidate = labeling.get("candidate_label", {})
    classification = candidate.get("classification", {}) if isinstance(candidate, dict) else {}
    grading = candidate.get("grading", {}) if isinstance(candidate, dict) else {}
    if locked_label:
        return {
            "label": locked_label.get("classification_path", "unknown"),
            "level": locked_label.get("level", grading.get("level", 0)),
            "level_name": locked_label.get("level_name", ""),
            "source": "RCS_rule_based_locked_label",
            "gcs": labeling.get("GCS", {}).get("score"),
            "decision": labeling.get("final_decision", {}).get("action"),
        }
    return {
        "label": "-".join(
            str(classification.get(key, ""))
            for key in ["business_level_1", "business_level_2", "data_level_1", "data_level_2", "data_level_3"]
            if classification.get(key)
        ) or "unknown",
        "level": grading.get("level", 0),
        "level_name": grading.get("importance", ""),
        "source": "LLM_MCC_candidate_label",
        "gcs": labeling.get("GCS", {}).get("score"),
        "decision": labeling.get("final_decision", {}).get("action"),
    }


def find_consistency_result(labeling: dict[str, Any], name: str) -> dict[str, Any]:
    for item in labeling.get("consistency_results", []):
        if item.get("name") == name:
            return item
    return {}


def apply_cli_overrides(mysql_cfg: dict[str, Any], args: argparse.Namespace) -> None:
    if args.sample_per_table is not None:
        mysql_cfg["sample_per_table"] = args.sample_per_table
    if args.max_workers is not None:
        mysql_cfg["max_workers"] = args.max_workers
    if args.tables:
        mysql_cfg["tables"] = [item.strip() for item in args.tables.split(",") if item.strip()]
    if args.output_jsonl:
        mysql_cfg["output_jsonl"] = args.output_jsonl
    if args.output_labels_jsonl:
        mysql_cfg["output_labels_jsonl"] = args.output_labels_jsonl
    if args.output_summary:
        mysql_cfg["output_summary"] = args.output_summary


def parse_disabled_modules(value: str | None) -> set[str]:
    disabled = {
        item.strip().upper()
        for item in str(value or "").split(",")
        if item.strip()
    }
    unknown = disabled - CONSISTENCY_MODULE_NAMES
    if unknown:
        valid = ",".join(MODULE_ORDER)
        raise ValueError(f"Unknown disabled modules {sorted(unknown)}; valid modules: {valid}")
    return disabled


def build_pipeline_version(
    disabled_modules: set[str] | None = None,
    output_top_k: int = DEFAULT_OUTPUT_TOP_K,
) -> str:
    disabled = {str(name).upper() for name in (disabled_modules or set())}
    version = LABELING_PIPELINE_VERSION
    if disabled:
        suffix = "-".join(name.lower() for name in MODULE_ORDER if name in disabled)
        version = f"{version}-without-{suffix}"
    if output_top_k != DEFAULT_OUTPUT_TOP_K:
        version = f"{version}-top{output_top_k}"
    return version


def to_label_line(result: dict[str, Any]) -> dict[str, Any]:
    label = result.get("security_label", {})
    labeling = result.get("labeling", {}) if isinstance(result.get("labeling"), dict) else {}
    topk_summary = select_output_topk(labeling.get("topk_summary", []))
    if topk_summary:
        label = extract_security_label(labeling)
    return {
        "record_id": result.get("record_id"),
        "recovery_id": result_recovery_id(result),
        "table_name": result.get("table_name"),
        "status": result.get("status"),
        "security_label": label.get("label"),
        "security_level": label.get("level"),
        "level_name": label.get("level_name"),
        "label_source": label.get("source"),
        "gcs": label.get("gcs"),
        "decision": label.get("decision"),
        "topk_summary": topk_summary,
        "candidate_pool_audit": labeling.get("candidate_pool_audit"),
        "full_candidate_pool": labeling.get("full_candidate_pool"),
        "candidate_generation_audit": labeling.get("candidate_generation_audit") or result.get("candidate_generation_audit"),
        "execution_audit": result.get("execution_audit"),
        "ranking_policy": labeling.get("ranking_policy"),
        "module_diagnostics": extract_module_diagnostics(labeling),
        "secondary_review": labeling.get("secondary_review"),
        "error": result.get("error"),
    }


def extract_module_diagnostics(labeling: dict[str, Any]) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for item in labeling.get("consistency_results", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        if name == "HCS":
            diagnostics[name] = {
                "score": item.get("score"),
                **{key: details.get(key) for key in (
                    "available", "evidence_available", "defaulted", "reason",
                    "retrieved_count", "excluded_current_table", "deviation", "ablated",
                )},
            }
        batch = details.get("batch_diagnostics")
        if name in AUXILIARY_DIAGNOSTIC_MODULES and isinstance(batch, dict):
            diagnostics[name] = {
                "available": details.get("available", True),
                "reason": details.get("reason"),
                "batch_diagnostics": batch,
            }
    return diagnostics


def select_output_topk(raw_summary: Any, top_k: int = DEFAULT_OUTPUT_TOP_K) -> list[dict[str, Any]]:
    """Export the highest GCS candidates, ignoring stale source/rank overrides."""

    if not isinstance(raw_summary, list):
        return []
    candidates = [dict(item) for item in raw_summary if isinstance(item, dict)]
    candidates.sort(
        key=lambda item: float(item.get("gcs") if item.get("gcs") is not None else float("-inf")),
        reverse=True,
    )
    selected = candidates[:top_k]
    for rank, item in enumerate(selected, 1):
        item["mcc_rank"] = rank
        item["gcs_rank"] = rank
    return selected


def load_latest_results(path: Path) -> dict[str, dict[str, Any]]:
    """Load an append-only JSONL result log; the latest valid row wins."""

    if not path.exists():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as reader:
        for line_number, line in enumerate(reader, 1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning("Resume: ignoring invalid JSONL line %d in %s: %s", line_number, path, exc)
                continue
            if not isinstance(result, dict):
                logging.warning("Resume: ignoring non-object JSONL line %d in %s", line_number, path)
                continue
            latest[result_recovery_id(result)] = result
    return latest


def split_records_for_resume(
    records: list[MySQLRecord],
    existing_results: dict[str, dict[str, Any]],
    force_retry_keys: set[tuple[str, str]] | None = None,
) -> tuple[list[MySQLRecord], list[dict[str, Any]]]:
    force_retry_keys = force_retry_keys or set()
    pending = []
    resumed = []
    for record in records:
        existing = existing_results.get(record_recovery_id(record))
        record_key = record_label_key(record)
        if record_key not in force_retry_keys and is_completed_result(existing):
            resumed.append(existing)
        else:
            pending.append(record)
    return pending, resumed


def load_incomplete_label_keys(path: Path) -> set[tuple[str, str]]:
    """Read the compact label JSONL and return records that still need labeling."""

    if not path.exists():
        return set()
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as reader:
        for line_number, line in enumerate(reader, 1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                logging.warning("Resume: ignoring invalid label JSONL line %d in %s: %s", line_number, path, exc)
                continue
            if not isinstance(result, dict):
                logging.warning("Resume: ignoring non-object label JSONL line %d in %s", line_number, path)
                continue
            key = result_label_key(result)
            if all(key):
                latest[key] = result
    return {key for key, result in latest.items() if is_incomplete_label_result(result)}


def is_completed_result(result: dict[str, Any] | None) -> bool:
    """Only structurally complete successful results are safe to skip on resume."""

    if not isinstance(result, dict) or result.get("status") != "ok" or result.get("error"):
        return False
    security_label = result.get("security_label")
    labeling = result.get("labeling")
    if not isinstance(security_label, dict) or not isinstance(labeling, dict) or not labeling:
        return False
    label = str(security_label.get("label") or "").strip()
    return label not in UNFINISHED_LABELS and security_label.get("status") != "error"


def is_incomplete_label_result(result: dict[str, Any]) -> bool:
    status = str(result.get("status") or "").strip().lower()
    security_label = str(result.get("security_label") or "").strip()
    return status != "ok" or security_label in UNFINISHED_LABELS or bool(result.get("error"))


def record_label_key(record: MySQLRecord) -> tuple[str, str]:
    return str(record.table_name), str(record.record_id)


def result_label_key(result: dict[str, Any]) -> tuple[str, str]:
    return str(result.get("table_name") or ""), str(result.get("record_id") or "")


def collect_current_results(
    records: list[MySQLRecord],
    latest_results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        latest_results[record_recovery_id(record)]
        for record in records
        if record_recovery_id(record) in latest_results
    ]


def record_recovery_id(record: MySQLRecord) -> str:
    return build_recovery_id(record.table_name, record.raw, record.record_id)


def result_recovery_id(result: dict[str, Any]) -> str:
    stored = result.get("recovery_id")
    if stored:
        return str(stored)
    return build_recovery_id(
        str(result.get("table_name") or "unknown"),
        result.get("raw") if isinstance(result.get("raw"), dict) else {},
        str(result.get("record_id") or "unknown"),
    )


def build_recovery_id(table_name: str, raw: dict[str, Any], record_id: str) -> str:
    """Build the original stable row key without coupling it to code versions."""

    masked_record = raw.get("masked_record") if isinstance(raw, dict) else None
    if isinstance(masked_record, dict) and masked_record:
        payload = json.dumps(masked_record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(f"{table_name}\n{payload}".encode("utf-8")).hexdigest()
        return f"sha256:{digest}"
    return f"legacy:{table_name}:{record_id}"


def pipeline_metadata_path(output_jsonl: Path) -> Path:
    return output_jsonl.with_name(f"{output_jsonl.name}.meta.json")


def archive_stale_output_files(
    *paths: Path,
    pipeline_version: str = LABELING_PIPELINE_VERSION,
) -> list[str]:
    """Move stale-version outputs aside so a new run never destroys them."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archived: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        backup = path.with_name(f"{path.stem}.before_{pipeline_version}_{timestamp}{path.suffix}")
        path.replace(backup)
        archived.append(str(backup))
    return archived


def load_pipeline_version(output_jsonl: Path) -> str | None:
    metadata_path = pipeline_metadata_path(output_jsonl)
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    version = metadata.get("pipeline_version") if isinstance(metadata, dict) else None
    return str(version) if version else None


def should_start_fresh(
    output_jsonl: Path,
    restart: bool = False,
    pipeline_version: str = LABELING_PIPELINE_VERSION,
) -> bool:
    if restart or not output_jsonl.exists():
        return True
    return load_pipeline_version(output_jsonl) != pipeline_version


def write_pipeline_metadata(
    output_jsonl: Path,
    pipeline_version: str = LABELING_PIPELINE_VERSION,
) -> None:
    metadata_path = pipeline_metadata_path(output_jsonl)
    temporary_path = metadata_path.with_name(f"{metadata_path.name}.tmp")
    temporary_path.write_text(
        json.dumps({"pipeline_version": pipeline_version}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(metadata_path)


def ensure_trailing_newline(path: Path) -> None:
    """Keep a truncated final JSON fragment separate from newly appended rows."""

    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, 2)
        if stream.read(1) != b"\n":
            stream.seek(0, 2)
            stream.write(b"\n")


def rewrite_label_snapshot(path: Path, results: list[dict[str, Any]]) -> None:
    """Atomically compact the label JSONL to one latest row per current record."""

    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as writer:
        for result in results:
            writer.write(json.dumps(to_label_line(result), ensure_ascii=False, default=str) + "\n")
        writer.flush()
    temporary_path.replace(path)


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


if __name__ == "__main__":
    main()
