from __future__ import annotations

# ruff: noqa: E402 -- this script supports direct execution from the baseline directory.

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from baseline.llm_direct import LLMDirectBaselineRunner
from baseline.llm_rag import LLMRAGBaselineRunner
from baseline.rag import RAGBaselineRunner
from baseline.rule_based import RuleBasedBaselineRunner
from baseline.simple_rule_based import SimpleRuleBasedBaselineRunner
from baseline.self_consistency import SelfConsistencyBaselineRunner
from consistency.evidence_consistency import RAGEvidenceConsistency
from data_sources.mysql_source import MySQLRecord, MySQLSampleSource
from data_sources.postgres_source import PostgresClassifySource
from llm.qwen_client import QwenOpenAIClient
from rag.embedding_model import create_embedding_model
from rag.vector_store import RAGVectorStore
from utils.config import load_config


DEFAULT_CONFIG = BASE_DIR / "config" / "llm_conf.yaml"
BASELINE_RECOVERY_VERSION = "baseline-stream-resume-v1"


class MySQLRecordSource(Protocol):
    host: str
    port: int
    database: str
    tables: list[str]
    sample_per_table: int
    sampling_strategy: str

    def fetch_all(self) -> list[MySQLRecord]: ...


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run labeling baselines")
    parser.add_argument(
        "--baseline",
        required=True,
        choices=[
            "llm_direct",
            "llm_rag",
            "rag",
            "simple_rule_based",
            "rule_based",
            "self_consistency",
        ],
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config YAML path")
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--query", help="Single data description instead of the default MySQL source")
    input_group.add_argument("--input-jsonl", help="Read records from a JSONL file instead of the default MySQL source")
    input_group.add_argument(
        "--from-postgres",
        action="store_true",
        help="Read records from PostgreSQL instead of the default MySQL source",
    )
    parser.add_argument("--sample-per-table", type=int, help="Override mysql.sample_per_table")
    parser.add_argument("--tables", help="Comma-separated MySQL tables overriding mysql.tables")
    parser.add_argument("--max-workers", type=int, help="Override Baseline concurrent worker count")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild the vector index for RAG baselines")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-k candidates for LLM Direct, RAG, or rule-based baselines",
    )
    parser.add_argument(
        "--classification-jsonl",
        help="Override the classification catalog for catalog-based baselines, including LLM Direct",
    )
    parser.add_argument(
        "--level-mapping-json",
        help="Override the security-level mapping for catalog-based baselines (ignored by LLM Direct)",
    )
    parser.add_argument("--output", help="Output JSON path")
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Archive existing Baseline output and ignore saved progress",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)
    cfg = load_config(args.config)
    output_path = Path(args.output) if args.output else BASE_DIR / "outputs" / f"baseline_{args.baseline}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    runner = build_runner(
        args.baseline,
        cfg,
        rebuild_index=args.rebuild_index,
        top_k=args.top_k,
        classification_jsonl=args.classification_jsonl,
        level_mapping_json=args.level_mapping_json,
    )

    if args.input_jsonl:
        records = load_input_jsonl(Path(args.input_jsonl))
        result = {
            "baseline": args.baseline,
            "source": "jsonl",
            "input_jsonl": str(Path(args.input_jsonl).resolve()),
            "record_count": len(records),
            "results": [run_input_record(runner, record) for record in records],
        }
    elif args.query:
        result = runner.run(args.query)
    elif args.from_postgres:
        source = PostgresClassifySource(cfg.get("postgres", {}))
        records = source.fetch()
        result = {
            "baseline": args.baseline,
            "source": "postgres",
            "table": source.table,
            "record_count": len(records),
            "results": [
                {
                    "record_id": record.record_id,
                    "raw": record.raw,
                    "baseline_result": runner.run(
                        record.data_description,
                        metadata={"record_id": record.record_id, "raw": record.raw},
                    ),
                }
                for record in records
            ],
        }
    else:
        mysql_cfg = dict(cfg.get("mysql", {}))
        apply_mysql_overrides(mysql_cfg, args.sample_per_table, args.tables)
        validate_mysql_config(mysql_cfg)
        source = MySQLSampleSource(mysql_cfg)
        result = build_mysql_result(
            runner,
            source,
            output_path=output_path,
            restart=args.restart,
            max_workers=resolve_baseline_max_workers(cfg, args.baseline, args.max_workers),
        )

    write_json_atomic(output_path, result)
    if isinstance(result, dict) and isinstance(result.get("results"), list):
        print(
            json.dumps(
                {
                    "baseline": result.get("baseline"),
                    "source": result.get("source"),
                    "record_count": result.get("record_count"),
                    "resumed_count": result.get("resumed_count", 0),
                    "processed_count": result.get("processed_count", result.get("record_count")),
                    "success_count": result.get("success_count"),
                    "error_count": result.get("error_count"),
                    "max_workers": result.get("max_workers"),
                    "progress_output": result.get("progress_output"),
                    "output": str(output_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    logging.info("Saved baseline result to %s", output_path)


def build_runner(
    baseline: str,
    cfg: dict[str, Any],
    rebuild_index: bool = False,
    top_k: int = 5,
    classification_jsonl: str | None = None,
    level_mapping_json: str | None = None,
):
    if baseline == "llm_direct":
        direct_cfg = dict(cfg["qwen_local"])
        direct_cfg["max_tokens"] = int(direct_cfg.get("direct_max_tokens", 1024))
        catalog_path = classification_jsonl or cfg.get("rag", {}).get(
            "classification_jsonl", "data/classification_rag.jsonl"
        )
        return LLMDirectBaselineRunner(
            llm_client=QwenOpenAIClient(direct_cfg),
            classification_jsonl_path=resolve_project_path(catalog_path),
            top_k=top_k,
        )
    if baseline == "rag":
        embedding_model, vector_store, _ = build_rag_resources(
            cfg,
            rebuild_index=rebuild_index,
            classification_jsonl=classification_jsonl,
        )
        return RAGBaselineRunner(
            vector_store=vector_store,
            embedding_model=embedding_model,
            top_k=top_k,
        )
    if baseline == "rule_based":
        rule_path = classification_jsonl or cfg.get("rag", {}).get(
            "classification_jsonl", "data/classification_rag.jsonl"
        )
        return RuleBasedBaselineRunner(
            classification_jsonl_path=resolve_project_path(rule_path),
            top_k=top_k,
        )
    if baseline == "simple_rule_based":
        rule_path = classification_jsonl or cfg.get("rag", {}).get(
            "classification_jsonl", "data/classification_rag.jsonl"
        )
        return SimpleRuleBasedBaselineRunner(
            classification_jsonl_path=resolve_project_path(rule_path),
            top_k=top_k,
        )
    if baseline == "self_consistency":
        sc_cfg = cfg.get("baseline", {}).get("self_consistency", {})
        return SelfConsistencyBaselineRunner(
            qwen_config=cfg["qwen_local"],
            n=int(sc_cfg.get("n", 5)),
            temperature=float(sc_cfg.get("temperature", 0.7)),
            classification_jsonl_path=resolve_project_path(
                classification_jsonl or cfg.get("rag", {}).get(
                    "classification_jsonl", "data/classification_rag.jsonl"
                )
            ),
            top_k=top_k,
        )
    if baseline == "llm_rag":
        return LLMRAGBaselineRunner(ecs_module=build_ecs_module(
            cfg, rebuild_index=rebuild_index, top_k=top_k,
            classification_jsonl=classification_jsonl,
        ))
    raise ValueError(f"Unsupported baseline: {baseline}")


def load_input_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Baseline input JSONL not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as reader:
        for line_number, line in enumerate(reader, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(value)
    return records


def run_input_record(runner, record: dict[str, Any]) -> dict[str, Any]:
    data_description = record.get("data_description")
    if not data_description:
        data_description = json.dumps(record.get("raw", record), ensure_ascii=False, default=str)
    metadata = {
        "record_id": record.get("record_id"),
        "table_name": record.get("table_name"),
        "table_comment": record.get("table_comment", ""),
        "field_comments": record.get("field_comments", {}),
        "raw": record.get("raw", {}),
        "input_granularity": "record",
    }
    return {
        "record_id": record.get("record_id"),
        "table_name": record.get("table_name"),
        "baseline_result": runner.run(str(data_description), metadata=metadata),
    }


def build_mysql_result(
    runner,
    source: MySQLRecordSource,
    output_path: Path | None = None,
    restart: bool = False,
    max_workers: int = 1,
) -> dict[str, Any]:
    max_workers = max(1, int(max_workers))
    fetch_started = time.monotonic()
    logging.info(
        "Baseline %s: loading MySQL records from %d table(s)",
        runner.name,
        len(source.tables),
    )
    records = source.fetch_all()
    logging.info(
        "Baseline %s: loaded %d MySQL records in %.1fs; starting labeling",
        runner.name,
        len(records),
        time.monotonic() - fetch_started,
    )
    progress_path = baseline_progress_path(output_path) if output_path else None
    if restart and output_path:
        archived = archive_baseline_outputs(output_path, progress_path)
        if archived:
            logging.info("Baseline restart: archived existing outputs: %s", archived)

    latest_results = (
        {}
        if restart or output_path is None
        else load_baseline_results(output_path, progress_path, runner)
    )
    resumed_results: dict[str, dict[str, Any]] = {}
    pending_records: list[MySQLRecord] = []
    for record in records:
        recovery_id = baseline_record_recovery_id(runner, record)
        existing = latest_results.get(recovery_id)
        if is_completed_baseline_result(existing):
            resumed_results[recovery_id] = existing
        else:
            pending_records.append(record)

    logging.info(
        "Baseline %s resume scan: existing=%d resumed_success=%d pending=%d",
        runner.name,
        len(latest_results),
        len(resumed_results),
        len(pending_records),
    )

    total = len(records)
    if progress_path:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        ensure_trailing_newline(progress_path)

    progress_writer = progress_path.open("a", encoding="utf-8", newline="\n") if progress_path else None
    try:
        logging.info(
            "Baseline %s: starting %d pending record(s) with max_workers=%d",
            runner.name,
            len(pending_records),
            max_workers,
        )
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    run_mysql_record_safely,
                    runner,
                    record,
                    baseline_record_recovery_id(runner, record),
                    len(resumed_results) + input_index,
                    total,
                ): record
                for input_index, record in enumerate(pending_records, 1)
            }
            for completed_index, future in enumerate(as_completed(futures), 1):
                record = futures[future]
                result = future.result()
                recovery_id = baseline_record_recovery_id(runner, record)
                latest_results[recovery_id] = result
                if progress_writer:
                    append_baseline_progress(progress_writer, result)
                logging.info(
                    "Baseline %s progress: %d/%d saved status=%s record_id=%s",
                    runner.name,
                    len(resumed_results) + completed_index,
                    total,
                    result.get("status"),
                    record.record_id,
                )
    finally:
        if progress_writer:
            progress_writer.close()

    results = [
        latest_results[baseline_record_recovery_id(runner, record)]
        for record in records
        if baseline_record_recovery_id(runner, record) in latest_results
    ]
    success_count = sum(is_completed_baseline_result(item) for item in results)
    error_count = len(results) - success_count
    for item in results:
        if "execution_audit" not in item:
            item["execution_audit"] = {
                **baseline_prediction_audit(item.get("baseline_result"), None),
                "reconstructed_from_saved_prediction": True,
            }
    return {
        "baseline": runner.name,
        "source": "mysql",
        "host": source.host,
        "port": source.port,
        "database": source.database,
        "tables": source.tables,
        "sample_per_table": source.sample_per_table,
        "sampling_strategy": source.sampling_strategy,
        "record_count": len(records),
        "resumed_count": len(resumed_results),
        "processed_count": len(pending_records),
        "max_workers": max_workers,
        "success_count": success_count,
        "error_count": error_count,
        "prediction_available_count": sum(item["execution_audit"]["prediction_available"] for item in results),
        "classification_available_count": sum(item["execution_audit"]["classification_available"] for item in results),
        "security_level_available_count": sum(item["execution_audit"]["security_level_available"] for item in results),
        "progress_output": str(progress_path) if progress_path else None,
        "results": results,
    }


def run_mysql_record(runner, record: MySQLRecord) -> dict[str, Any]:
    return {
        "record_id": record.record_id,
        "table_name": record.table_name,
        "baseline_result": runner.run(
            record.data_description,
            metadata={
                "record_id": record.record_id,
                "table_name": record.table_name,
                "table_comment": record.table_comment,
                "field_comments": record.field_comments,
                "raw": record.raw,
                "input_granularity": "record",
            },
        ),
    }


def baseline_prediction_audit(result: Any, elapsed_seconds: float | None) -> dict[str, Any]:
    """Transport success must not masquerade as usable classification output."""
    prediction = result.get("prediction", {}) if isinstance(result, dict) else {}
    prediction = prediction if isinstance(prediction, dict) else {}
    classification = prediction.get("classification", {})
    if isinstance(classification, dict):
        path = classification.get("classification_path") or "-".join(
            str(classification.get(k) or "") for k in (
                "business_level_1", "business_level_2", "data_level_1", "data_level_2", "data_level_3")
            if classification.get(k))
    else:
        path = str(classification or "")
    path = str(path or "").strip()
    grading = prediction.get("grading", {})
    level = grading.get("level") if isinstance(grading, dict) else None
    classification_available = bool(path and path.lower() not in {"unknown", "none", "null"}
                                    and not any(x in path for x in ("unknown", "incomplete", "\u672a\u77e5", "\u672a\u5b8c\u6210")))
    level_available = not isinstance(level, bool) and str(level) in {"1", "2", "3", "4"}
    return {"schema_version": 1, "elapsed_seconds": elapsed_seconds,
            "classification_available": classification_available, "security_level_available": level_available,
            "prediction_available": classification_available and level_available,
            "note": "Availability requires a known label and level. Accuracy is measured separately."}


def run_mysql_record_safely(
    runner,
    record: MySQLRecord,
    recovery_id: str,
    progress_position: int | None = None,
    progress_total: int | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    logging.info(
        "Baseline %s worker start: %s/%s record_id=%s table=%s",
        runner.name,
        progress_position if progress_position is not None else "?",
        progress_total if progress_total is not None else "?",
        record.record_id,
        record.table_name,
    )
    try:
        result = run_mysql_record(runner, record)
        result.update({"status": "ok", "recovery_id": recovery_id, "error": None})
        result["execution_audit"] = baseline_prediction_audit(result.get("baseline_result"), time.monotonic() - started)
        logging.info(
            "Baseline %s worker completed: record_id=%s in %.1fs",
            runner.name,
            record.record_id,
            time.monotonic() - started,
        )
        return result
    except Exception as exc:
        logging.exception(
            "Baseline %s failed record_id=%s table=%s",
            runner.name,
            record.record_id,
            record.table_name,
        )
        return {
            "status": "error",
            "recovery_id": recovery_id,
            "record_id": record.record_id,
            "table_name": record.table_name,
            "raw": record.raw,
            "baseline_result": None,
            "execution_audit": baseline_prediction_audit(None, time.monotonic() - started),
            "error": f"{type(exc).__name__}: {exc}",
        }


def baseline_progress_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.progress.jsonl")


def baseline_record_recovery_id(runner, record: MySQLRecord) -> str:
    raw = record.raw if isinstance(record.raw, dict) else {}
    masked_record = raw.get("masked_record") if isinstance(raw.get("masked_record"), dict) else raw
    if masked_record:
        payload = json.dumps(
            masked_record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        identity = f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
    else:
        identity = f"legacy:{record.record_id}"
    top_k = getattr(runner, "top_k", None)
    runner_name = runner.name
    runner_version = getattr(runner, "recovery_version", None)
    if runner_version:
        runner_name = f"{runner_name}:{runner_version}"
    digest = hashlib.sha256(
        f"{BASELINE_RECOVERY_VERSION}\n{runner_name}\n{top_k}\n{record.table_name}\n{identity}".encode("utf-8")
    ).hexdigest()
    return f"sha256:{BASELINE_RECOVERY_VERSION}:{digest}"


def baseline_result_recovery_id(runner, result: dict[str, Any]) -> str:
    stored = result.get("recovery_id")
    if stored:
        return str(stored)
    if getattr(runner, "recovery_version", None):
        return (
            f"legacy-unversioned:{runner.name}:"
            f"{result.get('table_name', 'unknown')}:{result.get('record_id', 'unknown')}"
        )
    baseline_result = result.get("baseline_result")
    metadata = baseline_result.get("metadata", {}) if isinstance(baseline_result, dict) else {}
    raw = result.get("raw") if isinstance(result.get("raw"), dict) else metadata.get("raw", {})
    record = MySQLRecord(
        record_id=str(result.get("record_id") or metadata.get("record_id") or "unknown"),
        table_name=str(result.get("table_name") or metadata.get("table_name") or "unknown"),
        data_description="",
        raw=raw if isinstance(raw, dict) else {},
    )
    return baseline_record_recovery_id(runner, record)


def is_completed_baseline_result(result: dict[str, Any] | None) -> bool:
    if not isinstance(result, dict) or result.get("error"):
        return False
    if result.get("status") not in {None, "ok"}:
        return False
    return isinstance(result.get("baseline_result"), dict)


def load_baseline_results(
    output_path: Path,
    progress_path: Path | None,
    runner,
) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        try:
            snapshot = json.loads(output_path.read_text(encoding="utf-8"))
            if isinstance(snapshot, dict) and snapshot.get("baseline") == runner.name:
                for result in snapshot.get("results", []):
                    if isinstance(result, dict):
                        latest[baseline_result_recovery_id(runner, result)] = result
        except (json.JSONDecodeError, OSError) as exc:
            logging.warning("Baseline resume: ignoring unreadable snapshot %s: %s", output_path, exc)
    if progress_path and progress_path.exists():
        with progress_path.open(encoding="utf-8") as reader:
            for line_number, line in enumerate(reader, 1):
                if not line.strip():
                    continue
                try:
                    result = json.loads(line)
                except json.JSONDecodeError as exc:
                    logging.warning(
                        "Baseline resume: ignoring invalid progress line %d in %s: %s",
                        line_number,
                        progress_path,
                        exc,
                    )
                    continue
                if isinstance(result, dict):
                    latest[baseline_result_recovery_id(runner, result)] = result
    return latest


def append_baseline_progress(writer, result: dict[str, Any]) -> None:
    writer.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
    writer.flush()
    os.fsync(writer.fileno())


def ensure_trailing_newline(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, 2)
        if stream.read(1) != b"\n":
            stream.seek(0, 2)
            stream.write(b"\n")


def archive_baseline_outputs(output_path: Path, progress_path: Path | None) -> list[str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archived = []
    for path in (output_path, progress_path):
        if path is None or not path.exists():
            continue
        backup = path.with_name(f"{path.stem}.before_restart_{timestamp}{path.suffix}")
        path.replace(backup)
        archived.append(str(backup))
    return archived


def write_json_atomic(path: Path, value: Any) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as writer:
        json.dump(value, writer, ensure_ascii=False, indent=2, default=str)
        writer.flush()
        os.fsync(writer.fileno())
    temporary_path.replace(path)


def resolve_baseline_max_workers(
    cfg: dict[str, Any],
    baseline: str,
    cli_max_workers: int | None,
) -> int:
    if cli_max_workers is not None:
        return max(1, int(cli_max_workers))
    baseline_cfg = cfg.get("baseline", {})
    runner_cfg = baseline_cfg.get(baseline, {}) if isinstance(baseline_cfg, dict) else {}
    if not isinstance(runner_cfg, dict):
        return 1
    return max(1, int(runner_cfg.get("max_workers", 1)))


def apply_mysql_overrides(mysql_cfg: dict[str, Any], sample_per_table: int | None, tables: str | None) -> None:
    if sample_per_table is not None:
        mysql_cfg["sample_per_table"] = sample_per_table
    if tables:
        mysql_cfg["tables"] = [item.strip() for item in tables.split(",") if item.strip()]


def validate_mysql_config(mysql_cfg: dict[str, Any]) -> None:
    if not mysql_cfg.get("user") or mysql_cfg.get("user") == "your_user":
        raise ValueError("Please set mysql.user in config/llm_conf.yaml before running the baseline.")
    if mysql_cfg.get("password") == "your_password":
        raise ValueError("Please set mysql.password in config/llm_conf.yaml before running the baseline.")
    if not mysql_cfg.get("tables"):
        raise ValueError("Please set mysql.tables in config/llm_conf.yaml before running the baseline.")


def build_ecs_module(
    cfg: dict[str, Any], rebuild_index: bool = False,
    top_k: int | None = None, classification_jsonl: str | None = None,
) -> RAGEvidenceConsistency:
    embedding_model, vector_store, classification_jsonl = build_rag_resources(
        cfg,
        rebuild_index=rebuild_index,
        classification_jsonl=classification_jsonl,
    )
    rag_cfg = cfg["rag"]
    return RAGEvidenceConsistency(
        vector_store=vector_store,
        embedding_model=embedding_model,
        llm_client=QwenOpenAIClient(cfg["qwen_local"]),
        top_k=int(rag_cfg.get("top_k", 6)) if top_k is None else top_k,
        rule_top_k=int(rag_cfg.get("rule_top_k", 3)),
        candidate_pool_size=int(rag_cfg.get("candidate_pool_size", 8)),
        rule_min_score=float(rag_cfg.get("rule_min_score", 4.0)),
        system_prompt_path=resolve_project_path(rag_cfg.get("system_prompt_path", "prompts/rag_evidence_system_prompt.txt")),
        user_prompt_path=resolve_project_path(rag_cfg.get("user_prompt_path", "prompts/rag_evidence_user_prompt.txt")),
        output_schema_path=resolve_project_path(rag_cfg.get("output_schema_path", "prompts/rag_evidence_output_schema.txt")),
        classification_jsonl_path=classification_jsonl,
        rule_enabled=False,
    )


def build_rag_resources(
    cfg: dict[str, Any],
    rebuild_index: bool = False,
    classification_jsonl: str | None = None,
) -> tuple[Any, RAGVectorStore, Path]:
    rag_cfg = cfg["rag"]
    emb_cfg = cfg["embedding"]
    embedding_model = create_embedding_model(emb_cfg)
    vector_store = RAGVectorStore(resolve_project_path(rag_cfg.get("index_dir", "data/rag_index")))
    classification_path = resolve_project_path(
        classification_jsonl or rag_cfg.get("classification_jsonl", "data/classification_rag.jsonl")
    )
    if classification_path.exists():
        if rebuild_index or not vector_store.is_built_from_jsonl(classification_path):
            vector_store.build_from_jsonl(
                jsonl_path=classification_path,
                embedding_model=embedding_model,
                batch_size=int(emb_cfg.get("batch_size", 8)),
            )
        else:
            vector_store.load()
    elif rebuild_index or not vector_store.exists():
        vector_store.build(
            pdf_path=Path(rag_cfg["standard_pdf"]),
            embedding_model=embedding_model,
            batch_size=int(emb_cfg.get("batch_size", 8)),
            chunk_size=int(rag_cfg.get("chunk_size", 900)),
            chunk_overlap=int(rag_cfg.get("chunk_overlap", 120)),
        )
    else:
        vector_store.load()
    return embedding_model, vector_store, classification_path


if __name__ == "__main__":
    main()
