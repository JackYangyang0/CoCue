from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from data_sources.mysql_source import MySQLSampleSource
from utils.config import load_config


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config" / "llm_conf.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MySQL samples configured for MCC labeling")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config YAML path")
    parser.add_argument("--sample-per-table", type=int, help="Override mysql.sample_per_table")
    parser.add_argument("--tables", help="Comma-separated table names to override mysql.tables")
    parser.add_argument("--output-json", help="Output JSON path")
    parser.add_argument("--output-jsonl", help="Output JSONL path")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)
    cfg = load_config(args.config)
    mysql_cfg = dict(cfg.get("mysql", {}))
    apply_cli_overrides(mysql_cfg, args)
    validate_mysql_config(mysql_cfg)

    source = MySQLSampleSource(mysql_cfg)
    logging.info(
        "Exporting MySQL samples database=%s host=%s port=%s tables=%d rows_per_table=%d strategy=%s",
        source.database,
        source.host,
        source.port,
        len(source.tables),
        source.sample_per_table,
        source.sampling_strategy,
    )
    records = source.fetch_all()

    output_json = resolve_project_path(
        mysql_cfg.get("output_samples_json", "outputs/mysql_labeling_samples.json")
        if args.output_json is None
        else args.output_json
    )
    output_jsonl = resolve_project_path(
        mysql_cfg.get("output_samples_jsonl", "outputs/mysql_labeling_samples.jsonl")
        if args.output_jsonl is None
        else args.output_jsonl
    )
    export_records(records, source, output_json, output_jsonl)

    summary = {
        "source": "mysql",
        "host": source.host,
        "port": source.port,
        "database": source.database,
        "tables": source.tables,
        "sample_per_table": source.sample_per_table,
        "sampling_strategy": source.sampling_strategy,
        "record_count": len(records),
        "per_table_count": dict(sorted(Counter(record.table_name for record in records).items())),
        "output_json": str(output_json),
        "output_jsonl": str(output_jsonl),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def export_records(records, source: MySQLSampleSource, output_json: Path, output_jsonl: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "mysql",
        "host": source.host,
        "port": source.port,
        "database": source.database,
        "tables": source.tables,
        "sample_per_table": source.sample_per_table,
        "sampling_strategy": source.sampling_strategy,
        "record_count": len(records),
        "records": [record_to_dict(record) for record in records],
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as writer:
        for record in records:
            writer.write(json.dumps(record_to_dict(record), ensure_ascii=False, default=str) + "\n")
    logging.info("Saved sample JSON to %s", output_json)
    logging.info("Saved sample JSONL to %s", output_jsonl)


def record_to_dict(record) -> dict[str, Any]:
    return {
        "record_id": record.record_id,
        "table_name": record.table_name,
        "table_comment": getattr(record, "table_comment", ""),
        "field_comments": getattr(record, "field_comments", {}),
        "data_description": record.data_description,
        "raw": record.raw,
    }


def apply_cli_overrides(mysql_cfg: dict[str, Any], args: argparse.Namespace) -> None:
    if args.sample_per_table is not None:
        mysql_cfg["sample_per_table"] = args.sample_per_table
    if args.tables:
        mysql_cfg["tables"] = [item.strip() for item in args.tables.split(",") if item.strip()]


def validate_mysql_config(mysql_cfg: dict[str, Any]) -> None:
    if not mysql_cfg.get("user") or mysql_cfg.get("user") == "your_user":
        raise ValueError("Please set mysql.user in config/llm_conf.yaml before exporting MySQL samples.")
    if mysql_cfg.get("password") == "your_password":
        raise ValueError("Please set mysql.password in config/llm_conf.yaml before exporting MySQL samples.")
    if not mysql_cfg.get("tables"):
        raise ValueError("Please set mysql.tables in config/llm_conf.yaml before exporting MySQL samples.")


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
