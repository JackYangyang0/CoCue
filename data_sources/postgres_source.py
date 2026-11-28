from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any


@dataclass
class ClassifyRecord:
    record_id: Any
    data_description: str
    raw: dict[str, Any]


class PostgresClassifySource:
    """Read pending labeling records from PostgreSQL."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.table = config.get("table", "classify")
        self.id_column = config.get("id_column", "id")
        self.description_column = config.get("description_column", "data_description")
        self.description_columns = config.get(
            "description_columns",
            ["field_name", "field_description", "business_scenario", "sample_value", "data_source"],
        )
        self.where = config.get("where", "")
        self.limit = int(config.get("limit", 100))
        self.order_by = config.get("order_by", self.id_column)

    def fetch(self) -> list[ClassifyRecord]:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
        except ImportError as exc:
            raise RuntimeError("Missing dependency: pip install psycopg2-binary") from exc

        logging.info(
            "PostgreSQL: connecting host=%s port=%s database=%s table=%s",
            self.config.get("host", "localhost"),
            self.config.get("port", 5432),
            self.config.get("database"),
            self.table,
        )
        conn = psycopg2.connect(
            host=self.config.get("host", "localhost"),
            port=int(self.config.get("port", 5432)),
            dbname=self.config.get("database"),
            user=self.config.get("user"),
            password=self.config.get("password"),
        )
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                sql = self._build_sql()
                logging.info("PostgreSQL: executing query: %s", sql)
                cur.execute(sql)
                rows = [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()
        records = [self._to_record(row) for row in rows]
        logging.info("PostgreSQL: fetched %d records", len(records))
        return records

    def _build_sql(self) -> str:
        where_clause = f" WHERE {self.where}" if self.where else ""
        order_clause = f" ORDER BY {self.order_by}" if self.order_by else ""
        limit_clause = f" LIMIT {self.limit}" if self.limit > 0 else ""
        return f"SELECT * FROM {self.table}{where_clause}{order_clause}{limit_clause}"

    def _to_record(self, row: dict[str, Any]) -> ClassifyRecord:
        record_id = row.get(self.id_column)
        description = row.get(self.description_column)
        if not description:
            description = build_description(row, self.description_columns)
        return ClassifyRecord(record_id=record_id, data_description=description, raw=row)


def build_description(row: dict[str, Any], columns: list[str]) -> str:
    labels = {
        "table_name": "table_name",
        "table_comment": "table_comment",
        "field_name": "field_name",
        "column_name": "field_name",
        "field_description": "field_description",
        "column_comment": "field_description",
        "business_scenario": "business_scenario",
        "data_source": "data_source",
        "sample_value": "sample_value",
    }
    parts = []
    for column in columns:
        value = row.get(column)
        if value not in (None, ""):
            label = labels.get(column, column)
            parts.append(f"{label}: {value}")
    if parts:
        return "Field metadata; " + " ; ".join(parts)
    return "Field metadata; " + " ; ".join(
        f"{labels.get(key, key)}: {value}" for key, value in row.items() if value not in (None, "")
    )
