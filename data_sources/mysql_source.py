from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any


@dataclass
class MySQLRecord:
    record_id: str
    table_name: str
    data_description: str
    raw: dict[str, Any]
    table_comment: str = ""
    field_comments: dict[str, str] = field(default_factory=dict)


class MySQLSampleSource:
    """Read masked row-level samples from multiple MySQL tables."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.host = config.get("host", "localhost")
        self.port = int(config.get("port", 3306))
        self.database = config.get("database", "testdb")
        self.user = config.get("user", "")
        self.password = config.get("password", "")
        self.tables = list(config.get("tables", []))
        self.sample_per_table = int(config.get("sample_per_table", 300))
        self.sampling_strategy = config.get("sampling_strategy", "random")
        self.include_table_comments = bool(config.get("include_table_comments", True))
        self.include_column_comments = bool(config.get("include_column_comments", True))

    def fetch_all(self) -> list[MySQLRecord]:
        rows: list[MySQLRecord] = []
        for table in self.tables:
            table_rows = self.fetch_table(table)
            logging.info("MySQL: fetched %d rows from table=%s", len(table_rows), table)
            rows.extend(table_rows)
        return rows

    def fetch_table(self, table: str) -> list[MySQLRecord]:
        logging.info("MySQL: connecting for table=%s", table)
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                table_comment = self._fetch_table_comment(cursor, table) if self.include_table_comments else ""
                field_comments = self._fetch_column_comments(cursor, table) if self.include_column_comments else {}
                sql = self._build_sample_sql(table)
                logging.info("MySQL: executing sample query: %s", sql)
                cursor.execute(sql)
                logging.info("MySQL: query completed for table=%s; fetching rows", table)
                rows = list(cursor.fetchall())
                logging.info("MySQL: row fetch completed for table=%s rows=%d", table, len(rows))
        finally:
            connection.close()
        return [self._to_record(table, index, row, field_comments, table_comment) for index, row in enumerate(rows, 1)]

    def _connect(self):
        try:
            import pymysql
            from pymysql.cursors import DictCursor
        except ImportError as exc:
            raise RuntimeError("Missing dependency: pip install pymysql") from exc

        return pymysql.connect(**self._connection_kwargs(DictCursor))

    def _connection_kwargs(self, cursorclass: Any) -> dict[str, Any]:
        """Build explicit connection options; MySQL SSL is disabled by default."""

        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "database": self.database,
            "charset": self.config.get("charset", "utf8mb4"),
            "cursorclass": cursorclass,
            "connect_timeout": int(self.config.get("connect_timeout", 10)),
            "read_timeout": int(self.config.get("read_timeout", 60)),
            "write_timeout": int(self.config.get("write_timeout", 60)),
            "ssl_disabled": bool(self.config.get("ssl_disabled", True)),
        }

    def _build_sample_sql(self, table: str) -> str:
        safe_table = quote_identifier(table)
        limit = max(0, self.sample_per_table)
        if self.sampling_strategy == "random":
            return f"SELECT * FROM {safe_table} ORDER BY RAND() LIMIT {limit}"
        return f"SELECT * FROM {safe_table} LIMIT {limit}"

    def _fetch_table_comment(self, cursor, table: str) -> str:
        cursor.execute(
            """
            SELECT TABLE_COMMENT
            FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
            """,
            (self.database, table),
        )
        row = cursor.fetchone()
        if not row:
            return ""
        return str(row.get("TABLE_COMMENT") or "").strip()

    def _fetch_column_comments(self, cursor, table: str) -> dict[str, str]:
        cursor.execute(
            """
            SELECT COLUMN_NAME, COLUMN_COMMENT
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
            ORDER BY ORDINAL_POSITION
            """,
            (self.database, table),
        )
        comments: dict[str, str] = {}
        for item in cursor.fetchall():
            column_name = str(item.get("COLUMN_NAME", ""))
            comment = str(item.get("COLUMN_COMMENT") or "").strip()
            if column_name and comment:
                comments[column_name] = comment
        return comments

    def _to_record(
        self,
        table: str,
        index: int,
        row: dict[str, Any],
        field_comments: dict[str, str] | None = None,
        table_comment: str = "",
    ) -> MySQLRecord:
        normalized = normalize_row(row)
        record_id = str(normalized.get("id") or normalized.get("ID") or f"{table}_{index:04d}")
        comments = {str(key): str(value) for key, value in (field_comments or {}).items() if str(value).strip()}
        database_context = build_database_context(table, table_comment, normalized, comments)
        payload = {
            "table_name": table,
            "table_comment": table_comment,
            "database_context": database_context,
            "field_comments": comments,
            "masked_record": normalized,
            **normalized,
        }
        description_payload = {
            "input_granularity": "masked_record",
            "desensitization_notice": (
                "This database row has been masked by encryption, redaction, truncation, generalization, substitution, or perturbation. "
                "Garbled text, random identifiers, hashes, and mixed characters are masking artifacts. "
                "Ignore the apparent meaning of masked values. "
                "Do not reconstruct real clients, accounts, products, securities, contracts, or institutions."
            ),
            "database_context": database_context,
            "masked_record": normalized,
        }
        description = json.dumps(description_payload, ensure_ascii=False, default=str)
        return MySQLRecord(
            record_id=record_id,
            table_name=table,
            data_description=description,
            raw=payload,
            table_comment=table_comment,
            field_comments=comments,
        )


def quote_identifier(identifier: str) -> str:
    if not identifier or not re.fullmatch(r"[A-Za-z0-9_]+", identifier):
        raise ValueError(f"Unsafe MySQL identifier: {identifier!r}")
    return f"`{identifier}`"


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {str(key): normalize_value(value) for key, value in row.items()}


def build_database_context(
    table_name: str,
    table_comment: str,
    row: dict[str, Any],
    field_comments: dict[str, str],
) -> dict[str, Any]:
    fields = []
    for field_name in row.keys():
        fields.append(
            {
                "field_name": field_name,
                "field_comment": field_comments.get(field_name, ""),
            }
        )
    return {
        "table_name": table_name,
        "table_comment": table_comment,
        "fields": fields,
    }


def normalize_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
