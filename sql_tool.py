"""Safe read-only SQLite tool for querying structured financial statements."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any


FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


class SafeSQLTool:
    """Executes strictly read-only SELECT queries against the financial SQLite database."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found at {self.db_path}. Run `python data/seed_db.py` first."
            )

    def _connect_readonly(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def get_schema(self) -> str:
        """Return DDL schema description for tool-calling prompts."""
        conn = self._connect_readonly()
        try:
            rows = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name"
            ).fetchall()
            return "\n\n".join(r["sql"] for r in rows)
        finally:
            conn.close()

    def query(self, sql: str, params: tuple[Any, ...] = (), max_rows: int = 50) -> dict[str, Any]:
        cleaned = sql.strip().rstrip(";")
        if ";" in cleaned:
            raise ValueError("Multiple SQL statements are not allowed.")
        if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
            raise ValueError("Only read-only SELECT / WITH queries are permitted.")
        if FORBIDDEN_SQL_PATTERN.search(cleaned):
            raise ValueError("Query contains forbidden write/DDL keywords.")

        conn = self._connect_readonly()
        try:
            cursor = conn.execute(cleaned, params)
            rows = cursor.fetchmany(max_rows)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            data = [dict(zip(columns, row)) for row in rows]
            return {"columns": columns, "rows": data, "row_count": len(data), "sql": cleaned}
        finally:
            conn.close()
