"""SQLite storage layer for the RAG scheduling demo.

Uses only the Python standard library (sqlite3). The database file path
comes from the APP_DB_PATH environment variable, or defaults to app.db
next to this file. Tests set APP_DB_PATH to a temp file before importing
the app, so they never touch the real database.
"""

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# Default DB location: the backend folder itself.
_BACKEND_DIR = Path(__file__).resolve().parent


def get_db_path() -> str:
    """Return the database path (env var wins, else backend/app.db)."""
    return os.environ.get("APP_DB_PATH", str(_BACKEND_DIR / "app.db"))


def _connect() -> sqlite3.Connection:
    """Open a connection and make rows behave like dicts."""
    path = get_db_path()
    # Make sure the parent folder exists (useful for temp paths in tests).
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the query_logs table if it does not exist yet."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                route TEXT NOT NULL,
                complexity_score REAL NOT NULL,
                estimated_latency_ms INTEGER NOT NULL,
                estimated_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def log_query(
    query: str,
    route: str,
    complexity_score: float,
    estimated_latency_ms: int,
    estimated_tokens: int,
) -> dict:
    """Insert one routed query into the log and return the saved row."""
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO query_logs
                (query, route, complexity_score,
                 estimated_latency_ms, estimated_tokens, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (query, route, complexity_score,
             estimated_latency_ms, estimated_tokens, created_at),
        )
        row = conn.execute(
            "SELECT * FROM query_logs WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
    return dict(row)


def list_queries(limit: int = 100) -> list[dict]:
    """Return logged queries, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM query_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def route_distribution() -> dict:
    """Count how many logged queries went to each route.

    All three routes are always present (with 0 when unused) so the
    frontend can render a stable chart.
    """
    counts = {"semantic_cache": 0, "bm25": 0, "dense_reranker": 0}
    with _connect() as conn:
        rows = conn.execute(
            "SELECT route, COUNT(*) AS n FROM query_logs GROUP BY route"
        ).fetchall()
    for row in rows:
        if row["route"] in counts:
            counts[row["route"]] = row["n"]
    return counts
