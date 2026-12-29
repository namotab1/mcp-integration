"""Second MCP server: screening history in SQLite.

Tools: save_screening, candidate_history. Resource: screenings://latest
SCREENING_DB sets the database file (default ./data/screenings.db).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("screening-db", version="1.0.0", log_level="WARNING")


def connect() -> sqlite3.Connection:
    path = Path(os.getenv("SCREENING_DB") or Path(__file__).resolve().parent / "data" / "screenings.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.execute("""CREATE TABLE IF NOT EXISTS screenings (
        run_id TEXT, candidate_id TEXT NOT NULL, name TEXT NOT NULL, score REAL NOT NULL,
        decision TEXT NOT NULL CHECK (decision IN ('HIRE', 'BORDERLINE', 'NO HIRE')),
        requirements TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (run_id, candidate_id))""")
    return db


@mcp.tool()
def save_screening(requirements: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    """Save one screening run. All rows are saved or none; saving the same run twice adds nothing."""
    if not results:
        raise ToolError("InvalidArgument: there are no results to save.")
    wanted = json.dumps(requirements, sort_keys=True)
    run_id = hashlib.sha256((wanted + json.dumps(results, sort_keys=True)).encode()).hexdigest()[:12]
    try:
        with closing(connect()) as db, db:  # "db" as a context manager is one transaction
            before = db.total_changes
            db.executemany(
                "INSERT INTO screenings (run_id, candidate_id, name, score, decision, requirements) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (run_id, candidate_id) DO NOTHING",
                [(run_id, r["candidate_id"], r["name"], r["score"], r["decision"], wanted) for r in results])
            added = db.total_changes - before
    except (KeyError, sqlite3.Error) as exc:
        raise ToolError(f"SaveFailed: nothing was saved ({type(exc).__name__}: {exc}).") from exc
    return {"run_id": run_id, "added": added}


def _rows(where: str, values: tuple) -> list[dict]:
    with closing(connect()) as db:
        db.row_factory = sqlite3.Row
        query = f"SELECT run_id, candidate_id, name, score, decision, created FROM screenings {where}"
        return [dict(row) for row in db.execute(query, values)]


@mcp.tool()
def candidate_history(candidate_id: str) -> dict[str, Any]:
    """Every saved screening decision for one candidate, newest first."""
    return {"history": _rows("WHERE candidate_id = ? ORDER BY rowid DESC", (candidate_id,))}


@mcp.resource("screenings://latest", mime_type="application/json")
def latest_screening() -> str:
    """The rows of the most recently saved screening run."""
    return json.dumps(_rows("WHERE run_id = (SELECT run_id FROM screenings ORDER BY rowid DESC LIMIT 1) "
                            "ORDER BY rowid", ()))


if __name__ == "__main__":
    mcp.run("stdio")
