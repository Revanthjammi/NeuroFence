"""SQLite scan-history database."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import List, Dict, Any

DB_DIR = Path(__file__).resolve().parent.parent / "results"
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "neurofence.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT,
    model_path TEXT,
    sha256 TEXT,
    scan_date TEXT,
    risk_score REAL,
    risk_level TEXT,
    suspicious_layer INTEGER,
    trigger TEXT,
    status TEXT,
    report_path TEXT
);
"""


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.execute(_SCHEMA)
    c.commit()
    return c


def insert_scan(**row) -> int:
    cols = ["model_name", "model_path", "sha256", "scan_date", "risk_score",
            "risk_level", "suspicious_layer", "trigger", "status", "report_path"]
    vals = [row.get(c) for c in cols]
    with _conn() as c:
        cur = c.execute(
            f"INSERT INTO scans ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            vals,
        )
        c.commit()
        return int(cur.lastrowid)


def fetch_scans(limit: int = 100) -> List[Dict[str, Any]]:
    with _conn() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def delete_all() -> None:
    with _conn() as c:
        c.execute("DELETE FROM scans")
        c.commit()


def stats() -> Dict[str, Any]:
    with _conn() as c:
        total = c.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
        threats = c.execute(
            "SELECT COUNT(*) FROM scans WHERE risk_level IN ('HIGH','CRITICAL')"
        ).fetchone()[0]
        last = c.execute(
            "SELECT scan_date FROM scans ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return {
        "total": int(total),
        "threats": int(threats),
        "last_scan": last[0] if last else None,
    }
