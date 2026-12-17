"""Local SQLite store for synced notebook runs."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .parsing import MetricPoint

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    notebook        TEXT NOT NULL,
    version         INTEGER NOT NULL,
    status          TEXT NOT NULL,
    failure_message TEXT,
    log             TEXT NOT NULL,
    synced_at       TEXT NOT NULL,
    PRIMARY KEY (notebook, version)
);
CREATE TABLE IF NOT EXISTS metrics (
    notebook TEXT NOT NULL,
    version  INTEGER NOT NULL,
    name     TEXT NOT NULL,
    step     INTEGER NOT NULL,
    value    REAL NOT NULL,
    seq      INTEGER NOT NULL,
    FOREIGN KEY (notebook, version) REFERENCES runs (notebook, version) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS metrics_run ON metrics (notebook, version, name);
"""


@dataclass(frozen=True)
class Run:
    notebook: str
    version: int
    status: str
    failure_message: str | None
    synced_at: str


def default_db_path() -> Path:
    home = os.environ.get("KAGGLEDIFF_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".kagglediff"
    return base / "runs.db"


class RunStore:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_db_path()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def save_run(
        self,
        notebook: str,
        version: int,
        status: str,
        log: str,
        metrics: list[MetricPoint],
        failure_message: str | None = None,
    ) -> Run:
        synced_at = datetime.now(UTC).isoformat(timespec="seconds")
        with self._conn:
            self._conn.execute("DELETE FROM runs WHERE notebook = ? AND version = ?", (notebook, version))
            self._conn.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                (notebook, version, status, failure_message, log, synced_at),
            )
            self._conn.executemany(
                "INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?)",
                [(notebook, version, p.name, p.step, p.value, i) for i, p in enumerate(metrics)],
            )
        return Run(notebook, version, status, failure_message, synced_at)

    def get_run(self, notebook: str, version: int) -> Run | None:
        row = self._conn.execute(
            "SELECT notebook, version, status, failure_message, synced_at FROM runs "
            "WHERE notebook = ? AND version = ?",
            (notebook, version),
        ).fetchone()
        return Run(**dict(row)) if row else None

    def list_runs(self, notebook: str | None = None) -> list[Run]:
        query = "SELECT notebook, version, status, failure_message, synced_at FROM runs"
        params: tuple[str, ...] = ()
        if notebook:
            query += " WHERE notebook = ?"
            params = (notebook,)
        query += " ORDER BY notebook, version DESC"
        with closing(self._conn.execute(query, params)) as cursor:
            return [Run(**dict(row)) for row in cursor]

    def latest_versions(self, notebook: str, count: int) -> list[int]:
        rows = self._conn.execute(
            "SELECT version FROM runs WHERE notebook = ? ORDER BY version DESC LIMIT ?",
            (notebook, count),
        ).fetchall()
        return [row["version"] for row in rows]

    def get_log(self, notebook: str, version: int) -> str | None:
        row = self._conn.execute(
            "SELECT log FROM runs WHERE notebook = ? AND version = ?", (notebook, version)
        ).fetchone()
        return row["log"] if row else None

    def get_metrics(self, notebook: str, version: int) -> list[MetricPoint]:
        rows = self._conn.execute(
            "SELECT name, value, step FROM metrics WHERE notebook = ? AND version = ? ORDER BY seq",
            (notebook, version),
        ).fetchall()
        return [MetricPoint(row["name"], row["value"], row["step"]) for row in rows]
