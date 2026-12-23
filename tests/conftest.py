from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from kagglediff.kaggle_client import NotebookInfo, RunStatus
from kagglediff.store import RunStore


def kaggle_log(*lines: str) -> str:
    """Build a log in the format Kaggle returns."""
    records = [
        {"stream_name": "stdout", "time": float(i), "data": line + "\n"} for i, line in enumerate(lines)
    ]
    return json.dumps(records)


@dataclass
class FakeKaggle:
    """Fake Kaggle client for tests."""

    versions: dict[str, int] = field(default_factory=dict)
    statuses: dict[tuple[str, int], RunStatus] = field(default_factory=dict)
    logs: dict[tuple[str, int], str] = field(default_factory=dict)
    outputs: dict[tuple[str, int, str], str] = field(default_factory=dict)
    sources: dict[tuple[str, int], str] = field(default_factory=dict)

    def add_run(self, notebook: str, version: int, log: str, status: str = "complete", failure=None):
        self.versions[notebook] = max(version, self.versions.get(notebook, 0))
        self.statuses[(notebook, version)] = RunStatus(status, failure)
        self.logs[(notebook, version)] = log

    def list_notebooks(self, search=None, limit=20):
        refs = [r for r in self.versions if not search or search in r]
        return [NotebookInfo(r, r.split("/")[1], self.versions[r], None) for r in refs][:limit]

    def current_version(self, notebook):
        if notebook not in self.versions:
            raise LookupError(f"Notebook '{notebook}' not found or has no saved versions.")
        return self.versions[notebook]

    def status(self, notebook, version):
        return self.statuses[(notebook, version)]

    def log(self, notebook, version):
        return self.logs[(notebook, version)]

    def output_file(self, notebook, version, filename):
        return self.outputs.get((notebook, version, filename))

    def source(self, notebook, version):
        return self.sources[(notebook, version)]


@pytest.fixture
def fake_kaggle() -> FakeKaggle:
    return FakeKaggle()


@pytest.fixture
def store() -> RunStore:
    s = RunStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def anyio_backend():
    return "asyncio"
