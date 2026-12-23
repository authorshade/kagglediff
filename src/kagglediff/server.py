"""MCP server for comparing Kaggle notebook versions."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable
from dataclasses import asdict
from typing import Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__
from .compare import compare, summarise
from .kaggle_client import KaggleClient, KaggleClientError, OfficialKaggleClient
from .parsing import extract_errors, metrics_from_json, parse_log, split_log
from .source import diff_source
from .store import RunStore

_READ_ONLY_LOCAL = ToolAnnotations(read_only_hint=True, open_world_hint=False)
_READ_ONLY_REMOTE = ToolAnnotations(read_only_hint=True, open_world_hint=True)
_URL_RE = re.compile(r"kaggle\.com/(?:code|notebooks?)/([^/?#]+)/([^/?#]+)")

F = TypeVar("F", bound=Callable)


def user_errors(func: F) -> F:
    """Send expected errors back to the client as readable messages."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (LookupError, ValueError, KaggleClientError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    return wrapper  # type: ignore[return-value]


def normalise_ref(notebook: str) -> str:
    """Turn a notebook link or 'owner/slug' into 'owner/slug'."""
    notebook = notebook.strip()
    match = _URL_RE.search(notebook)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    parts = [p for p in notebook.split("/") if p]
    if len(parts) != 2:
        raise ValueError(f"Expected 'owner/notebook-slug' or a kaggle.com URL, got '{notebook}'.")
    return f"{parts[0]}/{parts[1]}"


def create_server(client: KaggleClient | None = None, store: RunStore | None = None) -> MCPServer:
    kaggle = client or OfficialKaggleClient()
    runs = store or RunStore()
    server = MCPServer("kagglediff", version=__version__)

    def resolve_synced(notebook: str, version: int | None) -> tuple[str, int]:
        ref = normalise_ref(notebook)
        if version is None:
            latest = runs.latest_versions(ref, 1)
            if not latest:
                raise LookupError(f"No synced runs for '{ref}'. Call sync_run first.")
            return ref, latest[0]
        if runs.get_run(ref, version) is None:
            raise LookupError(f"Version {version} of '{ref}' is not synced. Call sync_run first.")
        return ref, version

    @server.tool(annotations=_READ_ONLY_REMOTE)
    @user_errors
    def list_notebooks(search: str | None = None, limit: int = 20) -> list[dict]:
        """List your own Kaggle notebooks, most recently run first."""
        limit = max(1, min(limit, 100))
        return [asdict(n) for n in kaggle.list_notebooks(search=search, limit=limit)]

    @server.tool(annotations=_READ_ONLY_REMOTE)
    @user_errors
    def run_status(notebook: str, version: int | None = None) -> dict:
        """Show whether a notebook version is queued, running, complete or failed."""
        ref = normalise_ref(notebook)
        version = version or kaggle.current_version(ref)
        status = kaggle.status(ref, version)
        return {"notebook": ref, "version": version, **asdict(status)}

    @server.tool(annotations=_READ_ONLY_REMOTE)
    @user_errors
    def sync_run(notebook: str, version: int | None = None, metrics_file: str = "metrics.json") -> dict:
        """Download a notebook version's log and save its metrics and errors.

        If the notebook writes a metrics.json file, its values are used instead of
        the log values. Syncing the same version again replaces it.
        """
        ref = normalise_ref(notebook)
        version = version or kaggle.current_version(ref)
        status = kaggle.status(ref, version)
        raw_log = kaggle.log(ref, version)
        parsed = parse_log(raw_log)

        metrics = parsed.metrics
        metrics_source = "log"
        if metrics_file:
            payload = kaggle.output_file(ref, version, metrics_file)
            if payload:
                try:
                    file_metrics = metrics_from_json(payload)
                except (json.JSONDecodeError, ValueError):
                    file_metrics = []
                if file_metrics:
                    names = {p.name for p in file_metrics}
                    metrics = [p for p in metrics if p.name not in names] + file_metrics
                    metrics_source = f"log+{metrics_file}"

        runs.save_run(ref, version, status.status, raw_log, metrics, status.failure_message)
        summary = summarise(metrics)
        return {
            "notebook": ref,
            "version": version,
            "status": status.status,
            "failure_message": status.failure_message,
            "metrics_source": metrics_source,
            "metrics": {name: s.to_dict() for name, s in summary.items()},
            "error_count": len(parsed.errors),
            "log_lines": len(parsed.lines),
        }

    @server.tool(annotations=_READ_ONLY_LOCAL)
    @user_errors
    def list_runs(notebook: str | None = None) -> list[dict]:
        """List the runs that have already been synced."""
        ref = normalise_ref(notebook) if notebook else None
        return [asdict(r) for r in runs.list_runs(ref)]

    @server.tool(annotations=_READ_ONLY_LOCAL)
    @user_errors
    def run_metrics(
        notebook: str, version: int | None = None, metric: str | None = None, history: bool = False
    ) -> dict:
        """Show the last, best and mean value of each metric. Set history to get every value."""
        ref, version = resolve_synced(notebook, version)
        points = runs.get_metrics(ref, version)
        if metric:
            points = [p for p in points if p.name == metric]
            if not points:
                raise LookupError(f"Metric '{metric}' not found in {ref} v{version}.")
        result: dict = {
            "notebook": ref,
            "version": version,
            "metrics": {name: s.to_dict() for name, s in summarise(points).items()},
        }
        if history:
            result["history"] = [asdict(p) for p in points]
        return result

    @server.tool(annotations=_READ_ONLY_LOCAL)
    @user_errors
    def compare_runs(
        notebook: str,
        version_a: int | None = None,
        version_b: int | None = None,
        use: Literal["final", "best", "mean"] = "final",
        other_notebook: str | None = None,
    ) -> dict:
        """Compare two runs metric by metric.

        Without version numbers, the two latest synced versions are compared.
        Use other_notebook to compare with a different notebook. Losses are then marked not_comparable,
        because the notebooks may use different loss functions.
        use can be "final", "best" or "mean". For multi-seed notebooks, "mean" gives the seed average,
        and significant shows whether the difference is larger than the seed noise (Welch's t-test, 95%).
        It is null when there are fewer than three seeds.
        """
        ref_a = normalise_ref(notebook)
        ref_b = normalise_ref(other_notebook) if other_notebook else ref_a

        if version_a is None and version_b is None and ref_a == ref_b:
            latest = runs.latest_versions(ref_a, 2)
            if len(latest) < 2:
                raise LookupError(f"Need two synced runs of '{ref_a}' to compare; found {len(latest)}.")
            version_b, version_a = latest
        ref_a, version_a = resolve_synced(ref_a, version_a)
        ref_b, version_b = resolve_synced(ref_b, version_b)

        diffs = compare(
            summarise(runs.get_metrics(ref_a, version_a)),
            summarise(runs.get_metrics(ref_b, version_b)),
            use=use,
            same_notebook=ref_a == ref_b,
        )
        counts: dict[str, int] = {}
        for d in diffs:
            counts[d.verdict] = counts.get(d.verdict, 0) + 1
        return {
            "a": {"notebook": ref_a, "version": version_a, "status": runs.get_run(ref_a, version_a).status},
            "b": {"notebook": ref_b, "version": version_b, "status": runs.get_run(ref_b, version_b).status},
            "compared_on": use,
            "summary": counts,
            "metrics": [d.to_dict() for d in diffs],
        }

    @server.tool(annotations=_READ_ONLY_REMOTE)
    @user_errors
    def diff_code(
        notebook: str,
        version_a: int | None = None,
        version_b: int | None = None,
        other_notebook: str | None = None,
        max_lines: int = 200,
    ) -> dict:
        """Show which code lines changed between two versions of a notebook.

        Without version numbers, the latest version is compared with the one before it.
        Use other_notebook to compare with a different notebook.
        Only code cells are compared. The runs do not have to be synced first.
        """
        ref_a = normalise_ref(notebook)
        ref_b = normalise_ref(other_notebook) if other_notebook else ref_a
        version_b = version_b or kaggle.current_version(ref_b)
        if version_a is None:
            version_a = version_b - 1 if ref_a == ref_b else kaggle.current_version(ref_a)
        if version_a < 1:
            raise LookupError(f"'{ref_a}' has no version before {version_b} to compare with.")

        diff = diff_source(kaggle.source(ref_a, version_a), kaggle.source(ref_b, version_b))
        max_lines = max(1, min(max_lines, 2000))
        return {
            "a": {"notebook": ref_a, "version": version_a},
            "b": {"notebook": ref_b, "version": version_b},
            "added": diff.added,
            "removed": diff.removed,
            "truncated": len(diff.lines) > max_lines,
            "diff": diff.lines[:max_lines],
        }

    @server.tool(annotations=_READ_ONLY_LOCAL)
    @user_errors
    def run_errors(notebook: str, version: int | None = None) -> dict:
        """Show tracebacks and error lines from a synced run."""
        ref, version = resolve_synced(notebook, version)
        run = runs.get_run(ref, version)
        errors = extract_errors(split_log(runs.get_log(ref, version) or ""))
        return {
            "notebook": ref,
            "version": version,
            "status": run.status,
            "failure_message": run.failure_message,
            "errors": errors,
        }

    @server.tool(annotations=_READ_ONLY_LOCAL)
    @user_errors
    def read_log(
        notebook: str, version: int | None = None, tail: int = 100, contains: str | None = None
    ) -> dict:
        """Show the last lines of a synced run's log, optionally filtered by text."""
        ref, version = resolve_synced(notebook, version)
        lines = split_log(runs.get_log(ref, version) or "")
        if contains:
            needle = contains.lower()
            lines = [line for line in lines if needle in line.lower()]
        tail = max(1, min(tail, 2000))
        return {"notebook": ref, "version": version, "total_lines": len(lines), "lines": lines[-tail:]}

    return server


def main() -> None:
    create_server().run("stdio")


if __name__ == "__main__":
    main()
