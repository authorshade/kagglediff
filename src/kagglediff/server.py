"""MCP server for comparing Kaggle notebook versions."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable
from dataclasses import asdict
from typing import Annotated, Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__
from .compare import compare, summarise
from .kaggle_client import KaggleClient, KaggleClientError, OfficialKaggleClient
from .parsing import extract_errors, metrics_from_json, parse_log, split_log
from .source import diff_source
from .store import RunStore

_READ_ONLY_LOCAL = ToolAnnotations(read_only_hint=True, open_world_hint=False)
_READ_ONLY_REMOTE = ToolAnnotations(read_only_hint=True, open_world_hint=True)
# Only the local database is written, nothing changes on Kaggle.
_WRITES_LOCAL = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
)
_URL_RE = re.compile(r"kaggle\.com/(?:code|notebooks?)/([^/?#]+)/([^/?#]+)")

F = TypeVar("F", bound=Callable)

Notebook = Annotated[str, Field(description="Notebook as 'owner/notebook-slug' or a kaggle.com/code link.")]
KaggleVersion = Annotated[
    int | None, Field(description="Version number on Kaggle. Defaults to the latest version.")
]
SyncedVersion = Annotated[
    int | None, Field(description="Version number of a synced run. Defaults to the latest synced version.")
]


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
    def list_notebooks(
        search: Annotated[str | None, Field(description="Only list notebooks matching this text.")] = None,
        limit: Annotated[int, Field(description="Maximum number of notebooks, from 1 to 100.")] = 20,
    ) -> list[dict]:
        """List your own Kaggle notebooks, most recently run first.

        Use this to find the 'owner/notebook-slug' the other tools need. Returns the slug, title and
        last run time of each notebook. For runs that are already downloaded, use list_runs.
        """
        limit = max(1, min(limit, 100))
        return [asdict(n) for n in kaggle.list_notebooks(search=search, limit=limit)]

    @server.tool(annotations=_READ_ONLY_REMOTE)
    @user_errors
    def get_status(notebook: Notebook, version: KaggleVersion = None) -> dict:
        """Check on Kaggle whether a notebook version is queued, running, complete or failed.

        Use this before sync_run if the notebook may still be running. Returns the current status and,
        for a failed run, Kaggle's failure message. For the traceback, use sync_run and then get_errors.
        """
        ref = normalise_ref(notebook)
        version = version or kaggle.current_version(ref)
        status = kaggle.status(ref, version)
        return {"notebook": ref, "version": version, **asdict(status)}

    @server.tool(annotations=_WRITES_LOCAL)
    @user_errors
    def sync_run(
        notebook: Notebook,
        version: KaggleVersion = None,
        metrics_file: Annotated[
            str,
            Field(description="Notebook output file with metrics. Its values replace those from the log."),
        ] = "metrics.json",
    ) -> dict:
        """Download a notebook version's log and save its metrics and errors in the local database.

        get_metrics, compare_runs, get_errors and read_log only work on synced runs, so call this first.
        Nothing changes on Kaggle. Syncing the same version again replaces the local copy.
        Returns the run status, a summary of each metric and the number of errors found.
        Needs a Kaggle login.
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
    def list_runs(
        notebook: Annotated[
            str | None,
            Field(description="Only list runs of this notebook ('owner/notebook-slug' or a link)."),
        ] = None,
    ) -> list[dict]:
        """List the runs saved in the local database by sync_run, newest version first.

        Use this to see which versions can be compared. Returns the version, status and sync time of each run.
        Does not contact Kaggle. To find notebooks on Kaggle, use list_notebooks.
        """
        ref = normalise_ref(notebook) if notebook else None
        return [asdict(r) for r in runs.list_runs(ref)]

    @server.tool(annotations=_READ_ONLY_LOCAL)
    @user_errors
    def get_metrics(
        notebook: Notebook,
        version: SyncedVersion = None,
        metric: Annotated[
            str | None, Field(description="Exact metric name, such as 'val_loss'. Defaults to all metrics.")
        ] = None,
        history: Annotated[
            bool, Field(description="Also return every logged value with its epoch or step.")
        ] = False,
    ) -> dict:
        """Show the metrics of one synced run.

        Returns the final, best and mean value of each metric, the step of the best value, the standard
        deviation, the number of seeds and whether lower or higher is better.
        To compare two runs, use compare_runs.
        """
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
        notebook: Notebook,
        version_a: Annotated[
            int | None,
            Field(description="Baseline version. If both versions are left out, the last two are compared."),
        ] = None,
        version_b: Annotated[
            int | None,
            Field(description="Synced version compared with the baseline. Defaults to the latest one."),
        ] = None,
        use: Annotated[
            Literal["final", "best", "mean"],
            Field(description="Value to compare: the last one, the best one, or the mean (seed average)."),
        ] = "final",
        other_notebook: Annotated[
            str | None,
            Field(
                description="Compare with this notebook instead of another version of the same one. "
                "Both versions then default to the latest synced one."
            ),
        ] = None,
    ) -> dict:
        """Compare the metrics of two synced runs.

        Returns both values, the change and a verdict for each metric: improved, regressed, unchanged,
        info (no better or worse), not_comparable, only_in_a or only_in_b.
        Losses of different notebooks are not_comparable, because the loss functions may differ.
        With use="mean", significant shows whether the difference is larger than the seed noise
        (Welch's t-test, 95%). It is null when there are fewer than three seeds.
        To see what changed in the code, use diff_code.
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
        notebook: Notebook,
        version_a: Annotated[
            int | None, Field(description="Old version. Defaults to the one before version_b.")
        ] = None,
        version_b: Annotated[
            int | None, Field(description="New version. Defaults to the latest version on Kaggle.")
        ] = None,
        other_notebook: Annotated[
            str | None,
            Field(
                description="Take version_b from this notebook instead. "
                "Both versions then default to the latest one."
            ),
        ] = None,
        max_lines: Annotated[int, Field(description="Cut the diff after this many lines, up to 2000.")] = 200,
    ) -> dict:
        """Show which code lines changed between two notebook versions.

        Use this next to compare_runs to see what may have caused a change in the metrics.
        The code is read from Kaggle, so the runs do not have to be synced. Only code cells are compared.
        Returns a unified diff with the number of added and removed lines.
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
    def get_errors(notebook: Notebook, version: SyncedVersion = None) -> dict:
        """Show the tracebacks and error lines of one synced run.

        Use this to find out why a run failed. Returns Kaggle's failure message and the errors found in
        the log, or an empty list if there are none. For the lines around an error, use read_log.
        """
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
        notebook: Notebook,
        version: SyncedVersion = None,
        tail: Annotated[int, Field(description="Number of lines to return from the end, up to 2000.")] = 100,
        contains: Annotated[
            str | None, Field(description="Only return lines containing this text. Case is ignored.")
        ] = None,
    ) -> dict:
        """Show the last lines of a synced run's log.

        Use this for output the other tools do not cover. For metrics or tracebacks, get_metrics and
        get_errors are shorter. Returns the lines and how many matched in total.
        """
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
