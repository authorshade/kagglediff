"""Read-only access to Kaggle through the official kaggle package."""

from __future__ import annotations

import contextlib
import re
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class KaggleClientError(RuntimeError):
    pass


class KaggleAuthError(KaggleClientError):
    pass


@dataclass(frozen=True)
class NotebookInfo:
    ref: str
    title: str
    current_version: int | None
    last_run: str | None


@dataclass(frozen=True)
class RunStatus:
    status: str
    failure_message: str | None


class KaggleClient(Protocol):
    def list_notebooks(self, search: str | None = None, limit: int = 20) -> list[NotebookInfo]: ...
    def current_version(self, notebook: str) -> int: ...
    def status(self, notebook: str, version: int) -> RunStatus: ...
    def log(self, notebook: str, version: int) -> str: ...
    def output_file(self, notebook: str, version: int, filename: str) -> str | None: ...
    def source(self, notebook: str, version: int) -> str: ...


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    with contextlib.redirect_stdout(sys.stderr):
        yield


@contextlib.contextmanager
def _api_call() -> Iterator[None]:
    """Keep stdout clean and turn common HTTP errors into readable ones."""
    try:
        with _stdout_to_stderr():
            yield
    except OSError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 429:
            raise KaggleClientError("Kaggle is limiting requests. Wait a minute and try again.") from exc
        if status in (403, 404):
            raise LookupError(
                "Kaggle could not find this notebook or version, or you do not have access to it."
            ) from exc
        raise


class OfficialKaggleClient:
    """Kaggle client based on the kaggle package.

    The package prints login messages and version warnings to stdout.
    stdout is used by the MCP connection, so that output is sent to stderr.
    """

    def __init__(self) -> None:
        self._api: Any | None = None

    @property
    def api(self) -> Any:
        if self._api is None:
            with _stdout_to_stderr():
                try:
                    from kaggle.api.kaggle_api_extended import KaggleApi

                    api = KaggleApi()
                    api.authenticate()
                except ImportError as exc:
                    raise KaggleClientError(f"Could not load the kaggle package: {exc}") from exc
                except SystemExit as exc:
                    raise KaggleAuthError(
                        "Kaggle credentials not found. Set KAGGLE_API_TOKEN or run `kaggle auth login`."
                    ) from exc
            self._api = api
        return self._api

    @_api_call()
    def list_notebooks(self, search: str | None = None, limit: int = 20) -> list[NotebookInfo]:
        kernels = self.api.kernels_list(mine=True, search=search, page_size=limit, sort_by="dateRun") or []
        return [_to_info(k) for k in kernels if k is not None]

    @_api_call()
    def current_version(self, notebook: str) -> int:
        # kernels_list does not return the version number, so it is read from get_kernel.
        response = self._get_kernel(notebook)
        version = getattr(response.metadata, "current_version_number", None) if response else None
        if not version:
            raise LookupError(
                f"Could not determine the latest version of '{notebook}'. Pass the version number explicitly."
            )
        return int(version)

    @_api_call()
    def source(self, notebook: str, version: int) -> str:
        response = self._get_kernel(notebook, version)
        source = response.blob.source if response and response.blob else None
        if not source:
            raise LookupError(f"Kaggle returned no code for version {version} of '{notebook}'.")
        return source

    def _get_kernel(self, notebook: str, version: int | None = None) -> Any:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

        owner, slug = _split_ref(notebook)
        request = ApiGetKernelRequest()
        request.user_name = owner
        request.kernel_slug = slug
        if version is not None:
            request.version_label = f"v{version}"
        with self.api.build_kaggle_client() as kaggle:
            return kaggle.kernels.kernels_api_client.get_kernel(request)

    @_api_call()
    def status(self, notebook: str, version: int) -> RunStatus:
        response = self.api.kernels_status(f"{notebook}/{version}")
        status = getattr(response.status, "name", str(response.status)).lower()
        return RunStatus(status=status, failure_message=response.failure_message or None)

    @_api_call()
    def log(self, notebook: str, version: int) -> str:
        return self.api.kernels_logs(f"{notebook}/{version}") or ""

    @_api_call()
    def output_file(self, notebook: str, version: int, filename: str) -> str | None:
        with tempfile.TemporaryDirectory() as tmp:
            pattern = rf"(^|/){re.escape(filename)}$"
            files, _ = self.api.kernels_output(f"{notebook}/{version}", tmp, file_pattern=pattern, force=True)
            for path in files or []:
                candidate = Path(path)
                if not candidate.is_absolute():
                    candidate = Path(tmp) / candidate
                if candidate.name == filename and candidate.exists():
                    return candidate.read_text(encoding="utf-8")
        return None


def _split_ref(notebook: str) -> tuple[str, str]:
    parts = notebook.strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Expected 'owner/notebook-slug', got '{notebook}'.")
    return parts[0], parts[1]


def _to_info(kernel: Any) -> NotebookInfo:
    last_run = getattr(kernel, "last_run_time", None)
    return NotebookInfo(
        ref=kernel.ref,
        title=kernel.title,
        current_version=kernel.current_version_number,
        last_run=last_run.isoformat()
        if hasattr(last_run, "isoformat")
        else (str(last_run) if last_run else None),
    )
