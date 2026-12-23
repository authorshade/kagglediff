"""Compare the code of two notebook versions."""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class CodeDiff:
    added: int
    removed: int
    lines: list[str]


def code_lines(source: str) -> list[str]:
    """Return the lines of all code cells. Scripts are returned as they are."""
    try:
        notebook = json.loads(source)
    except json.JSONDecodeError:
        notebook = None
    if not isinstance(notebook, dict) or "cells" not in notebook:
        return [line.rstrip() for line in source.splitlines()]

    lines: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code":
            # The notebook format allows both a string and a list of strings here.
            lines += [line.rstrip() for line in "".join(cell.get("source", "")).splitlines()]
    return lines


def diff_source(a: str, b: str, context: int = 1) -> CodeDiff:
    # The first two lines are the file names, which are empty here.
    lines = list(difflib.unified_diff(code_lines(a), code_lines(b), lineterm="", n=context))[2:]
    return CodeDiff(
        added=sum(line.startswith("+") for line in lines),
        removed=sum(line.startswith("-") for line in lines),
        lines=lines,
    )
