"""Read metrics and errors from Kaggle notebook logs."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field

_NUMBER = r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
# Skip numbers followed by a unit (1.5s), a range (0.50:0.95), a fraction (50/664),
# a percent sign, a thousands separator (45,676,595) or a memory size (14.7 GB).
_VALUE_END = r"(?![\w.:/%]|,\d|\s?[KMGT]i?B\b)"
_KEY = r"[A-Za-z][A-Za-z0-9_./-]{0,63}"

_SEPARATED_PAIR_RE = re.compile(rf"(?<![\w./-])({_KEY})\s*[:=]\s*({_NUMBER}){_VALUE_END}")
_SPACED_PAIR_RE = re.compile(rf"(?<![\w./-])({_KEY})[ \t]+({_NUMBER}){_VALUE_END}")
# "train 1.36 (mask 0.31)" -> "train 1.36 train_mask 0.31"
_NESTED_PAIR_RE = re.compile(rf"({_KEY})(\s*[:=]?\s*{_NUMBER})\s*\(\s*({_KEY})\s*[:=]?\s*({_NUMBER})\s*\)")
# "Valid Loss: 0.6" -> "Valid_Loss: 0.6" and "valid_1's auc: 0.9" -> "valid_1_auc: 0.9",
# otherwise the train and validation values on a line would share a name.
_SPLIT_NAME_RE = re.compile(
    rf"\b((?:train|val|test)\w*)(?:'s)?[ \t]+([A-Za-z]\w*)(?=\s*[:=]?\s*{_NUMBER})", re.IGNORECASE
)
_DICT_RE = re.compile(r"(\{.*\})\s*$")
_EPOCH_HEADER_RE = re.compile(r"^\s*epoch\s+(\d+)\s*(?:/\s*\d+)?\s*$", re.IGNORECASE)
_COCO_TYPE_RE = re.compile(r"Evaluate annotation type \*(\w+)\*")
_COCO_RE = re.compile(
    r"Average (Precision|Recall)\s+\((?:AP|AR)\)\s+@\[\s*IoU=([\d.:]+)\s*\|\s*area=\s*(\w+)\s*\|"
    rf"\s*maxDets=\s*(\d+)\s*\]\s*=\s*({_NUMBER})"
)
_NOISE_RE = re.compile(
    r"warning|deprecat|^\s*\d+\.\d+s - |^\s*\[NbConvertApp\]"
    r"|^\d{4}-\d\d-\d\d [\d:.]+: [IWEF] |memoryClockRate"  # TensorFlow start-up messages
    r"|^\s*-+> \d+ ",  # source line in an IPython traceback
    re.IGNORECASE,
)
_ENV_VAR_RE = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$")

_STEP_KEYS = ("epoch", "ep", "step", "iter", "iteration", "global_step")
_IGNORED_KEYS = {
    "http", "https", "line", "pid", "port", "seed", "version", "id", "t",
    "cuda", "gpu", "gpus", "device", "epochs", "steps",
    "and", "or", "with", "of", "in", "to", "for", "from", "at", "on", "by", "is",
}  # fmt: skip
# Source locations such as cuda_fft.cc:485
_SOURCE_FILE_RE = re.compile(r"\.(?:py|cc|cpp|cu|c|h|hpp)$")
# XGBoost and CatBoost style lines: "[100]  validation_0-auc:0.72"
_BRACKET_STEP_RE = re.compile(r"^\s*\[(\d+)\]\s")
# "name value" pairs only count when a line has at least two of them,
# so a line like "Writing 257526 bytes" is not read as a metric.
_MIN_SPACED_PAIRS = 2

_LOG_ENTRY_RE = re.compile(r'"data"\s*:\s*"((?:[^"\\]|\\.)*)"')
_ERROR_LINE_RE = re.compile(
    r"^\s*(?:[A-Za-z_][\w.]*(?:Error|Exception)\b|CUDA out of memory|Killed\b|RuntimeError)"
)


@dataclass(frozen=True)
class MetricPoint:
    name: str
    value: float
    step: int


@dataclass
class ParsedLog:
    lines: list[str]
    metrics: list[MetricPoint] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def split_log(raw: str) -> list[str]:
    """Split a Kaggle log into plain text lines.

    Kaggle logs are usually a JSON list of output records. Plain text logs
    are also accepted.
    """
    raw = raw.strip()
    if not raw:
        return []

    chunks: list[str] | None = None
    if raw.startswith("["):
        try:
            records = json.loads(raw)
            chunks = [str(r.get("data", "")) for r in records if isinstance(r, dict)]
        except json.JSONDecodeError:
            matches = _LOG_ENTRY_RE.findall(raw)
            if matches:
                chunks = [json.loads(f'"{m}"') for m in matches]

    text = "".join(chunks) if chunks is not None else raw
    # Progress bars overwrite the line with \r, keep only the last state.
    lines = [segment.split("\r")[-1] for segment in text.split("\n")]
    return [line.rstrip() for line in lines if line.strip()]


def extract_metrics(lines: list[str]) -> list[MetricPoint]:
    """Find metric values in log lines.

    Each value gets the epoch or step it was logged at. Supported formats:

        loss: 0.5    loss=0.5    loss 0.5 mask 0.2
        train 0.98 (mask 0.22)     -> train, train_mask
        seed42 {'AP': 0.35}         -> AP
        COCO evaluation summary     -> segm/AP, segm/AP50, ...
    """
    points: list[MetricPoint] = []
    current_step = 0
    coco_type = "coco"
    in_traceback = False
    for line in lines:
        if line.startswith("Traceback (most recent call last)"):
            in_traceback = True
            continue
        if in_traceback and line.startswith((" ", "\t")):
            continue
        in_traceback = False

        header = _EPOCH_HEADER_RE.match(line)
        if header:
            current_step = int(header.group(1))
            continue

        coco_header = _COCO_TYPE_RE.search(line)
        if coco_header:
            coco_type = coco_header.group(1)
            continue

        coco = _COCO_RE.search(line)
        if coco:
            point = _coco_point(coco, coco_type, current_step)
            if point:
                points.append(point)
            continue

        if _NOISE_RE.search(line):
            continue

        pairs = _parse_dict(line) or _parse_pairs(line)
        if not pairs:
            continue
        step_key = next((k for k in pairs if k.lower() in _STEP_KEYS), None)
        if step_key is not None:
            current_step = int(pairs.pop(step_key))
        bracket_step = _BRACKET_STEP_RE.match(line)
        step = int(bracket_step.group(1)) if bracket_step else current_step
        points.extend(MetricPoint(name, value, step) for name, value in pairs.items())
    return points


def extract_errors(lines: list[str]) -> list[str]:
    """Return tracebacks and error lines."""
    blocks: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("Traceback (most recent call last)"):
            start = i
            i += 1
            # Traceback frames are indented, the exception line is not.
            while i < len(lines) and lines[i].startswith((" ", "\t")):
                i += 1
            end = min(i + 1, len(lines))
            blocks.append("\n".join(lines[start:end]))
            i = end
            continue
        if _ERROR_LINE_RE.match(line):
            blocks.append(line.strip())
        i += 1
    return blocks


def parse_log(raw: str) -> ParsedLog:
    lines = split_log(raw)
    return ParsedLog(lines=lines, metrics=extract_metrics(lines), errors=extract_errors(lines))


def metrics_from_json(payload: str) -> list[MetricPoint]:
    """Read metrics from a metrics.json file.

    Examples:

        {"val_loss": 0.21, "mAP": 0.48}
        {"val_loss": [0.5, 0.3, 0.21]}
        [{"epoch": 1, "val_loss": 0.5}, {"epoch": 2, "val_loss": 0.3}]
    """
    data = json.loads(payload)
    points: list[MetricPoint] = []
    if isinstance(data, dict):
        for name, value in data.items():
            if isinstance(value, list):
                points.extend(
                    MetricPoint(name, float(v), step)
                    for step, v in enumerate(value, start=1)
                    if _is_number(v)
                )
            elif _is_number(value):
                points.append(MetricPoint(name, float(value), 0))
    elif isinstance(data, list):
        for index, row in enumerate(data, start=1):
            if not isinstance(row, dict):
                continue
            step = next((int(row[k]) for k in _STEP_KEYS if _is_number(row.get(k))), index)
            points.extend(
                MetricPoint(name, float(value), step)
                for name, value in row.items()
                if name not in _STEP_KEYS and _is_number(value)
            )
    return points


def _parse_pairs(line: str) -> dict[str, float]:
    line = _NESTED_PAIR_RE.sub(lambda m: f"{m[1]}{m[2]} {m[1]}_{m[3]} {m[4]}", line)
    line = _SPLIT_NAME_RE.sub(r"\1_\2", line)
    pairs: dict[str, float] = {}
    _collect(_SEPARATED_PAIR_RE.findall(line), pairs)

    spaced: dict[str, float] = {}
    _collect(_SPACED_PAIR_RE.findall(line), spaced)
    if len(spaced) >= _MIN_SPACED_PAIRS:
        for key, value in spaced.items():
            pairs.setdefault(key, value)
    return pairs


def _parse_dict(line: str) -> dict[str, float]:
    match = _DICT_RE.search(line)
    if not match:
        return {}
    try:
        data = ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): float(v) for k, v in data.items() if isinstance(k, str) and _is_number(v)}


def _collect(found: list[tuple[str, str]], into: dict[str, float]) -> None:
    for name, raw_value in found:
        key = name.strip("./-")
        if not key or key.lower() in _IGNORED_KEYS or _ENV_VAR_RE.match(key) or _SOURCE_FILE_RE.search(key):
            continue
        value = float(raw_value)
        if math.isfinite(value):
            into.setdefault(key, value)


def _coco_point(match: re.Match[str], iou_type: str, step: int) -> MetricPoint | None:
    kind, iou, area, max_dets, raw_value = match.groups()
    value = float(raw_value)
    if value < 0:  # -1 marks an empty category
        return None
    prefix = "AP" if kind == "Precision" else "AR"
    if area != "all":
        name = f"{prefix}{area[0]}"
    elif prefix == "AR":
        name = f"AR@{max_dets}"
    elif iou == "0.50:0.95":
        name = "AP"
    else:
        name = f"AP{round(float(iou) * 100)}"
    return MetricPoint(f"{iou_type}/{name}", value, step)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
