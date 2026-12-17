"""Summarise metric histories and compare two runs."""

from __future__ import annotations

import re
import statistics
from dataclasses import asdict, dataclass
from typing import Literal

from .parsing import MetricPoint

Direction = Literal["lower", "higher", "info"]
Aggregate = Literal["final", "best", "mean"]

_LOWER_TOKENS = ("loss", "error", "err", "mae", "mse", "rmse", "perplexity", "ppl", "time", "fpr", "fnr")
_HIGHER_TOKENS = (
    "acc", "ap", "map", "ar", "auc", "f1", "dice", "iou",
    "pq", "precision", "recall", "r2", "score",
)  # fmt: skip
_INFO_NAMES = {"lr", "learning_rate", "momentum", "weight_decay", "wd", "batch_size", "bs", "grad_norm"}
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_MIN_POINTS_FOR_TREND = 6


@dataclass(frozen=True)
class MetricSummary:
    name: str
    final: float
    best: float
    best_step: int
    mean: float
    std: float
    points: int
    direction: Direction

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MetricDiff:
    name: str
    a: float | None
    b: float | None
    delta: float | None
    change_pct: float | None
    verdict: str  # improved | regressed | unchanged | info | only_in_a | only_in_b

    def to_dict(self) -> dict:
        return asdict(self)


def direction_from_name(name: str) -> Direction | None:
    """Guess from the name whether lower or higher is better."""
    lowered = name.lower()
    tokens = [t for t in _TOKEN_SPLIT.split(lowered) if t]
    if lowered.rsplit("/", 1)[-1] in _INFO_NAMES or (tokens and tokens[-1] in _INFO_NAMES):
        return "info"
    if any(low in token for token in tokens for low in _LOWER_TOKENS):
        return "lower"
    if any(token.startswith(h) or token.endswith(h) for token in tokens for h in _HIGHER_TOKENS):
        return "higher"
    return None


def direction_from_trend(history: list[MetricPoint]) -> Direction | None:
    """Guess the direction from the training curve.

    If a value goes down during training, lower is treated as better.
    """
    by_step: dict[int, list[float]] = {}
    for point in history:
        by_step.setdefault(point.step, []).append(point.value)
    if len(history) < _MIN_POINTS_FOR_TREND or len(by_step) < 3:
        return None
    means = [statistics.fmean(by_step[s]) for s in sorted(by_step)]
    third = max(1, len(means) // 3)
    start, end = statistics.fmean(means[:third]), statistics.fmean(means[-third:])
    if start == end:
        return None
    return "lower" if end < start else "higher"


def summarise(points: list[MetricPoint]) -> dict[str, MetricSummary]:
    """Return the last, best and mean value of each metric.

    For a notebook that trains several seeds, the mean of a final metric
    is the mean over seeds.
    """
    grouped: dict[str, list[MetricPoint]] = {}
    for point in points:
        grouped.setdefault(point.name, []).append(point)

    summaries: dict[str, MetricSummary] = {}
    for name, history in grouped.items():
        direction = direction_from_name(name) or direction_from_trend(history) or "higher"
        values = [p.value for p in history]
        if direction == "lower":
            best = min(history, key=lambda p: p.value)
        else:
            best = max(history, key=lambda p: p.value)
        summaries[name] = MetricSummary(
            name=name,
            final=history[-1].value,
            best=best.value,
            best_step=best.step,
            mean=round(statistics.fmean(values), 6),
            std=round(statistics.pstdev(values), 6) if len(values) > 1 else 0.0,
            points=len(history),
            direction=direction,
        )
    return summaries


def compare(
    a: dict[str, MetricSummary],
    b: dict[str, MetricSummary],
    use: Aggregate = "final",
    tolerance: float = 1e-9,
) -> list[MetricDiff]:
    """Compare each metric of run b with run a."""
    if use not in ("final", "best", "mean"):
        raise ValueError("use must be 'final', 'best' or 'mean'")

    diffs: list[MetricDiff] = []
    for name in sorted(set(a) | set(b)):
        if name not in b:
            diffs.append(MetricDiff(name, getattr(a[name], use), None, None, None, "only_in_a"))
            continue
        if name not in a:
            diffs.append(MetricDiff(name, None, getattr(b[name], use), None, None, "only_in_b"))
            continue

        va, vb = getattr(a[name], use), getattr(b[name], use)
        delta = vb - va
        change = (delta / abs(va) * 100) if va else None
        direction = a[name].direction
        if direction == "info":
            verdict = "info"
        elif abs(delta) <= tolerance:
            verdict = "unchanged"
        elif (delta < 0) == (direction == "lower"):
            verdict = "improved"
        else:
            verdict = "regressed"
        diffs.append(
            MetricDiff(name, va, vb, round(delta, 6), None if change is None else round(change, 2), verdict)
        )
    return diffs
