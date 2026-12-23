"""Summarise metric histories and compare two runs."""

from __future__ import annotations

import math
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
    "jaccard", "kappa", "qwk", "corr", "mcc", "bleu", "rouge", "psnr", "ssim",
)  # fmt: skip
_INFO_NAMES = {
    "lr", "learning_rate", "momentum", "weight_decay", "wd", "batch_size", "bs", "accumulate",
    "grad", "grad_norm", "gpu_mem", "gpu_memory",
}  # fmt: skip
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_MIN_POINTS_FOR_TREND = 6
_MIN_SEEDS = 3
# Two-sided 95% critical values of Student's t for 1 to 30 degrees of freedom.
_T_95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


@dataclass(frozen=True)
class MetricSummary:
    name: str
    final: float
    best: float
    best_step: int
    mean: float
    std: float
    points: int
    seeds: int  # 0 if the values are a training curve rather than one per seed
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
    verdict: str  # improved | regressed | unchanged | info | not_comparable | only_in_a | only_in_b
    significant: bool | None = None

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


def is_loss(summary: MetricSummary) -> bool:
    """Check whether a metric is a training loss.

    "val" or "mask" can also be a loss, so unknown names count as one if
    they went down during training. RMSE and similar errors do not count.
    """
    if "loss" in summary.name.lower():
        return True
    return direction_from_name(summary.name) is None and summary.direction == "lower"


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


def count_seeds(history: list[MetricPoint]) -> int:
    """Count the values if there is one per seed, otherwise return 0.

    Final metrics of a multi-seed notebook are all logged at the same epoch.
    Step 0 is not counted, because logs without epochs put every value there.
    """
    steps = {point.step for point in history}
    return len(history) if len(steps) == 1 and 0 not in steps else 0


def is_significant(a: MetricSummary, b: MetricSummary) -> bool | None:
    """Welch's t-test on the seed means at the 95% level.

    Returns None if either run has fewer than three seeds or the seeds do not vary.
    """
    if a.seeds < _MIN_SEEDS or b.seeds < _MIN_SEEDS:
        return None
    # std is the population value, so dividing by n - 1 gives the squared standard error.
    var_a, var_b = a.std**2 / (a.seeds - 1), b.std**2 / (b.seeds - 1)
    if var_a + var_b == 0:
        return None
    df = (var_a + var_b) ** 2 / (var_a**2 / (a.seeds - 1) + var_b**2 / (b.seeds - 1))
    critical = _T_95[min(int(df + 1e-9), len(_T_95)) - 1]
    return abs(b.mean - a.mean) / math.sqrt(var_a + var_b) > critical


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
        direction = direction_from_name(name) or direction_from_trend(history) or "info"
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
            seeds=count_seeds(history),
            direction=direction,
        )
    return summaries


def compare(
    a: dict[str, MetricSummary],
    b: dict[str, MetricSummary],
    use: Aggregate = "final",
    tolerance: float = 1e-9,
    same_notebook: bool = True,
) -> list[MetricDiff]:
    """Compare each metric of run b with run a.

    Different notebooks may use different loss functions, so their losses are not judged.
    """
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
        elif not same_notebook and (is_loss(a[name]) or is_loss(b[name])):
            verdict = "not_comparable"
        elif abs(delta) <= tolerance:
            verdict = "unchanged"
        elif (delta < 0) == (direction == "lower"):
            verdict = "improved"
        else:
            verdict = "regressed"
        judged = verdict not in ("info", "not_comparable")
        significant = is_significant(a[name], b[name]) if use == "mean" and judged else None
        change = None if change is None else round(change, 2)
        diffs.append(MetricDiff(name, va, vb, round(delta, 6), change, verdict, significant))
    return diffs
