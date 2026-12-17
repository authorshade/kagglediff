import pytest

from kagglediff.compare import compare, direction_from_name, direction_from_trend, summarise
from kagglediff.parsing import MetricPoint


def points(name, *values):
    return [MetricPoint(name, v, i) for i, v in enumerate(values, start=1)]


def test_direction_from_name():
    assert direction_from_name("val_loss") == "lower"
    assert direction_from_name("RMSE") == "lower"
    assert direction_from_name("val_accuracy") == "higher"
    assert direction_from_name("mAP") == "higher"
    assert direction_from_name("segm/AP50") == "higher"
    assert direction_from_name("mPQ") == "higher"
    assert direction_from_name("lr") == "info"
    assert direction_from_name("val") is None
    assert direction_from_name("mask") is None


def test_direction_from_trend():
    falling = [MetricPoint("val", v, s) for s, v in enumerate([1.0, 0.9, 0.8, 0.7, 0.65, 0.6])]
    rising = [MetricPoint("x", v, s) for s, v in enumerate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])]
    assert direction_from_trend(falling) == "lower"
    assert direction_from_trend(rising) == "higher"
    assert direction_from_trend(falling[:2]) is None


def test_unnamed_falling_metric_is_compared_as_lower_is_better():
    a = summarise([MetricPoint("val", v, s) for s, v in enumerate([1.0, 0.9, 0.8, 0.7, 0.65, 0.6])])
    b = summarise([MetricPoint("val", v, s) for s, v in enumerate([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])])
    assert compare(a, b)[0].verdict == "improved"


def test_seed_mean_and_info_metrics():
    seeds = [MetricPoint("AP", v, 44) for v in (0.354, 0.356, 0.360)]
    summary = summarise(seeds + points("lr", 0.001, 0.005))
    assert summary["AP"].mean == pytest.approx(0.356667, abs=1e-6)
    assert summary["AP"].std > 0
    diffs = compare(summary, summarise(points("lr", 0.002) + [MetricPoint("AP", 0.36, 44)]), use="mean")
    assert {d.name: d.verdict for d in diffs} == {"AP": "improved", "lr": "info"}


def test_summarise_tracks_final_and_best():
    summary = summarise(points("val_loss", 0.9, 0.4, 0.5) + points("acc", 0.6, 0.8, 0.7))
    assert (summary["val_loss"].final, summary["val_loss"].best, summary["val_loss"].best_step) == (
        0.5,
        0.4,
        2,
    )
    assert (summary["acc"].final, summary["acc"].best, summary["acc"].best_step) == (0.7, 0.8, 2)


def test_compare_verdicts():
    a = summarise(points("loss", 0.5) + points("acc", 0.8) + points("old", 1.0))
    b = summarise(points("loss", 0.4) + points("acc", 0.7) + points("new", 2.0))
    verdicts = {d.name: d.verdict for d in compare(a, b)}
    assert verdicts == {"loss": "improved", "acc": "regressed", "old": "only_in_a", "new": "only_in_b"}


def test_compare_reports_percentage_change():
    diff = compare(summarise(points("acc", 0.8)), summarise(points("acc", 0.88)))[0]
    assert diff.change_pct == pytest.approx(10.0)


def test_compare_rejects_unknown_mode():
    with pytest.raises(ValueError):
        compare({}, {}, use="median")


def test_store_round_trip_and_replace(store):
    store.save_run("me/nb", 1, "complete", "log v1", points("loss", 0.5, 0.4))
    store.save_run("me/nb", 2, "error", "log v2", [], failure_message="OOM")
    store.save_run("me/nb", 1, "complete", "log v1b", points("loss", 0.3))

    assert [r.version for r in store.list_runs("me/nb")] == [2, 1]
    assert store.latest_versions("me/nb", 2) == [2, 1]
    assert store.get_run("me/nb", 2).failure_message == "OOM"
    assert store.get_log("me/nb", 1) == "log v1b"
    assert [p.value for p in store.get_metrics("me/nb", 1)] == [0.3]
    assert store.get_run("me/nb", 3) is None
