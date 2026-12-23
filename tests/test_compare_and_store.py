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
    assert direction_from_name("gpu_mem") == "info"
    assert direction_from_name("val_kappa") == "higher"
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


def seeds(name, *values, step=44):
    return summarise([MetricPoint(name, v, step) for v in values])


def test_significance_of_seed_means():
    a = seeds("AP", 0.354, 0.356, 0.360)
    assert compare(a, seeds("AP", 0.294, 0.296, 0.299), use="mean")[0].significant is True
    assert compare(a, seeds("AP", 0.350, 0.357, 0.361), use="mean")[0].significant is False


def test_significance_matches_t_table():
    # Equal variances and n=3 give df=4 and a standard error of sqrt(2/3), so the limit is 2.267.
    a = seeds("AP", 1.0, 2.0, 3.0)
    assert compare(a, seeds("AP", 3.25, 4.25, 5.25), use="mean")[0].significant is False
    assert compare(a, seeds("AP", 3.28, 4.28, 5.28), use="mean")[0].significant is True


def test_significance_is_null_when_it_cannot_be_tested():
    a = seeds("AP", 0.354, 0.356, 0.360)
    b = seeds("AP", 0.294, 0.296, 0.299)
    assert compare(a, b, use="final")[0].significant is None
    assert compare(a, seeds("AP", 0.294, 0.296), use="mean")[0].significant is None
    assert compare(seeds("AP", 0.3, 0.3, 0.3), seeds("AP", 0.2, 0.2, 0.2), use="mean")[0].significant is None
    # A training curve and a log without epochs are not seeds.
    curve = summarise(points("loss", 0.9, 0.5, 0.4))
    assert compare(curve, curve, use="mean")[0].significant is None
    assert (
        compare(seeds("AP", 1, 2, 3, step=0), seeds("AP", 7, 8, 9, step=0), use="mean")[0].significant is None
    )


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


def test_losses_of_different_notebooks_are_not_judged():
    falling = [MetricPoint("val", v, s) for s, v in enumerate([1.0, 0.9, 0.8, 0.7, 0.65, 0.6])]
    a = summarise(falling + points("mask_loss", 0.5) + points("rmse", 0.5) + points("AP", 0.3))
    b = summarise(falling + points("mask_loss", 0.4) + points("rmse", 0.4) + points("AP", 0.4))
    verdicts = {d.name: d.verdict for d in compare(a, b, same_notebook=False)}
    assert verdicts == {
        "val": "not_comparable",
        "mask_loss": "not_comparable",
        "rmse": "improved",
        "AP": "improved",
    }
    assert {d.name: d.verdict for d in compare(a, b)}["mask_loss"] == "improved"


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


def test_metrics_without_a_known_direction_are_not_judged():
    diff = compare(summarise(points("patience", 5)), summarise(points("patience", 10)))[0]
    assert (diff.delta, diff.verdict) == (5, "info")
