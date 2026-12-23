from pathlib import Path

import pytest

from kagglediff.parsing import (
    extract_errors,
    extract_metrics,
    metrics_from_json,
    parse_log,
    split_log,
)

from .conftest import kaggle_log


def test_split_log_reads_kaggle_json_records():
    raw = kaggle_log("loading data", "epoch: 1 loss: 0.9")
    assert split_log(raw) == ["loading data", "epoch: 1 loss: 0.9"]


def test_split_log_recovers_from_malformed_json():
    raw = (
        '[{"stream_name":"stdout","time":1.0,"data":"first\\n"}\n'
        ',{"stream_name":"stdout","time":2.0,"data":"second\\n"'
    )
    assert split_log(raw) == ["first", "second"]


def test_split_log_keeps_last_state_of_progress_bars():
    raw = "10%|#   | 1/10\r50%|#####| 5/10\r100%|##########| 10/10 loss=0.3\n"
    assert split_log(raw) == ["100%|##########| 10/10 loss=0.3"]


def test_split_log_passes_plain_text_through():
    assert split_log("a\n\nb\n") == ["a", "b"]


def test_extract_metrics_keras_style():
    lines = [
        "Epoch 1/2",
        "100/100 - 12s - loss: 0.6931 - accuracy: 0.5012 - val_loss: 0.6812 - val_accuracy: 0.55",
        "Epoch 2/2",
        "100/100 - 11s - loss: 0.4120 - accuracy: 0.8100 - val_loss: 0.4530 - val_accuracy: 0.79",
    ]
    points = extract_metrics(lines)
    val_loss = [(p.step, p.value) for p in points if p.name == "val_loss"]
    assert val_loss == [(1, 0.6812), (2, 0.453)]


def test_extract_metrics_key_value_style_with_step_on_line():
    points = extract_metrics(["epoch=3 train/loss=0.25 mAP=0.48 lr=1e-4"])
    found = {p.name: (p.step, p.value) for p in points}
    assert found == {"train/loss": (3, 0.25), "mAP": (3, 0.48), "lr": (3, 0.0001)}


def test_extract_metrics_ignores_urls_times_and_non_numbers():
    lines = ["see https://example.com:8080/x", "started at 12:30:01", "model: resnet50", "seed: 42"]
    assert extract_metrics(lines) == []


def test_extract_errors_groups_traceback_into_one_block():
    lines = [
        "epoch: 1 loss: 0.5",
        "Traceback (most recent call last):",
        '  File "train.py", line 10, in <module>',
        "    model(x)",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "done",
    ]
    errors = extract_errors(lines)
    assert len(errors) == 1
    assert errors[0].startswith("Traceback")
    assert errors[0].endswith("Tried to allocate 2.00 GiB")


def test_extract_errors_catches_stray_error_lines():
    assert extract_errors(["ValueError: bad shape", "all good"]) == ["ValueError: bad shape"]


def test_parse_log_end_to_end():
    parsed = parse_log(kaggle_log("epoch: 1 val_loss: 0.5", "KeyError: 'mask'"))
    assert [p.name for p in parsed.metrics] == ["val_loss"]
    assert parsed.errors == ["KeyError: 'mask'"]


def test_metrics_from_json_shapes():
    flat = metrics_from_json('{"mAP": 0.5, "name": "run", "ok": true}')
    assert [(p.name, p.value, p.step) for p in flat] == [("mAP", 0.5, 0)]

    series = metrics_from_json('{"val_loss": [0.5, 0.3]}')
    assert [(p.step, p.value) for p in series] == [(1, 0.5), (2, 0.3)]

    rows = metrics_from_json('[{"epoch": 5, "dice": 0.7}, {"epoch": 6, "dice": 0.75}]')
    assert [(p.name, p.step, p.value) for p in rows] == [("dice", 5, 0.7), ("dice", 6, 0.75)]


def test_extract_metrics_space_separated_pairs():
    points = extract_metrics(["[ep 03 it 0050/664] loss 0.8540 mask 0.2018 lr 5.00e-03"])
    assert {p.name: (p.step, p.value) for p in points} == {
        "loss": (3, 0.854),
        "mask": (3, 0.2018),
        "lr": (3, 0.005),
    }


def test_extract_metrics_needs_several_space_separated_pairs():
    assert extract_metrics(["Writing 257526 bytes to notebook", "Downloading 3 files"]) == []


def test_extract_metrics_nested_pairs_get_prefixed():
    points = extract_metrics(["epoch 4 | train 0.98 (mask 0.22) | val 0.94 (mask 0.21) | 5.2 min"])
    assert {p.name: p.value for p in points} == {
        "train": 0.98,
        "train_mask": 0.22,
        "val": 0.94,
        "val_mask": 0.21,
    }


def test_extract_metrics_reads_printed_dicts():
    points = extract_metrics(["seed42 {'AP': 0.3536, 'mPQ': 0.3905, 'name': 'a'}"])
    assert {p.name: p.value for p in points} == {"AP": 0.3536, "mPQ": 0.3905}


def test_extract_metrics_skips_units_ranges_env_vars_and_thousands():
    lines = [
        "DONE (t=1.52s)",
        "Set PYDEVD_DISABLE_FILE_VALIDATION=1 to disable this validation.",
        "model: 45,676,595 trainable parameters",
        "IoU=0.50:0.95",
    ]
    assert extract_metrics(lines) == []


def test_real_pannuke_log_excerpt():
    raw = (Path(__file__).parent / "data" / "pannuke_excerpt.log").read_text(encoding="utf-8")
    points = extract_metrics(split_log(raw))
    names = {p.name for p in points}

    assert {"loss", "mask", "lr", "train", "train_mask", "val", "val_mask"} <= names
    assert {"AP", "AP50", "AP75", "bPQ", "mPQ"} <= names
    assert {"segm/AP", "segm/AP50", "segm/AP75", "segm/APs", "segm/APm", "segm/AR@1", "segm/AR@100"} <= names
    assert "segm/APl" not in names  # -1 in the log, no large objects
    assert not names & {"PYDEVD_DISABLE_FILE_VALIDATION", "t", "Writing", "model_A_sigmoid_seed42"}

    by_name = {p.name: p for p in points}
    assert by_name["segm/AP"].value == 0.354
    assert by_name["mPQ"].value == 0.3905
    assert [p.step for p in points if p.name == "val"] == [0, 1, 2]


@pytest.mark.parametrize(
    "line",
    [
        "Ultralytics YOLOv8.0.72 torch-1.13.0 CUDA:0 (Tesla T4, 15110MiB)",
        "working on cuda:0",
        "E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:485] Unable to register cuFFT factory",
        "Unsloth 2024.10.7 patched 32 layers with 32 QKV layers, 32 O layers and 32 MLP layers.",
        "GPU = Tesla T4. Max memory = 14.741 GB.",
        "Num GPUs = 1 | Num Epochs = 1",
        "2019-06-16 02:14:55.138271: I tensorflow/core/platform/cpu.cc:94] CPU Frequency: 2200000000 Hz",
        "name: Tesla P100-PCIE-16GB major: 6 minor: 0 memoryClockRate(GHz): 1.3285",
        "---> 14 lr = 0.01",
        "[LightGBM] [Info] Number of data: 159999, number of used features: 2",
        "CPU times: user 3.07 s, sys: 5.97 s, total: 9.04 s",
        "  (conv_dw): Conv2d(32, 32, kernel_size=(3, 3), groups=32, bias=False)",
        "Starting fold: 0",
    ],
)
def test_lines_from_public_notebooks_without_metrics(line):
    assert extract_metrics([line]) == []


def test_boosting_rounds_are_used_as_steps():
    points = extract_metrics(
        ["[0]\tvalidation_0-auc:0.65144", "[100]\tvalidation_0-auc:0.72648", "AUC: 0.73"]
    )
    assert [(p.name, p.value, p.step) for p in points] == [
        ("validation_0-auc", 0.65144, 0),
        ("validation_0-auc", 0.72648, 100),
        ("AUC", 0.73, 0),
    ]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Train Loss: 0.51 | Valid Loss: 0.62", {"Train_Loss": 0.51, "Valid_Loss": 0.62}),
        ("Epoch 1 train loss 0.5 val loss 0.6", {"train_loss": 0.5, "val_loss": 0.6}),
        ("Training loss: 0.4, Validation accuracy: 0.8", {"Training_loss": 0.4, "Validation_accuracy": 0.8}),
        ("[50]\ttrain's auc: 0.99\tvalid_1's auc: 0.95", {"train_auc": 0.99, "valid_1_auc": 0.95}),
    ],
)
def test_train_and_validation_values_are_kept_apart(line, expected):
    assert {p.name: p.value for p in extract_metrics([line])} == expected


def test_code_in_tracebacks_is_not_read():
    lines = [
        "Traceback (most recent call last):",
        '  File "train.py", line 3, in <module>',
        "    fit(lr=0.1, timeout=60)",
        "ValueError: bad input",
        "loss: 0.5",
    ]
    assert [p.name for p in extract_metrics(lines)] == ["loss"]


@pytest.mark.parametrize(
    ("line", "name", "value", "step"),
    [
        ("Epoch 2/5 - Train loss: 1.55, Validation loss: 0.41", "Validation_loss", 0.41, 2),
        ("Epoch 1/5Valid Dice: 0.7509 | Valid Jaccard: 0.7166", "Valid_Dice", 0.7509, 1),
        ("Epoch: [3][20/366] Elapsed 0m 39s Loss: 0.3457(1.3300) LR: 0.00001999", "Loss", 0.3457, 3),
        ("epoch 9 loss: 0.3250: 100%|####| 134/134 [01:15<00:00,  1.77it/s]", "loss", 0.325, 9),
        ("Val loss avg: 0.0153, score: 0.8161", "Val_loss_avg", 0.0153, 0),
        ("100:\tlearn: 0.3425\ttest: 0.3435\tbest: 0.3435 (0)", "test", 0.3435, 100),
    ],
)
def test_step_and_name_in_common_formats(line, name, value, step):
    points = {p.name: p for p in extract_metrics([line])}
    assert (points[name].value, points[name].step) == (value, step)


def test_best_epoch_does_not_change_the_step():
    points = extract_metrics(["epoch 5 loss: 0.2", "best epoch: 3", "AP: 0.4"])
    assert [p.step for p in points if p.name == "AP"] == [5]
