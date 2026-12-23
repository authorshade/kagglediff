# Changelog

## 0.2.3 - 2026-12-23

- `run_status`, `run_metrics` and `run_errors` are now `get_status`, `get_metrics` and `get_errors`, like the other tools
- All tool parameters have descriptions
- `sync_run` is no longer marked read-only, since it writes to the local database
- Epoch numbers are read from more formats ("Epoch 1/5 - ...", "Epoch: [1][20/366] ...")
- Values logged many times in one epoch are no longer mistaken for seeds when the epoch was not recognised
- Metrics with an unknown direction are shown but not judged
- CatBoost rounds are used as steps
- Less noise from LightGBM, timing and model printouts

## 0.2.2 - 2026-12-23

- Added a changelog, linked from the PyPI page

## 0.2.1 - 2026-12-23

- Train and validation values on the same line are now kept apart ("Train Loss: 0.51 | Valid Loss: 0.62", LightGBM logs)
- XGBoost and LightGBM rounds are used as steps
- Less noise from GPU, TensorFlow and traceback lines
- Clearer messages when Kaggle limits requests or a notebook is not found

## 0.2.0 - 2026-12-23

- New `diff_code` tool: shows which code lines changed between two versions or notebooks

## 0.1.0 - 2026-12-23

- First release on PyPI
