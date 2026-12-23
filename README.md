# kagglediff

Compare Kaggle notebook versions like experiments.

kagglediff is an [MCP](https://modelcontextprotocol.io) server. It downloads the logs of your Kaggle notebook versions, pulls out the metrics and errors, and lets an MCP client such as Claude Desktop or VS Code compare runs for you.

I wrote it while comparing sigmoid and softmax mask heads for Mask R-CNN on the PanNuke dataset. Each notebook trained three seeds, and I got tired of opening logs one by one to compare them.

![Comparing two notebooks from Claude Desktop](https://raw.githubusercontent.com/authorshade/kagglediff/main/docs/demo.gif)

## Example

Comparing the two PanNuke notebooks, averaged over three seeds:

```
compare_runs(
    notebook="yasinkala/pannuke-02a-model-a-sigmoid-egitimi",
    other_notebook="yasinkala/pannuke-02b-model-b-softmax-egitimi",
    use="mean",
)

AP     0.356 -> 0.296   -17.0%  regressed
AP50   0.592 -> 0.498   -15.8%  regressed
AP75   0.390 -> 0.317   -18.7%  regressed
bPQ    0.634 -> 0.582    -8.2%  regressed
mPQ    0.393 -> 0.376    -4.2%  regressed
```

All of these come from the training logs, the notebooks themselves needed no changes.

With `use="mean"` the result also has a `significant` field, which tells whether the difference is larger than the variation between seeds (Welch's t-test, 95%). It needs at least three seeds per run, otherwise it is `null`.

`diff_code` shows what changed in the code. For the same two notebooks it is a single line:

```diff
-MASK_LOSS = "sigmoid"
+MASK_LOSS = "softmax"
```

## Tools

- `list_notebooks`: your notebooks, most recently run first
- `run_status`: whether a version is queued, running, complete or failed
- `sync_run`: downloads a version's log and saves its metrics and errors locally
- `list_runs`: runs that have already been synced
- `run_metrics`: final, best and mean value of each metric
- `compare_runs`: compares two versions, or two different notebooks, metric by metric
- `diff_code`: shows which code lines changed between two versions or notebooks
- `run_errors`: tracebacks and error lines from a run
- `read_log`: the end of a run's log, optionally filtered by text

Notebooks can be given as `owner/notebook-slug` or as a kaggle.com link. If no version is given, the latest one is used.

## How metrics are found

Lines like these are recognised:

```
loss: 0.2140 - accuracy: 0.9120 - val_loss: 0.2531
epoch=3 train/loss=0.214 val/dice=0.781
[ep 03 it 0050/664] loss 0.8540 mask 0.2018 lr 5.00e-03
epoch 03 | train 0.98 (mask 0.22) | val 0.94 (mask 0.21)
seed42 {'AP': 0.3536, 'AP50': 0.5855, 'mPQ': 0.3905}
Train Loss: 0.51 | Valid Loss: 0.62
[100]  train's auc: 0.991  valid's auc: 0.945
```

pycocotools summaries work too, and are saved as `segm/AP`, `segm/AP50`, `bbox/AR@100` and so on.

If your log has a different format, write a `metrics.json` file to the notebook output. Its values are used instead of the ones in the log:

```python
import json

json.dump({"test_dice": 0.812, "val_loss": [0.61, 0.52, 0.47]}, open("metrics.json", "w"))
```

Whether lower or higher is better is decided from the metric name (loss, error, mse / accuracy, AP, dice, PQ). For other names it is guessed from how the value changed during training. If that is not possible, the difference is shown but not judged. The same goes for learning rate and similar settings.

Losses are only judged between versions of the same notebook. Two notebooks may use different loss functions (binary cross-entropy and softmax cross-entropy, for example), so their losses are marked `not_comparable`.

## Installation

You need [uv](https://docs.astral.sh/uv/). Log in to Kaggle once:

```bash
uvx kaggle auth login
```

This opens Kaggle in your browser and saves your credentials. Alternatively, set a `KAGGLE_API_TOKEN` environment variable with a token from your Kaggle account settings.

Then add the server to your MCP client. For Claude Desktop, edit `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "kagglediff": {
      "command": "uvx",
      "args": ["kagglediff"]
    }
  }
}
```

Restart Claude Desktop afterwards. If it cannot find `uvx`, use the full path to it as the command.

You can also call the tools by hand with the MCP Inspector:

```bash
npx @modelcontextprotocol/inspector uvx kagglediff
```

Synced runs are stored in `~/.kagglediff/runs.db`. Set `KAGGLEDIFF_HOME` to use a different folder.

## Development

```bash
git clone https://github.com/authorshade/kagglediff.git
cd kagglediff
uv sync
uv run pytest
uv run ruff check .
```

The tests use a fake Kaggle client, so they run without an account or network access.

## Limitations

- Only saved notebook versions can be synced, not interactive sessions.
- Some versions have no printed output in their Kaggle log, usually because they were saved without running. No metrics can be read from those.
- The server only reads from Kaggle. It never runs or changes notebooks.

## License

MIT
