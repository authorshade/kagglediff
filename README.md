# kagglediff

Compare Kaggle notebook versions like experiments.

kagglediff is an [MCP](https://modelcontextprotocol.io) server. It downloads the logs of your Kaggle notebook versions, pulls out the metrics and errors, and lets an MCP client such as Claude Desktop or VS Code compare runs for you.

I wrote it while comparing sigmoid and softmax mask heads for Mask R-CNN on the PanNuke dataset. Each notebook trained three seeds, and opening logs one by one to compare versions got tedious quickly.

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

With `use="mean"` and at least three seeds per run, each metric also gets a `significant` field: `true` if the difference is larger than the variation between seeds (Welch's t-test, 95% level) and `false` if not. With fewer seeds it is `null`.

The notebooks were not changed in any way. Every number was read from their training logs.

## Tools

- `list_notebooks`: your notebooks, most recently run first
- `run_status`: whether a version is queued, running, complete or failed
- `sync_run`: downloads a version's log and saves its metrics and errors locally
- `list_runs`: runs that have already been synced
- `run_metrics`: final, best and mean value of each metric
- `compare_runs`: compares two versions, or two different notebooks, metric by metric
- `run_errors`: tracebacks and error lines from a run
- `read_log`: the end of a run's log, optionally filtered by text

Notebooks can be given as `owner/notebook-slug` or as a kaggle.com link. If no version is given, the latest one is used.

## How metrics are found

Most training logs work as they are. These kinds of lines are recognised:

```
loss: 0.2140 - accuracy: 0.9120 - val_loss: 0.2531
epoch=3 train/loss=0.214 val/dice=0.781
[ep 03 it 0050/664] loss 0.8540 mask 0.2018 lr 5.00e-03
epoch 03 | train 0.98 (mask 0.22) | val 0.94 (mask 0.21)
seed42 {'AP': 0.3536, 'AP50': 0.5855, 'mPQ': 0.3905}
```

COCO evaluation summaries printed by pycocotools are also read, and saved as `segm/AP`, `segm/AP50`, `bbox/AR@100` and so on.

If you want exact control, write a `metrics.json` file to the notebook output. Its values take priority over the log:

```python
import json

json.dump({"test_dice": 0.812, "val_loss": [0.61, 0.52, 0.47]}, open("metrics.json", "w"))
```

When comparing, metrics with names like loss, error or mse count as lower-is-better, and metrics like accuracy, AP, dice or PQ count as higher-is-better. For other names the direction is guessed from how the value changed during training. Learning rate and similar settings are shown but not judged.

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

To try the tools by hand without an AI client, use the MCP Inspector:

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
- Logs with an unusual format may need a `metrics.json` file.
- The server only reads from Kaggle. It never runs or changes notebooks.

## License

MIT
