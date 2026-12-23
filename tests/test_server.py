import json

import pytest
from mcp import Client

from kagglediff.server import create_server, normalise_ref

from .conftest import kaggle_log

pytestmark = pytest.mark.anyio

NB = "yasin/pannuke-maskrcnn"


async def call(server, tool, **args):
    async with Client(server) as client:
        result = await client.call_tool(tool, args)
    return result


def data(result):
    if result.structured_content is not None:
        content = result.structured_content
        return content.get("result", content) if isinstance(content, dict) else content
    return json.loads(result.content[0].text)


@pytest.fixture
def server(fake_kaggle, store):
    fake_kaggle.add_run(
        NB,
        1,
        kaggle_log("Epoch 1/2", "loss: 0.8 - val_dice: 0.60", "Epoch 2/2", "loss: 0.5 - val_dice: 0.70"),
    )
    fake_kaggle.add_run(
        NB,
        2,
        kaggle_log("Epoch 1/2", "loss: 0.7 - val_dice: 0.65", "Epoch 2/2", "loss: 0.4 - val_dice: 0.68"),
    )
    fake_kaggle.add_run(
        NB,
        3,
        kaggle_log(
            "Epoch 1/2",
            "Traceback (most recent call last):",
            '  File "train.py", line 3, in <module>',
            "torch.OutOfMemoryError: CUDA out of memory.",
        ),
        status="error",
        failure="Notebook exited with code 1",
    )
    return create_server(fake_kaggle, store)


@pytest.mark.parametrize(
    "ref",
    [
        NB,
        f"{NB}/",
        f"https://www.kaggle.com/code/{NB}",
        f"https://www.kaggle.com/code/{NB}?scriptVersionId=1",
    ],
)
def test_normalise_ref(ref):
    assert normalise_ref(ref) == NB


def test_normalise_ref_rejects_garbage():
    with pytest.raises(ValueError):
        normalise_ref("just-a-slug")


async def test_tools_are_listed_and_annotated(server):
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "list_notebooks",
        "get_status",
        "sync_run",
        "list_runs",
        "get_metrics",
        "compare_runs",
        "diff_code",
        "get_errors",
        "read_log",
    }
    assert [name for name, t in tools.items() if not t.annotations.read_only_hint] == ["sync_run"]
    for tool in tools.values():
        assert all("description" in p for p in tool.input_schema["properties"].values()), tool.name


async def test_sync_defaults_to_current_version(server):
    result = data(await call(server, "sync_run", notebook=NB))
    assert result["version"] == 3
    assert result["status"] == "error"
    assert result["error_count"] == 1


async def test_sync_and_compare_two_versions(server):
    await call(server, "sync_run", notebook=NB, version=1)
    synced = data(await call(server, "sync_run", notebook=NB, version=2))
    assert synced["metrics"]["val_dice"]["final"] == 0.68

    result = data(await call(server, "compare_runs", notebook=NB))
    assert (result["a"]["version"], result["b"]["version"]) == (1, 2)
    verdicts = {m["name"]: m["verdict"] for m in result["metrics"]}
    assert verdicts == {"loss": "improved", "val_dice": "regressed"}


async def test_compare_on_best_values(server):
    await call(server, "sync_run", notebook=NB, version=1)
    await call(server, "sync_run", notebook=NB, version=2)
    result = data(await call(server, "compare_runs", notebook=NB, version_a=1, version_b=2, use="best"))
    dice = next(m for m in result["metrics"] if m["name"] == "val_dice")
    assert (dice["a"], dice["b"], dice["verdict"]) == (0.70, 0.68, "regressed")


async def test_compare_with_other_notebook_does_not_judge_loss(server, fake_kaggle):
    other = "yasin/other"
    fake_kaggle.add_run(other, 1, kaggle_log("Epoch 1/1", "loss: 0.2 - val_dice: 0.75"))
    await call(server, "sync_run", notebook=NB, version=1)
    await call(server, "sync_run", notebook=other)
    result = data(await call(server, "compare_runs", notebook=NB, other_notebook=other))
    assert {m["name"]: m["verdict"] for m in result["metrics"]} == {
        "loss": "not_comparable",
        "val_dice": "improved",
    }
    assert result["summary"] == {"not_comparable": 1, "improved": 1}


async def test_metrics_file_takes_precedence(server, fake_kaggle):
    fake_kaggle.outputs[(NB, 1, "metrics.json")] = '{"val_dice": 0.91, "test_dice": 0.88}'
    result = data(await call(server, "sync_run", notebook=NB, version=1))
    assert result["metrics_source"] == "log+metrics.json"
    assert result["metrics"]["val_dice"]["final"] == 0.91
    assert result["metrics"]["loss"]["final"] == 0.5


async def test_errors_and_log_of_failed_run(server):
    await call(server, "sync_run", notebook=NB, version=3)
    errors = data(await call(server, "get_errors", notebook=NB))
    assert errors["failure_message"] == "Notebook exited with code 1"
    assert errors["errors"][0].endswith("CUDA out of memory.")

    log = data(await call(server, "read_log", notebook=NB, contains="cuda"))
    assert log["lines"] == ["torch.OutOfMemoryError: CUDA out of memory."]


async def test_unsynced_run_gives_helpful_error(server):
    result = await call(server, "get_metrics", notebook=NB, version=1)
    assert result.is_error
    assert "sync_run" in result.content[0].text


async def test_list_notebooks_and_runs(server):
    notebooks = data(await call(server, "list_notebooks"))
    assert notebooks[0]["ref"] == NB
    await call(server, "sync_run", notebook=NB, version=2)
    runs = data(await call(server, "list_runs"))
    assert [(r["notebook"], r["version"]) for r in runs] == [(NB, 2)]


async def test_diff_code_defaults_to_the_last_two_versions(server, fake_kaggle):
    fake_kaggle.sources = {(NB, 2): "lr = 0.01\nepochs = 2", (NB, 3): "lr = 0.001\nepochs = 2"}
    result = data(await call(server, "diff_code", notebook=NB))
    assert (result["a"]["version"], result["b"]["version"]) == (2, 3)
    assert (result["added"], result["removed"], result["truncated"]) == (1, 1, False)
    assert "-lr = 0.01" in result["diff"]
    assert "+lr = 0.001" in result["diff"]


async def test_diff_code_with_other_notebook_uses_latest_versions(server, fake_kaggle):
    fake_kaggle.versions["yasin/other"] = 1
    fake_kaggle.sources = {(NB, 3): "a = 1", ("yasin/other", 1): "a = 1"}
    result = data(await call(server, "diff_code", notebook=NB, other_notebook="yasin/other"))
    assert (result["a"]["version"], result["b"]["version"]) == (3, 1)
    assert result["diff"] == []


async def test_diff_code_truncates_long_diffs(server, fake_kaggle):
    fake_kaggle.sources = {(NB, 1): "", (NB, 2): "\n".join(f"x{i} = {i}" for i in range(50))}
    result = data(await call(server, "diff_code", notebook=NB, version_b=2, max_lines=10))
    assert result["truncated"]
    assert len(result["diff"]) == 10
    assert result["added"] == 50


async def test_diff_code_needs_an_earlier_version(server):
    result = await call(server, "diff_code", notebook=NB, version_b=1)
    assert result.is_error
    assert "no version before 1" in result.content[0].text
