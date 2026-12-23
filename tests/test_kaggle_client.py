from types import SimpleNamespace

import pytest

from kagglediff.kaggle_client import NotebookInfo, OfficialKaggleClient


class NoisyApi:
    """Prints to stdout on every call, like the kaggle package does when it is outdated."""

    def kernels_list(self, **kwargs):
        print("Warning: outdated version")
        kernel = SimpleNamespace(ref="me/nb", title="nb", current_version_number=0, last_run_time=None)
        return [kernel, None]

    def kernels_status(self, ref):
        print("Warning: outdated version")
        return SimpleNamespace(status="COMPLETE", failure_message="")

    def kernels_logs(self, ref):
        print("Warning: outdated version")
        return "log"

    def kernels_output(self, ref, path, **kwargs):
        print("Warning: outdated version")
        return [], None


@pytest.fixture
def client():
    client = OfficialKaggleClient()
    client._api = NoisyApi()
    return client


def test_list_notebooks_converts_kernels(client):
    assert client.list_notebooks() == [NotebookInfo("me/nb", "nb", 0, None)]


def test_package_output_does_not_reach_stdout(client, capsys):
    client.list_notebooks()
    client.status("me/nb", 1)
    client.log("me/nb", 1)
    client.output_file("me/nb", 1, "metrics.json")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("Warning") == 4
