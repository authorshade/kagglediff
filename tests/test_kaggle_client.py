from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from requests import HTTPError

from kagglediff.kaggle_client import KaggleClientError, NotebookInfo, OfficialKaggleClient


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


@pytest.mark.parametrize("source", ["x = 1", ""])
def test_source_requests_the_given_version(client, source):
    requests = []

    def get_kernel(request):
        requests.append(request)
        return SimpleNamespace(blob=SimpleNamespace(source=source))

    kernels = SimpleNamespace(kernels_api_client=SimpleNamespace(get_kernel=get_kernel))
    client._api.build_kaggle_client = lambda: nullcontext(SimpleNamespace(kernels=kernels))

    if source:
        assert client.source("me/nb", 3) == source
    else:
        with pytest.raises(LookupError, match="version 3"):
            client.source("me/nb", 3)
    assert (requests[0].user_name, requests[0].kernel_slug, requests[0].version_label) == ("me", "nb", "v3")


@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (404, LookupError, "could not find this notebook or version"),
        (403, LookupError, "do not have access"),
        (429, KaggleClientError, "limiting requests"),
        (500, HTTPError, "Client Error"),
    ],
)
def test_http_errors_are_readable(client, status, error, message):
    def kernels_status(ref):
        raise HTTPError("Client Error", response=SimpleNamespace(status_code=status))

    client._api.kernels_status = kernels_status
    with pytest.raises(error, match=message):
        client.status("me/nb", 99)
