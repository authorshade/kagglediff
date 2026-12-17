"""Run the real server without Kaggle credentials."""

import os
import sys

import pytest
from mcp import Client, StdioServerParameters

pytestmark = pytest.mark.anyio


async def test_stdio_server_starts_and_reports_missing_credentials(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE")}
    env.update(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        KAGGLE_CONFIG_DIR=str(tmp_path / ".kaggle"),
        KAGGLEDIFF_HOME=str(tmp_path / "store"),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    params = StdioServerParameters(command=sys.executable, args=["-m", "kagglediff"], env=env)

    async with Client(params) as client:
        tools = await client.list_tools()
        assert len(tools.tools) == 8

        result = await client.call_tool("list_notebooks", {})
        assert result.is_error
        assert "credentials" in result.content[0].text.lower()

        # The server should keep working after the login error.
        runs = await client.call_tool("list_runs", {})
        assert not runs.is_error
