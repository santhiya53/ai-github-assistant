"""Unit and STDIO integration tests for the Phase 3 Custom MCP Client."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import mcp.types as mcp_types
import pytest

from mcp_client import (
    GitHubMCPClient,
    MCPConnectionError,
    MCPInvalidInputError,
    MCPToolExecutionError,
    ToolManager,
)


def _sample_tools() -> list[mcp_types.Tool]:
    return [
        mcp_types.Tool(
            name="get_repo_info",
            description="Get repository metadata.",
            inputSchema={
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["owner", "repo"],
            },
        )
    ]


def test_tool_manager_discovery_formatting_and_validation() -> None:
    manager = ToolManager()
    assert manager.format_tools_summary() == "No MCP tools discovered."

    discovered = manager.set_tools(_sample_tools())
    assert len(discovered) == 1
    assert manager.has_tool("get_repo_info")
    assert manager.get_tool("missing") is None

    buffer = io.StringIO()
    summary = manager.display_tools(stream=buffer)
    assert "Name: get_repo_info" in summary
    assert "Description: Get repository metadata." in summary
    assert '"owner"' in summary
    assert buffer.getvalue().strip() == summary

    # Valid call
    args = manager.validate_tool_call("get_repo_info", {"owner": "octocat", "repo": "Hello-World"})
    assert args == {"owner": "octocat", "repo": "Hello-World"}

    # Invalid inputs
    with pytest.raises(MCPInvalidInputError, match="non-empty string"):
        manager.validate_tool_call("", {})
    with pytest.raises(MCPInvalidInputError, match="Unknown MCP tool"):
        manager.validate_tool_call("delete_repo", {"owner": "octocat", "repo": "x"})
    with pytest.raises(MCPInvalidInputError, match="must be a dictionary"):
        manager.validate_tool_call("get_repo_info", ["bad"])  # type: ignore[arg-type]
    with pytest.raises(MCPInvalidInputError, match="Missing required argument"):
        manager.validate_tool_call("get_repo_info", {"owner": "octocat"})
    with pytest.raises(MCPInvalidInputError, match="Unexpected argument"):
        manager.validate_tool_call(
            "get_repo_info", {"owner": "octocat", "repo": "x", "bogus": 1}
        )
    with pytest.raises(MCPInvalidInputError, match="must be a string"):
        manager.validate_tool_call("get_repo_info", {"owner": 123, "repo": "x"})
    with pytest.raises(MCPInvalidInputError, match="must be an integer"):
        manager.validate_tool_call(
            "get_repo_info", {"owner": "octocat", "repo": "x", "limit": True}
        )


def test_tool_manager_parse_call_result() -> None:
    manager = ToolManager()

    ok_result = mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text='{"stars": 42}')],
        isError=False,
    )
    assert manager.parse_call_result("get_repo_info", ok_result) == {"stars": 42}

    tool_err_result = mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text='{"error": "bad path", "error_type": "validation_error"}')],
        isError=False,
    )
    with pytest.raises(MCPToolExecutionError, match="bad path"):
        manager.parse_call_result("read_file_content", tool_err_result)

    raw_err = manager.parse_call_result(
        "read_file_content", tool_err_result, raise_on_error=False
    )
    assert raw_err["error"] == "bad path"

    is_error_result = mcp_types.CallToolResult(
        content=[mcp_types.TextContent(type="text", text="Server crashed")],
        isError=True,
    )
    with pytest.raises(MCPToolExecutionError, match="Server crashed"):
        manager.parse_call_result("get_repo_info", is_error_result)


@pytest.mark.asyncio
async def test_client_requires_connection_and_handles_bad_command() -> None:
    client = GitHubMCPClient()
    assert not client.is_connected

    with pytest.raises(MCPConnectionError, match="not connected"):
        await client.discover_tools()
    with pytest.raises(MCPConnectionError, match="not connected"):
        await client.call_tool("get_repo_info", {"owner": "a", "repo": "b"})

    bad_client = GitHubMCPClient(
        server_command="definitely_nonexistent_python_binary_xyz",
        server_args=[],
        connect_timeout=5.0,
    )
    with pytest.raises(MCPConnectionError, match="Failed to connect"):
        await bad_client.connect()
    assert not bad_client.is_connected


@pytest.mark.asyncio
async def test_client_connects_to_github_mcp_server_discovers_and_handles_errors() -> None:
    client = GitHubMCPClient(env={"GITHUB_TOKEN": ""})

    async with client:
        assert client.is_connected
        assert client.server_info is not None
        assert client.server_info["name"] == "github-repo-assistant"
        assert client.server_info["protocol_version"]

        tools = await client.discover_tools()
        assert {t.name for t in tools} == {
            "get_repo_info",
            "list_repo_files",
            "read_file_content",
            "get_repo_tree",
            "get_recent_commits",
            "list_issues",
        }

        summary = client.tool_manager.format_tools_summary()
        for expected_name in ("get_repo_info", "list_repo_files", "read_file_content"):
            assert expected_name in summary

        # Client-side input validation before RPC
        with pytest.raises(MCPInvalidInputError, match="Missing required argument"):
            await client.call_tool("read_file_content", {"owner": "octocat", "repo": "Hello-World"})

        # Server-side validation error propagated cleanly over STDIO
        with pytest.raises(MCPToolExecutionError, match="Invalid repository path"):
            await client.call_tool(
                "read_file_content",
                {"owner": "octocat", "repo": "Hello-World", "path": "../secret"},
            )

        # Non-raising mode returns the structured error dictionary
        err_dict = await client.call_tool(
            "get_repo_info",
            {"owner": "octocat", "repo": "Hello-World"},
            raise_on_tool_error=False,
        )
        assert err_dict["error_type"] == "github_api_error"
        assert "GITHUB_TOKEN" in err_dict["error"]

    # Clean shutdown resets connection state and cached tools
    assert not client.is_connected
    assert client.server_info is None
    assert client.tool_manager.list_tools() == []
    await client.close()  # Idempotent close should not raise


@pytest.mark.asyncio
async def test_client_executes_multiple_tools_and_timeout_over_stdio(tmp_path: Path) -> None:
    dummy_server = tmp_path / "multi_tool_mcp_server.py"
    dummy_server.write_text(
        """
import asyncio
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("dummy-github")

@mcp.tool()
def get_repo_info(owner: str, repo: str) -> dict:
    \"\"\"Return mock repo info.\"\"\"
    return {"full_name": f"{owner}/{repo}", "stars": 99}

@mcp.tool()
def list_repo_files(owner: str, repo: str, path: str = "") -> dict:
    \"\"\"Return mock file list.\"\"\"
    return {"repository": f"{owner}/{repo}", "path": path or "/", "entries": [{"name": "README.md", "type": "file"}]}

@mcp.tool()
def read_file_content(owner: str, repo: str, path: str) -> dict:
    \"\"\"Return mock file text.\"\"\"
    return {"repository": f"{owner}/{repo}", "path": path, "content": "# Hello"}

@mcp.tool()
async def slow_tool() -> dict:
    \"\"\"Simulate a slow tool.\"\"\"
    await asyncio.sleep(2.0)
    return {"ok": True}

if __name__ == "__main__":
    mcp.run(transport="stdio")
""".strip(),
        encoding="utf-8",
    )

    async with GitHubMCPClient(
        server_command=sys.executable,
        server_args=[str(dummy_server)],
        cwd=tmp_path,
        call_timeout=0.5,
    ) as client:
        info = await client.call_tool(
            "get_repo_info",
            {"owner": "octocat", "repo": "Hello-World"},
        )
        assert info == {"full_name": "octocat/Hello-World", "stars": 99}

        files = await client.call_tool(
            "list_repo_files",
            {"owner": "octocat", "repo": "Hello-World"},
        )
        assert files["entries"][0]["name"] == "README.md"

        readme = await client.call_tool(
            "read_file_content",
            {"owner": "octocat", "repo": "Hello-World", "path": "README.md"},
        )
        assert readme["content"] == "# Hello"

        with pytest.raises(MCPToolExecutionError, match="timed out"):
            await client.call_tool("slow_tool", {})
