"""Unit and protocol-level tests for the Phase 1 GitHub MCP server."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP

from mcp_server.github_client import (
    MAX_CONTENT_CHARS,
    MAX_FILE_SIZE_BYTES,
    GitHubAPIError,
    GitHubClient,
    GitHubValidationError,
    validate_identifier,
    validate_issue_state,
    validate_limit,
    validate_repo_path,
)
from mcp_server.github_tools import register_github_tools


def _make_mock_client(handler, *, token: str = "ghp_super_secret_test_token") -> GitHubClient:
    transport = httpx.MockTransport(handler)
    async_client = httpx.AsyncClient(
        base_url="https://api.github.com",
        transport=transport,
    )
    return GitHubClient(token=token, http_client=async_client)


async def _call_tool_json(mcp: FastMCP, name: str, args: dict) -> dict:
    result = await mcp.call_tool(name, args)
    content_list = result[0] if isinstance(result, tuple) else result
    return json.loads(content_list[0].text)


def test_validation_rejects_bad_inputs() -> None:
    with pytest.raises(GitHubValidationError):
        validate_identifier("", "owner")
    with pytest.raises(GitHubValidationError):
        validate_identifier("../etc", "repo")
    with pytest.raises(GitHubValidationError):
        validate_identifier("bad/name", "owner")
    with pytest.raises(GitHubValidationError):
        validate_repo_path("../../secret", allow_empty=True)
    with pytest.raises(GitHubValidationError):
        validate_repo_path("folder\\file.py", allow_empty=True)
    with pytest.raises(GitHubValidationError):
        validate_repo_path("", allow_empty=False)
    with pytest.raises(GitHubValidationError):
        validate_limit(0)
    with pytest.raises(GitHubValidationError):
        validate_limit(101)
    with pytest.raises(GitHubValidationError):
        validate_limit(True)  # type: ignore[arg-type]
    with pytest.raises(GitHubValidationError):
        validate_issue_state("merged")


@pytest.mark.asyncio
async def test_missing_token_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    client = GitHubClient(env_path=empty_env)
    with pytest.raises(GitHubAPIError, match="GITHUB_TOKEN is missing"):
        await client.get_repo_info("octocat", "Hello-World")


@pytest.mark.asyncio
async def test_loads_token_from_dotenv_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GITHUB_TOKEN=dotenv_loaded_token_123\n", encoding="utf-8")

    client = GitHubClient(env_path=env_file)
    assert client._require_token() == "dotenv_loaded_token_123"


@pytest.mark.asyncio
async def test_all_six_mcp_tools_with_mocked_github() -> None:
    readme_b64 = base64.b64encode(b"# Hello World\nSample README").decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.split(b"?")[0].decode("ascii")
        if path == "/repos/octocat/Hello-World":
            return httpx.Response(
                200,
                json={
                    "full_name": "octocat/Hello-World",
                    "description": "My first repository",
                    "visibility": "public",
                    "private": False,
                    "default_branch": "feature/v2",
                    "language": "Python",
                    "topics": ["demo"],
                    "stargazers_count": 10,
                    "forks_count": 2,
                    "open_issues_count": 1,
                    "license": {"spdx_id": "MIT"},
                    "html_url": "https://github.com/octocat/Hello-World",
                },
            )
        if path == "/repos/octocat/Hello-World/contents":
            return httpx.Response(
                200,
                json=[
                    {"name": "README.md", "path": "README.md", "type": "file", "size": 25},
                    {"name": "src", "path": "src", "type": "dir", "size": 0},
                ],
            )
        if path == "/repos/octocat/Hello-World/contents/README.md":
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "path": "README.md",
                    "size": 25,
                    "sha": "abc123",
                    "encoding": "base64",
                    "content": readme_b64,
                },
            )
        if path == "/repos/octocat/Hello-World/git/trees/feature%2Fv2":
            return httpx.Response(
                200,
                json={
                    "truncated": False,
                    "tree": [
                        {"path": "src", "type": "tree"},
                        {"path": "README.md", "type": "blob", "size": 25},
                    ],
                },
            )
        if path == "/repos/octocat/Hello-World/commits":
            return httpx.Response(
                200,
                json=[
                    {
                        "sha": "1234567890abcdef",
                        "html_url": "https://github.com/octocat/Hello-World/commit/1234567",
                        "commit": {
                            "message": "Initial commit\n\nDetails",
                            "author": {"name": "Octo", "date": "2026-01-01T00:00:00Z"},
                        },
                    }
                ],
            )
        if path == "/repos/octocat/Hello-World/issues":
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 1,
                        "title": "Bug report",
                        "state": "open",
                        "user": {"login": "alice"},
                        "labels": [{"name": "bug"}],
                        "comments": 0,
                        "created_at": "2026-01-02T00:00:00Z",
                        "html_url": "https://github.com/octocat/Hello-World/issues/1",
                        "body": "Something broke",
                    },
                    {
                        "number": 2,
                        "title": "A Pull Request",
                        "pull_request": {"url": "https://api.github.com/..."},
                    },
                ],
            )
        return httpx.Response(404, json={"message": "Not Found"})

    client = _make_mock_client(handler)
    mcp = FastMCP("test-github-server")
    register_github_tools(mcp, client=client)

    tools = await mcp.list_tools()
    assert {t.name for t in tools} == {
        "get_repo_info",
        "list_repo_files",
        "read_file_content",
        "get_repo_tree",
        "get_recent_commits",
        "list_issues",
    }

    info = await _call_tool_json(mcp, "get_repo_info", {"owner": "octocat", "repo": "Hello-World"})
    assert info["default_branch"] == "feature/v2"

    files = await _call_tool_json(mcp, "list_repo_files", {"owner": "octocat", "repo": "Hello-World", "path": ""})
    assert files["entries"][0]["name"] == "src"  # directories sorted first

    readme = await _call_tool_json(mcp, "read_file_content", {"owner": "octocat", "repo": "Hello-World", "path": "README.md"})
    assert "Sample README" in readme["content"]

    tree = await _call_tool_json(mcp, "get_repo_tree", {"owner": "octocat", "repo": "Hello-World"})
    assert tree["total_returned"] == 2
    assert tree["branch"] == "feature/v2"

    commits = await _call_tool_json(mcp, "get_recent_commits", {"owner": "octocat", "repo": "Hello-World", "limit": 5})
    assert commits["commits"][0]["sha"] == "1234567"

    issues = await _call_tool_json(mcp, "list_issues", {"owner": "octocat", "repo": "Hello-World"})
    assert issues["count"] == 1  # PR #2 filtered out
    assert issues["issues"][0]["title"] == "Bug report"


@pytest.mark.asyncio
async def test_edge_cases_empty_file_special_chars_binary_and_truncation() -> None:
    huge_text = ("a" * (MAX_CONTENT_CHARS + 50)).encode("utf-8")
    huge_b64 = base64.b64encode(huge_text).decode("ascii")
    binary_b64 = base64.b64encode(b"\xff\xfe\x00\x81").decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.split(b"?")[0].decode("ascii")
        if path == "/repos/octocat/repo/contents/empty.txt":
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "path": "empty.txt",
                    "size": 0,
                    "sha": "000",
                    "encoding": "base64",
                    "content": "",
                },
            )
        if path == "/repos/octocat/repo/contents/docs/My%20File%20%231.md":
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "path": "docs/My File #1.md",
                    "size": 5,
                    "sha": "111",
                    "encoding": "base64",
                    "content": base64.b64encode(b"hello").decode("ascii"),
                },
            )
        if path == "/repos/octocat/repo/contents/huge.txt":
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "path": "huge.txt",
                    "size": len(huge_text),
                    "sha": "222",
                    "encoding": "base64",
                    "content": huge_b64,
                },
            )
        if path == "/repos/octocat/repo/contents/too_big.bin":
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "path": "too_big.bin",
                    "size": MAX_FILE_SIZE_BYTES + 1,
                    "encoding": "none",
                },
            )
        if path == "/repos/octocat/repo/contents/image.png":
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "path": "image.png",
                    "size": 4,
                    "encoding": "base64",
                    "content": binary_b64,
                },
            )
        if path == "/repos/octocat/repo/contents/src":
            return httpx.Response(200, json=[{"name": "app.py"}])
        return httpx.Response(404, json={"message": "Not Found"})

    mcp = FastMCP("edge-test-server")
    register_github_tools(mcp, client=_make_mock_client(handler))

    empty_res = await _call_tool_json(mcp, "read_file_content", {"owner": "octocat", "repo": "repo", "path": "empty.txt"})
    assert empty_res["content"] == ""
    assert empty_res["truncated"] is False

    special_res = await _call_tool_json(mcp, "read_file_content", {"owner": "octocat", "repo": "repo", "path": "docs/My File #1.md"})
    assert special_res["content"] == "hello"

    huge_res = await _call_tool_json(mcp, "read_file_content", {"owner": "octocat", "repo": "repo", "path": "huge.txt"})
    assert huge_res["truncated"] is True
    assert len(huge_res["content"]) == MAX_CONTENT_CHARS

    too_big = await _call_tool_json(mcp, "read_file_content", {"owner": "octocat", "repo": "repo", "path": "too_big.bin"})
    assert too_big["error_type"] == "validation_error"

    binary_res = await _call_tool_json(mcp, "read_file_content", {"owner": "octocat", "repo": "repo", "path": "image.png"})
    assert binary_res["error_type"] == "validation_error"

    dir_res = await _call_tool_json(mcp, "read_file_content", {"owner": "octocat", "repo": "repo", "path": "src"})
    assert dir_res["error_type"] == "validation_error"


@pytest.mark.asyncio
async def test_api_errors_and_token_never_leaked(caplog: pytest.LogCaptureFixture) -> None:
    secret = "ghp_super_secret_token_xyz"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.split(b"?")[0].decode("ascii")
        if path == "/repos/octocat/unauth":
            return httpx.Response(401, json={"message": f"Bad token {secret}"})
        if path == "/repos/octocat/ratelimit":
            return httpx.Response(
                403,
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1767225600"},
                json={"message": "API rate limit exceeded"},
            )
        if path == "/repos/octocat/timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(404, json={"message": f"Missing {secret}"})

    mcp = FastMCP("error-test-server")
    register_github_tools(mcp, client=_make_mock_client(handler, token=secret))

    unauth = await _call_tool_json(mcp, "get_repo_info", {"owner": "octocat", "repo": "unauth"})
    assert unauth["error_type"] == "github_api_error"
    assert secret not in json.dumps(unauth)

    rate = await _call_tool_json(mcp, "get_repo_info", {"owner": "octocat", "repo": "ratelimit"})
    assert "rate limit exceeded" in rate["error"].lower()

    missing = await _call_tool_json(mcp, "get_repo_info", {"owner": "octocat", "repo": "missing"})
    assert missing["error_type"] == "github_api_error"
    assert secret not in json.dumps(missing)

    timed_out = await _call_tool_json(mcp, "get_repo_info", {"owner": "octocat", "repo": "timeout"})
    assert "timed out" in timed_out["error"].lower()

    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_stdio_server_handshake_and_tool_listing() -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env={"GITHUB_TOKEN": ""},
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            names = {tool.name for tool in tools_result.tools}
            assert names == {
                "get_repo_info",
                "list_repo_files",
                "read_file_content",
                "get_repo_tree",
                "get_recent_commits",
                "list_issues",
            }

            # Verify validation error returns cleanly over real stdio JSON-RPC
            res = await session.call_tool(
                "read_file_content",
                {"owner": "octocat", "repo": "Hello-World", "path": "../secret"},
            )
            payload = json.loads(res.content[0].text)
            assert payload["error_type"] == "validation_error"
