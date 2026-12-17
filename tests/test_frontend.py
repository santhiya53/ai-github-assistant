"""Unit and Streamlit AppTest tests for the Phase 5 Streamlit frontend."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from agent import AgentResponse, GitHubGeminiAgent, ToolCallTrace
from app.components import (
    build_analysis_report_markdown,
    detect_code_language,
    get_env_status,
    parse_github_repo_input,
)
from app.dashboard import AsyncAgentRunner, connect_to_repository
from mcp_client import ToolMetadata


class FakeDashboardAgent:
    """Mock GitHubGeminiAgent verifying Streamlit routes every call through the agent."""

    def __init__(self) -> None:
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []
        self.asked_prompts: list[str] = []
        self.history_cleared = 0
        self.discovered_tools = [
            ToolMetadata("get_repo_info", "Repo info", {}),
            ToolMetadata("get_repo_tree", "Repo tree", {}),
            ToolMetadata("read_file_content", "Read file", {}),
        ]

    def clear_history(self) -> None:
        self.history_cleared += 1

    async def close(self) -> None:
        return None

    async def run_mcp_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        self.tool_calls.append((tool_name, args))
        owner = args.get("owner", "octocat")
        repo = args.get("repo", "Hello-World")

        if tool_name == "get_repo_info":
            return {
                "full_name": f"{owner}/{repo}",
                "description": "Demo repo",
                "visibility": "public",
                "default_branch": "main",
                "language": "Python",
                "topics": ["mcp", "ai"],
                "stars": 120,
                "forks": 15,
                "open_issues_count": 2,
                "license": "MIT",
                "html_url": f"https://github.com/{owner}/{repo}",
            }
        if tool_name == "get_repo_tree":
            return {
                "branch": "main",
                "truncated": False,
                "tree": [
                    {"path": "README.md", "type": "file", "size": 100},
                    {"path": "src/main.py", "type": "file", "size": 250},
                ],
            }
        if tool_name == "read_file_content":
            return {
                "path": args["path"],
                "size_bytes": 18,
                "truncated": False,
                "content": "print('hello mcp')",
            }
        if tool_name == "get_recent_commits":
            return {
                "commits": [
                    {
                        "sha": "abc1234",
                        "message": "Initial commit",
                        "author": "Octo",
                        "date": "2026-01-01T00:00:00Z",
                        "html_url": f"https://github.com/{owner}/{repo}/commit/abc1234",
                    }
                ]
            }
        if tool_name == "list_issues":
            return {
                "state": args.get("state", "open"),
                "issues": [
                    {
                        "number": 1,
                        "title": "Add docs",
                        "state": "open",
                        "author": "alice",
                        "labels": ["docs"],
                        "comments": 1,
                        "html_url": f"https://github.com/{owner}/{repo}/issues/1",
                        "body_preview": "Please document setup.",
                    }
                ],
            }
        return {}

    async def ask(
        self,
        question: str,
        *,
        default_owner: str | None = None,
        default_repo: str | None = None,
    ) -> AgentResponse:
        self.asked_prompts.append(question)
        return AgentResponse(
            answer=f"AI analyzed `{default_owner}/{default_repo}` cleanly.",
            model="gemini-2.5-flash",
            hops_used=2,
            tool_calls=[
                ToolCallTrace(
                    name="get_repo_info",
                    arguments={"owner": default_owner, "repo": default_repo},
                    result={"full_name": f"{default_owner}/{default_repo}"},
                )
            ],
        )


def test_parse_github_repo_input_valid_and_invalid() -> None:
    assert parse_github_repo_input("octocat/Hello-World") == ("octocat", "Hello-World")
    assert parse_github_repo_input("https://github.com/octocat/Hello-World") == (
        "octocat",
        "Hello-World",
    )
    assert parse_github_repo_input("https://github.com/octocat/Hello-World.git") == (
        "octocat",
        "Hello-World",
    )
    assert parse_github_repo_input(
        "https://github.com/pallets/flask/tree/main"
    ) == ("pallets", "flask")

    for bad in [
        "",
        "justonepart",
        "https://gitlab.com/user/repo",
        "https://github.com/onlyowner",
        "../bad/repo",
    ]:
        with pytest.raises(ValueError):
            parse_github_repo_input(bad)


def test_detect_code_language_and_report_markdown() -> None:
    assert detect_code_language("app/main.py") == "python"
    assert detect_code_language("README.md") == "markdown"
    assert detect_code_language("Dockerfile") == "dockerfile"
    assert detect_code_language("unknown.xyz") == "text"

    md = build_analysis_report_markdown(
        owner="octocat",
        repo="Hello-World",
        repo_info={"full_name": "octocat/Hello-World", "stars": 10, "language": "Python"},
        ai_summary="Clean modular structure.",
        commits_data={"commits": [{"sha": "1234567", "message": "Init", "author": "Octo", "date": "2026-01-01"}]},
        issues_data={"issues": [{"number": 1, "title": "Bug", "author": "alice"}]},
    )
    assert "# Repository Analysis Report: octocat/Hello-World" in md
    assert "Clean modular structure." in md
    assert "`1234567`" in md
    assert "#1" in md


def test_env_status_never_exposes_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GITHUB_TOKEN=ghp_secret_abc\nGEMINI_API_KEY=AIza_secret_xyz\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    status = get_env_status(env_path=env_file)
    assert status == {
        "env_file_exists": True,
        "github_token_configured": True,
        "gemini_api_key_configured": True,
    }
    assert "ghp_secret_abc" not in str(status)
    assert "AIza_secret_xyz" not in str(status)


def test_connect_to_repository_routes_through_agent_and_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_state: dict[str, Any] = {"issue_state_filter": "open"}
    monkeypatch.setattr(st, "session_state", fake_state)

    runner = AsyncAgentRunner()
    fake_agent = FakeDashboardAgent()
    try:
        owner, repo = connect_to_repository(
            "https://github.com/octocat/Hello-World",
            runner=runner,
            agent=fake_agent,  # type: ignore[arg-type]
        )
        assert (owner, repo) == ("octocat", "Hello-World")
        assert fake_state["connected_owner"] == "octocat"
        assert fake_state["repo_info"]["stars"] == 120
        assert [c[0] for c in fake_agent.tool_calls] == [
            "get_repo_info",
            "get_repo_tree",
            "get_recent_commits",
            "list_issues",
        ]
        assert fake_agent.history_cleared == 1
    finally:
        runner.close(fake_agent)  # type: ignore[arg-type]


def test_streamlit_apptest_renders_and_connects_with_mocked_agent() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Inject mocked agent into session state, enter repo URL, and click Connect
    fake_agent = FakeDashboardAgent()
    at.session_state["agent"] = fake_agent
    at.text_input(key="repo_input").set_value("https://github.com/octocat/Hello-World")
    connect_btn = next(b for b in at.button if b.label == "Connect to Repository")
    connect_btn.click().run()

    assert not at.exception
    assert at.session_state["connected_owner"] == "octocat"
    assert at.session_state["connected_repo"] == "Hello-World"
    assert any("120" in m.value for m in at.metric)

    # Test AI chat message through the mocked agent
    at.chat_input[0].set_value("What does this repo do?").run()
    assert not at.exception
    assert any("What does this repo do?" in p for p in fake_agent.asked_prompts)

    # Test Analyze Repository Architecture & Generate Full AI Analysis Report buttons
    arch_btn = next(b for b in at.button if b.label == "Analyze Repository Architecture")
    arch_btn.click().run()
    assert not at.exception
    assert at.session_state["architecture_analysis"] is not None

    report_btn = next(b for b in at.button if b.label == "Generate Full AI Analysis Report")
    report_btn.click().run()
    assert not at.exception
    assert at.session_state["ai_report_markdown"] is not None

    # Test invalid repo URL validation message in UI
    at.text_input(key="repo_input").set_value("https://notgithub.com/a/b")
    connect_btn = next(b for b in at.button if b.label == "Connect to Repository")
    connect_btn.click().run()
    assert not at.exception
    assert len(at.sidebar.error) >= 1

    # Cleanly stop background runner created during AppTest
    runner = at.session_state["runner"]
    if runner is not None:
        runner.close(fake_agent)
