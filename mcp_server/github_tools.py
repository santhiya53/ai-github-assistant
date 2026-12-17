"""Read-only GitHub MCP tools registered onto a FastMCP server instance."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from mcp.server.fastmcp import FastMCP

from mcp_server.github_client import (
    GitHubAPIError,
    GitHubClient,
    GitHubValidationError,
)

logger = logging.getLogger(__name__)


async def _execute_tool(
    tool_name: str,
    operation: Callable[[], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    """Run a GitHub client call and convert expected errors into safe tool outputs."""
    try:
        return await operation()
    except GitHubValidationError as exc:
        logger.warning("Validation error in %s: %s", tool_name, exc)
        return {"error": str(exc), "error_type": "validation_error"}
    except GitHubAPIError as exc:
        logger.warning("GitHub API error in %s: %s", tool_name, exc)
        return {"error": str(exc), "error_type": "github_api_error"}
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.exception("Unexpected error in %s", tool_name)
        return {
            "error": f"Unexpected server error in {tool_name}: {type(exc).__name__}",
            "error_type": "internal_error",
        }


def register_github_tools(
    mcp: FastMCP,
    client: GitHubClient | None = None,
) -> None:
    """Register all read-only GitHub tools on the provided FastMCP server."""
    github = client or GitHubClient()

    @mcp.tool()
    async def get_repo_info(owner: str, repo: str) -> dict[str, Any]:
        """Get high-level metadata about a GitHub repository.

        Args:
            owner: GitHub username or organization name (e.g., "octocat").
            repo: Repository name (e.g., "Hello-World").
        """
        return await _execute_tool(
            "get_repo_info",
            lambda: github.get_repo_info(owner=owner, repo=repo),
        )

    @mcp.tool()
    async def list_repo_files(
        owner: str, repo: str, path: str = ""
    ) -> dict[str, Any]:
        """List files and folders in a GitHub repository directory.

        Args:
            owner: GitHub username or organization name.
            repo: Repository name.
            path: Directory path inside the repository (leave empty for root).
        """
        return await _execute_tool(
            "list_repo_files",
            lambda: github.list_repo_files(owner=owner, repo=repo, path=path),
        )

    @mcp.tool()
    async def read_file_content(
        owner: str, repo: str, path: str
    ) -> dict[str, Any]:
        """Read the UTF-8 text content of a specific file in a GitHub repository.

        Args:
            owner: GitHub username or organization name.
            repo: Repository name.
            path: Full path to the file inside the repository (e.g., "README.md").
        """
        return await _execute_tool(
            "read_file_content",
            lambda: github.read_file_content(owner=owner, repo=repo, path=path),
        )

    @mcp.tool()
    async def get_repo_tree(owner: str, repo: str) -> dict[str, Any]:
        """Get the full recursive file and directory tree of the default branch.

        Args:
            owner: GitHub username or organization name.
            repo: Repository name.
        """
        return await _execute_tool(
            "get_repo_tree",
            lambda: github.get_repo_tree(owner=owner, repo=repo),
        )

    @mcp.tool()
    async def get_recent_commits(
        owner: str, repo: str, limit: int = 10
    ) -> dict[str, Any]:
        """List the most recent commits on a repository's default branch.

        Args:
            owner: GitHub username or organization name.
            repo: Repository name.
            limit: Number of commits to fetch (1 to 100, default 10).
        """
        return await _execute_tool(
            "get_recent_commits",
            lambda: github.get_recent_commits(owner=owner, repo=repo, limit=limit),
        )

    @mcp.tool()
    async def list_issues(
        owner: str, repo: str, state: str = "open", limit: int = 20
    ) -> dict[str, Any]:
        """List issues in a GitHub repository (excluding pull requests).

        Args:
            owner: GitHub username or organization name.
            repo: Repository name.
            state: Issue state filter: "open", "closed", or "all" (default "open").
            limit: Maximum number of items to inspect from GitHub (1 to 100, default 20).
        """
        return await _execute_tool(
            "list_issues",
            lambda: github.list_issues(
                owner=owner, repo=repo, state=state, limit=limit
            ),
        )
