"""Custom MCP Client package for communicating with the GitHub MCP Server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp_client.client import (
        GitHubMCPClient,
        MCPClientError,
        MCPConnectionError,
    )
    from mcp_client.tool_manager import (
        MCPInvalidInputError,
        MCPToolExecutionError,
        ToolManager,
        ToolMetadata,
    )

__all__ = [
    "GitHubMCPClient",
    "MCPClientError",
    "MCPConnectionError",
    "MCPInvalidInputError",
    "MCPToolExecutionError",
    "ToolManager",
    "ToolMetadata",
]


def __getattr__(name: str) -> Any:
    """Lazily expose public symbols so `python -m mcp_client.client` emits no runpy warning."""
    if name in {"GitHubMCPClient", "MCPClientError", "MCPConnectionError"}:
        from mcp_client import client

        return getattr(client, name)
    if name in {
        "MCPInvalidInputError",
        "MCPToolExecutionError",
        "ToolManager",
        "ToolMetadata",
    }:
        from mcp_client import tool_manager

        return getattr(tool_manager, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
