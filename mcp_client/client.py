"""STDIO MCP Client that connects to the Custom GitHub MCP Server."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import os
from pathlib import Path
import sys
from typing import Any, Sequence

# Ensure project root is importable if run directly as `python mcp_client/client.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402
from mcp.shared.exceptions import McpError  # noqa: E402
import mcp.types as mcp_types  # noqa: E402

from mcp_client.tool_manager import (  # noqa: E402
    MCPClientError,
    MCPToolExecutionError,
    ToolManager,
    ToolMetadata,
)


class MCPConnectionError(MCPClientError):
    """Raised when connecting to, initializing, or communicating with the MCP server fails."""


class GitHubMCPClient:
    """Async MCP client communicating with the GitHub MCP Server over STDIO."""

    def __init__(
        self,
        *,
        server_command: str | None = None,
        server_args: Sequence[str] | None = None,
        cwd: Path | str | None = None,
        env: dict[str, str] | None = None,
        connect_timeout: float = 15.0,
        call_timeout: float = 30.0,
    ) -> None:
        self._server_command = server_command or sys.executable
        self._server_args = (
            list(server_args)
            if server_args is not None
            else ["-m", "mcp_server.server"]
        )
        self._cwd = str(cwd or _PROJECT_ROOT)
        self._env_overrides = dict(env) if env is not None else None
        self._connect_timeout = connect_timeout
        self._call_timeout = call_timeout

        self.tool_manager = ToolManager()
        self._exit_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._init_result: mcp_types.InitializeResult | None = None

    @property
    def is_connected(self) -> bool:
        """Return True if an initialized MCP ClientSession is active."""
        return self._session is not None

    @property
    def initialize_result(self) -> mcp_types.InitializeResult | None:
        """Return the MCP `InitializeResult` from the active session, if connected."""
        return self._init_result

    @property
    def server_info(self) -> dict[str, Any] | None:
        """Return basic server identity and protocol version after initialization."""
        if self._init_result is None:
            return None
        info = self._init_result.serverInfo
        return {
            "name": info.name,
            "version": info.version,
            "protocol_version": self._init_result.protocolVersion,
        }

    async def __aenter__(self) -> GitHubMCPClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    def _build_server_params(self) -> StdioServerParameters:
        """Build STDIO parameters while preserving host environment variables."""
        merged_env: dict[str, str] | None = None
        if self._env_overrides is not None:
            merged_env = os.environ.copy()
            merged_env.update(self._env_overrides)

        return StdioServerParameters(
            command=self._server_command,
            args=self._server_args,
            cwd=self._cwd,
            env=merged_env,
        )

    async def connect(self) -> None:
        """Launch the MCP Server subprocess over STDIO and initialize the session."""
        if self.is_connected:
            return

        stack = AsyncExitStack()
        try:
            server_params = self._build_server_params()
            read_stream, write_stream = await asyncio.wait_for(
                stack.enter_async_context(stdio_client(server_params)),
                timeout=self._connect_timeout,
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            init_result = await asyncio.wait_for(
                session.initialize(),
                timeout=self._connect_timeout,
            )
            self._exit_stack = stack
            self._session = session
            self._init_result = init_result
        except TimeoutError as exc:
            await self._safe_close_stack(stack)
            raise MCPConnectionError(
                f"Timed out after {self._connect_timeout}s connecting to MCP server."
            ) from exc
        except (OSError, McpError, ValueError) as exc:
            await self._safe_close_stack(stack)
            raise MCPConnectionError(
                f"Failed to connect to MCP server: {exc}"
            ) from exc
        except Exception as exc:
            await self._safe_close_stack(stack)
            raise MCPConnectionError(
                f"Unexpected error connecting to MCP server: {type(exc).__name__}: {exc}"
            ) from exc

    async def _safe_close_stack(self, stack: AsyncExitStack | None) -> None:
        """Close an AsyncExitStack quietly without masking original exceptions."""
        if stack is None:
            return
        try:
            await stack.aclose()
        except Exception:
            pass

    async def close(self) -> None:
        """Cleanly shut down the MCP ClientSession and STDIO subprocess."""
        stack = self._exit_stack
        self._session = None
        self._init_result = None
        self._exit_stack = None
        self.tool_manager.clear()
        await self._safe_close_stack(stack)

    def _require_session(self) -> ClientSession:
        """Ensure the client is connected before issuing MCP requests."""
        if self._session is None:
            raise MCPConnectionError(
                "MCP client is not connected. Call `await client.connect()` or use `async with GitHubMCPClient():` first."
            )
        return self._session

    async def discover_tools(self) -> list[ToolMetadata]:
        """Query `tools/list` (including pagination) and cache tool metadata."""
        session = self._require_session()
        all_tools: list[mcp_types.Tool] = []
        cursor: str | None = None
        try:
            while True:
                result = await asyncio.wait_for(
                    session.list_tools(cursor=cursor),
                    timeout=self._call_timeout,
                )
                all_tools.extend(result.tools)
                if not result.nextCursor:
                    break
                cursor = result.nextCursor
        except TimeoutError as exc:
            raise MCPConnectionError(
                f"Timed out after {self._call_timeout}s listing MCP tools."
            ) from exc
        except McpError as exc:
            raise MCPConnectionError(f"Failed to list MCP tools: {exc}") from exc
        except Exception as exc:
            raise MCPConnectionError(
                f"Transport error during tools/list: {type(exc).__name__}: {exc}"
            ) from exc

        return self.tool_manager.set_tools(all_tools)

    def display_tools(self) -> str:
        """Display each discovered tool's name, description, and input schema."""
        return self.tool_manager.display_tools()

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_tool_error: bool = True,
    ) -> dict[str, Any]:
        """Execute a discovered MCP tool using `tools/call`."""
        session = self._require_session()

        if not self.tool_manager.list_tools():
            await self.discover_tools()

        clean_args = self.tool_manager.validate_tool_call(name, arguments)
        clean_name = name.strip()

        try:
            result = await asyncio.wait_for(
                session.call_tool(clean_name, clean_args),
                timeout=self._call_timeout,
            )
        except TimeoutError as exc:
            raise MCPToolExecutionError(
                f"MCP tool '{clean_name}' timed out after {self._call_timeout}s.",
                error_type="timeout_error",
            ) from exc
        except McpError as exc:
            raise MCPToolExecutionError(
                f"MCP protocol error calling '{clean_name}': {exc}",
                error_type="mcp_protocol_error",
            ) from exc
        except Exception as exc:
            await self.close()
            raise MCPConnectionError(
                f"Transport error calling '{clean_name}': {type(exc).__name__}: {exc}"
            ) from exc

        return self.tool_manager.parse_call_result(
            clean_name,
            result,
            raise_on_error=raise_on_tool_error,
        )


async def _run_cli_demo() -> None:
    """Connect to the GitHub MCP Server, discover tools, display them, and close."""
    async with GitHubMCPClient() as client:
        await client.discover_tools()
        client.display_tools()


if __name__ == "__main__":
    asyncio.run(_run_cli_demo())
