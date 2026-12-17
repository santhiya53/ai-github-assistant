"""FastMCP server entrypoint for the read-only GitHub MCP Server."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys

# Ensure project root is importable even when executed as `mcp dev mcp_server/server.py`
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from mcp.server.fastmcp import FastMCP  # noqa: E402

from mcp_server.github_tools import register_github_tools  # noqa: E402


class _TokenRedactingFilter(logging.Filter):
    """Ensure GITHUB_TOKEN is never printed into log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        token = os.getenv("GITHUB_TOKEN", "").strip()
        if token and token != "your_github_personal_access_token_here":
            message = record.getMessage()
            if token in message:
                record.msg = message.replace(token, "[REDACTED]")
                record.args = ()
        return True


def _configure_logging() -> None:
    """Send all server logs to stderr so stdout stays clean for stdio JSON-RPC."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    redactor = _TokenRedactingFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(redactor)
    # Prevent HTTP libraries from emitting verbose request logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


_configure_logging()

# FastMCP instance discovered by `mcp dev` / `mcp run` and stdio clients
mcp = FastMCP("github-repo-assistant")
register_github_tools(mcp)


def main() -> None:
    """Start the MCP server using stdio transport."""
    logging.getLogger(__name__).info("Starting GitHub MCP server over stdio...")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
