"""Tool discovery storage, validation, display formatting, and result parsing."""

from __future__ import annotations

from dataclasses import dataclass
import json
import sys
from typing import Any, Sequence, TextIO

import mcp.types as mcp_types


class MCPClientError(RuntimeError):
    """Base exception for all MCP client errors."""


class MCPInvalidInputError(MCPClientError, ValueError):
    """Raised when a caller passes an unknown tool name or invalid arguments."""


class MCPToolExecutionError(MCPClientError):
    """Raised when an MCP tool returns an error or fails during execution."""

    def __init__(self, message: str, *, error_type: str = "tool_error") -> None:
        super().__init__(message)
        self.error_type = error_type


@dataclass(frozen=True)
class ToolMetadata:
    """Normalized metadata for a single discovered MCP tool."""

    name: str
    description: str
    input_schema: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert tool metadata into a plain dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolManager:
    """Manages discovered MCP tools, argument validation, and response parsing."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolMetadata] = {}

    def clear(self) -> None:
        """Remove all cached tools (e.g., on disconnect)."""
        self._tools.clear()

    def set_tools(self, tools: Sequence[mcp_types.Tool]) -> list[ToolMetadata]:
        """Store tools returned by MCP `tools/list`."""
        self._tools.clear()
        for tool in tools:
            metadata = ToolMetadata(
                name=tool.name,
                description=(tool.description or "").strip(),
                input_schema=dict(tool.inputSchema or {}),
            )
            self._tools[metadata.name] = metadata
        return self.list_tools()

    def list_tools(self) -> list[ToolMetadata]:
        """Return all discovered tools in registration order."""
        return list(self._tools.values())

    def get_tool(self, name: str) -> ToolMetadata | None:
        """Look up a discovered tool by its exact name."""
        return self._tools.get(name)

    def has_tool(self, name: str) -> bool:
        """Return True if a tool with this name has been discovered."""
        return name in self._tools

    def validate_tool_call(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate tool name and arguments against the discovered tool schema."""
        if not isinstance(name, str) or not name.strip():
            raise MCPInvalidInputError("Tool name must be a non-empty string.")

        clean_name = name.strip()
        tool = self._tools.get(clean_name)
        if tool is None:
            available = ", ".join(self._tools.keys()) or "(none discovered)"
            raise MCPInvalidInputError(
                f"Unknown MCP tool '{clean_name}'. Available tools: {available}"
            )

        if arguments is None:
            clean_args: dict[str, Any] = {}
        elif isinstance(arguments, dict):
            clean_args = dict(arguments)
        else:
            raise MCPInvalidInputError(
                f"Arguments for tool '{clean_name}' must be a dictionary."
            )

        required_fields = tool.input_schema.get("required", [])
        missing = [field for field in required_fields if field not in clean_args]
        if missing:
            raise MCPInvalidInputError(
                f"Missing required argument(s) for '{clean_name}': {', '.join(missing)}"
            )

        properties = tool.input_schema.get("properties")
        if isinstance(properties, dict) and properties:
            unexpected = [key for key in clean_args if key not in properties]
            if unexpected:
                raise MCPInvalidInputError(
                    f"Unexpected argument(s) for '{clean_name}': {', '.join(unexpected)}"
                )

            for key, value in clean_args.items():
                prop_schema = properties.get(key)
                if not isinstance(prop_schema, dict):
                    continue
                expected_type = prop_schema.get("type")
                if expected_type == "string" and not isinstance(value, str):
                    raise MCPInvalidInputError(
                        f"Argument '{key}' for '{clean_name}' must be a string."
                    )
                if expected_type == "integer" and (
                    isinstance(value, bool) or not isinstance(value, int)
                ):
                    raise MCPInvalidInputError(
                        f"Argument '{key}' for '{clean_name}' must be an integer."
                    )
                if expected_type == "boolean" and not isinstance(value, bool):
                    raise MCPInvalidInputError(
                        f"Argument '{key}' for '{clean_name}' must be a boolean."
                    )

        return clean_args

    def format_tools_summary(self) -> str:
        """Format each tool's name, description, and input schema for display."""
        tools = self.list_tools()
        if not tools:
            return "No MCP tools discovered."

        lines: list[str] = [f"Discovered {len(tools)} MCP tool(s):", ""]
        for index, tool in enumerate(tools, start=1):
            schema_json = json.dumps(tool.input_schema, indent=2)
            lines.append(f"[{index}] Name: {tool.name}")
            lines.append(f"    Description: {tool.description or '(no description)'}")
            lines.append("    Input Schema:")
            for schema_line in schema_json.splitlines():
                lines.append(f"      {schema_line}")
            lines.append("")
        return "\n".join(lines).rstrip()

    def display_tools(self, stream: TextIO | None = None) -> str:
        """Print the formatted tool list to stdout (or a custom stream) and return it."""
        summary = self.format_tools_summary()
        target = stream if stream is not None else sys.stdout
        print(summary, file=target)
        return summary

    def parse_call_result(
        self,
        tool_name: str,
        result: mcp_types.CallToolResult,
        *,
        raise_on_error: bool = True,
    ) -> dict[str, Any]:
        """Extract structured data from an MCP `CallToolResult`."""
        payload: dict[str, Any] | None = None

        if isinstance(result.structuredContent, dict):
            payload = dict(result.structuredContent)
        else:
            text_chunks: list[str] = []
            for block in result.content:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    text_chunks.append(text)
            combined_text = "\n".join(text_chunks).strip()
            if combined_text:
                try:
                    decoded = json.loads(combined_text)
                    if isinstance(decoded, dict):
                        payload = decoded
                    else:
                        payload = {"result": decoded}
                except json.JSONDecodeError:
                    payload = {"text": combined_text}
            else:
                payload = {}

        if result.isError:
            error_msg = str(
                payload.get("error")
                or payload.get("text")
                or f"MCP tool '{tool_name}' failed."
            )
            if raise_on_error:
                raise MCPToolExecutionError(error_msg, error_type="mcp_is_error")
            return {"error": error_msg, "error_type": "mcp_is_error"}

        if "error" in payload and raise_on_error:
            error_type = str(payload.get("error_type") or "tool_error")
            raise MCPToolExecutionError(str(payload["error"]), error_type=error_type)

        return payload
