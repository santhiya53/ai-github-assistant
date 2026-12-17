
"""Gemini AI Agent integrated with the Custom GitHub MCP Client."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from agent.analysis import (
    AgentResponse,
    ToolCallTrace,
    convert_mcp_tools_to_gemini_tool,
    format_tool_trace_summary,
    wrap_untrusted_tool_output,
)

from agent.prompts import build_system_instruction

from mcp_client import (
    GitHubMCPClient,
    MCPConnectionError,
    MCPInvalidInputError,
    MCPToolExecutionError,
    ToolMetadata,
)


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MAX_TOOL_HOPS = 10


class AgentConfigError(RuntimeError):
    """Raised when Gemini API configuration is invalid."""


class AgentExecutionError(RuntimeError):
    """Raised when Gemini or MCP execution fails."""


def _redact_api_key(message: str, api_key: str) -> str:
    """Prevent API keys from appearing in error messages."""

    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")

    return message


class GitHubGeminiAgent:
    """Orchestrates Gemini reasoning with read-only GitHub MCP tools."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        mcp_client: GitHubMCPClient | None = None,
        genai_client: Any | None = None,
        max_tool_hops: int = DEFAULT_MAX_TOOL_HOPS,
        temperature: float = 0.2,
        env_path: Path | None = None,
    ) -> None:

        if max_tool_hops < 1:
            raise ValueError("max_tool_hops must be at least 1.")

        self._model = model
        self._env_path = env_path or (_PROJECT_ROOT / ".env")

        self._explicit_api_key = (
            api_key.strip() if api_key is not None else None
        )

        self._mcp_client = mcp_client or GitHubMCPClient()
        self._genai_client: Any | None = genai_client

        self._max_tool_hops = max_tool_hops
        self._temperature = temperature

        self._discovered_tools: list[ToolMetadata] = []
        self._gemini_tool: types.Tool | None = None
        self._history: list[types.Content] = []
        self._initialized = False

        if self._explicit_api_key is None:
            load_dotenv(
                dotenv_path=self._env_path,
                override=False,
            )

    @property
    def is_initialized(self) -> bool:
        return (
            self._initialized
            and self._mcp_client.is_connected
        )

    @property
    def discovered_tools(self) -> list[ToolMetadata]:
        return list(self._discovered_tools)

    @property
    def history(self) -> list[types.Content]:
        return list(self._history)

    def clear_history(self) -> None:
        self._history.clear()

    def _current_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key

        key = os.getenv("GEMINI_API_KEY", "").strip()

        if not key:
            load_dotenv(
                dotenv_path=self._env_path,
                override=False,
            )
            key = os.getenv("GEMINI_API_KEY", "").strip()

        return key

    def _get_genai_client(self) -> Any:
        if self._genai_client is not None:
            return self._genai_client

        api_key = self._current_api_key()

        if not api_key or api_key == "your_gemini_api_key_here":
            raise AgentConfigError(
                "GEMINI_API_KEY is missing or not configured. "
                "Add GEMINI_API_KEY to your .env file."
            )

        self._genai_client = genai.Client(api_key=api_key)

        return self._genai_client

    async def __aenter__(self) -> GitHubGeminiAgent:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: Any,
        exc: Any,
        tb: Any,
    ) -> None:
        await self.close()

    async def initialize(self) -> list[ToolMetadata]:
        if not self._mcp_client.is_connected:
            try:
                await self._mcp_client.connect()
            except MCPConnectionError as exc:
                raise AgentExecutionError(
                    f"Could not connect to GitHub MCP Server: {exc}"
                ) from exc

        try:
            self._discovered_tools = (
                await self._mcp_client.discover_tools()
            )
        except MCPConnectionError as exc:
            raise AgentExecutionError(
                f"Failed to discover MCP tools: {exc}"
            ) from exc

        self._gemini_tool = convert_mcp_tools_to_gemini_tool(
            self._discovered_tools
        )

        self._get_genai_client()
        self._initialized = True

        return self.discovered_tools

    async def close(self) -> None:
        self._initialized = False
        await self._mcp_client.close()

    async def _call_gemini(
        self,
        contents: list[types.Content],
        system_instruction: str,
        *,
        include_tools: bool = True,
    ) -> Any:

        client = self._get_genai_client()

        for index, content in enumerate(contents):
            role = getattr(content, "role", None)

            if role not in {"user", "model"}:
                raise AgentExecutionError(
                    f"Invalid Gemini conversation role at "
                    f"message {index}: {role!r}. "
                    "Only 'user' and 'model' are allowed."
                )

        tools_config = (
            [self._gemini_tool]
            if include_tools and self._gemini_tool is not None
            else None
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self._temperature,
            tools=tools_config,
        )

        try:
            return await client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )

        except genai_errors.APIError as exc:
            safe_msg = _redact_api_key(
                str(exc),
                self._current_api_key(),
            )

            raise AgentExecutionError(
                f"Gemini API error: {safe_msg}"
            ) from exc

        except AgentExecutionError:
            raise

        except Exception as exc:
            safe_msg = _redact_api_key(
                str(exc),
                self._current_api_key(),
            )

            raise AgentExecutionError(
                f"Unexpected Gemini error "
                f"({type(exc).__name__}): {safe_msg}"
            ) from exc

    async def _execute_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:

        try:
            payload = await self._mcp_client.call_tool(
                tool_name,
                arguments,
                raise_on_tool_error=False,
            )

            return payload, "error" in payload

        except MCPInvalidInputError as exc:
            return {
                "error": str(exc),
                "error_type": "invalid_input",
            }, True

        except MCPToolExecutionError as exc:
            return {
                "error": str(exc),
                "error_type": exc.error_type,
            }, True

        except MCPConnectionError as exc:
            raise AgentExecutionError(
                f"Lost connection to MCP Server while running "
                f"'{tool_name}': {exc}"
            ) from exc

    async def run_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        if not self.is_initialized:
            await self.initialize()

        payload, is_error = await self._execute_mcp_tool(
            tool_name,
            dict(arguments or {}),
        )

        if is_error:
            raise AgentExecutionError(
                str(payload.get("error") or "MCP tool failed.")
            )

        return payload

    async def ask(
        self,
        question: str,
        *,
        default_owner: str | None = None,
        default_repo: str | None = None,
    ) -> AgentResponse:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not self.is_initialized:
            await self.initialize()

        system_instruction = build_system_instruction(
            default_owner=default_owner,
            default_repo=default_repo,
        )

        conversation = list(self._history)

        conversation.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=question.strip()
                    )
                ],
            )
        )

        tool_traces: list[ToolCallTrace] = []

        for hop in range(1, self._max_tool_hops + 1):
            response = await self._call_gemini(
                conversation,
                system_instruction,
                include_tools=True,
            )

            function_calls = list(
                getattr(response, "function_calls", None) or []
            )

            candidates = getattr(
                response,
                "candidates",
                None,
            ) or []

            model_content = (
                candidates[0].content
                if candidates
                else None
            )

            if not function_calls:
                answer_text = (
                    getattr(response, "text", None) or ""
                ).strip()

                if not answer_text:
                    answer_text = (
                        "I could not generate a text response from Gemini."
                    )

                if model_content is not None:
                    conversation.append(model_content)
                else:
                    conversation.append(
                        types.Content(
                            role="model",
                            parts=[
                                types.Part.from_text(
                                    text=answer_text
                                )
                            ],
                        )
                    )

                self._history = conversation

                return AgentResponse(
                    answer=answer_text,
                    model=self._model,
                    hops_used=hop,
                    tool_calls=tool_traces,
                )

            if model_content is None:
                raise AgentExecutionError(
                    "Gemini returned function calls without "
                    "a corresponding model content message."
                )

            if model_content.role not in {None, "model"}:
                raise AgentExecutionError(
                    f"Unexpected Gemini response role: "
                    f"{model_content.role!r}"
                )

            conversation.append(model_content)

            tool_response_parts: list[types.Part] = []

            for function_call in function_calls:
                tool_name = str(function_call.name or "")

                arguments = (
                    dict(function_call.args)
                    if isinstance(function_call.args, dict)
                    else {}
                )

                payload, is_error = await self._execute_mcp_tool(
                    tool_name,
                    arguments,
                )

                tool_traces.append(
                    ToolCallTrace(
                        name=tool_name,
                        arguments=arguments,
                        result=payload,
                        is_error=is_error,
                    )
                )

                wrapped_result = wrap_untrusted_tool_output(
                    tool_name,
                    payload,
                )

                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response=wrapped_result,
                    )
                )

            conversation.append(
                types.Content(
                    role="user",
                    parts=tool_response_parts,
                )
            )

        raise AgentExecutionError(
            f"Reached maximum limit of {self._max_tool_hops} tool-calling hops."
        )


async def _run_cli_demo() -> None:
    print(
        "Initializing AI GitHub Repository Assistant "
        "(Gemini + MCP)..."
    )

    async with GitHubGeminiAgent() as agent:
        print(
            f"Connected! Discovered "
            f"{len(agent.discovered_tools)} MCP tools."
        )

        owner = (
            input(
                "Default repo owner (optional, e.g. octocat): "
            ).strip()
            or None
        )

        repo = (
            input(
                "Default repo name (optional, e.g. Hello-World): "
            ).strip()
            or None
        )

        print("Type a question (or 'exit' to quit):")

        while True:
            question = input("\nYou: ").strip()

            if question.lower() in {"exit", "quit"}:
                break

            if not question:
                continue

            result = await agent.ask(
                question,
                default_owner=owner,
                default_repo=repo,
            )

            print(
                f"\n[{format_tool_trace_summary(result)}]"
            )

            print(
                f"\nAssistant:\n{result.answer}"
            )


if __name__ == "__main__":
    asyncio.run(_run_cli_demo())
