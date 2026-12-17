"""Gemini AI Agent package integrated with the Custom MCP Client."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.agent import AgentConfigError, AgentExecutionError, GitHubGeminiAgent
    from agent.analysis import AgentResponse, ToolCallTrace

__all__ = [
    "AgentConfigError",
    "AgentExecutionError",
    "AgentResponse",
    "GitHubGeminiAgent",
    "ToolCallTrace",
]


def __getattr__(name: str) -> Any:
    """Lazily expose public agent symbols to avoid runpy import warnings."""
    if name in {"AgentConfigError", "AgentExecutionError", "GitHubGeminiAgent"}:
        from agent import agent

        return getattr(agent, name)
    if name in {"AgentResponse", "ToolCallTrace"}:
        from agent import analysis

        return getattr(analysis, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
