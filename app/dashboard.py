
"""Dashboard controller, async-to-sync agent runner, and tab layouts."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from pathlib import Path
import sys
import threading
from typing import Any, Coroutine, TypeVar

# Ensure project root is importable when invoked via `streamlit run app/main.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from agent import (  # noqa: E402
    AgentConfigError,
    AgentExecutionError,
    AgentResponse,
    GitHubGeminiAgent,
)
from app.components import (  # noqa: E402
    build_analysis_report_markdown,
    detect_code_language,
    get_env_status,
    parse_github_repo_input,
    render_commits_list,
    render_custom_styles,
    render_header,
    render_issues_list,
    render_repo_overview,
    render_tool_trace_expander,
)

T = TypeVar("T")


class AsyncAgentRunner:
    """Runs async GitHubGeminiAgent coroutines on a persistent background event loop."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="mcp-agent-event-loop",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def run(self, coro: Coroutine[Any, Any, T], *, timeout: float = 90.0) -> T:
        """Execute an async coroutine safely from Streamlit's synchronous thread."""
        if self._loop.is_closed():
            raise RuntimeError("Background event loop is already closed.")

        future: Future[T] = asyncio.run_coroutine_threadsafe(
            coro,
            self._loop,
        )
        return future.result(timeout=timeout)

    def close(self, agent: GitHubGeminiAgent | None = None) -> None:
        """Shut down the agent's MCP connection and stop the background loop."""
        if agent is not None and not self._loop.is_closed():
            try:
                self.run(agent.close(), timeout=10.0)
            except Exception:
                pass

        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2.0)
            self._loop.close()


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys safely."""

    defaults: dict[str, Any] = {
        "runner": None,
        "agent": None,
        "repo_input": "https://github.com/octocat/Hello-World",
        "connected_owner": None,
        "connected_repo": None,
        "repo_info": None,
        "repo_tree": None,
        "commits_data": None,
        "issues_data": None,
        "issue_state_filter": "open",
        "selected_file_path": None,
        "file_contents_cache": {},
        "code_explanations": {},
        "architecture_analysis": None,
        "ai_report_markdown": None,
        "chat_messages": [],
        "last_error": None,
    }

    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def _get_runner_and_agent() -> tuple[AsyncAgentRunner, GitHubGeminiAgent]:
    """Return or create the persistent runner and Gemini agent."""

    if st.session_state["runner"] is None:
        st.session_state["runner"] = AsyncAgentRunner()

    if st.session_state["agent"] is None:
        st.session_state["agent"] = GitHubGeminiAgent()

    return st.session_state["runner"], st.session_state["agent"]


def _set_repo_input(repo: str) -> None:
    """Update repository input safely through a Streamlit button callback."""
    st.session_state["repo_input"] = repo


def _serialize_tool_calls(response: AgentResponse) -> list[dict[str, Any]]:
    """Convert ToolCallTrace list to JSON-safe dictionaries."""

    return [
        {
            "name": trace.name,
            "arguments": trace.arguments,
            "is_error": trace.is_error,
        }
        for trace in response.tool_calls
    ]


def connect_to_repository(
    raw_repo_input: str,
    *,
    runner: AsyncAgentRunner,
    agent: GitHubGeminiAgent,
) -> tuple[str, str]:
    """Connect to a GitHub repository and load its initial data."""

    owner, repo = parse_github_repo_input(raw_repo_input)

    repo_info = runner.run(
        agent.run_mcp_tool(
            "get_repo_info",
            {"owner": owner, "repo": repo},
        )
    )

    repo_tree = runner.run(
        agent.run_mcp_tool(
            "get_repo_tree",
            {"owner": owner, "repo": repo},
        )
    )

    commits_data = runner.run(
        agent.run_mcp_tool(
            "get_recent_commits",
            {"owner": owner, "repo": repo, "limit": 15},
        )
    )

    issues_data = runner.run(
        agent.run_mcp_tool(
            "list_issues",
            {
                "owner": owner,
                "repo": repo,
                "state": st.session_state.get("issue_state_filter", "open"),
                "limit": 20,
            },
        )
    )

    # Clear repository-specific data when connecting to a new repository.
    agent.clear_history()

    st.session_state["connected_owner"] = owner
    st.session_state["connected_repo"] = repo
    st.session_state["repo_info"] = repo_info
    st.session_state["repo_tree"] = repo_tree
    st.session_state["commits_data"] = commits_data
    st.session_state["issues_data"] = issues_data

    st.session_state["selected_file_path"] = None
    st.session_state["file_contents_cache"] = {}
    st.session_state["code_explanations"] = {}
    st.session_state["architecture_analysis"] = None
    st.session_state["ai_report_markdown"] = None
    st.session_state["chat_messages"] = []
    st.session_state["last_error"] = None

    return owner, repo


def _render_sidebar(
    runner: AsyncAgentRunner,
    agent: GitHubGeminiAgent,
) -> None:
    """Render repository connection form, environment status, and controls."""

    with st.sidebar:
        st.header("Repository Connection")

        # Repository input widget.
        repo_input = st.text_input(
            "GitHub Repository URL or owner/repo",
            key="repo_input",
            placeholder="https://github.com/owner/repo",
            help="Enter a public or accessible GitHub URL or owner/repo shorthand.",
        )

        # Main Connect button.
        if st.button(
            "Connect to Repository",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner(
                "Connecting via Gemini Agent → MCP Client → MCP Server..."
            ):
                try:
                    owner, repo = connect_to_repository(
                        repo_input,
                        runner=runner,
                        agent=agent,
                    )
                    st.success(f"Connected to `{owner}/{repo}`")

                except (
                    ValueError,
                    AgentConfigError,
                    AgentExecutionError,
                ) as exc:
                    st.session_state["last_error"] = str(exc)
                    st.error(str(exc))

        # Quick example buttons.
        # IMPORTANT: Use callbacks instead of directly assigning
        # st.session_state["repo_input"] after creating the text_input widget.
        st.caption("Quick examples:")

        ex1, ex2 = st.columns(2)

        with ex1:
            st.button(
                "octocat/Hello-World",
                use_container_width=True,
                on_click=_set_repo_input,
                args=("octocat/Hello-World",),
            )

        with ex2:
            st.button(
                "pallets/flask",
                use_container_width=True,
                on_click=_set_repo_input,
                args=("pallets/flask",),
            )

        st.caption(
            "Select an example to fill the repository field, "
            "then click Connect to Repository."
        )

        st.divider()

        # Environment status.
        st.subheader("System Readiness")

        env_status = get_env_status()

        st.write(
            f"{'✅' if env_status['github_token_configured'] else '⚠️'} "
            "`GITHUB_TOKEN` configured"
        )

        st.write(
            f"{'✅' if env_status['gemini_api_key_configured'] else '⚠️'} "
            "`GEMINI_API_KEY` configured"
        )

        if not (
            env_status["github_token_configured"]
            and env_status["gemini_api_key_configured"]
        ):
            st.caption("Set missing keys in `.env` (see `.env.example`).")

        # Discovered MCP tools.
        if agent.discovered_tools:
            with st.expander(
                f"MCP Tools ({len(agent.discovered_tools)})"
            ):
                for tool in agent.discovered_tools:
                    st.markdown(f"- `{tool.name}`")

        st.divider()

        # Clear chat history.
        if st.button(
            "Clear AI Chat History",
            use_container_width=True,
        ):
            agent.clear_history()
            st.session_state["chat_messages"] = []
            st.success("Chat history cleared.")


def _render_file_explorer_tab(
    runner: AsyncAgentRunner,
    agent: GitHubGeminiAgent,
    owner: str,
    repo: str,
) -> None:
    """Render repository file explorer and AI code explanation view."""

    tree_data = st.session_state.get("repo_tree") or {}
    raw_items = tree_data.get("tree") or []

    file_paths = [
        item["path"]
        for item in raw_items
        if item.get("type") == "file"
    ]

    if not file_paths:
        st.info("No files available in the repository tree.")
        return

    if tree_data.get("truncated"):
        st.warning(
            f"Repository tree is large and was capped at {len(raw_items)} entries."
        )

    filter_col, select_col = st.columns([1, 2])

    search_query = filter_col.text_input(
        "Filter files",
        placeholder="e.g. .py or README",
    ).strip().lower()

    filtered_paths = (
        [path for path in file_paths if search_query in path.lower()]
        if search_query
        else file_paths
    )

    if not filtered_paths:
        st.warning(f"No files match `{search_query}`.")
        return

    selected_path = select_col.selectbox(
        "Select a file to inspect",
        options=filtered_paths,
        index=0,
    )

    st.session_state["selected_file_path"] = selected_path

    action_col1, action_col2 = st.columns(2)

    load_clicked = action_col1.button(
        "Load File Content",
        use_container_width=True,
    )

    explain_clicked = action_col2.button(
        "Explain Code with Gemini AI",
        type="primary",
        use_container_width=True,
    )

    cache: dict[str, dict[str, Any]] = st.session_state[
        "file_contents_cache"
    ]

    if load_clicked:
        with st.spinner(
            f"Reading `{selected_path}` via MCP Server..."
        ):
            try:
                file_payload = runner.run(
                    agent.run_mcp_tool(
                        "read_file_content",
                        {
                            "owner": owner,
                            "repo": repo,
                            "path": selected_path,
                        },
                    )
                )

                cache[selected_path] = file_payload

            except (
                AgentConfigError,
                AgentExecutionError,
            ) as exc:
                st.error(str(exc))

    file_payload = cache.get(selected_path)

    if file_payload:
        st.caption(
            f"Path: `{file_payload.get('path')}` | "
            f"Size: {file_payload.get('size_bytes', 0):,} bytes"
            + (
                " | Truncated for safety"
                if file_payload.get("truncated")
                else ""
            )
        )

        st.code(
            file_payload.get("content", ""),
            language=detect_code_language(selected_path),
        )

    else:
        st.info(
            "Click **Load File Content** to view this file, "
            "or click **Explain Code with Gemini AI**."
        )

    if explain_clicked:
        with st.spinner(
            f"Gemini is analyzing `{selected_path}` via MCP tools..."
        ):
            try:
                prompt = (
                    f"Read and explain the file `{selected_path}` "
                    f"in `{owner}/{repo}`. "
                    "Cover its purpose, main components/functions, "
                    "how it fits into the repository, "
                    "and any important caveats."
                )

                ai_res = runner.run(
                    agent.ask(
                        prompt,
                        default_owner=owner,
                        default_repo=repo,
                    )
                )

                st.session_state["code_explanations"][selected_path] = {
                    "answer": ai_res.answer,
                    "tool_calls": _serialize_tool_calls(ai_res),
                }

            except (
                ValueError,
                AgentConfigError,
                AgentExecutionError,
            ) as exc:
                st.error(str(exc))

    explanation = st.session_state["code_explanations"].get(
        selected_path
    )

    if explanation:
        st.divider()
        st.subheader(f"AI Explanation: `{selected_path}`")
        st.markdown(explanation["answer"])

        render_tool_trace_expander(
            explanation.get("tool_calls", [])
        )


def _render_ai_chat_tab(
    runner: AsyncAgentRunner,
    agent: GitHubGeminiAgent,
    owner: str,
    repo: str,
) -> None:
    """Render the interactive Gemini AI repository chat interface."""

    st.subheader(f"Chat with `{owner}/{repo}`")

    st.caption(
        "Ask about code, architecture, recent commits, or issues. "
        "Gemini automatically calls read-only MCP tools."
    )

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and msg.get("tool_calls"):
                render_tool_trace_expander(msg["tool_calls"])

    user_prompt = st.chat_input(
        f"Ask a question about {owner}/{repo}..."
    )

    if user_prompt:
        st.session_state["chat_messages"].append(
            {
                "role": "user",
                "content": user_prompt,
            }
        )

        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner(
                "Gemini is thinking and calling MCP tools..."
            ):
                try:
                    response = runner.run(
                        agent.ask(
                            user_prompt,
                            default_owner=owner,
                            default_repo=repo,
                        )
                    )

                    tool_calls = _serialize_tool_calls(response)

                    st.markdown(response.answer)
                    render_tool_trace_expander(tool_calls)

                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "tool_calls": tool_calls,
                        }
                    )

                except (
                    ValueError,
                    AgentConfigError,
                    AgentExecutionError,
                ) as exc:
                    st.error(str(exc))


def _render_architecture_and_reports_tab(
    runner: AsyncAgentRunner,
    agent: GitHubGeminiAgent,
    owner: str,
    repo: str,
) -> None:
    """Render repository architecture analysis and downloadable reports."""

    st.subheader("Architecture Analysis & AI Reports")

    col1, col2 = st.columns(2)

    if col1.button(
        "Analyze Repository Architecture",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner(
            "Gemini is inspecting repository structure and key files via MCP..."
        ):
            try:
                prompt = (
                    f"Explain the architecture of `{owner}/{repo}`. "
                    "Inspect repository info, directory tree, README, "
                    "dependencies, and key source files before explaining "
                    "layers, data flow, and tech stack."
                )

                res = runner.run(
                    agent.ask(
                        prompt,
                        default_owner=owner,
                        default_repo=repo,
                    )
                )

                st.session_state["architecture_analysis"] = {
                    "answer": res.answer,
                    "tool_calls": _serialize_tool_calls(res),
                }

            except (
                ValueError,
                AgentConfigError,
                AgentExecutionError,
            ) as exc:
                st.error(str(exc))

    if col2.button(
        "Generate Full AI Analysis Report",
        use_container_width=True,
    ):
        with st.spinner(
            "Generating comprehensive AI repository report via MCP..."
        ):
            try:
                prompt = (
                    f"Produce a concise technical assessment for "
                    f"`{owner}/{repo}` covering: "
                    "(1) Purpose & Tech Stack, "
                    "(2) Architecture & Key Modules, "
                    "(3) Recent Development Activity (commits), and "
                    "(4) Notable Open Issues or Risks."
                )

                res = runner.run(
                    agent.ask(
                        prompt,
                        default_owner=owner,
                        default_repo=repo,
                    )
                )

                report_md = build_analysis_report_markdown(
                    owner=owner,
                    repo=repo,
                    repo_info=st.session_state.get("repo_info") or {},
                    ai_summary=res.answer,
                    commits_data=st.session_state.get("commits_data"),
                    issues_data=st.session_state.get("issues_data"),
                )

                st.session_state["ai_report_markdown"] = {
                    "markdown": report_md,
                    "tool_calls": _serialize_tool_calls(res),
                }

            except (
                ValueError,
                AgentConfigError,
                AgentExecutionError,
            ) as exc:
                st.error(str(exc))

    arch = st.session_state.get("architecture_analysis")

    if arch:
        st.divider()
        st.markdown("### Architecture Analysis")
        st.markdown(arch["answer"])

        render_tool_trace_expander(
            arch.get("tool_calls", [])
        )

    report = st.session_state.get("ai_report_markdown")

    if report:
        st.divider()
        st.markdown("### Generated AI Analysis Report")

        st.download_button(
            label="Download Report (.md)",
            data=report["markdown"],
            file_name=f"{owner}_{repo}_analysis_report.md",
            mime="text/markdown",
        )

        render_tool_trace_expander(
            report.get("tool_calls", [])
        )

        with st.expander(
            "Preview Markdown Report",
            expanded=True,
        ):
            st.markdown(report["markdown"])


def _render_commits_and_issues_tab(
    runner: AsyncAgentRunner,
    agent: GitHubGeminiAgent,
    owner: str,
    repo: str,
) -> None:
    """Render recent commits and repository issues."""

    commits_col, issues_col = st.columns(2)

    with commits_col:
        st.subheader("Recent Commits")

        if st.button(
            "Refresh Commits",
            use_container_width=True,
        ):
            with st.spinner("Loading commits via MCP Server..."):
                try:
                    st.session_state["commits_data"] = runner.run(
                        agent.run_mcp_tool(
                            "get_recent_commits",
                            {
                                "owner": owner,
                                "repo": repo,
                                "limit": 15,
                            },
                        )
                    )

                except (
                    AgentConfigError,
                    AgentExecutionError,
                ) as exc:
                    st.error(str(exc))

        render_commits_list(
            st.session_state.get("commits_data") or {}
        )

    with issues_col:
        st.subheader("GitHub Issues")

        selected_state = st.selectbox(
            "Issue state",
            options=["open", "closed", "all"],
            index=["open", "closed", "all"].index(
                st.session_state.get("issue_state_filter", "open")
            ),
        )

        if selected_state != st.session_state.get(
            "issue_state_filter"
        ):
            st.session_state["issue_state_filter"] = selected_state

            with st.spinner(
                f"Loading `{selected_state}` issues via MCP Server..."
            ):
                try:
                    st.session_state["issues_data"] = runner.run(
                        agent.run_mcp_tool(
                            "list_issues",
                            {
                                "owner": owner,
                                "repo": repo,
                                "state": selected_state,
                                "limit": 20,
                            },
                        )
                    )

                except (
                    AgentConfigError,
                    AgentExecutionError,
                ) as exc:
                    st.error(str(exc))

        render_issues_list(
            st.session_state.get("issues_data") or {}
        )


def render_dashboard() -> None:
    """Render the complete Streamlit dashboard."""

    _init_session_state()
    render_custom_styles()

    runner, agent = _get_runner_and_agent()

    _render_sidebar(runner, agent)

    owner = st.session_state.get("connected_owner")
    repo = st.session_state.get("connected_repo")

    connected_label = (
        f"{owner}/{repo}"
        if owner and repo
        else None
    )

    render_header(connected_label)

    if not connected_label:
        st.info(
            "Enter a GitHub repository URL or `owner/repo` "
            "in the left sidebar and click **Connect to Repository** "
            "to begin."
        )

        st.markdown(
            """
            **What you can do once connected:**

            - Inspect repository metadata, directory tree, and source code
            - Explain any code file using Gemini AI
            - Ask questions in the AI Repository Chat
            - Generate architecture analyses and downloadable Markdown reports
            - Browse recent commits and GitHub issues
            """
        )

        return

    tab_overview, tab_files, tab_chat, tab_arch, tab_activity = st.tabs(
        [
            "Overview",
            "File Explorer & Code AI",
            "AI Chat",
            "Architecture & Reports",
            "Commits & Issues",
        ]
    )

    with tab_overview:
        render_repo_overview(
            st.session_state.get("repo_info") or {}
        )

    with tab_files:
        _render_file_explorer_tab(
            runner,
            agent,
            owner,
            repo,
        )

    with tab_chat:
        _render_ai_chat_tab(
            runner,
            agent,
            owner,
            repo,
        )

    with tab_arch:
        _render_architecture_and_reports_tab(
            runner,
            agent,
            owner,
            repo,
        )

    with tab_activity:
        _render_commits_and_issues_tab(
            runner,
            agent,
            owner,
            repo,
        )
