
"""Validation helpers, report formatters, and reusable Streamlit UI components."""

from __future__ import annotations

import html
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import streamlit as st
from dotenv import load_dotenv

from mcp_server.github_client import validate_identifier


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


_EXTENSION_TO_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".json": "json",
    ".md": "markdown",
    ".markdown": "markdown",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".sh": "bash",
    ".ps1": "powershell",
    ".sql": "sql",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".rb": "ruby",
    ".php": "php",
    ".xml": "xml",
    ".txt": "text",
}


def parse_github_repo_input(raw_input: str) -> tuple[str, str]:
    """Parse and validate a GitHub URL or owner/repo string."""

    if not isinstance(raw_input, str) or not raw_input.strip():
        raise ValueError(
            "Please enter a GitHub repository URL or owner/repo "
            "(e.g., octocat/Hello-World)."
        )

    cleaned = raw_input.strip()

    if "://" in cleaned or cleaned.lower().startswith("github.com/"):
        candidate = (
            cleaned if "://" in cleaned else f"https://{cleaned}"
        )

        parsed = urlparse(candidate)
        host = (parsed.netloc or "").lower()

        if host not in {"github.com", "www.github.com"}:
            raise ValueError(
                "Only github.com repository URLs are supported "
                "(e.g., https://github.com/owner/repo)."
            )

        segments = [seg for seg in parsed.path.split("/") if seg]

        if len(segments) < 2:
            raise ValueError(
                "GitHub URL must include both owner and repository name "
                "(e.g., https://github.com/owner/repo)."
            )

        raw_owner, raw_repo = segments[0], segments[1]

    else:
        stripped = cleaned.strip("/")
        segments = [seg for seg in stripped.split("/") if seg]

        if len(segments) != 2:
            raise ValueError(
                "Invalid repository format. Use "
                "https://github.com/owner/repo or owner/repo."
            )

        raw_owner, raw_repo = segments[0], segments[1]

    if raw_repo.endswith(".git"):
        raw_repo = raw_repo[:-4]

    owner = validate_identifier(raw_owner, "owner")
    repo = validate_identifier(raw_repo, "repo")

    return owner, repo


def get_env_status(env_path: Path | None = None) -> dict[str, bool]:
    """Return boolean readiness flags without exposing API secrets."""

    resolved_env = env_path or (_PROJECT_ROOT / ".env")

    if resolved_env.exists():
        load_dotenv(dotenv_path=resolved_env, override=False)

    github_token = os.getenv("GITHUB_TOKEN", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    return {
        "env_file_exists": resolved_env.exists(),
        "github_token_configured": bool(
            github_token
            and github_token != "your_github_personal_access_token_here"
        ),
        "gemini_api_key_configured": bool(
            gemini_key
            and gemini_key != "your_gemini_api_key_here"
        ),
    }


def detect_code_language(file_path: str) -> str:
    """Detect a syntax-highlighting language from a repository file path."""

    suffix = Path(file_path).suffix.lower()

    if suffix in _EXTENSION_TO_LANGUAGE:
        return _EXTENSION_TO_LANGUAGE[suffix]

    name = Path(file_path).name.lower()

    if name == "dockerfile":
        return "dockerfile"

    if name in {"makefile", ".gitignore", ".env.example"}:
        return "text"

    return "text"


def build_analysis_report_markdown(
    *,
    owner: str,
    repo: str,
    repo_info: dict[str, Any],
    ai_summary: str,
    commits_data: dict[str, Any] | None = None,
    issues_data: dict[str, Any] | None = None,
) -> str:
    """Build a downloadable Markdown analysis report."""

    generated_at = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )

    full_name = repo_info.get("full_name") or f"{owner}/{repo}"

    commits = (commits_data or {}).get("commits", [])[:5]
    issues = (issues_data or {}).get("issues", [])[:5]

    lines = [
        f"# Repository Analysis Report: {full_name}",
        "",
        f"*Generated on {generated_at} via Gemini + MCP (Read-Only)*",
        "",
        "## 1. Repository Overview",
        f"- **Description:** {repo_info.get('description') or 'N/A'}",
        f"- **Primary Language:** {repo_info.get('language') or 'N/A'}",
        f"- **Default Branch:** {repo_info.get('default_branch') or 'N/A'}",
        (
            f"- **Stars:** {repo_info.get('stars', 0)} | "
            f"**Forks:** {repo_info.get('forks', 0)} | "
            f"**Open Issues:** {repo_info.get('open_issues_count', 0)}"
        ),
        f"- **License:** {repo_info.get('license') or 'N/A'}",
        (
            f"- **URL:** {repo_info.get('html_url') or f'https://github.com/{owner}/{repo}'}"
        ),
        "",
        "## 2. AI Architecture & Technical Analysis",
        ai_summary.strip() or "_No AI analysis generated yet._",
        "",
        "## 3. Recent Commits Snapshot",
    ]

    if commits:
        for commit in commits:
            lines.append(
                f"- `{commit.get('sha', '')}` "
                f"**{commit.get('message', '')}** — "
                f"{commit.get('author', 'Unknown')} "
                f"({commit.get('date', '')})"
            )
    else:
        lines.append("- No recent commits loaded.")

    lines.extend(["", "## 4. Open Issues Snapshot"])

    if issues:
        for issue in issues:
            lines.append(
                f"- **#{issue.get('number')}** "
                f"{issue.get('title')} "
                f"(by @{issue.get('author') or 'unknown'})"
            )
    else:
        lines.append("- No issues loaded.")

    return "\n".join(lines).strip() + "\n"


def render_custom_styles() -> None:
    """Inject CSS for dashboard cards, badges, and spacing."""

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        .repo-hero {
            padding: 1rem 1.25rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(
                135deg,
                rgba(59, 130, 246, 0.08),
                rgba(16, 185, 129, 0.06)
            );
            margin-bottom: 1rem;
        }

        .repo-hero h1 {
            margin: 0;
            font-size: 1.65rem;
        }

        .repo-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid rgba(16, 185, 129, 0.4);
            background: rgba(16, 185, 129, 0.12);
            margin-top: 0.4rem;
        }

        .topic-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            margin: 0.15rem 0.3rem 0.15rem 0;
            border-radius: 999px;
            font-size: 0.78rem;
            border: 1px solid rgba(59, 130, 246, 0.35);
            background: rgba(59, 130, 246, 0.1);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def render_header(connected_repo: str | None) -> None:
    """Render the top dashboard banner."""

    with st.container(border=True):
        st.title("AI GitHub Repository Assistant")

        st.caption(
            "Streamlit UI → Gemini Agent → MCP Client "
            "→ Custom MCP Server → GitHub REST API (Read-Only)"
        )

        if connected_repo:
            st.success(f"Connected: {connected_repo}")
        else:
            st.info("No Repository Connected")


def render_repo_overview(repo_info: dict[str, Any]) -> None:
    """Render repository metrics, description, and topics."""

    st.subheader(repo_info.get("full_name") or "Repository Overview")

    if repo_info.get("description"):
        st.write(repo_info["description"])
    else:
        st.caption("No repository description provided.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Stars", f"{repo_info.get('stars', 0):,}")
    col2.metric("Forks", f"{repo_info.get('forks', 0):,}")
    col3.metric("Open Issues", f"{repo_info.get('open_issues_count', 0):,}")
    col4.metric("Language", repo_info.get("language") or "N/A")

    meta1, meta2, meta3 = st.columns(3)

    meta1.info(
        f"**Default Branch:** "
        f"`{repo_info.get('default_branch') or 'main'}`"
    )

    meta2.info(
        f"**License:** `{repo_info.get('license') or 'None'}`"
    )

    visibility = repo_info.get("visibility") or (
        "private" if repo_info.get("private") else "public"
    )

    meta3.info(f"**Visibility:** `{visibility}`")

    topics = repo_info.get("topics") or []

    if topics:
        badges = "".join(
            f'<span class="topic-badge">{html.escape(str(topic))}</span>'
            for topic in topics
        )

        st.markdown(
            f"**Topics:**<br/>{badges}",
            unsafe_allow_html=True,
        )

    repo_url = repo_info.get("html_url")

    if repo_url:
        parsed_url = urlparse(repo_url)

        if (
            parsed_url.scheme == "https"
            and parsed_url.netloc.lower() in {"github.com", "www.github.com"}
        ):
            st.markdown(f"[Open Repository on GitHub]({repo_url})")


def render_commits_list(commits_data: dict[str, Any]) -> None:
    """Render recent repository commits."""

    commits = commits_data.get("commits") or []

    if not commits:
        st.info("No commits found on the default branch.")
        return

    st.caption(f"Showing {len(commits)} most recent commit(s)")

    for commit in commits:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])

            c1.markdown(
                f"**{commit.get('message') or '(no commit message)'}**"
            )

            commit_url = commit.get("html_url")

            if commit_url:
                parsed_url = urlparse(commit_url)

                if (
                    parsed_url.scheme == "https"
                    and parsed_url.netloc.lower() == "github.com"
                ):
                    c2.markdown(
                        f"[`{commit.get('sha', '')}`]({commit_url})"
                    )
                else:
                    c2.code(commit.get("sha", ""), language="text")
            else:
                c2.code(commit.get("sha", ""), language="text")

            st.caption(
                f"Author: {commit.get('author') or 'Unknown'} | "
                f"Date: {commit.get('date') or 'N/A'}"
            )


def render_issues_list(issues_data: dict[str, Any]) -> None:
    """Render GitHub repository issues, excluding pull requests."""

    issues = issues_data.get("issues") or []

    if not issues:
        st.info(
            f"No `{issues_data.get('state', 'open')}` "
            "issues found in this repository."
        )
        return

    st.caption(
        f"Showing {len(issues)} "
        f"`{issues_data.get('state', 'open')}` issue(s)"
    )

    for issue in issues:
        labels = issue.get("labels") or []

        label_str = (
            " ".join(f"`{html.escape(str(label))}`" for label in labels)
            if labels
            else ""
        )

        with st.container(border=True):
            title = issue.get("title") or "(untitled)"
            number = issue.get("number")
            url = issue.get("html_url")

            header = f"**#{number} — {title}**"

            if url:
                parsed_url = urlparse(url)

                if (
                    parsed_url.scheme == "https"
                    and parsed_url.netloc.lower() == "github.com"
                ):
                    st.markdown(f"[{header}]({url})")
                else:
                    st.markdown(header)
            else:
                st.markdown(header)

            st.caption(
                f"State: `{issue.get('state', 'open')}` | "
                f"Author: @{issue.get('author') or 'unknown'} | "
                f"Comments: {issue.get('comments', 0)}"
            )

            if label_str:
                st.markdown(f"Labels: {label_str}")

            if issue.get("body_preview"):
                st.write(issue["body_preview"])


def render_tool_trace_expander(
    tool_calls: list[dict[str, Any]]
) -> None:
    """Render collapsible MCP tool call details for transparency."""

    if not tool_calls:
        return

    with st.expander(
        f"MCP Tool Calls ({len(tool_calls)})",
        expanded=False,
    ):
        for idx, call in enumerate(tool_calls, start=1):
            status = "Error" if call.get("is_error") else "OK"

            st.markdown(
                f"**{idx}. `{call.get('name')}`** "
                f"(`{status}`)"
            )

            st.code(
                str(call.get("arguments", {})),
                language="json",
            )
