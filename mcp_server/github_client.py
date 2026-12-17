
"""Async GitHub REST API client with input validation and safe error handling."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Any, AsyncIterator
from urllib.parse import quote

from dotenv import load_dotenv
import httpx


PROJECT_ROOT = Path(__file__).resolve().parent.parent

GITHUB_API_BASE_URL = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"
REQUEST_TIMEOUT_SECONDS = 15.0

MAX_FILE_SIZE_BYTES = 500_000
MAX_CONTENT_CHARS = 20_000
MAX_TREE_ITEMS = 100_000

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_VALID_ISSUE_STATES = {"open", "closed", "all"}


class GitHubValidationError(ValueError):
    """Raised when user-supplied parameters fail validation."""


class GitHubAPIError(RuntimeError):
    """Raised when GitHub configuration, network, or API calls fail."""


def validate_identifier(value: str, field_name: str) -> str:
    """Validate a GitHub owner or repository name."""

    if not isinstance(value, str):
        raise GitHubValidationError(
            f"{field_name} must be a string."
        )

    cleaned = value.strip()

    if not cleaned:
        raise GitHubValidationError(
            f"{field_name} cannot be empty."
        )

    if len(cleaned) > 100:
        raise GitHubValidationError(
            f"{field_name} is too long (max 100 characters)."
        )

    if cleaned in {".", ".."} or ".." in cleaned:
        raise GitHubValidationError(
            f"Invalid {field_name}: '{cleaned}'."
        )

    if not _IDENTIFIER_PATTERN.fullmatch(cleaned):
        raise GitHubValidationError(
            f"Invalid {field_name}: '{cleaned}'. "
            "Only letters, numbers, '.', '_', and '-' are allowed."
        )

    return cleaned


def validate_repo_path(
    path: str,
    *,
    allow_empty: bool = True,
) -> str:
    """Validate and normalize a file or directory path."""

    if not isinstance(path, str):
        raise GitHubValidationError(
            "path must be a string."
        )

    cleaned = path.strip().strip("/")

    if not cleaned:
        if allow_empty:
            return ""

        raise GitHubValidationError(
            "path cannot be empty."
        )

    if "\\" in cleaned or "\x00" in cleaned:
        raise GitHubValidationError(
            "path contains invalid characters."
        )

    segments = cleaned.split("/")

    if any(segment in {"", ".", ".."} for segment in segments):
        raise GitHubValidationError(
            f"Invalid repository path: '{path}'."
        )

    return cleaned


def validate_limit(
    limit: int,
    *,
    min_val: int = 1,
    max_val: int = 100,
) -> int:
    """Validate a pagination/limit integer parameter."""

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise GitHubValidationError(
            "limit must be an integer."
        )

    if limit < min_val or limit > max_val:
        raise GitHubValidationError(
            f"limit must be between {min_val} and "
            f"{max_val}, got {limit}."
        )

    return limit


def validate_issue_state(state: str) -> str:
    """Validate GitHub issue filter state."""

    if not isinstance(state, str):
        raise GitHubValidationError(
            "state must be a string."
        )

    cleaned = state.strip().lower()

    if cleaned not in _VALID_ISSUE_STATES:
        raise GitHubValidationError(
            f"state must be one of "
            f"{sorted(_VALID_ISSUE_STATES)}, got '{state}'."
        )

    return cleaned


def _encode_repo_path(clean_path: str) -> str:
    """URL-encode each segment of a validated repository path."""

    return "/".join(
        quote(segment, safe="")
        for segment in clean_path.split("/")
    )


def _redact_secret(text: str, secret: str) -> str:
    """Mask a secret token if it appears in an error string."""

    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")

    return text


def _format_rate_limit_message(
    headers: httpx.Headers,
) -> str:
    """Build a readable message when GitHub rate limiting occurs."""

    reset_ts = headers.get("X-RateLimit-Reset")

    if reset_ts and reset_ts.isdigit():
        reset_dt = datetime.fromtimestamp(
            int(reset_ts),
            tz=timezone.utc,
        )

        return (
            "GitHub API rate limit exceeded. "
            f"Limit resets at "
            f"{reset_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}."
        )

    return (
        "GitHub API rate limit exceeded. "
        "Please wait and try again later."
    )


def _extract_github_error_message(
    response: httpx.Response,
) -> str:
    """Extract a safe error message from a GitHub API response."""

    try:
        payload = response.json()

        if isinstance(payload, dict) and payload.get("message"):
            return str(payload["message"])

    except ValueError:
        pass

    return f"HTTP {response.status_code}"


class GitHubClient:
    """Read-only async client for the GitHub REST API."""

    def __init__(
        self,
        token: str | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        env_path: Path | None = None,
    ) -> None:

        self._env_path = env_path or (
            PROJECT_ROOT / ".env"
        )

        self._explicit_token = (
            token.strip()
            if token is not None
            else None
        )

        self._external_client = http_client

        if self._explicit_token is None:
            load_dotenv(
                dotenv_path=self._env_path,
                override=False,
            )

    def _current_token(self) -> str:
        """Resolve the configured GitHub token."""

        if self._explicit_token is not None:
            return self._explicit_token

        token = os.getenv("GITHUB_TOKEN", "").strip()

        if not token:
            load_dotenv(
                dotenv_path=self._env_path,
                override=False,
            )

            token = os.getenv("GITHUB_TOKEN", "").strip()

        return token

    def _require_token(self) -> str:
        """Ensure a GitHub Personal Access Token is configured."""

        token = self._current_token()

        if (
            not token
            or token == "your_github_personal_access_token_here"
        ):
            raise GitHubAPIError(
                "GITHUB_TOKEN is missing or not configured. "
                "Copy .env.example to .env and set your "
                "GitHub Personal Access Token."
            )

        return token

    @asynccontextmanager
    async def _client_session(
        self,
    ) -> AsyncIterator[httpx.AsyncClient]:
        """Yield an injected test client or configured AsyncClient."""

        if self._external_client is not None:
            yield self._external_client
            return

        token = self._require_token()

        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
            "User-Agent": "ai-github-assistant-mcp/0.1",
        }

        async with httpx.AsyncClient(
            base_url=GITHUB_API_BASE_URL,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as client:
            yield client

    async def _get(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Perform an authenticated GET request."""

        try:
            async with self._client_session() as client:
                response = await client.get(
                    endpoint,
                    params=params,
                )

        except httpx.TimeoutException as exc:
            raise GitHubAPIError(
                f"GitHub API request timed out after "
                f"{REQUEST_TIMEOUT_SECONDS}s."
            ) from exc

        except httpx.RequestError as exc:
            raise GitHubAPIError(
                "Network error while contacting GitHub API: "
                f"{type(exc).__name__}"
            ) from exc

        if response.status_code == 200:
            try:
                return response.json()

            except ValueError as exc:
                raise GitHubAPIError(
                    "GitHub returned invalid JSON."
                ) from exc

        api_message = _redact_secret(
            _extract_github_error_message(response),
            self._current_token(),
        )

        if response.status_code == 401:
            raise GitHubAPIError(
                "GitHub authentication failed (401). "
                "Check that GITHUB_TOKEN in .env is valid "
                "and not expired."
            )

        if response.status_code == 403:
            if response.headers.get(
                "X-RateLimit-Remaining"
            ) == "0":
                raise GitHubAPIError(
                    _format_rate_limit_message(response.headers)
                )

            raise GitHubAPIError(
                f"GitHub access forbidden (403): {api_message}. "
                "Verify token permissions."
            )

        if response.status_code == 404:
            raise GitHubAPIError(
                f"GitHub resource not found (404) for '{endpoint}'. "
                "Check owner/repo/path spelling or token access "
                "for private repositories."
            )

        if response.status_code == 409:
            raise GitHubAPIError(
                f"GitHub conflict (409): {api_message}"
            )

        if response.status_code == 422:
            raise GitHubAPIError(
                f"GitHub rejected parameters (422): {api_message}"
            )

        raise GitHubAPIError(
            f"GitHub API error ({response.status_code}): "
            f"{api_message}"
        )

    async def get_repo_info(
        self,
        owner: str,
        repo: str,
    ) -> dict[str, Any]:
        """Fetch core metadata about a GitHub repository."""

        owner = validate_identifier(owner, "owner")
        repo = validate_identifier(repo, "repo")

        data = await self._get(
            f"/repos/{owner}/{repo}"
        )

        if not isinstance(data, dict):
            raise GitHubAPIError(
                "Unexpected GitHub API response format "
                "for repository info."
            )

        license_info = data.get("license") or {}

        return {
            "full_name": data.get("full_name"),
            "description": data.get("description"),
            "visibility": data.get("visibility"),
            "private": data.get("private"),
            "default_branch": data.get("default_branch"),
            "language": data.get("language"),
            "topics": data.get("topics", []),
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            "open_issues_count": data.get("open_issues_count", 0),
            "license": (
                license_info.get("spdx_id")
                or license_info.get("name")
            ),
            "html_url": data.get("html_url"),
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
        }

    async def list_repo_files(
        self,
        owner: str,
        repo: str,
        path: str = "",
    ) -> dict[str, Any]:
        """List files and subdirectories at a repository path."""

        owner = validate_identifier(owner, "owner")
        repo = validate_identifier(repo, "repo")

        clean_path = validate_repo_path(
            path,
            allow_empty=True,
        )

        endpoint = f"/repos/{owner}/{repo}/contents"

        if clean_path:
            endpoint = (
                f"{endpoint}/{_encode_repo_path(clean_path)}"
            )

        data = await self._get(endpoint)

        if isinstance(data, dict):
            return {
                "repository": f"{owner}/{repo}",
                "path": clean_path or "/",
                "is_file": True,
                "entries": [
                    {
                        "name": data.get("name"),
                        "path": data.get("path"),
                        "type": data.get("type"),
                        "size": data.get("size"),
                    }
                ],
                "note": (
                    "The specified path points to a single file. "
                    "Use read_file_content to read it."
                ),
            }

        if not isinstance(data, list):
            raise GitHubAPIError(
                "Unexpected GitHub API response format "
                "for directory listing."
            )

        entries = [
            {
                "name": item.get("name"),
                "path": item.get("path"),
                "type": item.get("type"),
                "size": item.get("size"),
            }
            for item in data
        ]

        entries.sort(
            key=lambda entry: (
                entry["type"] != "dir",
                str(entry["name"]).lower(),
            )
        )

        return {
            "repository": f"{owner}/{repo}",
            "path": clean_path or "/",
            "count": len(entries),
            "entries": entries,
        }

    async def read_file_content(
        self,
        owner: str,
        repo: str,
        path: str,
    ) -> dict[str, Any]:
        """Read and decode a text file from GitHub."""

        owner = validate_identifier(owner, "owner")
        repo = validate_identifier(repo, "repo")

        clean_path = validate_repo_path(
            path,
            allow_empty=False,
        )

        encoded_path = _encode_repo_path(clean_path)

        data = await self._get(
            f"/repos/{owner}/{repo}/contents/{encoded_path}"
        )

        if isinstance(data, list):
            raise GitHubValidationError(
                f"'{clean_path}' is a directory, not a file. "
                "Use list_repo_files instead."
            )

        if not isinstance(data, dict):
            raise GitHubAPIError(
                "Unexpected GitHub API response format "
                "for file content."
            )

        if data.get("type") != "file":
            raise GitHubValidationError(
                f"'{clean_path}' is of type "
                f"'{data.get('type')}', not a regular file."
            )

        file_size = int(data.get("size") or 0)

        if file_size > MAX_FILE_SIZE_BYTES:
            raise GitHubValidationError(
                f"File '{clean_path}' is {file_size} bytes, "
                f"exceeding the {MAX_FILE_SIZE_BYTES}-byte "
                "safety limit."
            )

        encoding = data.get("encoding")
        raw_content = data.get("content", "")

        if encoding == "base64" and file_size == 0 and not raw_content:
            text = ""

        elif encoding != "base64" or not raw_content:
            raise GitHubAPIError(
                f"Cannot decode file '{clean_path}' "
                f"(unsupported or empty encoding: {encoding})."
            )

        else:
            try:
                decoded_bytes = base64.b64decode(
                    raw_content,
                    validate=False,
                )

                text = decoded_bytes.decode("utf-8")

            except (ValueError, UnicodeDecodeError) as exc:
                raise GitHubValidationError(
                    f"File '{clean_path}' appears to be binary "
                    "or non-UTF-8 text and cannot be displayed."
                ) from exc

        truncated = len(text) > MAX_CONTENT_CHARS

        if truncated:
            text = text[:MAX_CONTENT_CHARS]

        return {
            "repository": f"{owner}/{repo}",
            "path": data.get("path", clean_path),
            "size_bytes": file_size,
            "sha": data.get("sha"),
            "truncated": truncated,
            "content": text,
        }

    async def get_repo_tree(
        self,
        owner: str,
        repo: str,
    ) -> dict[str, Any]:
        """Fetch the recursive file/directory tree of the default branch."""

        owner = validate_identifier(owner, "owner")
        repo = validate_identifier(repo, "repo")

        # Step 1: Get repository information.
        repo_data = await self._get(
            f"/repos/{owner}/{repo}"
        )

        if not isinstance(repo_data, dict):
            raise GitHubAPIError(
                "Unexpected GitHub API response format "
                "for repository info."
            )

        default_branch = repo_data.get("default_branch") or "main"

        # Step 2: Request the recursive tree using the default branch.
        encoded_branch = quote(str(default_branch), safe="")

        tree_data = await self._get(
            f"/repos/{owner}/{repo}/git/trees/{encoded_branch}",
            params={"recursive": "1"},
        )

        if not isinstance(tree_data, dict):
            raise GitHubAPIError(
                "Unexpected GitHub API response format "
                "for repository tree."
            )

        raw_tree = tree_data.get("tree", [])

        if not isinstance(raw_tree, list):
            raise GitHubAPIError(
                "GitHub returned an invalid repository tree."
            )

        # Step 3: Convert GitHub tree entries into application entries.
        items = []

        for item in raw_tree[:MAX_TREE_ITEMS]:
            if not isinstance(item, dict):
                continue

            if item.get("type") == "tree":
                display_type = "dir"

            elif item.get("type") == "blob":
                display_type = "file"

            elif item.get("type") == "commit":
                display_type = "submodule"

            else:
                continue

            items.append(
                {
                    "path": item.get("path"),
                    "type": display_type,
                    "size": item.get("size"),
                    "sha": item.get("sha"),
                }
            )

        # Step 4: Sort directories and files.
        items.sort(
            key=lambda item: (
                item["type"] != "dir",
                str(item.get("path") or "").lower(),
            )
        )

        return {
            "repository": f"{owner}/{repo}",
            "branch": default_branch,
            "total_returned": len(items),
            "truncated": (
                bool(tree_data.get("truncated"))
                or len(raw_tree) > MAX_TREE_ITEMS
            ),
            "tree": items,
        }

    async def get_recent_commits(
        self,
        owner: str,
        repo: str,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Fetch recent commits on a repository's default branch."""

        owner = validate_identifier(owner, "owner")
        repo = validate_identifier(repo, "repo")

        clean_limit = validate_limit(
            limit,
            min_val=1,
            max_val=100,
        )

        data = await self._get(
            f"/repos/{owner}/{repo}/commits",
            params={"per_page": clean_limit},
        )

        if not isinstance(data, list):
            raise GitHubAPIError(
                "Unexpected GitHub API response format for commits."
            )

        commits = []

        for item in data:
            commit_obj = item.get("commit") or {}
            author_obj = commit_obj.get("author") or {}

            full_message = str(
                commit_obj.get("message") or ""
            )

            summary = (
                full_message.splitlines()[0]
                if full_message
                else ""
            )

            sha = str(item.get("sha") or "")

            commits.append(
                {
                    "sha": sha[:7],
                    "full_sha": sha,
                    "message": summary,
                    "author": author_obj.get("name"),
                    "date": author_obj.get("date"),
                    "html_url": item.get("html_url"),
                }
            )

        return {
            "repository": f"{owner}/{repo}",
            "count": len(commits),
            "commits": commits,
        }

    async def list_issues(
        self,
        owner: str,
        repo: str,
        state: str = "open",
        limit: int = 20,
    ) -> dict[str, Any]:
        """List repository issues, excluding pull requests."""

        owner = validate_identifier(owner, "owner")
        repo = validate_identifier(repo, "repo")

        clean_state = validate_issue_state(state)

        clean_limit = validate_limit(
            limit,
            min_val=1,
            max_val=100,
        )

        data = await self._get(
            f"/repos/{owner}/{repo}/issues",
            params={
                "state": clean_state,
                "per_page": clean_limit,
            },
        )

        if not isinstance(data, list):
            raise GitHubAPIError(
                "Unexpected GitHub API response format for issues."
            )

        issues = []

        # GitHub's issues endpoint also includes pull requests.
        for item in data:
            if "pull_request" in item:
                continue

            user_obj = item.get("user") or {}
            body = str(item.get("body") or "")

            issues.append(
                {
                    "number": item.get("number"),
                    "title": item.get("title"),
                    "state": item.get("state"),
                    "author": user_obj.get("login"),
                    "labels": [
                        label.get("name")
                        for label in item.get("labels", [])
                    ],
                    "comments": item.get("comments", 0),
                    "created_at": item.get("created_at"),
                    "html_url": item.get("html_url"),
                    "body_preview": (
                        body[:300]
                        + ("..." if len(body) > 300 else "")
                    ),
                }
            )

        return {
            "repository": f"{owner}/{repo}",
            "state": clean_state,
            "count": len(issues),
            "issues": issues,
        }
