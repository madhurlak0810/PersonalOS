"""Read-only GitHub tools: a public repository's README, for project ingestion.

One tool, `get_readme`. What it can reach is fixed here, not by its caller:

- **One host.** Every request goes to `https://api.github.com/repos/<owner>/<repo>/readme`.
  `repo` must be an `owner/name` slug (GitHub's own character rules), so no
  argument can name another host, path or query. Redirects are not followed.
- **Public data, no credentials.** Requests are unauthenticated: the server
  holds no token, so it cannot read a private repository or act as anyone.
  (Authenticated reads, for private repositories, are a follow-up: they need
  a token in the keychain and a credential broker, like the Google server.)
- **Bounded.** A README larger than `MAX_README_BYTES` is refused, and a
  request times out after `DEFAULT_TIMEOUT_SECONDS`.

What the README says is not interpreted here. It is returned as data for
`personalos.retrieval.project_ingestion`, which chunks and redacts it.
"""

import base64
import binascii
import hashlib
import logging
import re
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import field_validator

from personalos.domain.errors import NotFound, ToolFailure, ValidationFailed
from personalos.domain.models import Intent
from personalos.mcp.base import MCPServer, ToolSchema

logger = logging.getLogger(__name__)

API_BASE_URL = "https://api.github.com"
DEFAULT_TIMEOUT_SECONDS = 15.0
#: Largest README read. GitHub's contents API itself stops at 1 MB.
MAX_README_BYTES = 1024 * 1024
#: Identifies the client without carrying anything about its user.
USER_AGENT = "PersonalOS-project-ingestion/1.0 (read-only)"

#: `owner/name`: an owner is 1-39 letters, digits or single hyphens; a
#: repository name is letters, digits, `.`, `_` and `-`, and never `.` or `..`.
_REPO = re.compile(
    r"^(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/(?P<name>[A-Za-z0-9._-]{1,100})$"
)
#: A branch, tag or commit: no `..`, no leading `-` or `/`, nothing a URL would read.
_REF = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")


def parse_repo(value: str) -> tuple[str, str]:
    """`(owner, name)` of an `owner/name` slug or a `github.com` URL, or `ValueError`."""
    text = value.strip()
    url = re.match(r"^(?:https?://)?(?:www\.)?github\.com/([^/?#]+)/([^/?#]+?)(?:\.git)?/?$", text)
    if url:
        text = f"{url.group(1)}/{url.group(2)}"
    match = _REPO.match(text)
    if not match or match.group("name") in (".", ".."):
        raise ValueError(f"{value!r} is not a GitHub repository (expected owner/name)")
    return match.group("owner"), match.group("name")


class GetReadmeIntent(Intent):
    """Typed parameters for `get_readme`."""

    repo: str
    ref: str | None = None

    @field_validator("repo")
    @classmethod
    def _check_repo(cls, value: str) -> str:
        owner, name = parse_repo(value)
        return f"{owner}/{name}"

    @field_validator("ref")
    @classmethod
    def _check_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _REF.match(value) or ".." in value or value.startswith(("-", "/")):
            raise ValueError(f"{value!r} is not a branch, tag or commit")
        return value


class GitHubMCPServer(MCPServer):
    """MCP server for reading public GitHub repositories' READMEs."""

    def __init__(
        self,
        *,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
        max_bytes: int = MAX_README_BYTES,
    ):
        """`client_factory` builds the HTTP client per call; tests pass a mock transport."""
        super().__init__("github", "Read public GitHub repositories' READMEs (read-only)")
        self.client_factory = client_factory or _default_client
        self.max_bytes = max_bytes
        self.initialize()

    def initialize(self):
        """Register the one tool."""
        self.register_tool(
            ToolSchema(
                name="get_readme",
                description=(
                    "Read the README of a public GitHub repository. Returns its text, "
                    "a stable path for it and its sha256. Read-only."
                ),
                intent_type=GetReadmeIntent,
                parameters={
                    "type": "object",
                    "properties": {
                        "repo": {"type": "string", "description": "owner/name"},
                        "ref": {"type": "string", "description": "Branch, tag or commit"},
                    },
                },
                required=["repo"],
            ),
            self._get_readme,
        )

    async def _get_readme(self, repo: str, ref: str | None = None) -> dict[str, Any]:
        owner, name = parse_repo(repo)
        url = f"{API_BASE_URL}/repos/{owner}/{name}/readme"
        async with self.client_factory() as client:
            try:
                response = await client.get(url, params={"ref": ref} if ref else None)
            except httpx.HTTPError as exc:
                raise ToolFailure(f"GitHub could not be reached: {type(exc).__name__}") from exc
        if response.status_code == 404:
            raise NotFound(f"{owner}/{name} has no README, or is not a public repository")
        if response.status_code != 200:
            raise ToolFailure(
                f"GitHub answered {response.status_code} for the README of {owner}/{name}"
            )
        try:
            payload = response.json()
            encoded = payload["content"]
            if payload.get("encoding") != "base64":
                raise ValidationFailed("GitHub returned the README in an unexpected encoding")
            content = base64.b64decode(encoded, validate=False)
            readme_name = str(payload.get("name") or "README.md")
        except (ValueError, KeyError, TypeError, binascii.Error) as exc:
            raise ValidationFailed("GitHub returned an unreadable README payload") from exc
        if len(content) > self.max_bytes:
            raise ValidationFailed(
                f"the README of {owner}/{name} is larger than {self.max_bytes} bytes"
            )
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationFailed(f"the README of {owner}/{name} is not UTF-8 text") from exc
        logger.info("Read %s bytes of README from %s/%s", len(content), owner, name)
        return {
            "repo": f"{owner}/{name}",
            "name": readme_name,
            # Stable across branches and README renames: one document per repository.
            "path": f"github:{owner.lower()}/{name.lower()}",
            "html_url": payload.get("html_url"),
            "content": text,
            "sha256": hashlib.sha256(content).hexdigest(),
        }


def _default_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=DEFAULT_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )


__all__ = [
    "API_BASE_URL",
    "MAX_README_BYTES",
    "GetReadmeIntent",
    "GitHubMCPServer",
    "parse_repo",
]
