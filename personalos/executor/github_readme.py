"""Reading a GitHub repository's README for project ingestion, through the tool gateway.

`GatewayReadmeReader` holds no HTTP client: every read is a
`github.get_readme` intent dispatched through the gateway, so policy records
a `READ_EXTERNAL` decision for it, and the GitHub server's own bounds (one
host, an `owner/name` slug, no credentials, a size cap) decide what is read.
A refusal or failure is raised as `DocumentReadRefused`, like a refused file.
"""

import logging

from personalos.domain.errors import ValidationFailed
from personalos.domain.evidence import SourceDocument
from personalos.executor.document_reader import DocumentReadRefused, check_content_hash
from personalos.policy import IntentOrigin, ToolIntent
from personalos.tools.gateway import ToolGateway

logger = logging.getLogger(__name__)

GITHUB_SERVER = "github"
README_TOOL = "get_readme"


class GatewayReadmeReader:
    """Reads one repository's README through `github.get_readme`."""

    def __init__(self, gateway: ToolGateway, *, requested_by: str = "project_ingestion"):
        """Take the gateway reads are dispatched through, and who they are for."""
        if gateway is None:
            raise ValueError("GatewayReadmeReader requires a ToolGateway")
        self.gateway = gateway
        self.requested_by = requested_by

    async def read(self, repo: str) -> tuple[str, SourceDocument]:
        """`(repository name, README)`, or `DocumentReadRefused`."""
        intent = ToolIntent(
            server=GITHUB_SERVER,
            tool=README_TOOL,
            arguments={"repo": repo},
            origin=IntentOrigin.USER,
            requested_by=self.requested_by,
        )
        result = await self.gateway.dispatch(intent)
        if not result.success:
            logger.warning("github.get_readme refused %r: %s", repo, result.error)
            raise DocumentReadRefused(result.error or f"could not read the README of {repo!r}")
        payload = result.result or {}
        try:
            content = str(payload["content"]).encode("utf-8")
            path, sha256 = str(payload["path"]), str(payload["sha256"])
            name = str(payload["repo"]).split("/", 1)[1]
        except (KeyError, TypeError, IndexError) as exc:
            raise ValidationFailed("github.get_readme returned an unreadable payload") from exc
        check_content_hash(content, sha256, path)
        return name, SourceDocument(path=path, content=content, sha256=sha256)


__all__ = ["GITHUB_SERVER", "README_TOOL", "GatewayReadmeReader"]
