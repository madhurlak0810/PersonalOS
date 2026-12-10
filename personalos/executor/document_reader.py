"""Reading a resume for ingestion, through the sandboxed files tool.

`GatewayDocumentReader` satisfies the `DocumentReader` port of
`personalos.retrieval.evidence_ingestion.ResumeIngestor`. It holds no file
handle and does not resolve paths itself: every read is a `files.read_file`
intent dispatched through the tool gateway, so policy records a `READ_LOCAL`
decision for it and the files server's sandbox decides -- on the canonical
path, after `..` and symlinks are resolved -- whether the file is inside the
allowed roots. A path outside them is refused there, with nothing read, and
that refusal is raised here as `DocumentReadRefused`.
"""

import base64
import hashlib
import logging

from personalos.domain.errors import PolicyDeniedError, ValidationFailed
from personalos.domain.evidence import SourceDocument
from personalos.domain.redaction import REDACTED
from personalos.policy import IntentOrigin, ToolIntent
from personalos.tools.gateway import ToolGateway

logger = logging.getLogger(__name__)

FILES_SERVER = "files"
READ_TOOL = "read_file"
LIST_TOOL = "list_files"


class DocumentReadRefused(PolicyDeniedError):
    """The files tool would not read the document: outside the roots, missing, or unsafe."""

    default_message = "the files tool refused to read the document"


def check_content_hash(content: bytes, sha256: str, where: str) -> None:
    """Raise unless `content` is what hashes to `sha256`, or that content redacted.

    The gateway redacts every tool result before handing it on, so a file
    with a pasted credential in it arrives with `[REDACTED]` where the
    credential was, and no longer hashes to the file's SHA-256. That is the
    text that should be indexed; `sha256` still names the file's version, so
    re-reading the unchanged file is still a no-op. Content that differs
    without a redaction in it is refused.
    """
    if hashlib.sha256(content).hexdigest() == sha256:
        return
    if REDACTED.encode("utf-8") in content:
        logger.info("credentials were redacted from %s as it was read", where)
        return
    raise ValidationFailed(f"the content read from {where!r} does not match its hash")


class GatewayDocumentReader:
    """Reads one file's bytes and hash through `files.read_file`."""

    def __init__(self, gateway: ToolGateway, *, requested_by: str = "evidence_ingestion"):
        """Take the gateway reads are dispatched through, and who they are for."""
        if gateway is None:
            raise ValueError("GatewayDocumentReader requires a ToolGateway")
        self.gateway = gateway
        self.requested_by = requested_by

    async def read(self, path: str) -> SourceDocument:
        """The file at `path`, as the sandbox resolved it, or `DocumentReadRefused`."""
        intent = ToolIntent(
            server=FILES_SERVER,
            tool=READ_TOOL,
            arguments={"path": path},
            origin=IntentOrigin.USER,
            requested_by=self.requested_by,
        )
        result = await self.gateway.dispatch(intent)
        if not result.success:
            logger.warning("files.read_file refused %r: %s", path, result.error)
            raise DocumentReadRefused(result.error or f"could not read {path!r}")

        payload = result.result or {}
        try:
            if payload["encoding"] == "base64":
                content = base64.b64decode(payload["content"], validate=True)
            else:
                content = payload["content"].encode("utf-8")
            canonical, sha256 = str(payload["path"]), str(payload["sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationFailed("files.read_file returned an unreadable payload") from exc
        check_content_hash(content, sha256, canonical)
        return SourceDocument(path=canonical, content=content, sha256=sha256)

    async def list(self, directory: str) -> list[str]:
        """Canonical paths of the files below `directory`, or `DocumentReadRefused`.

        A `files.list_files` intent, so the directory is resolved and bounded
        by the sandbox exactly as a read is, and hidden or denied directories
        and symlinks out of the roots are never listed.
        """
        intent = ToolIntent(
            server=FILES_SERVER,
            tool=LIST_TOOL,
            arguments={"directory": directory, "recursive": True, "documents_only": False},
            origin=IntentOrigin.USER,
            requested_by=self.requested_by,
        )
        result = await self.gateway.dispatch(intent)
        if not result.success:
            logger.warning("files.list_files refused %r: %s", directory, result.error)
            raise DocumentReadRefused(result.error or f"could not list {directory!r}")
        try:
            return [str(entry["path"]) for entry in (result.result or {})["entries"]]
        except (KeyError, TypeError) as exc:
            raise ValidationFailed("files.list_files returned an unreadable payload") from exc


__all__ = [
    "FILES_SERVER",
    "LIST_TOOL",
    "check_content_hash",
    "READ_TOOL",
    "DocumentReadRefused",
    "GatewayDocumentReader",
]
