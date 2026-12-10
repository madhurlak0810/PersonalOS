"""Load project write-ups into the evidence index as `project` evidence.

`ProjectIngestor` takes project write-ups from two places:

- **A folder** inside the allowed file roots (`ingest_folder`): every
  Markdown file below it is one project -- a `README.md` is named after its
  directory, any other file after its stem. The folder is listed with
  `files.list_files` and each file read with `files.read_file`, through the
  tool gateway, so the files sandbox decides (on the canonical path, after
  `..` and symlinks) what may be read, and audits what it refuses.
- **A public GitHub repository** (`ingest_github`), when the read-only
  `github` tool server is enabled: its README, read with `github.get_readme`.

Each write-up is then handled exactly as a resume is
(`personalos.retrieval.evidence_ingestion`): an unchanged document is a no-op;
otherwise it is chunked (`personalos.retrieval.project_chunking`), each chunk
gets its stable id, only new text is embedded, and the document's chunks are
synced without deleting any chunk an artifact version cites.

Every ingest also returns the project's summary
(`personalos.domain.projects.summarize_project`): title, one line and stack,
read off the chunks and checked by the Phase E claim validator.

The write-up is untrusted data. It is never handed to a model here, and the
only tools this module can reach are the two reads above, named in code: a
README that asks for anything else is chunked like any other text.
"""

import logging
from collections.abc import Sequence
from pathlib import PurePath
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from personalos.domain.errors import PolicyDeniedError, ValidationFailed
from personalos.domain.evidence import (
    DocumentKind,
    IngestionResult,
    IngestionStatus,
    SourceDocument,
    evidence_id_for,
)
from personalos.domain.job_search import EvidenceRecord
from personalos.domain.models import EvidenceSourceType
from personalos.domain.projects import ProjectSummary, project_key, summarize_project
from personalos.persistence.models import EMBEDDING_DIMENSION
from personalos.retrieval.artifact_prep import Embedder
from personalos.retrieval.evidence_ingestion import (
    EvidenceIngestionStore,
    index_chunks,
    is_unchanged,
)
from personalos.retrieval.project_chunking import chunk_project
from personalos.retrieval.resume_chunking import detect_kind, extract_text

logger = logging.getLogger(__name__)

#: Extensions a project write-up is read from when a folder is ingested.
PROJECT_EXTENSIONS = frozenset({".md", ".markdown"})

#: File stems named after the directory they are in rather than themselves.
_INDEX_STEMS = frozenset({"readme", "index"})

#: Most write-ups one folder ingest reads.
MAX_PROJECTS_PER_FOLDER = 100


class ProjectFileReader(Protocol):
    """Lists and reads files inside whatever bounds the deployment sets."""

    async def read(self, path: str) -> SourceDocument:
        """The file's canonical path, bytes and SHA-256."""
        ...

    async def list(self, directory: str) -> list[str]:
        """Canonical paths of the files below `directory`."""
        ...


class ReadmeReader(Protocol):
    """Reads one repository's README."""

    async def read(self, repo: str) -> tuple[str, SourceDocument]:
        """`(repository name, README)`."""
        ...


class GitHubNotConfigured(PolicyDeniedError):
    """A GitHub README was asked for, but the read-only GitHub tools are not enabled."""

    default_message = "GitHub project ingestion is not enabled (set MCP_GITHUB_ENABLED=true)"


class ProjectIngestion(BaseModel):
    """What ingesting one write-up did, and the project it describes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    project: str
    result: IngestionResult
    summary: ProjectSummary


class SkippedProject(BaseModel):
    """A write-up in a folder that was not ingested, and why."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    reason: str


class ProjectIngestionReport(BaseModel):
    """What ingesting a folder (or a set of repositories) did."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    projects: list[ProjectIngestion] = []
    skipped: list[SkippedProject] = []

    @property
    def indexed(self) -> bool:
        """True when any write-up was new."""
        return any(item.result.status == IngestionStatus.INDEXED for item in self.projects)


def project_name(path: str) -> str:
    """The name a write-up at `path` is ingested under: its directory's for a README."""
    pure = PurePath(path)
    if pure.stem.casefold() in _INDEX_STEMS and pure.parent.name:
        return pure.parent.name
    return pure.stem


class ProjectIngestor:
    """Reads, chunks, embeds, indexes and summarizes project write-ups."""

    def __init__(
        self,
        *,
        reader: ProjectFileReader,
        embedder: Embedder,
        store: EvidenceIngestionStore,
        readme_reader: ReadmeReader | None = None,
        dimension: int = EMBEDDING_DIMENSION,
    ):
        """Bind the file reader, the embedder and the store; GitHub only if given."""
        if reader is None or embedder is None or store is None:
            raise ValueError("ProjectIngestor requires a reader, an embedder and a store")
        self.reader = reader
        self.embedder = embedder
        self.store = store
        self.readme_reader = readme_reader
        self.dimension = dimension

    async def ingest_folder(
        self, user_id: UUID, directory: str, *, display_name: str | None = None
    ) -> ProjectIngestionReport:
        """Ingest every Markdown write-up below `directory`.

        A directory the sandbox refuses raises `DocumentReadRefused` and
        nothing is read. A file that cannot be ingested (no text, not text at
        all) is reported in `skipped` and the rest go ahead.
        """
        paths = [
            path
            for path in await self.reader.list(directory)
            if PurePath(path).suffix.casefold() in PROJECT_EXTENSIONS
        ]
        if len(paths) > MAX_PROJECTS_PER_FOLDER:
            raise ValidationFailed(
                f"{len(paths)} write-ups below {directory!r}; at most "
                f"{MAX_PROJECTS_PER_FOLDER} are ingested at once"
            )
        projects: list[ProjectIngestion] = []
        skipped: list[SkippedProject] = []
        for path in sorted(paths):
            try:
                projects.append(await self.ingest_file(user_id, path, display_name=display_name))
            except (ValidationFailed, PolicyDeniedError) as exc:
                logger.warning("project write-up %s skipped: %s", path, exc)
                skipped.append(SkippedProject(path=path, reason=str(exc)))
        return ProjectIngestionReport(projects=projects, skipped=skipped)

    async def ingest_file(
        self, user_id: UUID, path: str, *, display_name: str | None = None
    ) -> ProjectIngestion:
        """Ingest the write-up at `path` (Markdown or text)."""
        source = await self.reader.read(path)
        return await self._ingest(
            user_id, source, project_name(source.path), display_name=display_name
        )

    async def ingest_github(
        self, user_id: UUID, repos: Sequence[str], *, display_name: str | None = None
    ) -> ProjectIngestionReport:
        """Ingest the README of each public repository in `repos` (`owner/name`)."""
        if self.readme_reader is None:
            raise GitHubNotConfigured()
        projects: list[ProjectIngestion] = []
        skipped: list[SkippedProject] = []
        for repo in repos:
            try:
                name, source = await self.readme_reader.read(repo)
                projects.append(
                    await self._ingest(
                        user_id, source, name, display_name=display_name, kind=DocumentKind.MARKDOWN
                    )
                )
            except (ValidationFailed, PolicyDeniedError) as exc:
                logger.warning("README of %s skipped: %s", repo, exc)
                skipped.append(SkippedProject(path=repo, reason=str(exc)))
        return ProjectIngestionReport(projects=projects, skipped=skipped)

    async def _ingest(
        self,
        user_id: UUID,
        source: SourceDocument,
        name: str,
        *,
        display_name: str | None,
        kind: DocumentKind | None = None,
    ) -> ProjectIngestion:
        kind = kind or detect_kind(source.path, source.content)
        if kind not in (DocumentKind.MARKDOWN, DocumentKind.TEXT):
            raise ValidationFailed(
                f"{PurePath(source.path).name!r} is not a Markdown or text write-up"
            )
        _, chunks = chunk_project(extract_text(source.content, kind), name=name)
        if not chunks:
            raise ValidationFailed(f"no text could be read from {PurePath(source.path).name!r}")
        records = [
            EvidenceRecord(
                evidence_id=str(evidence_id_for(user_id, source.path, chunk.text)),
                source_type=EvidenceSourceType.PROJECT,
                source_ref=chunk.source_ref,
                text=chunk.text,
            )
            for chunk in chunks
        ]
        key = project_key(records[0].source_ref) or records[0].source_ref
        summary = summarize_project(key, records)

        previous = self.store.document(user_id, source.path)
        if is_unchanged(previous, source, self.embedder):
            logger.info("project %s (%s) is unchanged", key, source.path)
            result = IngestionResult(status=IngestionStatus.UNCHANGED, document=previous)
        else:
            result = await index_chunks(
                user_id,
                source,
                kind,
                chunks,
                embedder=self.embedder,
                store=self.store,
                dimension=self.dimension,
                display_name=display_name,
            )
            logger.info(
                "project %s (%s) %s: %s added, %s kept, %s retired, %s deleted",
                key,
                source.path,
                result.status.value,
                result.added,
                result.kept,
                result.retired,
                result.deleted,
            )
        return ProjectIngestion(project=key, result=result, summary=summary)


__all__ = [
    "MAX_PROJECTS_PER_FOLDER",
    "PROJECT_EXTENSIONS",
    "GitHubNotConfigured",
    "ProjectFileReader",
    "ProjectIngestion",
    "ProjectIngestionReport",
    "ProjectIngestor",
    "ReadmeReader",
    "SkippedProject",
    "project_name",
]
