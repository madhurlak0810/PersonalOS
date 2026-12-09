"""Loading the caller's resume into the evidence index over HTTP. Version 1.

- `POST /v1/evidence/documents` ingests the resume at `path` (PDF, DOCX,
  Markdown or text): the file is read through the sandboxed files tool,
  chunked into sections, roles, projects and skills, embedded and indexed as
  the evidence job matching and artifact prep cite. 201 when the path is new;
  200 when it was re-ingested (`updated`) or had not changed (`unchanged`, a
  no-op).

`path` names a file on the server, inside `FILES_ALLOWED_ROOTS`; a relative
path is resolved against the first root. Anything outside them -- including by
`..` or a symlink -- is a 403 and nothing is read. Nothing is uploaded.

This is the one route allowed a body bigger than `API_MAX_BODY_BYTES`
(`API_MAX_RESUME_BODY_BYTES`), and its rate is `API_RATE_EVIDENCE_INGEST_PER_MINUTE`
per actor: ingesting embeds every chunk, which is model time.

- `POST /v1/evidence/projects` ingests project write-ups as `project`
  evidence: every Markdown file below `directory` (inside the allowed roots,
  like `path` above), and the README of each public repository in `github`
  (`owner/name`) when the read-only GitHub tools are enabled. Each project
  comes back with its summary (title, one line, stack). 201 when any
  write-up was new; 200 otherwise.

Like `/v1/profile`, the evidence belongs to the authenticated actor
(`apps.api.auth.current_actor`); a caller cannot name another.
"""

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from apps.api.auth import current_actor
from apps.api.limits import LimitName, rate_limited_deps
from personalos.bootstrap import build_project_ingestor, build_resume_ingestor
from personalos.domain.evidence import IngestionResult, IngestionStatus
from personalos.domain.search_profiles import actor_user_id
from personalos.persistence.database import SessionLocal
from personalos.retrieval.evidence_ingestion import ResumeIngestor
from personalos.retrieval.project_ingestion import ProjectIngestionReport, ProjectIngestor

router = APIRouter()


class IngestResumeRequest(BaseModel):
    """Which file to ingest."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=1024)


def get_resume_ingestor() -> ResumeIngestor:
    """FastAPI dependency: an ingestor over the configured database and files tool."""
    return build_resume_ingestor(SessionLocal, requested_by="api:ingest_resume")


@router.post(
    "/evidence/documents",
    response_model=IngestionResult,
    dependencies=rate_limited_deps(LimitName.EVIDENCE_INGEST),
)
async def ingest_resume(
    body: IngestResumeRequest,
    http_response: Response,
    ingestor: ResumeIngestor = Depends(get_resume_ingestor),
    actor_id: str = Depends(current_actor),
):
    """Ingest the resume at `path` as the actor's evidence."""
    result = await ingestor.ingest(actor_user_id(actor_id), body.path, display_name=actor_id)
    http_response.status_code = 201 if result.status == IngestionStatus.INDEXED else 200
    return result


class IngestProjectsRequest(BaseModel):
    """Which write-ups to ingest: a folder, repositories, or both."""

    model_config = ConfigDict(extra="forbid")

    directory: str | None = Field(default=None, min_length=1, max_length=1024)
    github: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def _names_something(self) -> "IngestProjectsRequest":
        if not self.directory and not self.github:
            raise ValueError("name a directory, or at least one GitHub repository")
        return self


def get_project_ingestor() -> ProjectIngestor:
    """FastAPI dependency: a project ingestor over the configured database and tools."""
    return build_project_ingestor(SessionLocal, requested_by="api:ingest_projects")


@router.post(
    "/evidence/projects",
    response_model=ProjectIngestionReport,
    dependencies=rate_limited_deps(LimitName.EVIDENCE_INGEST),
)
async def ingest_projects(
    body: IngestProjectsRequest,
    http_response: Response,
    ingestor: ProjectIngestor = Depends(get_project_ingestor),
    actor_id: str = Depends(current_actor),
):
    """Ingest the project write-ups named in `body` as the actor's evidence."""
    user_id = actor_user_id(actor_id)
    projects, skipped = [], []
    if body.directory:
        report = await ingestor.ingest_folder(user_id, body.directory, display_name=actor_id)
        projects += report.projects
        skipped += report.skipped
    if body.github:
        report = await ingestor.ingest_github(user_id, body.github, display_name=actor_id)
        projects += report.projects
        skipped += report.skipped
    result = ProjectIngestionReport(projects=projects, skipped=skipped)
    http_response.status_code = 201 if result.indexed else 200
    return result


__all__ = [
    "router",
    "get_project_ingestor",
    "get_resume_ingestor",
    "IngestProjectsRequest",
    "IngestResumeRequest",
]
