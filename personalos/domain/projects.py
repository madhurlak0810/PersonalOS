"""Projects: which evidence chunks make up one project, what it is, and what it covers.

A project's evidence is every active `project` chunk that shares a project
key (`project_key`):

- a write-up ingested by `personalos.retrieval.project_ingestion` has chunks
  under `project/<slug>` (its overview) and `project/<slug>#<section>`;
- a project listed in the resume's projects section has chunks under
  `resume.md#projects/<entry>`, possibly split `~1`, `~2`.

Two things are read off those chunks, both pure functions of their text:

- **`summarize_projects`** -- per project, a title, one line and a stack.
  The line is copied out of the project's own text, never written; the stack
  is the O1 skills vocabulary applied to it (`skills_named_in`), each skill
  citing the chunk that names it. The summary is then put through the Phase E
  claim validator (`personalos.domain.artifacts.validate_draft`) against the
  same chunks, so a summary that says anything they do not is refused rather
  than stored or shown.
- **`align_projects`** -- per project, which of a posting's stated
  requirements it covers, each citing the chunk that mentions it, through the
  same aliases requirement coverage uses (`personalos.domain.skills.mentions`).

Project text is untrusted data: it is matched against and copied, and
nothing here acts on what it says.
"""

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from personalos.domain.artifacts import (
    DraftProposal,
    DraftSegment,
    UntraceableClaim,
    validate_draft,
)
from personalos.domain.job_search import AlignedProject, EvidenceRecord, ProjectRequirement
from personalos.domain.models import ArtifactType, EvidenceSourceType
from personalos.domain.requirements import skills_named_in
from personalos.domain.skills import fold_text, mentions

#: `source_ref` prefix of every chunk cut from a project write-up.
PROJECT_REF_PREFIX = "project/"

#: First line of every project write-up chunk: `Project: <title>`.
PROJECT_TITLE_PREFIX = "Project: "

#: Longest one-line description, in characters.
MAX_ONE_LINE_CHARS = 200

_PART_SUFFIX = re.compile(r"~\d+$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_BULLET = re.compile(r"^(?:[-*+•]|\d{1,2}[.)])\s+")


def project_key(source_ref: str | None) -> str | None:
    """Which project a chunk belongs to, from its `source_ref`; None if unknown.

    `project/tool#usage~2` and `project/tool` are both `project/tool`;
    `resume.md#projects/tool~1` is `resume.md#projects/tool`.
    """
    if not source_ref:
        return None
    if source_ref.startswith(PROJECT_REF_PREFIX):
        return _PART_SUFFIX.sub("", source_ref.split("#", 1)[0]) or None
    return _PART_SUFFIX.sub("", source_ref) or None


class _Value(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectStackItem(_Value):
    """One skill of a project's stack and the chunk that names it."""

    skill: str
    evidence_id: str


class ProjectSummary(_Value):
    """A project in one line: what it is called, what it is, what it is built with.

    Built only from the project's own chunks (`summarize_projects`); every
    field cites the chunk it was read from.
    """

    project: str
    title: str
    one_line: str | None = None
    #: The chunk `one_line` was copied from.
    one_line_evidence_id: str | None = None
    stack: tuple[ProjectStackItem, ...] = ()
    #: Every active chunk of the project, in order.
    evidence_ids: tuple[str, ...] = ()

    @property
    def stack_names(self) -> tuple[str, ...]:
        """The stack as vocabulary names."""
        return tuple(item.skill for item in self.stack)


def group_projects(records: Sequence[EvidenceRecord]) -> dict[str, list[EvidenceRecord]]:
    """The `project` records, grouped by project key, in the order first seen."""
    groups: dict[str, list[EvidenceRecord]] = {}
    for record in records:
        if record.source_type != EvidenceSourceType.PROJECT:
            continue
        key = project_key(record.source_ref)
        if key is not None:
            groups.setdefault(key, []).append(record)
    return groups


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _title(key: str, records: Sequence[EvidenceRecord]) -> str:
    for record in records:
        lines = _lines(record.text)
        if lines and lines[0].startswith(PROJECT_TITLE_PREFIX):
            title = lines[0][len(PROJECT_TITLE_PREFIX) :].strip()
            if title:
                return title
    # A resume project chunk opens with the section title, then the entry's header.
    lines = _lines(records[0].text)
    if len(lines) > 1:
        return _BULLET.sub("", lines[1])
    return key.rsplit("/", 1)[-1]


def _is_overview(record: EvidenceRecord) -> bool:
    ref = record.source_ref or ""
    return ref.startswith(PROJECT_REF_PREFIX) and "#" not in ref


def _first_sentence(line: str) -> str:
    sentence = _SENTENCE_END.split(line, maxsplit=1)[0].strip()
    if len(sentence) <= MAX_ONE_LINE_CHARS:
        return sentence
    cut = sentence.rfind(" ", 0, MAX_ONE_LINE_CHARS - 1)
    return (
        sentence[: cut if cut > MAX_ONE_LINE_CHARS // 2 else MAX_ONE_LINE_CHARS - 1].rstrip(" ,;:")
        + "…"
    )


def _one_line(records: Sequence[EvidenceRecord], title: str) -> tuple[str, str] | None:
    """The first sentence of the project's own prose, and the chunk it is in."""
    ordered = sorted(records, key=lambda record: not _is_overview(record))
    for record in ordered:
        lines = _lines(record.text)
        # Skip the context lines every chunk repeats: a write-up's `Project:`
        # line and section heading, or a resume chunk's section title and
        # entry header. An overview has only the `Project:` line.
        skip = 1 if _is_overview(record) else 2
        for line in lines[skip:]:
            text = _BULLET.sub("", line).strip()
            if not text or fold_text(text) == fold_text(title) or "|" in text:
                continue
            if len(fold_text(text).split()) < 3:
                continue
            return _first_sentence(text), record.evidence_id
    return None


def _stack(records: Sequence[EvidenceRecord]) -> tuple[ProjectStackItem, ...]:
    found: dict[str, str] = {}
    for record in records:
        for skill in skills_named_in(record.text):
            found.setdefault(skill.name, record.evidence_id)
    return tuple(ProjectStackItem(skill=name, evidence_id=eid) for name, eid in found.items())


def summary_proposal(summary: ProjectSummary) -> DraftProposal:
    """The summary as draft segments, each citing what it restates, for the validator."""
    segments = [
        DraftSegment(
            text=summary.title,
            evidence_ids=(summary.one_line_evidence_id or summary.evidence_ids[0],),
        )
    ]
    if summary.one_line and summary.one_line_evidence_id:
        segments.append(
            DraftSegment(text=summary.one_line, evidence_ids=(summary.one_line_evidence_id,))
        )
    segments.extend(
        DraftSegment(text=item.skill, evidence_ids=(item.evidence_id,)) for item in summary.stack
    )
    return DraftProposal(artifact_type=ArtifactType.RESUME, segments=tuple(segments))


def summarize_project(key: str, records: Sequence[EvidenceRecord]) -> ProjectSummary:
    """One project's summary, or `UntraceableClaim` if it says what its chunks do not."""
    if not records:
        raise ValueError(f"project {key!r} has no evidence")
    title = _title(key, records)
    line = _one_line(records, title)
    summary = ProjectSummary(
        project=key,
        title=title,
        one_line=line[0] if line else None,
        one_line_evidence_id=line[1] if line else None,
        stack=_stack(records),
        evidence_ids=tuple(record.evidence_id for record in records),
    )
    validation = validate_draft(summary_proposal(summary), records)
    if not validation.ok:
        raise UntraceableClaim(validation)
    # The validator compares words, and a stack names a skill by its
    # vocabulary name where the text may use an alias ("Postgres" for
    # `postgresql`). So each stack entry is also held to the vocabulary: the
    # chunk it cites must name it.
    by_id = {record.evidence_id: record for record in records}
    for item in summary.stack:
        if not mentions(fold_text(by_id[item.evidence_id].text), item.skill):
            raise ValueError(f"stack entry {item.skill!r} is not named by its evidence")
    return summary


def summarize_projects(records: Sequence[EvidenceRecord]) -> list[ProjectSummary]:
    """A summary of every project among `records`, in the order first seen."""
    return [summarize_project(key, group) for key, group in group_projects(records).items()]


def align_projects(
    requirements: Sequence[str], records: Sequence[EvidenceRecord]
) -> tuple[AlignedProject, ...]:
    """The projects that cover at least one of `requirements`, most covered first.

    Each covered requirement cites the first chunk of the project that
    mentions it, through the vocabulary's aliases -- the same test requirement
    coverage applies to the whole record.
    """
    wanted: list[str] = []
    seen: set[str] = set()
    for requirement in requirements:
        folded = fold_text(requirement)
        if folded and folded not in seen:
            seen.add(folded)
            wanted.append(requirement)
    if not wanted:
        return ()

    aligned: list[tuple[int, AlignedProject]] = []
    for order, (key, group) in enumerate(group_projects(records).items()):
        texts = [(record, fold_text(record.text)) for record in group]
        covers = []
        for requirement in wanted:
            record = next((rec for rec, text in texts if mentions(text, requirement)), None)
            if record is not None:
                covers.append(
                    ProjectRequirement(requirement=requirement, evidence_id=record.evidence_id)
                )
        if not covers:
            continue
        aligned.append(
            (
                order,
                AlignedProject(
                    project=key,
                    title=_title(key, group),
                    stack=tuple(item.skill for item in _stack(group)),
                    covers=tuple(covers),
                ),
            )
        )
    aligned.sort(key=lambda item: (-len(item[1].covers), item[0]))
    return tuple(project for _, project in aligned)


__all__ = [
    "MAX_ONE_LINE_CHARS",
    "PROJECT_REF_PREFIX",
    "PROJECT_TITLE_PREFIX",
    "ProjectStackItem",
    "ProjectSummary",
    "align_projects",
    "group_projects",
    "project_key",
    "summarize_project",
    "summarize_projects",
    "summary_proposal",
]
