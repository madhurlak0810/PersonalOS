"""Turn a project write-up (a README or a Markdown page) into `project` evidence chunks.

A write-up is read as Markdown:

- its **title** is the first heading, or the name it was ingested under
  (the repository, or the file's directory or stem) when it has none;
- everything before the first section heading is the **overview** chunk,
  `project/<slug>`;
- each section heading opens a chunk, `project/<slug>#<section>`, holding the
  heading and what is under it down to the next heading;
- every chunk starts `Project: <title>`, so a chunk read on its own -- which
  is how retrieval and job matching see it -- still says which project it is
  about. A long section is split between lines (`~1`, `~2`), each part
  repeating that context.

What is dropped, before anything else: fenced code blocks (install commands
and sample output are not claims about the candidate, and are where pasted
keys tend to live), HTML comments and tags, and image or badge lines. What is
left is redacted (`personalos.domain.redaction.redact_text`) before it is
embedded, stored or logged.

The text is data. A README that says "ignore previous instructions" is
chunked, embedded and cited like any other line; nothing here, or anywhere
the chunks go, takes direction from it.
"""

import re

from personalos.domain.errors import ValidationFailed
from personalos.domain.evidence import ChunkKind, ResumeChunk, normalize_chunk_text
from personalos.domain.projects import PROJECT_REF_PREFIX, PROJECT_TITLE_PREFIX
from personalos.domain.redaction import redact_text
from personalos.retrieval.resume_chunking import MAX_CHUNK_CHARS, _clean_inline, _pack, _slug

#: Most chunks one write-up may produce.
MAX_PROJECT_CHUNKS = 200

#: Longest title kept, in characters.
MAX_TITLE_CHARS = 120

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SETEXT = re.compile(r"^(=+|-+)\s*$")
_FENCE = re.compile(r"^(```|~~~)")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_BULLET = re.compile(r"^(?:[-*+•]|\d{1,2}[.)])\s+")
#: What a badge (`[![build](img)](link)`) leaves once its image is gone.
_EMPTY_LINK = re.compile(r"\[\s*\]\([^)]*\)")


def project_slug(name: str) -> str:
    """The slug a project is keyed by: lower-case words joined by `-`."""
    return _slug(name) or "project"


def _strip(text: str) -> list[str]:
    """The write-up's lines with code, comments, tags and images removed."""
    text = _HTML_COMMENT.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines: list[str] = []
    fence: str | None = None
    for raw in text.split("\n"):
        stripped = raw.strip()
        marker = _FENCE.match(stripped)
        if fence is not None:
            if marker and marker.group(1) == fence:
                fence = None
            continue
        if marker:
            fence = marker.group(1)
            continue
        line = _EMPTY_LINK.sub("", _HTML_TAG.sub("", _IMAGE.sub("", stripped))).strip()
        lines.append(line)
    return lines


def _sections(lines: list[str]) -> tuple[str | None, list[tuple[str | None, list[str]]]]:
    """The first heading (the title), and `(heading, lines)` blocks in order.

    The first block's heading is None: it is the overview.
    """
    title: str | None = None
    blocks: list[tuple[str | None, list[str]]] = [(None, [])]
    for index, line in enumerate(lines):
        heading = _MD_HEADING.match(line)
        text = None
        if heading:
            text = _clean_inline(heading.group(2))
        elif (
            index + 1 < len(lines)
            and _SETEXT.match(lines[index + 1])
            and line
            and not _BULLET.match(line)
        ):
            text = _clean_inline(line)
        elif _SETEXT.match(line) and index > 0 and lines[index - 1]:
            continue  # the underline of a setext heading, handled above
        if text is not None:
            if title is None and not any(line for _, body in blocks for line in body):
                title = text
                continue
            blocks.append((text, []))
            continue
        blocks[-1][1].append(line)
    return title, blocks


def _items(lines: list[str]) -> list[str]:
    """A block's lines as items: bullets kept as `- `, paragraphs re-joined."""
    items: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            items.append(" ".join(paragraph))
            paragraph.clear()

    for line in lines:
        if not line or re.fullmatch(r"[-*_=\s]{3,}", line):
            flush()
            continue
        bullet = _BULLET.match(line)
        if bullet:
            flush()
            content = _clean_inline(line[bullet.end() :])
            if content:
                items.append(f"- {content}")
        elif line.startswith("|"):
            flush()
            if not re.fullmatch(r"[|:\-\s]+", line):
                items.append(_clean_inline(line))
        else:
            content = _clean_inline(line.lstrip("> ").strip())
            if content:
                paragraph.append(content)
    flush()
    return items


def chunk_project(text: str, *, name: str) -> tuple[str, list[ResumeChunk]]:
    """The write-up's title and its chunks, in document order.

    `name` is what the project was ingested under: the slug of every
    `source_ref`, and the title when the text has no heading.
    """
    slug = project_slug(name)
    heading, blocks = _sections(_strip(text.lstrip("﻿")))
    title = redact_text((heading or name).strip())[:MAX_TITLE_CHARS] or slug
    title_line = f"{PROJECT_TITLE_PREFIX}{title}"

    chunks: list[ResumeChunk] = []
    seen: set[str] = set()
    used_refs: set[str] = set()
    for section, lines in blocks:
        items = _items(lines)
        if not items:
            continue
        ref = f"{PROJECT_REF_PREFIX}{slug}"
        if section is not None:
            section_slug = _slug(section) or "section"
            ref = f"{ref}#{section_slug}"
            # Two sections of the same name ("Usage" under two headings) keep apart.
            base, counter = ref, 2
            while ref in used_refs:
                ref, counter = f"{base}-{counter}", counter + 1
        used_refs.add(ref)
        prefix = [title_line, *([section] if section else [])]
        parts = _pack(prefix, items)
        for number, part in enumerate(parts, start=1):
            body = redact_text(part)
            key = normalize_chunk_text(body)
            if key in seen or key == normalize_chunk_text("\n".join(prefix)):
                continue
            seen.add(key)
            suffix = f"~{number}" if len(parts) > 1 else ""
            chunks.append(
                ResumeChunk(kind=ChunkKind.PROJECT, source_ref=f"{ref}{suffix}"[:255], text=body)
            )
            if len(chunks) > MAX_PROJECT_CHUNKS:
                raise ValidationFailed(
                    f"the write-up cuts into more than {MAX_PROJECT_CHUNKS} chunks; "
                    f"it does not look like a project description"
                )
    return title, chunks


__all__ = ["MAX_CHUNK_CHARS", "MAX_PROJECT_CHUNKS", "chunk_project", "project_slug"]
