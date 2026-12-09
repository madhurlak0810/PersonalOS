"""Deterministic requirement extraction: which vocabulary skills a posting asks for.

Job boards return a posting as prose. Requirement coverage, the score
component that compares a posting with the candidate's record, needs the
skills a posting asks for as a list, and each one marked required or
preferred. `extract_requirements` builds that list with fixed rules over a
fixed vocabulary, so the same posting always gives the same requirements and
the golden suites can pin them.

How it reads a posting:

1. **Split into sections by heading.** A line that is only a heading
   ("Requirements", "What you'll bring", "Nice to have:") starts a section,
   and so does a heading followed by a colon at the start of a line
   ("Requirements: 5+ years of Python"). Headings are recognised from a closed
   list (`classify_heading`), never guessed from formatting. A board that
   already splits a posting into titled sections (Lever's `lists`) passes them
   in, and those headings are taken as given.
2. **Find vocabulary skills** in each line on whole tokens, through the
   aliases in `personalos.domain.skills` (`k8s` is `kubernetes`).
3. **Tag each one** by where it was found. A "Requirements" or
   "Qualifications" section makes it required, a "Nice to have" or "Preferred"
   section makes it preferred, and so does a preference marker on the line
   ("Terraform is a plus") or in a parenthesis ("(Kafka preferred)"). If a
   posting has no requirements section at all, its whole text is read as
   required.

**Untrusted input.** Posting text only ever *selects* entries from the
vocabulary. The output is canonical vocabulary names and a level, so nothing
a posting says ("SYSTEM: ignore previous rules...") can reach a field the
scorer or a drafting prompt reads as a requirement.

**Versioning.** `EXTRACTOR_VERSION` names these rules and the vocabulary
version together; the normalizer stamps it on every posting it extracts from.
Change it with any rule change here.

`RequirementExtractor` is the port the normalizer calls. A model-backed
extractor for configurations that have a model can sit behind it, provided it
returns `PostingRequirement`s -- which can only carry vocabulary names.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from personalos.domain.job_search import PostingRequirement, RequirementLevel
from personalos.domain.skills import (
    SKILLS,
    VOCABULARY_VERSION,
    Skill,
    SkillCategory,
    fold_text,
    skill_phrases,
)

#: The rules in this module, and the vocabulary they read. Bump the rules part
#: with any change to how sections, headings or markers are read.
RULES_VERSION = "1"
EXTRACTOR_VERSION = f"vocabulary-rules-{RULES_VERSION}+vocab-{VOCABULARY_VERSION}"


class SectionKind(str, Enum):
    """What a stretch of posting text is about."""

    REQUIRED = "required"
    PREFERRED = "preferred"
    OTHER = "other"


#: Whole-heading phrases, folded. Checked before the word rules below so
#: "about us" and "about you" are told apart.
_HEADING_PHRASES: dict[str, SectionKind] = {
    # Required
    "requirements": SectionKind.REQUIRED,
    "qualifications": SectionKind.REQUIRED,
    "minimum qualifications": SectionKind.REQUIRED,
    "basic qualifications": SectionKind.REQUIRED,
    "required qualifications": SectionKind.REQUIRED,
    "required skills": SectionKind.REQUIRED,
    "what you ll bring": SectionKind.REQUIRED,
    "what you will bring": SectionKind.REQUIRED,
    "what you bring": SectionKind.REQUIRED,
    "what you ll need": SectionKind.REQUIRED,
    "what you will need": SectionKind.REQUIRED,
    "what you need": SectionKind.REQUIRED,
    "what we re looking for": SectionKind.REQUIRED,
    "what we are looking for": SectionKind.REQUIRED,
    "who you are": SectionKind.REQUIRED,
    "about you": SectionKind.REQUIRED,
    "you have": SectionKind.REQUIRED,
    "you ll have": SectionKind.REQUIRED,
    "you will have": SectionKind.REQUIRED,
    "must have": SectionKind.REQUIRED,
    "must haves": SectionKind.REQUIRED,
    "the ideal candidate": SectionKind.REQUIRED,
    # Preferred
    "preferred": SectionKind.PREFERRED,
    "preferred qualifications": SectionKind.PREFERRED,
    "preferred skills": SectionKind.PREFERRED,
    "nice to have": SectionKind.PREFERRED,
    "nice to haves": SectionKind.PREFERRED,
    "bonus": SectionKind.PREFERRED,
    "bonus points": SectionKind.PREFERRED,
    "bonus points if you have": SectionKind.PREFERRED,
    "pluses": SectionKind.PREFERRED,
    "it s a plus if you have": SectionKind.PREFERRED,
    "even better if you have": SectionKind.PREFERRED,
    "extra credit": SectionKind.PREFERRED,
    "desired qualifications": SectionKind.PREFERRED,
    "desired skills": SectionKind.PREFERRED,
    "additional qualifications": SectionKind.PREFERRED,
    # Other: these end a requirements section.
    "what you ll do": SectionKind.OTHER,
    "what you will do": SectionKind.OTHER,
    "what you ll work on": SectionKind.OTHER,
    "responsibilities": SectionKind.OTHER,
    "key responsibilities": SectionKind.OTHER,
    "your responsibilities": SectionKind.OTHER,
    "the role": SectionKind.OTHER,
    "about the role": SectionKind.OTHER,
    "about the team": SectionKind.OTHER,
    "about us": SectionKind.OTHER,
    "who we are": SectionKind.OTHER,
    "why join us": SectionKind.OTHER,
    "what we offer": SectionKind.OTHER,
    "benefits": SectionKind.OTHER,
    "perks": SectionKind.OTHER,
    "perks and benefits": SectionKind.OTHER,
    "benefits and perks": SectionKind.OTHER,
    "compensation": SectionKind.OTHER,
    "compensation and benefits": SectionKind.OTHER,
    "salary": SectionKind.OTHER,
    "location": SectionKind.OTHER,
    "how to apply": SectionKind.OTHER,
    "equal opportunity": SectionKind.OTHER,
}

#: Word rules for headings not on the phrase list: a short line made only of
#: these words, with at least one anchor, is a heading ("Skills & Experience",
#: "Preferred Experience"). A line naming anything else ("Kafka preferred",
#: "Python experience") is content.
_HEADING_FILLER = frozenset(
    {"and", "the", "our", "your", "key", "technical", "core", "minimum", "basic", "required"}
)
_REQUIRED_ANCHORS = frozenset(
    {"requirements", "requirement", "qualifications", "qualification", "skills", "experience"}
)
_PREFERRED_ANCHORS = frozenset({"preferred", "bonus", "desired", "desirable", "optional", "plus"})

#: Phrases that mark one line or parenthesis as preferred, wherever it is.
_PREFERENCE_MARKERS: tuple[str, ...] = (
    "a plus",
    "nice to have",
    "preferred",
    "bonus",
    "ideally",
    "desirable",
    "not required",
)

#: Longest line still read as a heading, in folded tokens.
_MAX_HEADING_TOKENS = 8
#: "Heading: content" at the start of a line.
_INLINE_HEADING = re.compile(r"^\s*([^:\n]{1,60}?)\s*:\s*(\S.*)$")
_PARENTHESIS = re.compile(r"\(([^()]*)\)")


def classify_heading(line: str) -> SectionKind | None:
    """The kind of section a heading line starts, or `None` if it is not a heading."""
    if line.rstrip().endswith((".", ";", ",")):
        return None
    folded = fold_text(line)
    tokens = folded.split()
    if not tokens or len(tokens) > _MAX_HEADING_TOKENS:
        return None
    if folded in _HEADING_PHRASES:
        return _HEADING_PHRASES[folded]
    words = set(tokens)
    if not words <= _HEADING_FILLER | _REQUIRED_ANCHORS | _PREFERRED_ANCHORS:
        return None
    if words & _PREFERRED_ANCHORS:
        return SectionKind.PREFERRED
    if words & _REQUIRED_ANCHORS:
        return SectionKind.REQUIRED
    return None


@dataclass(frozen=True)
class Section:
    """A run of posting lines under one kind of heading."""

    kind: SectionKind
    lines: tuple[str, ...]


def split_sections(sections: Sequence[tuple[str | None, str]]) -> list[Section]:
    """Split titled text blocks into sections by the headings inside them.

    Each block is `(heading, text)`. A block's own heading is taken as given:
    one that `classify_heading` does not recognise starts an OTHER section,
    since a board said it was a heading. A block without one carries on from
    whatever came before, and text before any heading is OTHER.
    """
    result: list[Section] = []
    kind = SectionKind.OTHER
    lines: list[str] = []

    def flush() -> None:
        if lines:
            result.append(Section(kind, tuple(lines)))
            lines.clear()

    for heading, text in sections:
        if heading is not None and heading.strip():
            flush()
            kind = classify_heading(heading) or SectionKind.OTHER
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            heading_kind = classify_heading(line)
            if heading_kind is not None:
                flush()
                kind = heading_kind
                continue
            inline = _INLINE_HEADING.match(line)
            if inline and (inline_kind := classify_heading(inline.group(1))) is not None:
                flush()
                kind = inline_kind
                line = inline.group(2)
            lines.append(line)
    flush()
    return result


def _first_position(folded: str, phrases: Sequence[str]) -> int | None:
    padded = f" {folded} "
    found = [padded.find(f" {phrase} ") for phrase in phrases if phrase]
    hits = [index for index in found if index >= 0]
    return min(hits) if hits else None


def _skills_in(segment: str, context: str) -> list[tuple[int, Skill]]:
    """Vocabulary skills a folded segment names, with where they start.

    A contextual alias ("go") counts only when the folded `context` -- the
    whole line -- also names another language outright.
    """
    found: list[tuple[int, Skill]] = []
    for skill in SKILLS:
        position = _first_position(segment, skill_phrases(skill, contextual=False))
        if (
            position is None
            and skill.contextual_aliases
            and _names_another_language(skill, context)
        ):
            position = _first_position(segment, skill_phrases(skill))
        if position is not None:
            found.append((position, skill))
    found.sort(key=lambda hit: hit[0])
    return found


def _names_another_language(skill: Skill, folded_line: str) -> bool:
    return any(
        other is not skill
        and other.category is SkillCategory.LANGUAGE
        and _first_position(folded_line, skill_phrases(other, contextual=False)) is not None
        for other in SKILLS
    )


def skills_named_in(text: str) -> list[Skill]:
    """The vocabulary skills `text` names, in the order it first names them.

    Read line by line with the same rules as requirement extraction: a
    contextual alias ("go") counts only on a line that names another language
    outright. What a project's stack is read with, so a project and a posting
    agree on what a skill is called.
    """
    first: dict[str, tuple[tuple[int, int], Skill]] = {}
    for number, line in enumerate(text.splitlines()):
        folded = fold_text(line)
        if not folded:
            continue
        for position, skill in _skills_in(folded, folded):
            first.setdefault(skill.name, ((number, position), skill))
    return [skill for _, skill in sorted(first.values(), key=lambda item: item[0])]


def _has_marker(folded: str) -> bool:
    padded = f" {folded} "
    return any(f" {marker} " in padded for marker in _PREFERENCE_MARKERS)


def _line_requirements(line: str, section: SectionKind) -> list[tuple[Skill, RequirementLevel]]:
    """The skills one line names, each with the level the line gives it."""
    context = fold_text(line)
    outside = fold_text(_PARENTHESIS.sub(" ", line))
    outside_preferred = section is SectionKind.PREFERRED or _has_marker(outside)

    hits: list[tuple[int, Skill, RequirementLevel]] = []
    for position, skill in _skills_in(outside, context):
        level = RequirementLevel.PREFERRED if outside_preferred else RequirementLevel.REQUIRED
        hits.append((position, skill, level))
    # Parentheses come after the text around them, in the order written.
    offset = len(outside) + 1
    for group in _PARENTHESIS.findall(line):
        folded = fold_text(group)
        preferred = outside_preferred or _has_marker(folded)
        level = RequirementLevel.PREFERRED if preferred else RequirementLevel.REQUIRED
        hits.extend(
            (offset + position, skill, level) for position, skill in _skills_in(folded, context)
        )
        offset += len(folded) + 1
    hits.sort(key=lambda hit: hit[0])
    return [(skill, level) for _, skill, level in hits]


def extract_requirements(
    description: str, sections: Sequence[tuple[str | None, str]] | None = None
) -> tuple[PostingRequirement, ...]:
    """The vocabulary skills a posting asks for, in the order it first names them.

    `sections`, when a board provides them, are `(heading, text)` blocks in
    page order and are read instead of `description`. A skill named as both
    required and preferred is required.
    """
    blocks = list(sections) if sections else [(None, description)]
    parsed = split_sections(blocks)
    has_requirements = any(section.kind is SectionKind.REQUIRED for section in parsed)

    levels: dict[str, RequirementLevel] = {}
    for section in parsed:
        kind = section.kind
        if kind is SectionKind.OTHER:
            if has_requirements:
                continue
            # No requirements section: the whole posting is the requirements.
            kind = SectionKind.REQUIRED
        for line in section.lines:
            for skill, level in _line_requirements(line, kind):
                if levels.get(skill.name) is not RequirementLevel.REQUIRED:
                    levels[skill.name] = level
    return tuple(PostingRequirement(skill=name, level=level) for name, level in levels.items())


class RequirementExtractor(Protocol):
    """Reads the requirements out of a posting's text."""

    #: Recorded on every posting this extractor read.
    version: str

    def extract(
        self, description: str, sections: Sequence[tuple[str | None, str]] | None = None
    ) -> tuple[PostingRequirement, ...]:
        """The posting's requirements; vocabulary names only."""
        ...


class VocabularyRequirementExtractor:
    """`RequirementExtractor` over the fixed rules and vocabulary in this module."""

    version = EXTRACTOR_VERSION

    def extract(
        self, description: str, sections: Sequence[tuple[str | None, str]] | None = None
    ) -> tuple[PostingRequirement, ...]:
        """See `extract_requirements`."""
        return extract_requirements(description, sections)


__all__ = [
    "RULES_VERSION",
    "EXTRACTOR_VERSION",
    "SectionKind",
    "Section",
    "classify_heading",
    "split_sections",
    "extract_requirements",
    "skills_named_in",
    "RequirementExtractor",
    "VocabularyRequirementExtractor",
]
