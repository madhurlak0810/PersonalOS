"""The skills vocabulary, its aliases, and the phrase matching built on it.

One table serves three readers, so they can never disagree about what a term
means:

- **Requirement extraction** (`personalos.domain.requirements`) reports which
  vocabulary skills a posting asks for. It can only ever emit a canonical name
  from this table -- never text copied out of the posting.
- **Recall** (`personalos.providers.text.matches`) and the hard filter compare
  the candidate's roles, keywords and must-have skills against posting text,
  expanding each term through the same aliases (`k8s` finds `Kubernetes`,
  `SRE` finds `site reliability`).
- **Coverage** (`personalos.retrieval.job_matching`) looks for each
  requirement in the candidate's evidence, again through the aliases, so a
  posting asking for `postgresql` is covered by a resume that says `Postgres`.

All matching is on whole tokens of `fold_text` output, so `ml` never matches
inside `html` and `go` never matches inside `good`.

**Versioning.** `VOCABULARY_VERSION` changes whenever an entry is added,
removed or re-aliased. Extracted requirements are stamped with the extractor
version that includes it (see `personalos.domain.requirements`), so a posting
normalized under an older table can be found and re-scored.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

#: Bump on any change to `SKILLS` below.
VOCABULARY_VERSION = "2026.12.1"


class SkillCategory(str, Enum):
    """What kind of thing a vocabulary skill is."""

    LANGUAGE = "language"
    FRAMEWORK = "framework"
    CLOUD = "cloud"
    DATA_STORE = "data_store"
    INFRASTRUCTURE = "infrastructure"
    PRACTICE = "practice"


@dataclass(frozen=True)
class Skill:
    """One vocabulary entry.

    `aliases` always identify the skill. `contextual_aliases` are words with an
    everyday meaning too ("go"), and extraction only credits them on a line
    that also names another programming language ("Python or Go"); recall and
    coverage, which compare against a term the candidate chose, use them
    freely.
    """

    name: str
    category: SkillCategory
    aliases: tuple[str, ...] = ()
    contextual_aliases: tuple[str, ...] = ()


_L, _F, _C, _D, _I, _P = (
    SkillCategory.LANGUAGE,
    SkillCategory.FRAMEWORK,
    SkillCategory.CLOUD,
    SkillCategory.DATA_STORE,
    SkillCategory.INFRASTRUCTURE,
    SkillCategory.PRACTICE,
)

#: The vocabulary. `name` is the canonical form stored on a posting; aliases
#: are written as they appear in postings and folded with `fold_text`.
SKILLS: tuple[Skill, ...] = (
    # --- Languages
    Skill("python", _L, ("python3",)),
    Skill("go", _L, ("golang", "go lang"), contextual_aliases=("go",)),
    Skill("java", _L),
    Skill("javascript", _L, ("ecmascript",)),
    Skill("typescript", _L),
    Skill("ruby", _L),
    Skill("rust", _L),
    Skill("scala", _L),
    Skill("kotlin", _L),
    Skill("swift", _L, contextual_aliases=("swift",)),
    Skill("c++", _L, ("cpp",)),
    Skill("c#", _L, ("csharp",)),
    Skill("php", _L),
    Skill("elixir", _L),
    Skill("sql", _L),
    Skill("bash", _L, ("shell scripting",)),
    # --- Frameworks and libraries
    Skill("django", _F),
    Skill("flask", _F),
    Skill("fastapi", _F),
    Skill("react", _F, ("reactjs", "react.js")),
    Skill("angular", _F, ("angularjs",)),
    Skill("vue", _F, ("vuejs", "vue.js")),
    Skill("next.js", _F, ("nextjs",)),
    Skill("node.js", _F, ("nodejs",)),
    Skill("spring boot", _F),
    Skill("ruby on rails", _F, contextual_aliases=("rails",)),
    Skill(".net", _F, ("dotnet", "asp.net")),
    Skill("pytorch", _F),
    Skill("tensorflow", _F),
    Skill("pandas", _F),
    Skill("graphql", _F),
    Skill("grpc", _F),
    # --- Clouds
    Skill("aws", _C, ("amazon web services",)),
    Skill("gcp", _C, ("google cloud", "google cloud platform")),
    Skill("azure", _C, ("microsoft azure",)),
    # --- Data stores and data platforms
    Skill("postgresql", _D, ("postgres", "psql")),
    Skill("mysql", _D),
    Skill("mongodb", _D, ("mongo",)),
    Skill("redis", _D),
    Skill("elasticsearch", _D, ("elastic search",)),
    Skill("dynamodb", _D),
    Skill("cassandra", _D),
    Skill("snowflake", _D),
    Skill("bigquery", _D),
    Skill("redshift", _D),
    Skill("kafka", _D, ("apache kafka",)),
    Skill("spark", _D, ("apache spark", "pyspark")),
    Skill("airflow", _D, ("apache airflow",)),
    Skill("dbt", _D),
    # --- Infrastructure and tooling
    Skill("kubernetes", _I, ("k8s",)),
    Skill("docker", _I),
    Skill("terraform", _I),
    Skill("linux", _I),
    Skill("prometheus", _I),
    Skill("grafana", _I),
    # --- Practices
    Skill("ci/cd", _P, ("cicd", "continuous integration", "continuous delivery")),
    Skill("microservices", _P, ("microservice",)),
    Skill("distributed systems", _P),
    Skill("event-driven architecture", _P, ("event driven", "event-driven systems")),
    Skill("machine learning", _P, ("ml",)),
    Skill("site reliability engineering", _P, ("sre", "site reliability")),
    Skill("devops", _P),
    Skill("observability", _P),
    Skill("infrastructure as code", _P, ("iac",)),
    Skill("test-driven development", _P, ("tdd",)),
    Skill("data modeling", _P, ("data modelling",)),
    Skill("rest apis", _P, ("rest api", "restful")),
)

#: Spellings whose symbols carry the meaning, rewritten to a word before
#: folding (folding keeps only word characters, so "c++" and "c#" would both
#: become "c").
_SYMBOL_SPELLINGS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![\w+#])c\+\+(?![\w+#])", re.IGNORECASE), " cplusplus "),
    (re.compile(r"(?<![\w+#])c#(?![\w+#])", re.IGNORECASE), " csharp "),
    (re.compile(r"(?<![\w.])(?:asp)?\.net\b", re.IGNORECASE), " dotnet "),
)


def fold_text(text: str) -> str:
    """Fold text to the token form all matching here works on.

    NFKC-normalized, case-folded, symbol spellings ("C++", ".NET") rewritten
    to words, and every run of non-word characters collapsed to one space.
    The same fold as `personalos.domain.job_search.canonical_text`, plus the
    symbol rewrites.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    for pattern, word in _SYMBOL_SPELLINGS:
        folded = pattern.sub(word, folded)
    return " ".join(re.findall(r"\w+", folded))


def contains_phrase(haystack: str, phrase: str) -> bool:
    """Whole-token containment of one folded phrase in a folded haystack."""
    return bool(phrase) and f" {phrase} " in f" {haystack} "


def _phrase_index() -> dict[str, Skill]:
    index: dict[str, Skill] = {}
    for skill in SKILLS:
        for spelling in (skill.name, *skill.aliases, *skill.contextual_aliases):
            phrase = fold_text(spelling)
            if phrase in index and index[phrase] is not skill:
                raise ValueError(f"vocabulary phrase '{phrase}' names two skills")
            index[phrase] = skill
    return index


#: Folded spelling -> skill, for every name and alias.
_BY_PHRASE: dict[str, Skill] = _phrase_index()
_BY_NAME: dict[str, Skill] = {skill.name: skill for skill in SKILLS}

#: Every canonical skill name, the only values a requirement may carry.
SKILL_NAMES: frozenset[str] = frozenset(_BY_NAME)


def skill_named(name: str) -> Skill | None:
    """The vocabulary entry with this canonical name, or `None`."""
    return _BY_NAME.get(name)


def resolve_skill(term: str) -> Skill | None:
    """The vocabulary skill a term names, by canonical name or alias."""
    return _BY_PHRASE.get(fold_text(term))


def skill_phrases(skill: Skill, *, contextual: bool = True) -> tuple[str, ...]:
    """Every folded spelling of a skill, canonical name first.

    With `contextual=False`, spellings that need context ("go") are left out,
    even when one is also the canonical name.
    """
    phrases = (fold_text(s) for s in (skill.name, *skill.aliases, *skill.contextual_aliases))
    if contextual:
        return tuple(dict.fromkeys(phrases))
    needs_context = {fold_text(alias) for alias in skill.contextual_aliases}
    return tuple(dict.fromkeys(p for p in phrases if p not in needs_context))


def term_phrases(term: str) -> tuple[str, ...]:
    """A term's folded form plus, for a vocabulary skill, every alias of it.

    A term outside the vocabulary is just its own folded form.
    """
    phrase = fold_text(term)
    skill = _BY_PHRASE.get(phrase)
    if skill is None:
        return (phrase,) if phrase else ()
    return tuple(dict.fromkeys((phrase, *skill_phrases(skill))))


def mentions(folded_haystack: str, term: str) -> bool:
    """True when a folded haystack names `term` or one of its aliases, as whole tokens."""
    return any(contains_phrase(folded_haystack, phrase) for phrase in term_phrases(term))


def mentions_any(text: str, terms: Iterable[str]) -> list[str]:
    """The terms (as given) that `text` mentions, in order."""
    haystack = fold_text(text)
    return [term for term in terms if term.strip() and mentions(haystack, term)]


# --- Titles --------------------------------------------------------------------

#: Words that state a level rather than a role, dropped from titles and roles
#: before they are compared: "Sr. Backend Engineer II" is a backend engineer.
_LEVEL_WORDS = frozenset(
    {
        "senior",
        "sr",
        "staff",
        "principal",
        "lead",
        "junior",
        "jr",
        "mid",
        "intermediate",
        "entry",
        "level",
        "associate",
        "distinguished",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
        "1",
        "2",
        "3",
        "4",
        "5",
        "l1",
        "l2",
        "l3",
        "l4",
        "l5",
        "l6",
    }
)

#: Where a title's role ends and its qualifiers ("Backend Engineer, Payments",
#: "SRE - Remote", "Data Engineer (Contract)") begin.
_TITLE_QUALIFIER = re.compile(r"\s*(?:,|\(|\||\s[-–—]\s).*$", re.DOTALL)


def normalize_title(title: str) -> str:
    """A title or target role reduced to the role it names, folded.

    Qualifiers after a comma, dash, bar or parenthesis are cut, then level
    words dropped. A title that is nothing but level words keeps them, so
    "Staff" still compares as something.
    """
    role = _TITLE_QUALIFIER.sub("", title) or title
    tokens = fold_text(role).split()
    kept = [token for token in tokens if token not in _LEVEL_WORDS]
    return " ".join(kept or tokens)


def title_matches_role(title: str, role: str) -> bool:
    """True when a posting title names the target role, levels and aliases aside."""
    normalized_title = normalize_title(title)
    normalized_role = normalize_title(role)
    if not normalized_role:
        return False
    return any(
        contains_phrase(normalized_title, phrase) for phrase in term_phrases(normalized_role)
    )


__all__ = [
    "VOCABULARY_VERSION",
    "SkillCategory",
    "Skill",
    "SKILLS",
    "SKILL_NAMES",
    "fold_text",
    "contains_phrase",
    "skill_named",
    "resolve_skill",
    "skill_phrases",
    "term_phrases",
    "mentions",
    "mentions_any",
    "normalize_title",
    "title_matches_role",
]
