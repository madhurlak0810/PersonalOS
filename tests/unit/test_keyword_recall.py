"""Keyword recall: which board postings a profile's roles and keywords pick up.

`personalos.providers.text.matches` is the filter the Greenhouse, Lever, Ashby
and Workday adapters apply before a posting enters the pipeline, and
`hard_filter` applies the profile's must-haves and exclusions after it.
Both compare whole words through the skills vocabulary's aliases; these are
the false positives and misses plain substring matching had.
"""

import pytest

from personalos.domain.skills import normalize_title, title_matches_role
from personalos.providers.text import matches
from tests.fixtures import job_search_fakes as fakes
from tests.unit.test_job_search_nodes import dumped, graph


def payload(title: str = "Software Engineer", description: str = "") -> dict:
    return {"title": title, "description": description}


def profile(**overrides):
    defaults = {"target_roles": (), "keywords": (), "excluded_keywords": ()}
    return fakes.profile(**{**defaults, **overrides})


# --- False positives --------------------------------------------------------------


@pytest.mark.parametrize(
    ("keyword", "text"),
    [
        ("ml", "Build HTML emails for our marketing team."),
        ("go", "A good engineer with good judgement."),
        ("java", "Our JavaScript frontend."),
        ("sql", "We run PostgreSQL."),
        ("ai", "Maintain the email pipeline."),
    ],
)
def test_a_keyword_does_not_match_inside_another_word(keyword, text):
    assert not matches(payload(description=text), profile(keywords=(keyword,)))


@pytest.mark.parametrize(
    ("keyword", "text"),
    [
        ("ml", "Ship ML models to production."),
        ("go", "Write services in Go."),
        ("java", "Java 21 services."),
    ],
)
def test_the_same_keyword_matches_as_a_whole_word(keyword, text):
    assert matches(payload(description=text), profile(keywords=(keyword,)))


# --- Synonyms ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("keyword", "posting"),
    [
        ("SRE", payload("Site Reliability Engineer")),
        ("SRE", payload(description="Join our site reliability team.")),
        ("site reliability", payload("SRE, Infrastructure")),
        ("k8s", payload(description="Operate Kubernetes clusters.")),
        ("postgres", payload(description="PostgreSQL at scale.")),
        ("golang", payload(description="Services in Go and Python.")),
        ("machine learning", payload("ML Engineer")),
    ],
)
def test_a_keyword_matches_its_aliases(keyword, posting):
    assert matches(posting, profile(keywords=(keyword,)))


def test_an_sre_role_matches_a_site_reliability_title():
    assert matches(payload("Site Reliability Engineer II"), profile(target_roles=("SRE",)))


# --- Titles -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "normalized"),
    [
        ("Senior Backend Engineer", "backend engineer"),
        ("Sr. Backend Engineer II", "backend engineer"),
        ("Backend Engineer, Payments", "backend engineer"),
        ("Staff Data Engineer (Contract)", "data engineer"),
        ("Platform Engineer - Remote", "platform engineer"),
        ("Lead Engineer | Billing", "engineer"),
        ("Staff", "staff"),
    ],
)
def test_titles_are_normalized_to_the_role_they_name(title, normalized):
    assert normalize_title(title) == normalized


@pytest.mark.parametrize(
    "title",
    ["Backend Engineer", "Sr. Backend Engineer III", "Senior Backend Engineer, Payments"],
)
def test_a_target_role_matches_titles_that_differ_only_in_level_or_qualifier(title):
    assert title_matches_role(title, "Senior Backend Engineer")
    assert matches(payload(title), profile(target_roles=("Senior Backend Engineer",)))


def test_a_target_role_does_not_match_a_different_role():
    assert not title_matches_role("Frontend Engineer", "Backend Engineer")
    assert not matches(
        payload("Frontend Engineer", "React and CSS."), profile(target_roles=("Backend Engineer",))
    )


def test_a_profile_without_roles_or_keywords_matches_everything():
    assert matches(payload("Anything"), profile())


# --- Excluded keywords ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Active TS/SCI clearance required.",
        "This role is ON-SITE ONLY in Austin.",
    ],
)
def test_an_excluded_keyword_drops_a_posting_at_recall(text):
    excluded = profile(
        keywords=("python",), excluded_keywords=("clearance required", "on-site only")
    )

    assert matches(payload(description=f"Python services. {text}"), profile(keywords=("python",)))
    assert not matches(payload(description=f"Python services. {text}"), excluded)


def test_an_excluded_keyword_ignores_punctuation_but_not_word_boundaries():
    excluded = profile(excluded_keywords=("on-site only",))

    assert not matches(payload(description="Work is on site only."), excluded)
    assert matches(payload(description="Remote, with on-site onlyness optional."), excluded)


def test_an_excluded_keyword_drops_a_posting_at_the_hard_filter():
    """Providers without a recall filter (aggregators, fakes) are caught after normalization."""
    subgraph, _ = graph()
    state = {
        "search_profile": fakes.profile(excluded_keywords=("clearance required",)).model_dump(
            mode="json"
        )
    }
    kept = fakes.posting(company="Acme")
    dropped = fakes.posting(
        company="Initrode", description="Python and Postgres. Secret clearance required."
    )

    update = subgraph.hard_filter({**state, "deduplicated_postings": dumped(kept, dropped)})

    assert [p["company"] for p in update["filtered_postings"]] == ["Acme"]
    (rejection,) = update["filter_rejections"]
    assert rejection["company"] == "Initrode"
    assert "excluded keyword(s): clearance required" in rejection["reason"]


# --- Must-have skills ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("must_have", "description", "kept"),
    [
        ("ml", "Build HTML templates.", False),
        ("go", "Good communication.", False),
        ("go", "Services in Go and Python.", True),
        ("postgres", "PostgreSQL in production.", True),
        ("kubernetes", "Run our k8s fleet.", True),
    ],
)
def test_must_have_skills_match_whole_words_through_aliases(must_have, description, kept):
    subgraph, _ = graph()
    state = {"search_profile": fakes.profile(must_have_skills=(must_have,)).model_dump(mode="json")}
    posting = fakes.posting(description=description, skills=())

    update = subgraph.hard_filter({**state, "deduplicated_postings": dumped(posting)})

    assert bool(update["filtered_postings"]) is kept
