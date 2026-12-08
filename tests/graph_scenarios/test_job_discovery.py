"""Scenario tests for the discovery half of the Job Search subgraph.

Providers are real `JobProvider` adapters reached through the policy gateway,
and postings land in a real `job_postings` table, so what is asserted here is
the row count a deployment would actually see.
"""

from uuid import uuid4

from personalos.domain.job_search import posting_identity_key
from personalos.policy import Decision
from personalos.providers import FakeJobProvider
from tests.fixtures import job_provider_contract as recorded
from tests.fixtures import job_search_fakes as fakes
from tests.fixtures.job_discovery import (
    build_discovery_graph,
    posting_payload,
    session_factory,
    stored_postings,
)


async def discover(graph):
    """Run a discovery-only search on a fresh thread."""
    return await graph.ainvoke(
        {"user_id": str(fakes.USER_ID), "prepare_application": False},
        config={"configurable": {"thread_id": f"t-{uuid4()}"}},
    )


def two_boards_one_posting() -> list[FakeJobProvider]:
    """The same opening on two boards, each with its own id and formatting."""
    return [
        FakeJobProvider("board_a", [posting_payload(id="a-17")]),
        FakeJobProvider(
            "board_b",
            [
                posting_payload(
                    id="b-90210",
                    company="ACME, Inc.",
                    title="Senior  Backend Engineer",
                    description="We need Python and Postgres experience.\n",
                    url="https://board-b.test/jobs/90210",
                )
            ],
        ),
    ]


async def test_same_posting_from_two_adapters_collapses_into_one_row(tmp_path):
    """The acceptance criterion: two adapters, one opening, one `job_postings` row."""
    factory = session_factory(tmp_path)
    adapters = two_boards_one_posting()
    graph, _, _ = build_discovery_graph(adapters, factory)

    final = await discover(graph)

    assert [len(adapter.search_calls) for adapter in adapters] == [1, 1]
    assert len(final["raw_postings"]) == 2
    assert len(final["normalized_postings"]) == 2
    assert len(final["deduplicated_postings"]) == 1
    assert len(final["duplicate_dedupe_keys"]) == 1

    rows = stored_postings(factory)
    assert len(rows) == 1
    # First provider to return it keeps the attribution, and the row is keyed
    # by that posting's identity: provider, board and id.
    assert rows[0].source == "board_a"
    assert rows[0].source_job_id == "a-17"
    assert rows[0].dedupe_key == posting_identity_key("board_a", None, "a-17")
    assert len(rows[0].description_hash) == 64
    assert final["persisted_postings"] == [
        {
            "job_posting_id": str(rows[0].id),
            "dedupe_key": rows[0].dedupe_key,
            "created": True,
            "changed": False,
            "content_version": 1,
            "reopened": False,
        }
    ]


async def test_repeating_a_search_does_not_add_rows(tmp_path):
    """A second run of the same search resolves to the rows the first created."""
    factory = session_factory(tmp_path)
    graph, _, _ = build_discovery_graph(two_boards_one_posting(), factory)

    first = await discover(graph)
    second = await discover(graph)

    assert len(stored_postings(factory)) == 1
    assert second["persisted_postings"] == [{**first["persisted_postings"][0], "created": False}]


async def test_a_posting_seen_first_on_another_board_in_a_later_run_is_linked_not_merged(tmp_path):
    """Across runs, the same role on another board is its own row, linked as a cross-post.

    Each board's posting has its own id and lifecycle (one may close while
    the other stays up), so the catalog keeps both and links them by
    `cross_post_key` rather than merging them.
    """
    factory = session_factory(tmp_path)
    board_a, board_b = two_boards_one_posting()

    graph_a, _, _ = build_discovery_graph([board_a], factory)
    await discover(graph_a)
    graph_b, _, _ = build_discovery_graph([board_b], factory)
    later = await discover(graph_b)

    rows = stored_postings(factory)
    assert [row.source for row in rows] == ["board_a", "board_b"]
    assert later["persisted_postings"][0]["created"] is True
    assert rows[0].cross_post_key == rows[1].cross_post_key


async def test_distinct_postings_are_kept_apart(tmp_path):
    """Dedupe collapses the same opening, not merely the same employer."""
    factory = session_factory(tmp_path)
    adapters = [
        FakeJobProvider(
            "board_a",
            [
                posting_payload(id="a-1"),
                posting_payload(id="a-2", title="Staff Data Engineer"),
                posting_payload(id="a-3", description="A different python team entirely."),
            ],
        )
    ]
    graph, _, _ = build_discovery_graph(adapters, factory)

    await discover(graph)

    assert len(stored_postings(factory)) == 3


async def test_a_filtered_out_posting_is_still_recorded(tmp_path):
    """Recording precedes `hard_filter`, so a rejected posting is not rediscovered."""
    factory = session_factory(tmp_path)
    adapters = [FakeJobProvider("board_a", [posting_payload(company="Stealth Co")])]
    graph, _, _ = build_discovery_graph(adapters, factory)

    final = await discover(graph)

    assert final["filtered_postings"] == []
    assert [row.company for row in stored_postings(factory)] == ["Stealth Co"]


async def test_every_provider_call_is_an_allowed_read_external_decision(tmp_path):
    """Discovery reaches providers only as recorded, non-mutating policy decisions."""
    factory = session_factory(tmp_path)
    graph, _, decisions = build_discovery_graph(two_boards_one_posting(), factory)

    await discover(graph)

    assert [intent.tool_ref for intent, _ in decisions] == ["job_providers.search"] * 2
    assert [intent.arguments["provider"] for intent, _ in decisions] == ["board_a", "board_b"]
    assert all(not intent.mutating for intent, _ in decisions)
    assert all(decision.decision is Decision.ALLOW for _, decision in decisions)


async def test_one_provider_failing_does_not_lose_the_others(tmp_path):
    """A dead board is a recorded failure; the rest of the search still lands."""

    class DownProvider(FakeJobProvider):
        async def search(self, profile):
            raise RuntimeError("upstream 503")

    factory = session_factory(tmp_path)
    adapters = [DownProvider("deadboard"), FakeJobProvider("board_a", [posting_payload()])]
    graph, _, _ = build_discovery_graph(adapters, factory)

    final = await discover(graph)

    assert [failure["provider"] for failure in final["provider_failures"]] == ["deadboard"]
    assert len(stored_postings(factory)) == 1


# --- Real adapters, recorded responses ---------------------------------------


def real_boards():
    """Greenhouse, Lever, Ashby and Workday over their recorded responses.

    Each lists Acme's Senior Backend Engineer opening in its own markup, with
    its own id and URL; Lever names the employer "Acme, Inc.".
    """
    return [recorded.build(name).provider for name in recorded.PROVIDERS]


async def test_the_same_posting_on_greenhouse_lever_ashby_and_workday_is_one_row(tmp_path):
    """The acceptance criterion, with the real adapters' normalization in the loop."""
    factory = session_factory(tmp_path)
    graph, _, decisions = build_discovery_graph(real_boards(), factory)

    final = await discover(graph)

    assert [intent.arguments["provider"] for intent, _ in decisions] == list(recorded.PROVIDERS)
    shared = [p for p in final["normalized_postings"] if p["title"] == "Senior Backend Engineer"]
    assert [p["source"] for p in shared] == list(recorded.PROVIDERS)

    rows = stored_postings(factory)
    (row,) = [r for r in rows if r.title == "Senior Backend Engineer"]
    # The first provider to return it keeps the attribution.
    assert (row.source, row.source_job_id) == ("greenhouse", "acme:4012345")
    assert row.dedupe_key == posting_identity_key("greenhouse", "acme", "acme:4012345")
    # One row per distinct opening within a run, however many boards listed it.
    assert len(final["raw_postings"]) > len(final["deduplicated_postings"]) == len(rows)
    assert len({r.dedupe_key for r in rows}) == len(rows)
    assert {p["dedupe_key"] for p in final["persisted_postings"]} == {r.dedupe_key for r in rows}


async def test_a_board_listing_it_later_is_linked_to_the_existing_row(tmp_path):
    """Each later board's copy is a row of its own, linked to the first by `cross_post_key`.

    The rows already stored are untouched: same keys, same ids.
    """
    factory = session_factory(tmp_path)
    first, *later = real_boards()

    graph, _, _ = build_discovery_graph([first], factory)
    await discover(graph)
    before = {r.dedupe_key: r.id for r in stored_postings(factory)}
    (original,) = [r for r in stored_postings(factory) if r.title == "Senior Backend Engineer"]
    for adapter in later:
        graph, _, _ = build_discovery_graph([adapter], factory)
        await discover(graph)
        copies = [
            r
            for r in stored_postings(factory)
            if r.source == adapter.name and r.title == "Senior Backend Engineer"
        ]
        assert len(copies) == 1, adapter.name
        assert copies[0].id != original.id
        assert copies[0].cross_post_key == original.cross_post_key, adapter.name

    rows = {r.dedupe_key: r.id for r in stored_postings(factory)}
    assert {k: v for k, v in rows.items() if k in before} == before
