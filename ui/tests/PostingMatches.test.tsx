/**
 * The matches tab against a fake API: each match with the evidence it cites
 * and the requirements it is missing, filters sent as query parameters, and
 * pages.
 */
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { createApiClient, type PostingMatch, type PostingMatchPage } from "../src/api/client";
import { PostingMatches } from "../src/components/PostingMatches";
import { parseRoute } from "../src/router";
import { API, TOKEN, fakeApi, json, type Recorded } from "./fixtures";

const PYTHON_CHUNK = "0c000000-0000-4000-8000-0000000000a1";
const BILLING_CHUNK = "0c000000-0000-4000-8000-0000000000a2";

function postingMatch(overrides: Partial<PostingMatch> = {}): PostingMatch {
  return {
    match_id: "0d000000-0000-4000-8000-000000000001",
    job_posting_id: "0e000000-0000-4000-8000-000000000001",
    title: "Backend Engineer",
    company: "Acme",
    source: "greenhouse",
    board: "acme",
    location: "Remote",
    url: "https://boards.example.com/acme/1001",
    score: 0.72,
    recommendation: "APPLY",
    components: { location: 1, level: 1, employment_type: 1, requirement_coverage: 0.67, semantic: 0.46, similarity: 0.8 },
    weights: { location: 0.15, level: 0.1, employment_type: 0.1, requirement_coverage: 0.3, semantic: 0.175, similarity: 0.175 },
    matched_requirements: [
      { requirement: "python", evidence_id: PYTHON_CHUNK, evidence_type: "resume", strength: "partial", rationale: null },
    ],
    missing_requirements: [{ requirement: "kubernetes", severity: "major", note: null }],
    similarity_evidence: [{ evidence_id: BILLING_CHUNK, evidence_type: "resume", similarity: 0.41 }],
    aligned_projects: [],
    risks: [],
    reasons: [],
    evidence: [
      { evidence_id: PYTHON_CHUNK, source_type: "resume", source_ref: "resume.md", excerpt: "Built Python services on PostgreSQL.", retired: false },
      { evidence_id: BILLING_CHUNK, source_type: "resume", source_ref: "resume.md", excerpt: "Designed billing pipelines.", retired: false },
    ],
    state: "open",
    profile_version: 1,
    evidence_version: "abc",
    scorer_version: "hybrid-2+123",
    content_version: 1,
    scored_at: "2026-12-08T09:00:00",
    closed_at: null,
    ...overrides,
  };
}

function page(matches: PostingMatch[], overrides: Partial<PostingMatchPage> = {}): PostingMatchPage {
  return { matches, total: matches.length, limit: 25, offset: 0, next_offset: null, ...overrides };
}

function renderMatches(fetch: (request: Request) => Promise<Response>) {
  const client = createApiClient({ baseUrl: API, token: TOKEN, fetch });
  return render(<PostingMatches client={client} onUnauthenticated={() => {}} />);
}

const listings = (requests: Recorded[]) =>
  requests.filter((r) => r.method === "GET" && r.url === "/v1/postings/matches");

describe("the matches tab", () => {
  it("is routed at #/matches", () => {
    expect(parseRoute("#/matches")).toEqual({ name: "matches" });
  });

  it("lists each match with the evidence it cites and what it is missing", async () => {
    const api = fakeApi({ "GET /v1/postings/matches": () => json(page([postingMatch()])) });
    renderMatches(api.fetch);

    const card = await screen.findByTestId("match-card");
    expect(card).toHaveTextContent("APPLY");
    expect(card).toHaveTextContent("Backend Engineer");
    expect(within(card).getByTestId("match-score")).toHaveTextContent("72%");

    const covered = within(card).getByTestId("match-covered");
    expect(covered).toHaveTextContent("python");
    expect(covered).toHaveTextContent("Built Python services on PostgreSQL.");
    expect(covered.querySelector(`[data-evidence-id="${PYTHON_CHUNK}"]`)).not.toBeNull();

    expect(within(card).getByTestId("match-missing")).toHaveTextContent("kubernetes");
    const similar = within(card).getByTestId("match-similarity");
    expect(similar).toHaveTextContent("Designed billing pipelines.");
    expect(similar).toHaveTextContent("0.41");
  });

  it("asks for open APPLY and MAYBE matches first, and sends the filters it is given", async () => {
    const api = fakeApi({ "GET /v1/postings/matches": () => json(page([])) });
    renderMatches(api.fetch);
    await screen.findByText(/No matches yet/);

    const first = new URLSearchParams(listings(api.requests)[0]!.search);
    expect(first.getAll("recommendation")).toEqual(["APPLY", "MAYBE"]);
    expect(first.get("state")).toBe("open");

    const user = userEvent.setup();
    await user.click(screen.getByLabelText("MAYBE"));
    await user.type(screen.getByLabelText("Company"), "Acme");
    await user.type(screen.getByLabelText("Board"), "acme");
    await user.selectOptions(screen.getByLabelText("State"), "closed");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));

    await screen.findByText(/No matches yet/);
    const last = new URLSearchParams(listings(api.requests).at(-1)!.search);
    expect(last.getAll("recommendation")).toEqual(["APPLY"]);
    expect(last.get("company")).toBe("Acme");
    expect(last.get("board")).toBe("acme");
    expect(last.get("state")).toBe("closed");
  });

  it("pages through the matches", async () => {
    const api = fakeApi({
      "GET /v1/postings/matches": (_body, request) => {
        const offset = Number(new URL(request.url).searchParams.get("offset") ?? 0);
        return json(
          offset === 0
            ? page([postingMatch()], { total: 2, limit: 1, next_offset: 1 })
            : page([postingMatch({ match_id: "0d000000-0000-4000-8000-000000000002", company: "Globex" })], {
                total: 2,
                limit: 1,
                offset: 1,
              }),
        );
      },
    });
    renderMatches(api.fetch);
    expect(await screen.findByTestId("matches-range")).toHaveTextContent("1–1 of 2");

    await userEvent.setup().click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText("Globex")).toBeInTheDocument();
    expect(screen.getByTestId("matches-range")).toHaveTextContent("2–2 of 2");
  });
});
