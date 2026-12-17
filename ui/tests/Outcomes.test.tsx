/**
 * The outcomes tab against a fake API: rates always beside their counts,
 * "not enough data" instead of a percentage below the minimum sample, each
 * recommendation's timeline, and outcomes recorded by hand.
 */
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import {
  createApiClient,
  type GroupSummary,
  type OutcomeSummary,
  type RecommendationTimeline,
  type TimelinePage,
} from "../src/api/client";
import { Outcomes } from "../src/components/Outcomes";
import { parseRoute } from "../src/router";
import { API, TOKEN, fakeApi, json } from "./fixtures";

const REC_ID = "0f000000-0000-4000-8000-000000000001";

function group(name: string, overrides: Partial<GroupSummary> = {}): GroupSummary {
  return {
    group: name,
    recommendations: 8,
    decisions: { accepted: 6 },
    submitted: 6,
    responded: 3,
    interviewed: 2,
    response_rate: {
      count: 3,
      total: 6,
      value: 0.5,
      low: 0.19,
      high: 0.81,
      enough_data: true,
      label: "3/6 = 50% (95% CI 19%-81%)",
    },
    interview_rate: {
      count: 2,
      total: 6,
      value: 0.33,
      low: 0.1,
      high: 0.7,
      enough_data: true,
      label: "2/6 = 33% (95% CI 10%-70%)",
    },
    median_days_to_first_response: 3,
    responses_timed: 3,
    ...overrides,
  };
}

const thin = group("MAYBE", {
  recommendations: 4,
  submitted: 3,
  responded: 2,
  interviewed: 0,
  response_rate: { count: 2, total: 3, value: null, low: null, high: null, enough_data: false, label: "2/3 (not enough data)" },
  interview_rate: { count: 0, total: 3, value: null, low: null, high: null, enough_data: false, label: "0/3 (not enough data)" },
});

function summary(overrides: Partial<OutcomeSummary> = {}): OutcomeSummary {
  return {
    generated_at: "2026-12-17T09:00:00",
    min_sample_size: 5,
    total: group("all"),
    by_band: [group("APPLY"), thin],
    by_kind: [],
    by_board: [],
    by_score_band: [],
    by_component: [],
    hints: [],
    ...overrides,
  };
}

function timeline(overrides: Partial<RecommendationTimeline> = {}): RecommendationTimeline {
  return {
    recommendation: {
      recommendation_id: REC_ID,
      kind: "apply",
      band: "APPLY",
      score: 0.82,
      score_band: "0.8-1.0",
      components: { skills: 0.9 },
      reasoning_summary: "APPLY at 0.82; 4 requirement(s) covered, 1 missing",
      evidence_ids: ["chunk-1"],
      missing_requirements: ["Kubernetes"],
      scorer_version: "hybrid-3+abc",
      profile_version: 2,
      evidence_version: "ev",
      company: "Acme",
      board: "acme",
      created_at: "2026-12-01T09:00:00",
    },
    status: "open",
    decisions: [],
    outcomes: [],
    superseded_by: null,
    ...overrides,
  };
}

function page(timelines: RecommendationTimeline[]): TimelinePage {
  return { timelines, total: timelines.length, limit: 20, offset: 0, next_offset: null };
}

function renderOutcomes(fetch: (request: Request) => Promise<Response>) {
  const client = createApiClient({ baseUrl: API, token: TOKEN, fetch });
  return render(<Outcomes client={client} onUnauthenticated={() => {}} />);
}

describe("the outcomes tab", () => {
  it("is routed at #/outcomes", () => {
    expect(parseRoute("#/outcomes")).toEqual({ name: "outcomes" });
  });

  it("shows every rate with its count, and no percentage below the minimum sample", async () => {
    const api = fakeApi({
      "GET /v1/outcomes/summary": () => json(summary()),
      "GET /v1/outcomes/recommendations": () => json(page([timeline()])),
    });
    renderOutcomes(api.fetch);

    const table = await screen.findByRole("table", { name: "By recommendation band" });
    const apply = within(table).getByRole("row", { name: /APPLY/ });
    expect(apply).toHaveTextContent("3/6 = 50% (95% CI 19%-81%)");
    const maybe = within(table).getByRole("row", { name: /MAYBE/ });
    expect(maybe).toHaveTextContent("2/3 (not enough data)");
    expect(maybe).not.toHaveTextContent("67%");
  });

  it("shows each recommendation's timeline and records an outcome by hand", async () => {
    let recorded: unknown = null;
    const api = fakeApi({
      "GET /v1/outcomes/summary": () => json(summary()),
      "GET /v1/outcomes/recommendations": () =>
        json(
          page([
            timeline({
              status: "completed",
              decisions: [
                {
                  decision_id: "0f000000-0000-4000-8000-0000000000d1",
                  decision: "accepted",
                  executed: true,
                  decided_at: "2026-12-01T10:00:00",
                },
              ],
              outcomes: [
                {
                  outcome_id: "0f000000-0000-4000-8000-0000000000e1",
                  outcome: "application_submitted",
                  source: "lifecycle",
                  occurred_at: "2026-12-02T09:00:00",
                },
              ],
            }),
          ]),
        ),
      [`POST /v1/outcomes/recommendations/${REC_ID}/outcomes`]: (body) => {
        recorded = body;
        return json(timeline());
      },
    });
    renderOutcomes(api.fetch);

    const card = await screen.findByTestId("timeline-card");
    expect(within(card).getByTestId("timeline-status")).toHaveTextContent("completed");
    const events = within(card).getByTestId("timeline-events");
    expect(events).toHaveTextContent("decision: accepted (ran)");
    expect(events).toHaveTextContent("outcome: application submitted");

    const user = userEvent.setup();
    await user.selectOptions(within(card).getByLabelText("Outcome"), "screen");
    await user.type(within(card).getByLabelText("Note"), "phone screen");
    await user.click(within(card).getByRole("button", { name: "Record outcome" }));

    await screen.findByTestId("timeline-card");
    expect(recorded).toEqual({ outcome: "screen", note: "phone screen" });
  });

  it("offers accept and reject only on an open recommendation", async () => {
    const decisions: unknown[] = [];
    const api = fakeApi({
      "GET /v1/outcomes/summary": () => json(summary()),
      "GET /v1/outcomes/recommendations": () => json(page([timeline()])),
      [`POST /v1/outcomes/recommendations/${REC_ID}/decision`]: (body) => {
        decisions.push(body);
        return json(timeline({ status: "accepted" }));
      },
    });
    renderOutcomes(api.fetch);

    const card = await screen.findByTestId("timeline-card");
    await userEvent.setup().click(within(card).getByRole("button", { name: "Accept" }));

    await screen.findByTestId("timeline-card");
    expect(decisions).toEqual([{ decision: "accepted" }]);
  });

  it("sends the filters it is given", async () => {
    const api = fakeApi({
      "GET /v1/outcomes/summary": () => json(summary()),
      "GET /v1/outcomes/recommendations": () => json(page([])),
    });
    renderOutcomes(api.fetch);
    await screen.findByText(/Nothing recorded yet/);

    const user = userEvent.setup();
    await user.click(screen.getByLabelText("MAYBE"));
    await user.type(screen.getByLabelText("Board or provider"), "greenhouse");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));

    await screen.findByText(/Nothing recorded yet/);
    const last = api.requests.filter((r) => r.url === "/v1/outcomes/summary").at(-1)!;
    const params = new URLSearchParams(last.search);
    expect(params.getAll("band")).toEqual(["MAYBE"]);
    expect(params.get("board")).toBe("greenhouse");
  });
});
