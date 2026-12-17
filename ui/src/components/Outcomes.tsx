/**
 * Outcomes: the recommendation ledger. `GET /v1/outcomes/summary` and
 * `GET /v1/outcomes/recommendations`.
 *
 * The summary is a table per grouping (band, kind, board, score band, score
 * component). Every rate is printed with its count -- "3/6 = 50% (95% CI
 * 19%-81%)" -- and below the minimum sample size it says "not enough data"
 * instead of a percentage, so two of three is never read as 67%.
 *
 * Below it, each recommendation's timeline: what was recommended and why,
 * what was decided, and what happened. An outcome that happened off-system (a
 * phone screen, a referral's answer) can be recorded here, and an open
 * recommendation accepted or rejected. Accepting runs nothing: a
 * recommendation reads as completed only once its action actually ran or the
 * application went in. Nothing on this page changes scoring.
 */
import { useCallback, useEffect, useState, type FormEvent } from "react";

import {
  ApiError,
  MANUAL_OUTCOMES,
  NetworkError,
  RECOMMENDATIONS,
  type ApiClient,
  type GroupSummary,
  type OutcomeKind,
  type OutcomeQueryParams,
  type OutcomeSummary,
  type Recommendation,
  type RecommendationTimeline,
  type TimelinePage,
} from "../api/client";
import { dateInputToApi, formatDateTime, formatScore } from "../format";

interface Props {
  client: ApiClient;
  onUnauthenticated: () => void;
  pageSize?: number;
}

type Load =
  | { kind: "loading" }
  | { kind: "loaded"; summary: OutcomeSummary; page: TimelinePage }
  | { kind: "error"; message: string };

interface Filters {
  bands: Recommendation[];
  board: string;
  company: string;
  since: string;
}

const NO_FILTERS: Filters = { bands: [], board: "", company: "", since: "" };

function toQuery(filters: Filters): OutcomeQueryParams {
  return {
    bands: filters.bands,
    board: filters.board.trim() || undefined,
    company: filters.company.trim() || undefined,
    since: dateInputToApi(filters.since, "start"),
  };
}

function describeError(error: unknown): string {
  return error instanceof NetworkError
    ? "Could not reach the PersonalOS API. Is `python -m personalos.cli api` running?"
    : error instanceof Error
      ? error.message
      : String(error);
}

export function Outcomes({ client, onUnauthenticated, pageSize = 20 }: Props) {
  const [draft, setDraft] = useState<Filters>(NO_FILTERS);
  const [filters, setFilters] = useState<Filters>(NO_FILTERS);
  const [offset, setOffset] = useState(0);
  const [load, setLoad] = useState<Load>({ kind: "loading" });

  const refresh = useCallback(async () => {
    try {
      const query = toQuery(filters);
      const [summary, page] = await Promise.all([
        client.outcomeSummary(query),
        client.listRecommendations({ ...query, offset, limit: pageSize }),
      ]);
      setLoad({ kind: "loaded", summary, page });
    } catch (error) {
      if (error instanceof ApiError && error.isUnauthenticated) {
        onUnauthenticated();
        return;
      }
      setLoad({ kind: "error", message: describeError(error) });
    }
  }, [client, filters, offset, pageSize, onUnauthenticated]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    setFilters(draft);
    setOffset(0);
  };

  const toggle = (value: Recommendation) =>
    setDraft((prev) => ({
      ...prev,
      bands: prev.bands.includes(value)
        ? prev.bands.filter((item) => item !== value)
        : RECOMMENDATIONS.filter((item) => item === value || prev.bands.includes(item)),
    }));

  return (
    <section aria-labelledby="outcomes-title">
      <h2 id="outcomes-title">Outcomes</h2>
      <form className="board-filters" onSubmit={submit} aria-label="Outcome filters">
        <fieldset className="field">
          <legend>Band</legend>
          {RECOMMENDATIONS.map((value) => (
            <label key={value} className="inline">
              <input type="checkbox" checked={draft.bands.includes(value)} onChange={() => toggle(value)} />
              {value}
            </label>
          ))}
        </fieldset>
        <label className="field">
          Board or provider
          <input value={draft.board} onChange={(event) => setDraft({ ...draft, board: event.target.value })} />
        </label>
        <label className="field">
          Company
          <input value={draft.company} onChange={(event) => setDraft({ ...draft, company: event.target.value })} />
        </label>
        <label className="field">
          Made since
          <input
            type="date"
            value={draft.since}
            onChange={(event) => setDraft({ ...draft, since: event.target.value })}
          />
        </label>
        <div className="actions">
          <button type="submit" className="approve">
            Apply filters
          </button>
          <button
            type="button"
            onClick={() => {
              setDraft(NO_FILTERS);
              setFilters(NO_FILTERS);
              setOffset(0);
            }}
          >
            Reset
          </button>
        </div>
      </form>
      {load.kind === "error" && (
        <p className="callout error" role="alert">
          {load.message}
        </p>
      )}
      {load.kind === "loading" && <p className="muted">Loading…</p>}
      {load.kind === "loaded" && (
        <>
          <Summary summary={load.summary} />
          <h3>Recommendations</h3>
          <div className="pager">
            <span className="muted" data-testid="outcomes-range">
              {load.page.total === 0
                ? "Nothing recorded yet. Recommendations are kept as Job Search runs make them."
                : `${load.page.offset + 1}–${load.page.offset + load.page.timelines.length} of ${load.page.total}, newest first`}
            </span>
            <div className="actions">
              <button
                type="button"
                disabled={load.page.offset === 0}
                onClick={() => setOffset(Math.max(0, load.page.offset - load.page.limit))}
              >
                Previous
              </button>
              <button
                type="button"
                disabled={load.page.next_offset == null}
                onClick={() => load.page.next_offset != null && setOffset(load.page.next_offset)}
              >
                Next
              </button>
            </div>
          </div>
          <ol className="matches">
            {load.page.timelines.map((timeline) => (
              <TimelineCard
                key={timeline.recommendation.recommendation_id}
                timeline={timeline}
                client={client}
                onChanged={() => void refresh()}
                onUnauthenticated={onUnauthenticated}
              />
            ))}
          </ol>
        </>
      )}
    </section>
  );
}

function Summary({ summary }: { summary: OutcomeSummary }) {
  const sections: Array<[string, GroupSummary[]]> = [
    ["Overall", [summary.total]],
    ["By recommendation band", summary.by_band],
    ["By kind", summary.by_kind],
    ["By board or provider", summary.by_board],
    ["By score band", summary.by_score_band],
    ["By score component", summary.by_component],
  ];
  return (
    <div data-testid="outcome-summary">
      <p className="muted small">
        Rates need at least {summary.min_sample_size} submitted applications; below that the count is shown
        instead of a percentage. Intervals are 95% Wilson intervals.
      </p>
      {sections
        .filter(([, groups]) => groups.length > 0)
        .map(([title, groups]) => (
          <table key={title} className="outcome-table" aria-label={title}>
            <caption>{title}</caption>
            <thead>
              <tr>
                <th scope="col">Group</th>
                <th scope="col">Recommendations</th>
                <th scope="col">Submitted</th>
                <th scope="col">Response rate</th>
                <th scope="col">Interview rate</th>
                <th scope="col">Median days to response</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((group) => (
                <tr key={group.group} data-group={group.group}>
                  <th scope="row">{group.group}</th>
                  <td>{group.recommendations}</td>
                  <td>{group.submitted}</td>
                  <td data-testid="response-rate">{group.response_rate.label}</td>
                  <td data-testid="interview-rate">{group.interview_rate.label}</td>
                  <td>
                    {group.median_days_to_first_response == null
                      ? "–"
                      : `${group.median_days_to_first_response.toFixed(1)} (n=${group.responses_timed ?? 0})`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      {(summary.hints ?? []).length > 0 && (
        <div className="callout warning" data-testid="outcome-hints">
          <p>Possible miscalibration. Suggestions only: scoring is not changed from here.</p>
          <ul>
            {(summary.hints ?? []).map((hint) => (
              <li key={hint}>{hint}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function TimelineCard({
  timeline,
  client,
  onChanged,
  onUnauthenticated,
}: {
  timeline: RecommendationTimeline;
  client: ApiClient;
  onChanged: () => void;
  onUnauthenticated: () => void;
}) {
  const entry = timeline.recommendation;
  const [outcome, setOutcome] = useState<OutcomeKind>("screen");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const act = async (call: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await call();
      setNote("");
      onChanged();
    } catch (failure) {
      if (failure instanceof ApiError && failure.isUnauthenticated) {
        onUnauthenticated();
        return;
      }
      setError(describeError(failure));
    } finally {
      setBusy(false);
    }
  };

  const record = (event: FormEvent) => {
    event.preventDefault();
    void act(() => client.recordOutcome(entry.recommendation_id, outcome, note.trim() || undefined));
  };

  return (
    <li className="match-card" data-testid="timeline-card" data-recommendation-id={entry.recommendation_id}>
      <header>
        {entry.band && <span className={`recommendation rec-${entry.band.toLowerCase()}`}>{entry.band}</span>}{" "}
        <strong>{entry.kind.replace("_", " ")}</strong>
        {entry.company && (
          <>
            {" "}
            <span className="muted">at</span> {entry.company}
          </>
        )}
        {entry.score != null && <span className="muted"> {formatScore(entry.score)}</span>}{" "}
        <span className="muted" data-testid="timeline-status">
          · {timeline.status}
        </span>
      </header>
      <p className="muted small">
        {[entry.board ?? entry.source, `made ${formatDateTime(entry.created_at)}`, `scorer ${entry.scorer_version ?? "–"}`]
          .filter(Boolean)
          .join(" · ")}
        {timeline.superseded_by && " · corrected later"}
      </p>
      {entry.reasoning_summary && <p className="small">{entry.reasoning_summary}</p>}
      {entry.correction_note && <p className="small muted">Correction: {entry.correction_note}</p>}
      <ol className="timeline small" data-testid="timeline-events">
        {(timeline.decisions ?? []).map((decision) => (
          <li key={decision.decision_id}>
            {formatDateTime(decision.decided_at)} · decision: <strong>{decision.decision}</strong>
            {decision.executed ? " (ran)" : ""}
          </li>
        ))}
        {(timeline.outcomes ?? []).map((item) => (
          <li key={item.outcome_id}>
            {formatDateTime(item.occurred_at)} · outcome: <strong>{item.outcome.replace(/_/g, " ")}</strong>{" "}
            <span className="muted">({item.source})</span>
            {item.note ? ` — ${item.note}` : ""}
          </li>
        ))}
      </ol>
      {timeline.status === "open" && (
        <div className="actions">
          <button
            type="button"
            className="approve"
            disabled={busy}
            onClick={() => void act(() => client.decideRecommendation(entry.recommendation_id, "accepted"))}
          >
            Accept
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void act(() => client.decideRecommendation(entry.recommendation_id, "rejected"))}
          >
            Reject
          </button>
        </div>
      )}
      <form className="inline-form" onSubmit={record} aria-label="Record an outcome">
        <label className="field">
          Outcome
          <select value={outcome} onChange={(event) => setOutcome(event.target.value as OutcomeKind)}>
            {MANUAL_OUTCOMES.map((value) => (
              <option key={value} value={value}>
                {value.replace(/_/g, " ")}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Note
          <input value={note} maxLength={280} onChange={(event) => setNote(event.target.value)} />
        </label>
        <button type="submit" disabled={busy}>
          Record outcome
        </button>
      </form>
      {error && (
        <p className="callout error" role="alert">
          {error}
        </p>
      )}
    </li>
  );
}
