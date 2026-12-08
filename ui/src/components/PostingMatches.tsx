/**
 * Tracked matches: `GET /v1/postings/matches`, the caller's postings scored
 * against their profile and evidence, best first.
 *
 * Each match shows its recommendation and score, the requirements it covers
 * with the evidence chunk each one cites, what it is missing, and the chunks
 * behind the similarity component when there is one. Filters (recommendation,
 * board, company, scored since, open or closed) and pages are sent as query
 * parameters. Nothing here acts on a match: applying goes through a Job Search
 * run and its approval.
 */
import { useCallback, useEffect, useState, type FormEvent } from "react";

import {
  ApiError,
  NetworkError,
  RECOMMENDATIONS,
  type ApiClient,
  type CitedEvidence,
  type MatchQuery,
  type MatchState,
  type PostingMatch,
  type PostingMatchPage,
  type Recommendation,
} from "../api/client";
import { dateInputToApi, formatDateTime, formatScore } from "../format";

interface Props {
  client: ApiClient;
  onUnauthenticated: () => void;
  pageSize?: number;
}

type Load =
  | { kind: "loading"; previous: PostingMatchPage | null }
  | { kind: "loaded"; page: PostingMatchPage }
  | { kind: "error"; message: string };

interface Filters {
  recommendations: Recommendation[];
  board: string;
  company: string;
  since: string;
  state: "" | MatchState;
}

/** Open APPLY and MAYBE matches: what is worth a look. */
const DEFAULT_FILTERS: Filters = {
  recommendations: ["APPLY", "MAYBE"],
  board: "",
  company: "",
  since: "",
  state: "open",
};

function toQuery(filters: Filters, offset: number, limit: number): MatchQuery {
  return {
    recommendations: filters.recommendations,
    board: filters.board.trim() || undefined,
    company: filters.company.trim() || undefined,
    since: dateInputToApi(filters.since, "start"),
    state: filters.state || undefined,
    offset,
    limit,
  };
}

export function PostingMatches({ client, onUnauthenticated, pageSize = 25 }: Props) {
  const [draft, setDraft] = useState<Filters>(DEFAULT_FILTERS);
  const [filters, setFilters] = useState<Filters>(DEFAULT_FILTERS);
  const [offset, setOffset] = useState(0);
  const [load, setLoad] = useState<Load>({ kind: "loading", previous: null });

  const refresh = useCallback(async () => {
    setLoad((prev) => ({
      kind: "loading",
      previous: prev.kind === "loaded" ? prev.page : prev.kind === "loading" ? prev.previous : null,
    }));
    try {
      const page = await client.listPostingMatches(toQuery(filters, offset, pageSize));
      setLoad({ kind: "loaded", page });
    } catch (error) {
      if (error instanceof ApiError && error.isUnauthenticated) {
        onUnauthenticated();
        return;
      }
      setLoad({
        kind: "error",
        message:
          error instanceof NetworkError
            ? "Could not reach the PersonalOS API. Is `python -m personalos.cli api` running?"
            : error instanceof Error
              ? error.message
              : String(error),
      });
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
      recommendations: prev.recommendations.includes(value)
        ? prev.recommendations.filter((item) => item !== value)
        : RECOMMENDATIONS.filter((item) => item === value || prev.recommendations.includes(item)),
    }));

  const page = load.kind === "loaded" ? load.page : load.kind === "loading" ? load.previous : null;
  const matches = page?.matches ?? [];

  return (
    <section aria-labelledby="matches-title">
      <h2 id="matches-title">Matches</h2>
      <form className="board-filters" onSubmit={submit} aria-label="Match filters">
        <fieldset className="field">
          <legend>Recommendation</legend>
          {RECOMMENDATIONS.map((value) => (
            <label key={value} className="inline">
              <input
                type="checkbox"
                checked={draft.recommendations.includes(value)}
                onChange={() => toggle(value)}
              />
              {value}
            </label>
          ))}
        </fieldset>
        <label className="field">
          Board
          <input
            value={draft.board}
            placeholder="board token"
            onChange={(event) => setDraft({ ...draft, board: event.target.value })}
          />
        </label>
        <label className="field">
          Company
          <input
            value={draft.company}
            onChange={(event) => setDraft({ ...draft, company: event.target.value })}
          />
        </label>
        <label className="field">
          Scored since
          <input
            type="date"
            value={draft.since}
            onChange={(event) => setDraft({ ...draft, since: event.target.value })}
          />
        </label>
        <label className="field">
          State
          <select
            value={draft.state}
            onChange={(event) => setDraft({ ...draft, state: event.target.value as Filters["state"] })}
          >
            <option value="">Any</option>
            <option value="open">Open</option>
            <option value="closed">Closed</option>
          </select>
        </label>
        <div className="actions">
          <button type="submit" className="approve">
            Apply filters
          </button>
          <button
            type="button"
            onClick={() => {
              setDraft(DEFAULT_FILTERS);
              setFilters(DEFAULT_FILTERS);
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
      {load.kind === "loading" && !page && <p className="muted">Loading…</p>}
      {page && (
        <>
          <div className="pager">
            <span className="muted" data-testid="matches-range">
              {page.total === 0
                ? "No matches yet. New postings are scored as the crawl finds them."
                : `${page.offset + 1}–${page.offset + matches.length} of ${page.total}, best first`}
            </span>
            <div className="actions">
              <button
                type="button"
                disabled={page.offset === 0}
                onClick={() => setOffset(Math.max(0, page.offset - page.limit))}
              >
                Previous
              </button>
              <button
                type="button"
                disabled={page.next_offset == null}
                onClick={() => page.next_offset != null && setOffset(page.next_offset)}
              >
                Next
              </button>
            </div>
          </div>
          <ol className="matches">
            {matches.map((match) => (
              <MatchCard key={match.match_id} match={match} />
            ))}
          </ol>
        </>
      )}
    </section>
  );
}

function MatchCard({ match }: { match: PostingMatch }) {
  const evidence = new Map<string, CitedEvidence>(
    (match.evidence ?? []).map((item) => [item.evidence_id, item]),
  );
  const covered = match.matched_requirements ?? [];
  const missing = match.missing_requirements ?? [];
  const similar = match.similarity_evidence ?? [];
  return (
    <li className="match-card" data-testid="match-card" data-match-id={match.match_id}>
      <header>
        <span className={`recommendation rec-${match.recommendation.toLowerCase()}`}>
          {match.recommendation}
        </span>{" "}
        <strong>{match.title}</strong> <span className="muted">at</span> {match.company}{" "}
        <span className="muted" data-testid="match-score">
          {formatScore(match.score)}
        </span>
        {match.state === "closed" && <span className="muted"> · closed</span>}
      </header>
      <p className="muted small">
        {[match.board, match.location].filter(Boolean).join(" · ")}
        {match.url && (
          <>
            {" · "}
            <a href={match.url} target="_blank" rel="noopener noreferrer">
              posting
            </a>
          </>
        )}
        {" · scored "}
        {formatDateTime(match.scored_at)}
      </p>
      <div className="match-columns">
        <div>
          <h4>Covered</h4>
          {covered.length === 0 ? (
            <p className="muted small">Nothing in your evidence covers a stated requirement.</p>
          ) : (
            <ul data-testid="match-covered">
              {covered.map((item) => (
                <li key={`${item.requirement}-${item.evidence_id}`}>
                  <strong>{item.requirement}</strong> <span className="muted">({item.strength})</span>
                  <EvidenceLine id={item.evidence_id} item={evidence.get(item.evidence_id)} />
                </li>
              ))}
            </ul>
          )}
        </div>
        <div>
          <h4>Missing</h4>
          {missing.length === 0 ? (
            <p className="muted small">No gaps found.</p>
          ) : (
            <ul data-testid="match-missing">
              {missing.map((item) => (
                <li key={item.requirement}>
                  {item.requirement} <span className="muted">({item.severity})</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
      {similar.length > 0 && (
        <div data-testid="match-similarity">
          <h4>Most similar evidence</h4>
          <ul>
            {similar.map((hit) => (
              <li key={hit.evidence_id}>
                <span className="muted">cosine {hit.similarity.toFixed(2)}</span>
                <EvidenceLine id={hit.evidence_id} item={evidence.get(hit.evidence_id)} />
              </li>
            ))}
          </ul>
        </div>
      )}
    </li>
  );
}

function EvidenceLine({ id, item }: { id: string; item: CitedEvidence | undefined }) {
  return (
    <div className="evidence small" data-evidence-id={id}>
      {item ? (
        <>
          <span className="muted">
            {item.source_type}
            {item.source_ref ? `: ${item.source_ref}` : ""}
            {item.retired ? " (retired)" : ""}
          </span>{" "}
          “{item.excerpt}”
        </>
      ) : (
        <code>{id}</code>
      )}
    </div>
  );
}
