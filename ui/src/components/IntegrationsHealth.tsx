/**
 * Integration health: `GET /v1/integrations` (Phase J health checks).
 *
 * Each integration's connection and its last health check -- `healthy`,
 * `degraded` or `down` -- with the reason, the last error (redacted), when it
 * last worked, and what fixes it: a reconnect, or nothing but waiting for the
 * worker's next check. No token or credential is shown; a Google account's
 * `credential_ref` is left off on purpose, and anything credential-shaped the
 * API sends by mistake is withheld by the client.
 *
 * Below them, the job boards the background crawl reads (`GET /v1/boards/health`,
 * Phase O): every board that is failing, gone from its provider or suddenly
 * empty, with the one remedy the API offers -- re-validate it (ask the
 * provider again) or remove it -- and a count of the healthy ones.
 *
 * `compact` shows only the integrations and boards that are not healthy, and
 * nothing at all when every one is (or when the API has no health to give),
 * for embedding next to a workflow's failures.
 */
import { useCallback, useEffect, useState } from "react";

import { ApiError, type ApiClient, type BoardHealth, type IntegrationStatus } from "../api/client";
import { formatDateTime } from "../format";
import { href } from "../router";
import { describeError } from "./AuditTrail";
import { WithheldNotice } from "./WithheldNotice";

interface Props {
  client: ApiClient;
  onUnauthenticated?: () => void;
  compact?: boolean;
}

type Load =
  | { kind: "loading" }
  | { kind: "loaded"; integrations: IntegrationStatus[]; withheld: string[] }
  | { kind: "unavailable"; message: string };

/** Board health is optional: an API without it simply shows no boards section. */
type BoardsLoad =
  | { kind: "loading" }
  | { kind: "loaded"; boards: BoardHealth[]; withheld: string[] }
  | { kind: "unavailable" };

/** What a board action did, or why it could not. */
type BoardNotice = { boardId: number; ok: boolean; text: string };

export function boardName(board: BoardHealth): string {
  return `${board.provider}/${board.board}`;
}

export function isBoardUnhealthy(board: BoardHealth): boolean {
  return board.status !== "healthy";
}

/** How to reconnect a provider. Google is the only one with a consent flow. */
export function reconnectHint(provider: string): string {
  return provider === "google" || provider.startsWith("gmail") || provider.startsWith("google")
    ? "python -m personalos.cli auth google"
    : `reconnect ${provider} and wait for the next health check`;
}

export function isUnhealthy(integration: IntegrationStatus): boolean {
  return (
    integration.reconnect_required === true ||
    integration.health === "degraded" ||
    integration.health === "down"
  );
}

function healthText(integration: IntegrationStatus): string {
  return integration.health ?? "not checked";
}

function connectionText(integration: IntegrationStatus): string {
  if (integration.reconnect_required) return "Reconnect required";
  return integration.connected ? "Connected" : "Not connected";
}

export function IntegrationsHealth({ client, onUnauthenticated, compact }: Props) {
  const [load, setLoad] = useState<Load>({ kind: "loading" });
  const [boards, setBoards] = useState<BoardsLoad>({ kind: "loading" });
  const [notice, setNotice] = useState<BoardNotice | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const [confirmRemove, setConfirmRemove] = useState<number | null>(null);

  const refreshBoards = useCallback(async () => {
    try {
      const { value, withheld } = await client.listBoardHealth();
      setBoards({ kind: "loaded", boards: value, withheld });
    } catch (error) {
      if (error instanceof ApiError && error.isUnauthenticated) {
        onUnauthenticated?.();
        return;
      }
      setBoards({ kind: "unavailable" });
    }
  }, [client, onUnauthenticated]);

  const actOnBoard = useCallback(
    async (board: BoardHealth, action: "validate" | "remove") => {
      setBusy(board.board_id);
      setConfirmRemove(null);
      try {
        if (action === "validate") {
          const result = await client.validateBoard(board.board_id);
          setNotice({
            boardId: board.board_id,
            ok: result.last_status !== "not_found",
            text:
              result.last_status === "not_found"
                ? `${boardName(board)}: the provider says it no longer exists. Remove it.`
                : `${boardName(board)} answered; it will be crawled afresh on its next turn.`,
          });
        } else {
          await client.removeBoard(board.board_id);
          setNotice({ boardId: board.board_id, ok: true, text: `${boardName(board)} removed.` });
        }
      } catch (error) {
        if (error instanceof ApiError && error.isUnauthenticated) {
          onUnauthenticated?.();
          return;
        }
        setNotice({
          boardId: board.board_id,
          ok: false,
          text: `${boardName(board)}: ${describeError(error, "the request failed")}`,
        });
      } finally {
        setBusy(null);
      }
      await refreshBoards();
    },
    [client, onUnauthenticated, refreshBoards],
  );

  const refresh = useCallback(async () => {
    try {
      const { value, withheld } = await client.listIntegrations();
      setLoad({ kind: "loaded", integrations: value, withheld });
    } catch (error) {
      if (error instanceof ApiError && error.isUnauthenticated) {
        onUnauthenticated?.();
        return;
      }
      // "When available": an API without health checks is not an error here.
      setLoad({
        kind: "unavailable",
        message: describeError(error, "This API does not report integration health."),
      });
    }
  }, [client, onUnauthenticated]);

  useEffect(() => {
    void refresh();
    void refreshBoards();
  }, [refresh, refreshBoards]);

  if (compact) {
    const unhealthy = load.kind === "loaded" ? load.integrations.filter(isUnhealthy) : [];
    const badBoards = boards.kind === "loaded" ? boards.boards.filter(isBoardUnhealthy) : [];
    const withheld = [
      ...(load.kind === "loaded" ? load.withheld : []),
      ...(boards.kind === "loaded" ? boards.withheld : []),
    ];
    if (unhealthy.length === 0 && badBoards.length === 0 && withheld.length === 0) return null;
    return (
      <div className="callout warning" role="status" data-testid="integrations-degraded">
        <WithheldNotice paths={withheld} />
        {unhealthy.length > 0 && (
          <p>
            <strong>Integrations not healthy:</strong>{" "}
            {unhealthy
              .map((i) => `${i.provider} (${healthText(i)}${i.health_reason ? `: ${i.health_reason}` : ""})`)
              .join("; ")}
            .{" "}
            <a href={href.integrations()}>Integration health</a>
          </p>
        )}
        {badBoards.length > 0 && (
          <p data-testid="boards-degraded">
            <strong>Job boards not healthy:</strong>{" "}
            {badBoards.map((b) => `${boardName(b)} (${b.status})`).join("; ")}. Remove or re-validate
            them on <a href={href.integrations()}>Integration health</a>.
          </p>
        )}
      </div>
    );
  }

  const boardsSection =
    boards.kind !== "loaded" ? null : (
      <section aria-label="Job board health" data-testid="board-health">
        <h3>Job boards</h3>
        <WithheldNotice paths={boards.withheld} />
        {notice && (
          <p
            className={`callout small ${notice.ok ? "" : "warning"}`}
            role="status"
            data-testid="board-notice"
          >
            {notice.text}
          </p>
        )}
        {boards.boards.length === 0 ? (
          <p className="empty">No job boards are enabled.</p>
        ) : boards.boards.filter(isBoardUnhealthy).length === 0 ? (
          <p className="muted">All {boards.boards.length} enabled boards are healthy.</p>
        ) : (
          <>
            <table className="requirements integrations">
              <thead>
                <tr>
                  <th scope="col">Board</th>
                  <th scope="col">Health</th>
                  <th scope="col">Details</th>
                  <th scope="col">Action</th>
                </tr>
              </thead>
              <tbody>
                {boards.boards.filter(isBoardUnhealthy).map((board) => (
                  <tr
                    key={board.board_id}
                    data-testid="board"
                    data-board-id={board.board_id}
                    data-health={board.status}
                  >
                    <th scope="row">
                      <code>{boardName(board)}</code>
                      <div className="small muted">{board.company}</div>
                    </th>
                    <td>
                      <span className={`health health-${board.status}`}>{board.status}</span>
                    </td>
                    <td>
                      {board.reason && <div>{board.reason}</div>}
                      <div className="small muted">
                        {board.last_crawled_at
                          ? `Last crawled ${formatDateTime(board.last_crawled_at)}`
                          : "Never crawled"}
                        {board.consecutive_failures
                          ? ` · ${board.consecutive_failures} failed in a row`
                          : ""}
                      </div>
                    </td>
                    <td>
                      {board.action === "remove_or_revalidate" && (
                        <div data-testid="board-actions">
                          <div className="small">Remove or re-validate this board.</div>
                          <div className="actions">
                            <button
                              type="button"
                              disabled={busy !== null}
                              onClick={() => void actOnBoard(board, "validate")}
                            >
                              Re-validate
                            </button>
                            {confirmRemove === board.board_id ? (
                              <button
                                type="button"
                                className="danger"
                                disabled={busy !== null}
                                onClick={() => void actOnBoard(board, "remove")}
                              >
                                Confirm remove
                              </button>
                            ) : (
                              <button
                                type="button"
                                disabled={busy !== null}
                                onClick={() => setConfirmRemove(board.board_id)}
                              >
                                Remove
                              </button>
                            )}
                          </div>
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {boards.boards.length > boards.boards.filter(isBoardUnhealthy).length && (
              <p className="small muted">
                {boards.boards.length - boards.boards.filter(isBoardUnhealthy).length} other enabled
                board(s) healthy.
              </p>
            )}
          </>
        )}
      </section>
    );

  return (
    <section aria-label="Integration health">
      <div className="panel-header">
        <h2>Integrations</h2>
        <button
          type="button"
          onClick={() => {
            void refresh();
            void refreshBoards();
          }}
        >
          Refresh
        </button>
      </div>
      {load.kind === "loading" && <p className="muted">Loading…</p>}
      {load.kind === "unavailable" && (
        <p className="callout" role="status" data-testid="integrations-unavailable">
          Integration health is not available: {load.message}
        </p>
      )}
      {load.kind === "loaded" && (
        <>
          <WithheldNotice paths={load.withheld} />
          {load.integrations.length === 0 ? (
            <p className="empty">No integrations reported.</p>
          ) : (
            <table className="requirements integrations">
              <thead>
                <tr>
                  <th scope="col">Integration</th>
                  <th scope="col">Connection</th>
                  <th scope="col">Health</th>
                  <th scope="col">Details</th>
                </tr>
              </thead>
              <tbody>
                {load.integrations.map((integration) => (
                  <tr
                    key={integration.provider}
                    data-testid="integration"
                    data-provider={integration.provider}
                    data-health={integration.health ?? "unknown"}
                  >
                    <th scope="row">
                      <code>{integration.provider}</code>
                    </th>
                    <td>{connectionText(integration)}</td>
                    <td>
                      <span className={`health health-${integration.health ?? "unknown"}`}>
                        {healthText(integration)}
                      </span>
                    </td>
                    <td>
                      {integration.health_reason && <div>{integration.health_reason}</div>}
                      {integration.action === "reconnect" || integration.reconnect_required ? (
                        <div className="callout warning small" data-testid="reconnect-prompt">
                          Needs reconnecting; nothing retries it meanwhile. Run{" "}
                          <code>{reconnectHint(integration.provider)}</code>.
                        </div>
                      ) : integration.action === "retry" ? (
                        <div className="small muted">The worker's next health check will try again.</div>
                      ) : null}
                      {integration.last_error && (
                        <div className="small">
                          Last error: <pre>{integration.last_error}</pre>
                        </div>
                      )}
                      <div className="small muted">
                        {integration.last_success_at
                          ? `Last worked ${formatDateTime(integration.last_success_at)}`
                          : "Never worked yet"}
                        {integration.last_checked_at
                          ? ` · checked ${formatDateTime(integration.last_checked_at)}`
                          : ""}
                      </div>
                      {(integration.accounts ?? []).length > 0 && (
                        <ul className="small accounts">
                          {(integration.accounts ?? []).map((account) => (
                            <li key={account.account}>
                              {account.account} — {account.status}
                              {account.consent_expires_at
                                ? `, consent expires ${formatDateTime(account.consent_expires_at)}`
                                : ""}
                              {account.capabilities?.length ? ` (${account.capabilities.join(", ")})` : ""}
                            </li>
                          ))}
                        </ul>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
      {boardsSection}
    </section>
  );
}
