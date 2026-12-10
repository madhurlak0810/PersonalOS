import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { createApiClient } from "../src/api/client";
import { IntegrationsHealth } from "../src/components/IntegrationsHealth";
import { API, TOKEN, boardHealth, fakeApi, integrations, json } from "./fixtures";

function renderHealth(fetch: (request: Request) => Promise<Response>) {
  const client = createApiClient({ baseUrl: API, token: TOKEN, fetch });
  return render(<IntegrationsHealth client={client} />);
}

describe("integration health", () => {
  it("shows each integration's health, including degraded and down", async () => {
    const api = fakeApi({ "GET /v1/integrations": () => json({ integrations: integrations() }) });
    const { container } = renderHealth(api.fetch);

    const rows = await screen.findAllByTestId("integration");
    expect(rows.map((row) => [row.dataset.provider, row.dataset.health])).toEqual([
      ["google", "unknown"],
      ["gmail", "degraded"],
      ["greenhouse", "down"],
      ["ollama", "healthy"],
    ]);

    const gmail = rows[1]!;
    expect(gmail).toHaveTextContent("Reconnect required");
    expect(gmail).toHaveTextContent("the refresh token was revoked");
    expect(within(gmail).getByTestId("reconnect-prompt")).toHaveTextContent(
      "python -m personalos.cli auth google",
    );
    expect(rows[2]).toHaveTextContent("next health check will try again");
    expect(rows[0]).toHaveTextContent("me@example.com — active");
    // A credential reference is not a secret, but it is not shown either.
    expect(container.textContent).not.toContain("cred://");
  });

  it("says health is unavailable when the API has none", async () => {
    const api = fakeApi({
      "GET /v1/integrations": () =>
        json({ error_code: "port_not_configured", message: "not configured", context_id: "c" }, 503),
    });
    renderHealth(api.fetch);
    expect(await screen.findByTestId("integrations-unavailable")).toHaveTextContent("not available");
  });

  it("withholds a token that came back in a last error", async () => {
    const list = integrations();
    list[1] = { ...list[1]!, last_error: "rejected Authorization: Bearer pos_at_abcdefghijklmnopqrstuvwxyz0123" };
    const api = fakeApi({ "GET /v1/integrations": () => json({ integrations: list }) });
    const { container } = renderHealth(api.fetch);

    await screen.findAllByTestId("integration");
    expect(container.textContent).not.toContain("pos_at_");
    expect(screen.getByTestId("withheld-notice")).toBeVisible();
  });

  it("lists degraded job boards with a remove or re-validate action", async () => {
    const api = fakeApi({
      "GET /v1/integrations": () => json({ integrations: integrations() }),
      "GET /v1/boards/health": () => json({ lag_seconds: 0, boards: boardHealth() }),
    });
    renderHealth(api.fetch);

    const rows = await screen.findAllByTestId("board");
    expect(rows.map((row) => [row.dataset.boardId, row.dataset.health])).toEqual([
      ["3", "down"],
      ["5", "degraded"],
    ]);
    expect(rows[0]).toHaveTextContent("greenhouse/acme");
    expect(rows[0]).toHaveTextContent("Every crawl has failed for 26 hours");
    expect(rows[1]).toHaveTextContent("listed no postings");
    for (const row of rows) {
      expect(within(row).getByTestId("board-actions")).toHaveTextContent("Remove or re-validate");
      expect(within(row).getByRole("button", { name: "Re-validate" })).toBeEnabled();
      expect(within(row).getByRole("button", { name: "Remove" })).toBeEnabled();
    }
    expect(screen.getByTestId("board-health")).toHaveTextContent("1 other enabled board(s) healthy");
  });

  it("re-validates a board and shows the result", async () => {
    let healthy = false;
    const api = fakeApi({
      "GET /v1/integrations": () => json({ integrations: [] }),
      "GET /v1/boards/health": () =>
        json({ lag_seconds: 0, boards: healthy ? [boardHealth()[2]] : boardHealth().slice(0, 1) }),
      "POST /v1/boards/3/validate": () => {
        healthy = true;
        return json({ id: 3, provider: "greenhouse", token: "acme", last_status: "ok" });
      },
    });
    renderHealth(api.fetch);

    const row = await screen.findByTestId("board");
    await userEvent.click(within(row).getByRole("button", { name: "Re-validate" }));

    expect(await screen.findByTestId("board-notice")).toHaveTextContent(
      "greenhouse/acme answered; it will be crawled afresh",
    );
    expect(await screen.findByText("All 1 enabled boards are healthy.")).toBeVisible();
    expect(api.requests.some((r) => r.method === "POST" && r.url === "/v1/boards/3/validate")).toBe(true);
  });

  it("removes a board only after a second, confirming click", async () => {
    const api = fakeApi({
      "GET /v1/integrations": () => json({ integrations: [] }),
      "GET /v1/boards/health": () => json({ lag_seconds: 0, boards: boardHealth().slice(0, 1) }),
      "DELETE /v1/boards/3": () => json({ id: 3, provider: "greenhouse", token: "acme" }),
    });
    renderHealth(api.fetch);

    const row = await screen.findByTestId("board");
    await userEvent.click(within(row).getByRole("button", { name: "Remove" }));
    expect(api.requests.some((r) => r.method === "DELETE")).toBe(false);
    await userEvent.click(within(row).getByRole("button", { name: "Confirm remove" }));

    expect(await screen.findByTestId("board-notice")).toHaveTextContent("greenhouse/acme removed.");
    expect(api.requests.filter((r) => r.method === "DELETE").map((r) => r.url)).toEqual(["/v1/boards/3"]);
  });

  it("names degraded boards in the compact view, and nothing when all are healthy", async () => {
    const api = fakeApi({
      "GET /v1/integrations": () => json({ integrations: [] }),
      "GET /v1/boards/health": () => json({ lag_seconds: 0, boards: boardHealth() }),
    });
    const client = createApiClient({ baseUrl: API, token: TOKEN, fetch: api.fetch });
    const { unmount } = render(<IntegrationsHealth client={client} compact />);

    const banner = await screen.findByTestId("boards-degraded");
    expect(banner).toHaveTextContent("greenhouse/acme (down); lever/globex (degraded)");
    expect(banner).toHaveTextContent("Remove or re-validate");
    expect(banner).not.toHaveTextContent("initech");
    unmount();

    const quiet = fakeApi({
      "GET /v1/integrations": () => json({ integrations: [] }),
      "GET /v1/boards/health": () => json({ lag_seconds: 0, boards: [boardHealth()[2]] }),
    });
    const quietClient = createApiClient({ baseUrl: API, token: TOKEN, fetch: quiet.fetch });
    const { container } = render(<IntegrationsHealth client={quietClient} compact />);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(container).toBeEmptyDOMElement();
  });
});
