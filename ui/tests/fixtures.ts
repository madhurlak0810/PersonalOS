/**
 * Approvals shaped exactly as `GET /v1/approvals` returns them, typed against
 * the generated schema so a fixture that drifts from the API fails to compile.
 */
import { vi } from "vitest";

import type {
  AuditTrailEntry,
  BoardHealth,
  IntegrationStatus,
  RetryResponse,
  WorkflowFailure,
  WorkflowFailuresResponse,
  ApplicationCard,
  ApplicationDetail,
  ApplicationStatus,
  BoardResponse,
  DecisionResponse,
  PendingApproval,
  TransitionResponse,
  WorkflowProgressEvent,
} from "../src/api/client";
import { APPLICATION_STATUSES } from "../src/api/client";

export const API = "http://api.test";
export const TOKEN = "pos_at_test-token";

const inAnHour = () => new Date(Date.now() + 60 * 60 * 1000).toISOString().replace("Z", "");
const anHourAgo = () => new Date(Date.now() - 60 * 60 * 1000).toISOString().replace("Z", "");

export function emailApproval(overrides: Partial<PendingApproval> = {}): PendingApproval {
  return {
    id: "0b6c0d4e-1111-4000-8000-000000000001",
    workflow_id: "0b6c0d4e-2222-4000-8000-000000000002",
    thread_id: "job_search:abc",
    status: "pending",
    action_id: "0b6c0d4e-3333-4000-8000-000000000003",
    action_status: "AWAITING_APPROVAL",
    action_type: "send_recruiter_message",
    target: "recruiter@acme.example",
    summary: "Reply to Acme's recruiter with your availability",
    preview: {
      recipient: "recruiter@acme.example",
      subject: "Re: Backend Engineer at Acme",
      body_diff: [
        "--- current",
        "+++ proposed",
        "@@ -0,0 +1,2 @@",
        "+Hi Dana, thanks for reaching out.",
        "+I am free Tuesday afternoon.",
      ].join("\n"),
      attachments: [
        { name: "resume.pdf", artifact_type: "resume", sha256: "a".repeat(64), evidence_ids: [] },
      ],
      in_reply_to: "<msg-123@acme.example>",
    },
    payload: {
      recipient: "recruiter@acme.example",
      subject: "Re: Backend Engineer at Acme",
      body: "Hi Dana, thanks for reaching out.\nI am free Tuesday afternoon.",
    },
    consequences: [
      "Sends an email to recruiter@acme.example as a reply in thread <msg-123@acme.example>.",
      "It cannot be unsent; a correction would be a second message.",
    ],
    risk_level: "medium",
    requested_scopes: ["gmail.send"],
    action_hash: "f00dfeed".repeat(8),
    requested_at: anHourAgo(),
    expires_at: inAnHour(),
    ...overrides,
  };
}

export function calendarApproval(overrides: Partial<PendingApproval> = {}): PendingApproval {
  return emailApproval({
    id: "0b6c0d4e-1111-4000-8000-0000000000c1",
    action_type: "create_calendar_event",
    target: "primary",
    summary: "Put the Acme phone screen on your calendar",
    preview: { recipient: "primary", body_diff: "", attachments: [] },
    payload: {
      title: "Acme phone screen",
      starts_at: "2026-12-01T17:00:00Z",
      ends_at: "2026-12-01T18:00:00Z",
      time_zone: "America/New_York",
      role: "interview",
      logical_key: "acme-screen",
    },
    consequences: ["Adds an event to your calendar: primary."],
    requested_scopes: ["calendar.events"],
    action_hash: "ca1e0da5".repeat(8),
    ...overrides,
  });
}

export function expired(approval: PendingApproval): PendingApproval {
  return { ...approval, status: "expired", expires_at: anHourAgo() };
}

export function decision(approval: PendingApproval, approved: boolean): DecisionResponse {
  return {
    id: approval.id,
    workflow_id: approval.workflow_id,
    status: approved ? "approved" : "denied",
    outcome: approved ? "APPROVED" : "DENIED_BY_USER",
    action_hash: approval.action_hash,
    decided_by: "local",
    decided_at: new Date().toISOString(),
    resumed: true,
  };
}

export function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "X-Correlation-Id": "corr-1" },
  });
}

export interface Recorded {
  method: string;
  url: string;
  /** The query string, e.g. `?state=saved&offset=0`. */
  search: string;
  authorization: string | null;
  lastEventId: string | null;
  body: unknown;
}

type Handler = (body: unknown, request: Request) => Response | Promise<Response>;

/**
 * A fake API: `routes` maps "METHOD /path" to a response factory. Every request
 * is recorded, body parsed, so a test can assert on exactly what was sent.
 */
export function fakeApi(routes: Record<string, Handler>) {
  const requests: Recorded[] = [];
  const fetch = vi.fn(async (request: Request) => {
    const url = new URL(request.url);
    const text = request.method === "GET" ? "" : await request.clone().text();
    const body = text ? JSON.parse(text) : undefined;
    requests.push({
      method: request.method,
      url: url.pathname,
      search: url.search,
      authorization: request.headers.get("Authorization"),
      lastEventId: request.headers.get("Last-Event-ID"),
      body,
    });
    const handler = routes[`${request.method} ${url.pathname}`];
    if (!handler) return json({ error_code: "not_found", message: "no route", context_id: "x" }, 404);
    return handler(body, request);
  });
  return { fetch, requests };
}

// --- Applications ---------------------------------------------------------------

export const USER_ID = "0b6c0d4e-5555-4000-8000-000000000005";

export function applicationCard(overrides: Partial<ApplicationCard> = {}): ApplicationCard {
  return {
    application_id: "0a000000-0000-4000-8000-000000000001",
    job_posting_id: "0a000000-0000-4000-8000-0000000000f1",
    user_id: USER_ID,
    company: "Acme",
    title: "Backend Engineer",
    location: "Remote",
    url: "https://jobs.acme.example/backend",
    status: "discovered",
    status_updated_at: "2026-11-10T12:00:00",
    created_at: "2026-11-10T12:00:00",
    last_activity_at: "2026-11-12T09:30:00",
    ...overrides,
  };
}

/** A board with one column per status, every card in its own status's column. */
export function board(
  cards: ApplicationCard[],
  overrides: Partial<BoardResponse> = {},
  statuses: readonly ApplicationStatus[] = APPLICATION_STATUSES,
): BoardResponse {
  return {
    columns: statuses.map((status) => {
      const applications = cards.filter((card) => card.status === status);
      return { status, total: applications.length, applications };
    }),
    total: cards.length,
    limit: 50,
    offset: 0,
    next_offset: null,
    ...overrides,
  };
}

export function applied(card: ApplicationCard, to: ApplicationStatus): TransitionResponse {
  return {
    outcome: "applied",
    from_status: card.status,
    to_status: to,
    application: { ...card, status: to, status_updated_at: "2026-11-17T10:00:00" },
    event_id: "0e000000-0000-4000-8000-000000000001",
  };
}

export const WORKFLOW_ID = "0f000000-0000-4000-8000-000000000001";

export function queued(card: ApplicationCard, to: ApplicationStatus): TransitionResponse {
  return {
    outcome: "queued",
    from_status: card.status,
    to_status: to,
    effect: "submit_application",
    application: card,
    event_id: "0e000000-0000-4000-8000-000000000002",
    workflow_id: WORKFLOW_ID,
    thread_id: `application_transition:${card.application_id}`,
    command_id: "0c000000-0000-4000-8000-000000000001",
    policy_decision: "require_approval",
  };
}

export function invalidTransition(message: string, allowed: ApplicationStatus[]): Response {
  return json(
    {
      error_code: "validation_failed",
      message,
      context_id: "ctx-1",
      allowed_next_states: allowed,
    },
    422,
  );
}

export function applicationDetail(overrides: Partial<ApplicationDetail> = {}): ApplicationDetail {
  const card = applicationCard({ status: "ready_to_apply" });
  return {
    application: card,
    fit_score: 0.82,
    match: {
      dedupe_key: "acme:backend",
      score: 0.82,
      weighted_score: 0.82,
      recommendation: "APPLY",
      reasons: ["Strong Python and PostgreSQL background"],
      risks: [],
      constraints: [],
      tailoring_suggestions: [],
      ungrounded_claims: [],
      similarity_evidence: [],
      aligned_projects: [],
      matched_requirements: [
        {
          requirement: "5+ years of Python",
          evidence_id: "ev-python",
          evidence_type: "resume",
          strength: "strong",
          rationale: "Six years at two employers",
        },
        {
          requirement: "PostgreSQL",
          evidence_id: "ev-postgres",
          evidence_type: "project",
          strength: "partial",
        },
      ],
      missing_requirements: [{ requirement: "Kubernetes", severity: "minor", note: "Nice to have" }],
    },
    match_recorded_at: "2026-11-11T08:00:00",
    allowed_next_states: ["applied", "skipped"],
    artifacts: [
      {
        artifact_version_id: "0d000000-0000-4000-8000-000000000001",
        artifact_type: "cover_letter",
        version: 2,
        created_at: "2026-11-11T09:00:00",
        generated_by: "draft_writer",
        evidence: [{ ref: "ev-python" }],
      },
    ],
    recruiter_events: [
      {
        communication_event_id: "0e000000-0000-4000-8000-0000000000a1",
        classification: "interview_invite",
        occurred_at: "2026-11-13T15:00:00",
        commitments: [
          {
            action: "Send availability",
            actor: "user",
            confidence: 0.9,
            source_message_id: "msg-1",
            due_at: "2026-11-15T17:00:00",
          },
        ],
      },
    ],
    pending_checkpoints: [],
    pending_approvals: [],
    history: [
      {
        event_id: "0e000000-0000-4000-8000-0000000000b1",
        from_status: "preparing",
        to_status: "ready_to_apply",
        occurred_at: "2026-11-11T09:05:00",
        actor: "worker",
      },
    ],
    ...overrides,
  };
}

// --- Workflow progress stream ---------------------------------------------------

let eventCounter = 0;

/** A progress event with a fresh, ordered id. */
export function progressEvent(
  type: WorkflowProgressEvent["type"],
  data: Record<string, unknown> = {},
  overrides: Partial<WorkflowProgressEvent> = {},
): WorkflowProgressEvent {
  eventCounter += 1;
  const n = String(eventCounter).padStart(12, "0");
  return {
    event_id: `0e7e0000-0000-4000-8000-${n}`,
    type,
    workflow_id: WORKFLOW_ID,
    thread_id: "job_search:abc",
    at: "2026-11-17T10:00:00",
    data,
    ...overrides,
  };
}

/** One event as the API frames it (`apps.api.routes.events.sse_frame`). */
export function frame(event: WorkflowProgressEvent): string {
  return `id: ${event.event_id}\nevent: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
}

/** A `text/event-stream` response the test writes to, closes, or cuts. */
export function sseStream() {
  const encoder = new TextEncoder();
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  let open = true;
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c;
    },
    cancel() {
      open = false;
    },
  });
  return {
    response: () =>
      new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } }),
    send(text: string) {
      if (open) controller.enqueue(encoder.encode(text));
    },
    close() {
      if (open) controller.close();
      open = false;
    },
    /** A dropped connection: the read fails mid-stream. */
    drop() {
      if (open) controller.error(new TypeError("network connection lost"));
      open = false;
    },
  };
}

// --- Audit trail ----------------------------------------------------------------

export const AUDIT_WORKFLOW_ID = "0f000000-0000-4000-8000-0000000000a1";
const ACTION_HASH = "f".repeat(64);
const DECISION_ID = "0d000000-0000-4000-8000-0000000000d1";
const APPROVAL_ID = "0d000000-0000-4000-8000-0000000000a1";
const OPERATION_ID = "0d000000-0000-4000-8000-0000000000e1";

/**
 * A completed workflow with one approved send, as `GET /v1/workflows/{id}/audit`
 * returns it (compare `tests/unit/test_audit_routes.py`): intent, the
 * REQUIRE_APPROVAL verdict, the approval, the executor's own re-check, and the
 * execution carrying the provider's receipt.
 */
export function approvedSendTrail(receipt: Record<string, unknown> = {}): AuditTrailEntry[] {
  const decision = {
    id: DECISION_ID,
    principal: "local",
    tool: "google.gmail_send_message",
    args_hash: ACTION_HASH,
    decision: "require_approval",
    requested_scopes: ["gmail.send"],
    decided_at: "2026-11-17T10:00:00",
  };
  const approval = {
    id: APPROVAL_ID,
    status: "approved",
    action_hash: ACTION_HASH,
    decided_by: "local",
    requested_at: "2026-11-17T10:00:00",
    decided_at: "2026-11-17T10:01:00",
  };
  const execution = {
    operation_id: OPERATION_ID,
    tool_name: "google.gmail_send_message",
    idempotency_key: "send-1",
    status: "completed",
    request_fingerprint: ACTION_HASH,
    policy_decision_id: DECISION_ID,
    approval_ref: APPROVAL_ID,
    approved_by: "local",
    attempts: 1,
    receipt: { ok: true, external_reference: "gmail-1", ...receipt },
    created_at: "2026-11-17T10:02:00",
    completed_at: "2026-11-17T10:02:01",
  };
  const links = { policy_decision: decision, approval, tool_execution: execution };
  const base = {
    action_hash: ACTION_HASH,
    workflow_id: AUDIT_WORKFLOW_ID,
    links,
  };
  return [
    { ...base, stage: "intent", at: "2026-11-17T10:00:00", actor: "local", action: "google.gmail_send_message", target_ref: "recruiter@acme.example" },
    { ...base, stage: "policy_decision", at: "2026-11-17T10:00:00", actor: "local", action: "google.gmail_send_message", policy_decision: "require_approval" },
    { ...base, stage: "approval", at: "2026-11-17T10:01:00", actor: "local", action: "approval.APPROVED", result: "success", policy_decision: "require_approval", audit_event_id: "0a0d0000-0000-4000-8000-000000000001" },
    { ...base, stage: "policy_decision", at: "2026-11-17T10:02:00", actor: "local", action: "google.gmail_send_message", policy_decision: "allow" },
    { ...base, stage: "execution", at: "2026-11-17T10:02:01", actor: "local", action: "google.gmail_send_message", result: "success", policy_decision: "require_approval", audit_event_id: "0a0d0000-0000-4000-8000-000000000002" },
  ];
}

// --- Failures -------------------------------------------------------------------

export const FAILED_WORKFLOW_ID = "0f000000-0000-4000-8000-0000000000f1";

export function failure(overrides: Partial<WorkflowFailure> = {}): WorkflowFailure {
  return {
    failure_id: "0fa10000-0000-4000-8000-000000000001",
    workflow_id: FAILED_WORKFLOW_ID,
    thread_id: "job_search:abc",
    step: "fetch_postings",
    failure_class: "provider_transient",
    status: "failed",
    retryable: true,
    actions: ["retry", "dismiss"],
    last_error: "Greenhouse timed out after 30s",
    error_type: "ToolFailure",
    attempts: 1,
    max_attempts: 5,
    operations: [],
    failed_at: "2026-11-17T09:00:00",
    ...overrides,
  };
}

export function policyDenial(overrides: Partial<WorkflowFailure> = {}): WorkflowFailure {
  return failure({
    failure_id: "0fa10000-0000-4000-8000-0000000000d1",
    step: "send_reply",
    failure_class: "policy_denial",
    status: "denied",
    retryable: false,
    not_retryable_reason: "policy denied this action; asking again gets the same answer",
    actions: ["dismiss"],
    last_error: "send_email to an unverified recipient is denied",
    ...overrides,
  });
}

export function revokedOAuth(overrides: Partial<WorkflowFailure> = {}): WorkflowFailure {
  return failure({
    failure_id: "0fa10000-0000-4000-8000-0000000000e1",
    step: "send_reply",
    failure_class: "provider_permanent",
    retryable: false,
    not_retryable_reason: "google rejected the request permanently; reconnect it instead of retrying",
    actions: ["reconnect", "dismiss"],
    last_error: "invalid_grant: Token has been expired or revoked.",
    integration: {
      provider: "google",
      status: "degraded",
      reason: "the refresh token was revoked",
      reconnect_required: true,
      action: "reconnect",
      consecutive_failures: 1,
    },
    ...overrides,
  });
}

export function failures(
  items: WorkflowFailure[],
  overrides: Partial<WorkflowFailuresResponse> = {},
): WorkflowFailuresResponse {
  return {
    workflow_id: FAILED_WORKFLOW_ID,
    status: "failed",
    failures: items,
    event_failures: [],
    ...overrides,
  };
}

export function retried(item: WorkflowFailure): RetryResponse {
  return {
    workflow_id: item.workflow_id,
    failure_id: item.failure_id,
    thread_id: item.thread_id,
    step: item.step,
    command_id: "0c000000-0000-4000-8000-0000000000c1",
    attempt: item.attempts + 1,
    status: "retry_queued",
    operations: [],
    correlation_id: "0c000000-0000-4000-8000-0000000000c2",
    actor_id: "local",
  };
}

// --- Integrations ---------------------------------------------------------------

export function integrations(): IntegrationStatus[] {
  return [
    {
      provider: "google",
      connected: true,
      reconnect_required: false,
      accounts: [
        {
          provider: "google",
          account: "me@example.com",
          status: "active",
          credential_ref: "cred://personalos/google/me@example.com",
          capabilities: ["gmail.read"],
          granted_scopes: [],
        },
      ],
    },
    {
      provider: "gmail",
      connected: true,
      reconnect_required: true,
      health: "degraded",
      health_reason: "the refresh token was revoked",
      action: "reconnect",
      last_error: "invalid_grant: Token has been expired or revoked.",
      last_success_at: "2026-11-16T08:00:00",
      last_checked_at: "2026-11-17T09:00:00",
    },
    {
      provider: "greenhouse",
      connected: true,
      reconnect_required: false,
      health: "down",
      health_reason: "timed out",
      action: "retry",
      last_checked_at: "2026-11-17T09:00:00",
    },
    {
      provider: "ollama",
      connected: true,
      reconnect_required: false,
      health: "healthy",
      last_success_at: "2026-11-17T09:00:00",
      last_checked_at: "2026-11-17T09:00:00",
    },
  ];
}

/** Board health as `GET /v1/boards/health` returns it: unhealthy first. */
export function boardHealth(): BoardHealth[] {
  return [
    {
      board_id: 3,
      provider: "greenhouse",
      board: "acme",
      company: "Acme",
      status: "down",
      problem: "failing",
      reason: "Every crawl has failed for 26 hours (3 in a row).",
      action: "remove_or_revalidate",
      consecutive_failures: 3,
      failing_for_seconds: 93600,
      last_crawled_at: "2026-11-17T08:00:00",
      last_status: "failed",
      posting_count: 41,
    },
    {
      board_id: 5,
      provider: "lever",
      board: "globex",
      company: "Globex",
      status: "degraded",
      problem: "emptied",
      reason: "The last crawl listed no postings, though 30 were listed in the last 7 days.",
      action: "remove_or_revalidate",
      consecutive_failures: 0,
      failing_for_seconds: 0,
      last_crawled_at: "2026-11-17T09:00:00",
      last_status: "ok",
      posting_count: 0,
      recent_postings: 30,
    },
    {
      board_id: 8,
      provider: "ashby",
      board: "initech",
      company: "Initech",
      status: "healthy",
      consecutive_failures: 0,
      failing_for_seconds: 0,
      last_crawled_at: "2026-11-17T09:00:00",
      last_status: "ok",
      posting_count: 12,
    },
  ];
}
