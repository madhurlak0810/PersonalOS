# Architecture Boundaries

This document defines who owns what in PersonalOS, and which layer may depend on
which. It is prose; the enforced version lives in
[tests/architecture/boundaries.py](../tests/architecture/boundaries.py) and is
checked by [tests/architecture/test_boundaries.py](../tests/architecture/test_boundaries.py)
on every CI run. **If you change a boundary, change both, in the same commit,
with a reason.**

## The one rule everything else serves

> Orchestration proposes. Policy decides. Executors run what policy approved.
> Adapters do the I/O. Persistence remembers. Nothing skips a step.

The failure mode this prevents is concrete: a model emits something that looks
like a tool call, and code somewhere splats it into an adapter. Then the
allowlist, the approval gate, and the idempotency guard were all advisory. So
the boundary is not a convention — it is a type. An executor cannot call a tool,
because it has no adapter to call; the only thing it holds is a
[`ToolGateway`](../personalos/tools/gateway.py), and the only thing a gateway
accepts is a `ToolIntent`, which it will not execute until the policy engine
turns it into an `ApprovedIntent`.

## Layers

Each layer lists what it owns, and what it is explicitly *not* allowed to do.
"May import" is the complete list; importing within a layer is always fine.

### `domain` — `personalos/domain/`

Entities and invariants: `Job`, `AgentState`, `Event`, `MutatingIntent`,
idempotency-key validation.

- **May import:** nothing internal.
- **Must not:** know about databases, transports, models, or policy. If a domain
  model needs a session, it is not a domain model.

### `policy` — `personalos/policy/`

The only component that answers *may this run?* Owns `ToolIntent` (a proposal),
`PolicyRule`, `PermissionClass`, `PolicyEngine`, and `ApprovedIntent` (a cleared
proposal).

- **May import:** `domain`.
- **Must not:** perform I/O, read storage, call tools, or import an adapter.
  Rules are pure functions of an intent, which is what makes them cheap to test
  exhaustively.

Two properties are load-bearing:

1. **Default deny.** `PolicyEngine` denies anything no rule allowed. A newly
   added MCP tool is unreachable until it is listed in
   [`rules.py`](../personalos/policy/rules.py).
2. **Approvals are unforgeable.** `ApprovedIntent.__init__` raises
   `PolicyViolation` unless it is handed a module-private mint token, so
   `ApprovedIntent(...)` cannot be constructed anywhere else in the codebase —
   not in a graph, not in an executor, not in a test helper. The only way to get
   one is `PolicyEngine.authorize()`.

Resolution order inside the engine is deny → require-approval → allow → default
deny, so adding a rule can only ever tighten behaviour.

**Permission classes.** Every tool is assigned one class in
[`permissions.py`](../personalos/policy/permissions.py), and the class sets the
default outcome:

| Class | Examples | Default |
| --- | --- | --- |
| `READ_LOCAL` | filter jobs, read a local file | allow |
| `READ_EXTERNAL` | job search, read Gmail, list calendar | allow |
| `WRITE_REVERSIBLE` | create a draft, tentative calendar block | allow |
| `WRITE_EXTERNAL` | send email, create/update event, submit application | require approval |
| `DESTRUCTIVE` | delete a file, overwrite an important document | require approval |
| `SENSITIVE` | credential or permission changes | deny |

`PolicyEngine.evaluate(principal, workflow_id, tool, args_hash,
requested_scopes, provenance)` returns the class verdict. A tool with no class,
an action with no provenance, or a request for a scope the tool does not declare
is denied. A write proposed by a model (`origin=LLM`) needs approval even where
the class would allow it, and `SENSITIVE` is denied to a model regardless of
configuration. `authorize(intent)` applies the same verdict on top of the rule
chain; the stricter of the two wins.

**Every verdict is recorded first.** The engine writes each decision to a
`PolicyDecisionLog` before returning it. That port is defined in `policy` and
implemented by `persistence.policy_log.SqlPolicyDecisionLog` (one committed
`policy_decisions` row per call), wired in `bootstrap.build_policy_engine` — the
policy layer still imports no storage. If the write fails the exception
propagates and no outcome is returned, so a tool never runs ahead of its
decision row.

**Verdicts are terminal for retries.** `executor.retry.dispatch_with_retry`
retries transient failures only; any `PolicyError` (`PolicyDenied`,
`ApprovalRequired`) propagates on the first attempt.

### `tools` — `personalos/tools/`

The tool boundary. `gateway.py` defines the two ports:

- `ToolGateway` — what executors depend on. `dispatch(intent)` authorizes, then
  executes.
- `ToolInvoker` — what adapters implement. Takes an `ApprovedIntent` and nothing
  else, so an adapter cannot be driven from raw arguments even by accident.

`registry.py` is an adapter for in-process tools; it takes loose keyword
arguments and therefore must only be reached through `ToolRegistryInvoker`.

- **May import:** `domain`, `policy`, `observability` (tracing API only).
- **Must not:** import `mcp`, `executor`, `graphs`, or `persistence`. The
  gateway is a port, not a hub.

Denials raise (`PolicyDenied`, `ApprovalRequired`) rather than returning a
failed `ToolResult`: a blocked tool call is a control-flow event the caller must
handle, not an ordinary error it might skip past while continuing to act.

### `executor` — `personalos/executor/`

Owns *how* a task runs: step sequence, agent state, result persistence, failure
handling. Every step is expressed as a `ToolIntent` and submitted to the
gateway.

- **May import:** `domain`, `policy`, `persistence`, `tools`, `events`,
  `config`, `secrets`, `observability` (tracing API only).
- **Must not:** import `personalos.mcp`, `mcp_servers`, or
  `personalos.tools.registry`. Must not construct its own gateway or reach for
  a global tool manager — the gateway is a required constructor argument.

Intents built by executor code carry `origin=SYSTEM`, meaning their *shape* is
fixed by reviewed code. Anything a model proposes must be built with
`origin=LLM` so `UntrustedOriginRule` can escalate it. Passing raw model output
into `arguments` without going through an intent is the bug this layering
exists to make impossible to write accidentally.

### `graphs` — `personalos/graphs/`

Orchestration: which step happens next, branching, retries, human-in-the-loop
pauses.

- **May import:** `domain`, `policy`, `executor`, `events`, `models`,
  `config`, `observability` (tracing API only).
- **Must not:** import `tools`, `mcp`, `mcp_servers`, or `persistence`. A graph
  that can call a tool directly is a graph that can bypass policy; a graph that
  can write to the database is a graph whose state transitions are untraceable.
  Delegate both to an executor.

A graph therefore reaches the outside world in exactly one way: it declares a
port — a `Protocol` in the graph module — and the composition root binds an
adapter to it. [`graphs/job_search.py`](../personalos/graphs/job_search.py) is
the worked example. Nine of its ports are required constructor arguments — a
profile store, job board providers, a scorer, an evidence checker, a packet
builder, an approval gate, an action executor, an application store and an
event emitter — because a graph that can fall back to a global default is a
graph whose reach is not visible at its construction site. Four are genuinely optional:
the posting normalizer (which has a pure, dependency-free default), the
recruiter inbox plus its classifier, which are what turn the
recruiter-response branch on and must be supplied together, and the pending
checkpoint scheduler, which turns durable follow-up waits on. The inbound-mail
entry adds three more that must be supplied together — a recruiter event
extractor, an application directory and a recruiter event recorder — plus a
reply drafter with a pure default. The board-transition entry adds an
`ApplicationTransitioner`, bound to `ApplicationLifecycleStore` by
`bootstrap.build_application_transitioner`; without it a requested transition
is refused rather than proposed. The checkpoint scheduler is
optional rather than defaulted because scheduling a wait no process will ever
sweep is worse than scheduling none — the row reads, in SQL, as a follow-up
that is coming.

Three nodes in that graph are load-bearing for this boundary. Every node that
wants to act outwardly returns an `ActionIntent` and has no executor and no edge
to one; the only route from an intent to the outside world is:

    request_approval_for_external_write
      -> approval_checkpoint_for_external_submission   (LangGraph `interrupt()`)
      -> execute_approved_actions

`request_approval` mints an `ApprovalRequest` — the action's hash, target,
human-readable summary, risk level, requested scopes and expiry — and returns,
so all of it is checkpointed. `approval_checkpoint` is the only node that calls
`interrupt()`; the run parks there and the answer may arrive days later, from a
different process. `execute_approved_actions` is the only node holding an
`ActionExecutor`, and it runs a super-step *later*, so it re-reads the pending
action from the checkpoint and passes it through
`personalos.domain.job_search.authorize_execution` before acting.

The split is why it is three nodes and not one. LangGraph discards the state
update of a node that interrupts, so a node that minted the request and then
interrupted would lose it — and that recorded hash is the only fixed point a
resume can check a mutated action against. And the recompute has to happen on
the far side of the pause: while a run is parked, `pending_actions` is just
state, so an action can be rewritten between the request and the resume. A
rewritten action fails closed, with a recorded `ApprovalRefusal` and no call.

The `ApprovalGate` port that remains is not a second approver. It answers only
"is there already a decision on file for this?" — a standing grant, an answer
recorded through the API before the graph got here. `PENDING` is its honest
answer to "nobody has decided", and that is what triggers the interrupt; a
deployment with no such source wires `InterruptOnlyApprovalGate` and pauses on
every outward-facing write. Whatever it returns is still bound to the
checkpointed request and re-checked against a freshly recomputed hash.

The graph has a second entry point, and it enters *into* that same triple. A
run invoked with `fired_checkpoints` in its input is a durable wait coming due;
`route_from_start` sends it to `draft_follow_up_for_triggered_checkpoint`
instead of to discovery, and that node proposes an `ActionIntent` like every
other node that wants to act. It holds no executor, so a follow-up drafted at
3am by a sweep with no human anywhere near it still parks at the interrupt.

A board move enters the same way. `POST /v1/applications/{id}/transition`
applies a move that only records a fact (SKIPPED, a manual APPLIED) at once,
through `ApplicationLifecycleStore.transition` -- validated, guarded, and
evented like every other write. A move that asks for an external effect
(`submit_application`, `notify_recruiter`) is put to the policy engine and,
unless denied, queued as a job-search run with `requested_transitions` in its
input. `propose_requested_transitions` turns it into an `ActionIntent`, the
approval triple runs, and `apply_requested_transitions` writes the status
change only on an `ok` receipt. The API never applies an effectful move
itself.

### The intent-only boundary

The layer graph above polices imports between *our* packages. It cannot see a
graph node doing `from googleapiclient.discovery import build`, opening a
`sqlalchemy` session, or calling `Path.write_text` — none of those is an
internal import. So there is a second, complementary check,
[tests/architecture/intent_boundary.py](../tests/architecture/intent_boundary.py),
enforced by [test_intent_boundary.py](../tests/architecture/test_intent_boundary.py)
and by `scripts/check_boundaries.py` in CI.

> The only thing an LLM-backed node may produce is a typed intent. Only the
> executor performs the side effect:
> `ActionIntent → PolicyEngine / approval → executor`.

It applies to the **reasoning layers** — `graphs`, `models`, `domain`,
`policy`, `events` — and refuses, by AST:

| Category | Examples | Why |
| --- | --- | --- |
| `provider-sdk` | `googleapiclient`, `google.oauth2`, `gcsa`, `caldav`, `msal`, `jobspy`, `linkedin_api`, `mcp` | a provider client performs writes policy never saw |
| `database` | `sqlalchemy`, `psycopg2`, `sqlite3`, `redis`, `langgraph.checkpoint.postgres` | a raw DB/broker write is a transition nothing journals |
| `network` | `httpx`, `requests`, `aiohttp`, `urllib.request`, `smtplib` | a bare HTTP or mail client is a hand-rolled provider SDK |
| `secret-store` | `keyring`, `secretstorage`, `hvac` | a node that can read the keychain can put a refresh token in state |
| `process` | `subprocess`, `os.system`, `os.exec*` | anything can happen, none of it as an intent |
| `filesystem` | `shutil`, `tempfile`, `open(p, "w")`, `Path.write_text`/`mkdir`/`unlink`, `os.remove`/`makedirs`/`replace` | mutation belongs to an executor |
| `llm-sdk` | `anthropic`, `langchain_anthropic`, `openai` | model clients live in `models` behind a port (exempt there) |
| `dynamic-import` | `importlib.import_module`, `__import__` | cannot be checked, so refused |

Imports count wherever they appear, including inside a function body; `from
os import remove as rm; rm(p)` resolves through the alias. Reading a file
(`open(p)`, `open(p, "rb")`, `Path.read_text`) is not a side effect and is not
flagged; `open(p, mode)` with a non-literal mode is, because the check cannot
show it is read-only.

The check is also **transitive**. A reasoning module may not reach an effect
layer (`persistence`, `tools`, `mcp`, `mcp_servers`, `providers`, `secrets`,
composition), or a
non-reasoning module that breaks the rules above, through any chain of
internal imports — except through `executor`, which is the sanctioned door
because everything it does is dispatched through a `ToolGateway`. That closes
routes the layer graph only sees one hop at a time: a graph reaching a DB session
through a helper in a non-reasoning layer (`graphs → observability →
persistence`) is refused even though the graph never imports `persistence`.

`langgraph.checkpoint.base`, `langgraph.checkpoint.memory` and `interrupt()`
are fine: a checkpointer is a port the composition root binds, and the
durable one lives in `persistence`.

#### Required node shape

Every node in a reasoning layer has the same five steps, and side effects
appear in none of them:

    NodeInput -> validate -> reason/compute -> emit typed decision -> state update

1. **NodeInput** — read the narrow slice of graph state the node needs.
2. **validate** — rebuild the typed domain values from that slice (state is
   JSON, see `graphs/job_search.py`) and fail or short-circuit on bad input.
3. **reason/compute** — pure computation, or calls to *injected ports*
   (`Protocol`s declared in the graph module, bound by the composition root).
   A model call goes through a `models` port such as `IntentClassifier`, never
   a raw SDK.
4. **emit typed decision** — the result is a typed value: a `RouteDecision`,
   a ranked shortlist, or, for anything outward-facing, an `ActionIntent` with
   target, summary, payload and idempotency key.
5. **state update** — return a partial state dict. An intent goes into
   `pending_actions`; the node has no executor and no edge to one.

Side effects are isolated to executor nodes. In the job-search graph that is
`execute_approved_actions`, the one node holding an `ActionExecutor` port, and
it runs only after `request_approval` → `approval_checkpoint`. It lives in
`graphs` but satisfies the rule, because the port is all it holds; the adapter
that does the I/O is bound in `bootstrap` and lives in an effect layer.

To add a node that needs something new from the outside world, declare a port
for it, and if it *writes*, make it propose an `ActionIntent` instead. Do not
add an exemption to `SIDE_EFFECT_RULES` for one node.

### `persistence` — `personalos/persistence/`

Storage and retrieval: ORM models, sessions, repositories, the idempotency guard
that makes mutating operations at-most-once, and the three pieces that make a
workflow survive its own process —
[`checkpointer.py`](../personalos/persistence/checkpointer.py),
[`leases.py`](../personalos/persistence/leases.py) and
[`action_journal.py`](../personalos/persistence/action_journal.py).

- **May import:** `domain`, `config`, `observability` (tracing API only).
- **Must not:** make decisions, call tools, or import `executor` / `graphs` /
  `policy`. Repositories translate between domain models and rows; that is all.

Durability lives here rather than in `graphs` because `graphs` may not import
`persistence` at all. That constraint shapes the design rather than bending it:

- **`SqlAlchemyCheckpointSaver`** implements LangGraph's own
  `BaseCheckpointSaver` port, which the graphs already compile against. A graph
  is handed a durable saver by the composition root and does not change a line.
- **`WorkflowLeaseStore`** takes an exclusive, expiring lease on a
  `workflow_id`, so two workers cannot resume the same business process.
- **`PendingCheckpointStore`** owns `pending_checkpoints`, the table behind a
  durable conditional wait. The graph reaches it through a
  `PendingCheckpointScheduler` port, same inversion as everywhere else.
- **`JournaledActionExecutor`** *wraps* the graph's `ActionExecutor` port rather
  than reaching inside the approval node, declaring the shape it wraps as a
  local `Protocol`. Same inversion as `PolicyEnforcingToolGateway` one level up:
  the adapter the composition root binds is what adds the guarantee, and the
  caller's contract does not change. The graph's own invariant is untouched:
  `execute_approved_actions` still decides *whether* to act, and the journal
  only decides whether the act has already happened.
- **`ExecutionLedger`** groups the writes that describe one mutating action
  into transactions: the claim on its own before the call, then the receipt,
  the `audit_events` row and the outbox event together after it. It records and
  decides nothing; `executor.tool_executor.ToolExecutor` drives it.
- **`EventOutbox`** is the first implementation of the event-transport ports
  (`EventPublisher`, `EventConsumer` in `domain/event_transport.py`). The
  outbox tables are its implementation detail. Only the modules that implement
  it (`OUTBOX_OWNERS` in the spec) may name `OutboxEventModel`,
  `ConsumedEventModel` or `OutboxEventRepository`. Every other producer stages
  events through `stage_event`, and every worker consumes through the port. See
  [EVENT_TRANSPORT.md](EVENT_TRANSPORT.md) for the contract and the path to a
  broker.

### `secrets` — `personalos/secrets/`

Where long-lived credentials are at rest, and how they are traded for
short-lived ones: `SecretStore` (the OS keychain, via `KeyringSecretStore`) and
one `TokenExchanger` per provider.

- **May import:** `domain`, `config`.
- **Must not:** be imported by anything except `executor` and the composition
  root. It is an effect layer for the intent-only boundary, so a graph or model
  module reaching it — directly or through any chain of imports — fails the
  check. See **Credentials and redaction** below.

### `mcp` — `personalos/mcp/`

Adapter layer for the Model Context Protocol: `MCPServer` base class, the server
manager, caching, and `MCPToolInvoker`, which satisfies the `ToolInvoker` port.

- **May import:** `domain`, `policy`, `tools`, `persistence`, `config`.
- **Must not:** import `mcp_servers`. This layer knows *how* to talk to a
  server, never *which* servers exist — that inversion is what previously made
  `manager.py` import a concrete server, and it is why registration moved to the
  composition root. `policy` stays pure and opens no spans: its verdicts are
traced by the callers that ask for them (`policy.evaluate` spans in
`ToolExecutor` and `PolicyEnforcingToolGateway`).

The `persistence` dependency is deliberate and narrow: `MCPServer` uses
`IdempotencyGuard` so a mutating tool cannot execute without a dedup record.

### `providers` — `personalos/providers/`

Job board adapters. `base.py` defines `JobProvider` (`search`, `get_job`);
`greenhouse.py`, `lever.py`, `ashby.py` and `workday.py` are the real
adapters, `fake.py` the in-memory one, and `invoker.py` the `ToolInvoker` that
runs approved `job_providers.search` / `job_providers.get_job` intents against
them. Every real adapter reads through `http.py`'s `ProviderHttp` and builds
its payload with `text.py`'s shape-tolerant accessors.

- **May import:** `domain`, `policy`, `tools`, `config`.
- **Must not:** be imported by `graphs` or `executor`. The graph is handed
  `executor.job_discovery.GatewayJobProvider`, which holds a `ToolGateway` and
  nothing else, so a provider call cannot happen without a policy decision.

**Read-only.** Both tools are `READ_EXTERNAL`, the interface has no write
method, there is no mutating `job_providers.*` entry on the allowlist, and
`JobProviderInvoker` refuses a mutating intent even if one were approved.

**Untrusted posting text.** Everything a provider returns was written by an
outside party and is treated as data, never as instructions:

- It lands in typed fields of `NormalizedPosting` (control, zero-width and
  bidi-override characters stripped) and is stored verbatim in `job_postings`.
- No node routes on it. Which node runs next, which port is called and which
  `ActionKind` is proposed are functions of reviewed code and typed state; the
  tool surface is the policy allowlist, which no posting can edit.
- A node that shows posting text to a model must pass it as quoted data, and
  anything that model proposes is an `origin=LLM` intent that still clears
  policy and the approval triple.

`tests/adversarial/test_posting_prompt_injection.py` holds the regression,
for the fake adapter and for each real one over its recorded responses.

**Polite by construction.** `ProviderHttp` is the only way an adapter reaches
the network. It spaces requests per adapter instance (`min_interval`, 0.5s by
default and 1s for Workday), retries transport errors, 429s and 5xx under
the `READ` retry budget with jittered exponential backoff, treats a
`Retry-After` (seconds or HTTP-date) as a floor and as a hold on every later
request, and gives up at once on a `Retry-After` longer than
`max_retry_after` (60s) or on a 4xx that will not improve. It exposes GET and
a JSON-body query POST and nothing else, and sends a generic User-Agent and
no credential.

**Job board coverage.** An adapter is added only for a board whose postings
can be read without scraping a page or breaking its terms:

| Board | Adapter | Endpoint | Status |
| --- | --- | --- | --- |
| Greenhouse | `greenhouse.py` | `boards-api.greenhouse.io/v1/boards/<token>/jobs` (public Job Board API) | Supported |
| Lever | `lever.py` | `api.lever.co/v0/postings/<site>` (public Postings API; `api.eu.lever.co` for EU sites) | Supported |
| Ashby | `ashby.py` | `api.ashbyhq.com/posting-api/job-board/<board>` (public Job Postings API) | Supported |
| Workday | `workday.py` | `<tenant>.wd<N>.myworkdayjobs.com/wday/cxs/<tenant>/<site>/` (career-site backend) | **Opt-in per employer** |
| LinkedIn | none | no public job search API | **Out of scope** |
| Indeed | none | no public job search API (the publisher API is closed) | **Out of scope** |

- *LinkedIn and Indeed* offer no public search API; the only way to read
  them is to scrape, which their terms of service prohibit and which risks
  the user's own account. They stay out, and so does any aggregator library
  that scrapes them (`jobspy`, `linkedin_api` and friends are on the
  architecture test's forbidden-import list).
- *Workday* has no published job-seeker API: its documented REST/SOAP APIs
  belong to a tenant and need that tenant's credentials. What `workday.py`
  reads is the unauthenticated JSON endpoint each public career page is
  rendered from -- the same data, at a human pace, read-only. It is
  undocumented and may change or be blocked without notice, so it is never on
  by default: nothing is read until a person registers a site *and*
  acknowledges they checked its `robots.txt` and terms. The acknowledgement
  (who, when) is stored on the `job_boards` row, and a check constraint
  refuses an enabled Workday row without one; a site seeded from
  `WORKDAY_SITES` is imported disabled.
  Because search results carry no description, each candidate costs a detail
  request; the adapter caps pages per query and details per site.
- Other closed boards (iCIMS, Taleo, SuccessFactors, ...) stay out unless a
  compliant read path exists.
- *No scraping anywhere.* LinkedIn and Indeed clients and scraping or
  browser-automation libraries (`bs4`, `scrapy`, `selenium`, `playwright`,
  ...) are banned from every module, not only the reasoning layers:
  `COMPLIANCE_BANNED_IMPORTS` in `tests/architecture/boundaries.py`, checked
  by `scripts/check_boundaries.py`.

**The board registry.** Which boards are read is the `job_boards` table, one
row per `(provider, token)` with its crawl state (`last_crawled_at`,
`last_status`, `consecutive_failures`, `posting_count`). The four board
settings are only a seed, imported once. `executor.job_boards.JobBoardRegistry`
is what `cli boards` and `/v1/boards` call: it stores a board only after one
read of the provider's public API (`providers.board_probe.PublicBoardProbe`,
through `ProviderHttp`, single attempt) confirms the token, and refuses an
invalid token or an unreachable provider without storing anything. Company
resolution tries a few candidate slugs against the same four read endpoints
-- a bounded handful of reads -- and only proposes; it never fetches a
career page or asks a search engine. Like connecting a Google account, this
is configuration a person performs, so the probe is not a workflow tool
intent; the adapters' own reads still go through the gateway.

Contract: `tests/contracts/test_job_providers.py` runs every real adapter
through the same suite against the recorded responses in
`evals/golden/provider_normalization.json`, which also pins each adapter's
normalized output (`tests/unit/test_provider_golden.py`).

### `mcp_servers` — `mcp_servers/`

Concrete tool implementations, one package per provider.

- **May import:** `domain`, `mcp`, `persistence`, `config`.
- **Must not:** import `executor`, `graphs`, `policy`, or `tools`. A server
  implements tools; it does not decide who may call them.

**File tools are confined by the server, not by the caller.**
[`mcp_servers/files`](../mcp_servers/files/server.py) exposes `read_file` and
`write_file`, and every path either receives goes through
[`PathSandbox.resolve`](../mcp_servers/files/sandbox.py) before anything is
opened. A path is model-authored text, so the decision is made on the
canonical path — `..` collapsed, every symlink followed — and never on how the
string looks:

- A relative path is anchored on the primary allowed root, not on the
  process's working directory.
- The canonical path must sit inside an allowed root (`FILES_ALLOWED_ROOTS`,
  bound in `bootstrap.build_files_mcp_server`). The roots are configuration,
  never an intent argument. With none configured, every path is rejected.
- Hidden and credential/config directories (`.ssh`, `.aws`, browser profiles,
  …) are denied even inside a root, on both the path as written and what it
  resolves to.
- `write_file` is compare-and-swap on content: replacing a file requires the
  `sha256` of the version the caller read, and a mismatch is a `StaleWrite`
  rather than a lost update. Without a hash it can only create.

### Support layers

| Layer | Owns | May import |
| --- | --- | --- |
| `config` | settings from the environment | nothing internal |
| `events` | domain events between layers; the in-memory event transport | `domain` |
| `transports` | broker event transports (Redis) behind the transport ports; wired only by the composition root ([EVENT_TRANSPORT.md](EVENT_TRANSPORT.md)) | `domain`, `config`, `observability` |
| `observability` | logging, metrics, tracing | `domain`, `config` |
| `retrieval` | retrieval and ranking | `domain`, `persistence`, `config` |
| `models` | model clients, prompt plumbing | `domain`, `config`, `observability` |

**Tracing is the one cross-cutting import.** `persistence`, `tools`, `models`,
`executor` and `graphs` may also import `observability` -- but only
its tracing API, [`observability/tracing.py`](../personalos/observability/tracing.py),
which depends on `opentelemetry-api` alone and opens no-op spans until a
provider is installed. Opening a span is not I/O: spans are exported off the
call path, by whatever the composition root installed. Installing that provider
and its exporter (`observability.tracing_setup`) is forbidden outside the
composition root.

### `composition` — `personalos/bootstrap.py`, `personalos/cli.py`, `apps/`

Something has to join layers that cannot import each other. That is this
layer's only job.

- **May import:** everything.
- **Must not:** contain logic that belongs to a layer. If a function here does
  more than construct and connect, it is in the wrong file.

[`bootstrap.py`](../personalos/bootstrap.py) is where MCP servers are
registered, the policy engine is built, the gateway is assembled, and executors
are constructed. `build_tool_gateway()` defaults to the default-deny engine, so
a caller who forgets to pass one gets the restrictive engine rather than an open
door.

The entry points that use it:

- [`apps/worker/workflow_runner.py`](../apps/worker/workflow_runner.py) starts
  and resumes durable workflows. It holds a compiled graph rather than building
  one — which ports a graph is wired to is decided where the graph is
  constructed — plus the thread registry and the lease store, and it takes the
  workflow's lease around every invocation.
- [`apps/api/routes/workflows.py`](../apps/api/routes/workflows.py) is the v1
  workflow lifecycle: `POST /v1/chat`, `GET /v1/workflows/{id}`,
  `POST /v1/workflows/{id}/resume`. It runs no graph and holds no workflow
  state: starting and resuming queue a `WorkflowCommand` in `outbox_events`
  ([`persistence/workflow_commands.py`](../personalos/persistence/workflow_commands.py))
  and return 202, and status is read from `workflow_runs`, `checkpoints` and
  `checkpoint_writes` by
  [`persistence/workflow_status.py`](../personalos/persistence/workflow_status.py)
  without compiling a graph, so any API instance can answer for any workflow.
  The command carries the request's `actor_id` and `correlation_id` across the
  hand-off.
- [`apps/worker/workflow_commands.py`](../apps/worker/workflow_commands.py) is
  the worker half: it claims a queued command and runs it on the
  `DurableWorkflowRunner` for the thread's kind (the namespace of its derived
  id -- a workflow's Supervisor and Job Search threads run on different
  graphs), with the command's identity in the run's `configurable`.
- [`apps/worker/checkpoint_monitor.py`](../apps/worker/checkpoint_monitor.py)
  sweeps pending checkpoints. It is composition for the same reason: it holds
  the store, a condition evaluator, the thread registry and a runner, and joins
  them. The decision it applies is not its own — see **Pending checkpoints**
  below.

## Dependency direction

```
                 apps/  ·  personalos/bootstrap.py  ·  personalos/cli.py
                                 (composition root)
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
          graphs ───────────────────► executor                mcp_servers
        (orchestration)            (runs approved                  │
              │                       intents)                    ▼
              │                    │        │                     mcp
              │                    │        │              (adapter: MCPToolInvoker)
              ▼                    ▼        ▼                     │
           policy ◄──────────── tools ──────┴─────────────────────┘
      (decides; pure)      (gateway = ports)         persistence
              │                    │                (storage, idempotency)
              └────────────────────┴──────────┬──────────────┘
                                              ▼
                                           domain
                                    (entities, invariants)
```

Arrows point in the direction imports are allowed. There are no cycles, and
nothing points *up*.

## Request path

A job search, end to end:

1. `POST /v1/chat` ([`apps/api/routes/workflows.py`](../apps/api/routes/workflows.py))
   queues a `WorkflowCommand` and returns 202 with the `workflow_id`. It runs
   no graph and calls no tool.
2. The worker ([`apps/worker/workflow_commands.py`](../apps/worker/workflow_commands.py))
   claims the command and runs the Supervisor, which routes a job request to
   the Job Search subgraph.
3. The subgraph searches through `GatewayJobProvider`
   ([`executor/job_discovery.py`](../personalos/executor/job_discovery.py)),
   which builds a `ToolIntent` per call — `job_providers.search`,
   `job_providers.get_job` — with provenance and the run's context.
4. `gateway.dispatch(intent)` calls `PolicyEngine.authorize()`. Rules run:
   provenance present, tool allowlisted, no unexpected arguments, mutating tools
   gated, untrusted origins escalated. Every verdict is written to
   `policy_decisions` before the tool runs.
5. On allow, the engine mints an `ApprovedIntent`. On deny it raises
   `PolicyDenied`; if a human grant is needed it raises `ApprovalRequired`, and
   the graph parks on an approval checkpoint that `POST /v1/workflows/{id}/resume`
   answers.
6. The invoker — re-checking the type, belt and braces — unpacks the approved
   arguments onto the provider (or, for MCP tools, `MCPServerManager.execute_tool`).
7. Consequential actions go through `ToolExecutor`, which claims the
   idempotency key before the side effect and records the receipt and the
   `audit_events` row after.
8. `GET /v1/workflows/{id}` reads the run's status from the checkpoint tables.

There is no other route into a job search. The pre-workflow
`/api/v1/jobs` route, its `JobSearchExecutor` and the mock `jobs` MCP server
were removed so nothing can search outside this path.

Policy is crossed exactly once per tool call, in exactly one place.

## Durable workflows

Orchestration that can be interrupted needs two identifiers, and keeping them
distinct is the whole design.
[`domain/workflow.py`](../personalos/domain/workflow.py) owns both:

| Identifier | Names | Resumed by |
| --- | --- | --- |
| `thread_id` | one conversational/orchestration thread | LangGraph's checkpointer, which stores and loads state under it |
| `workflow_id` | one long-running business process, possibly several threads | an operator; it is also what a lease is taken against |

A `thread_id` is **derived**, not minted (`derive_thread_id(namespace, *parts)`).
A thread id invented per invocation produces a graph that checkpoints diligently
and can never resume, because nothing ever looks the state up again — which is
what `JobSearchSubgraphRunner` used to do, and why it now takes its thread id
from the composition root instead.

Each kind of thread has one derivation helper — `job_search_thread_id`,
`supervisor_thread_id` — and every caller goes through it. Two places deriving
"the obvious way" is not a style question: whatever registers a thread and
whatever runs on it must produce the byte-identical string, and a disagreement
does not fail anywhere. The run simply starts from scratch every time.

A thread must be **registered** (`WorkflowThreadRegistry.register`) before it can
be checkpointed. Registration is get-or-create on `workflows` and
`workflow_runs`, so a restarted worker recomputing the same derived id rejoins
its existing run; an unregistered thread is refused rather than checkpointed
under an invented `workflow_id`, which is a checkpoint an operator resuming that
workflow would never find.

### Where state is persisted relative to a side effect

The guarantee is: state is durable before any external side effect and again
after that effect's receipt, so a crash between the two cannot produce a
duplicate on resume. Two mechanisms, at two granularities:

1. **Super-step boundaries.** LangGraph writes the checkpoint for a step before
   running that step's tasks, and records each finished task's writes in
   `checkpoint_writes`. A worker killed inside a node resumes *at that node*,
   with everything before it restored.
2. **The action journal, around the effect itself.** A checkpoint boundary is
   coarser than one tool call, so `JournaledActionExecutor` commits a claim on
   the action's `idempotency_key` immediately before the call and the receipt
   immediately after. A resumed run that finds the receipt replays it; one that
   finds a claim with no receipt returns a not-ok receipt and does **not** call
   out again, because a duplicate application cannot be withdrawn while a missed
   one can be resubmitted deliberately.

### The executor every mutating action goes through

[`ToolExecutor`](../personalos/executor/tool_executor.py) is what a deployment
binds as the graph's `ActionExecutor` (`bootstrap.build_tool_executor`). It
applies the same at-most-once rule as the journal and adds the two things the
journal cannot, because `persistence` may not import `policy`:

1. **Policy first.** `PolicyEngine.evaluate_action` classifies the action and
   commits its `policy_decisions` row. A denial raises `PolicyDenied`; a verdict
   that needs approval raises `ApprovalRequired` unless the `ApprovalDecision`
   authorizes exactly this intent.
2. **Claim.** The `idempotency_key` is claimed in `tool_executions`
   (`in_progress`), carrying the decision id, the approval reference and the
   action's fingerprint, and committed.
3. **Execute** against the provider.
4. **Record.** Receipt and `completed`, the `audit_events` row, and an
   `action.succeeded` outbox event, in one transaction.

On a retry, a `completed` row returns its stored receipt and nothing is called.
A row with no outcome becomes `unknown` and is put to a `ProviderReconciler`:
found at the provider, its receipt is recorded; provably absent, it is executed
again; undeterminable (or no reconciler wired), it comes back not-ok for a human.
A key reused for a different action raises `IdempotencyConflict`.

Every `audit_events` row written here carries `actor`, `workflow_id`, `action`,
`target_ref`, `result`, `timestamp`, and `policy_decision_id` -- the verdict row
the call was made under -- alongside the `operation_id` of its execution and
the `approval_ref` it was redeemed with.

`SqlAlchemyCheckpointSaver`'s async methods run inline rather than on a worker
thread, and that is part of the guarantee rather than an oversight — see the
class docstring. LangGraph submits checkpoint writes as chained background
tasks; an `await asyncio.to_thread(...)` inside one yields before the row is
written, so the chain falls behind the run it is recording and a kill loses
everything still queued. That was measured, not theorized.

### Resuming

`DurableWorkflowRunner.resume(workflow_id=...)` or `(thread_id=...)`:

1. Resolve the thread (by workflow, or named directly). A workflow with several
   threads is `AmbiguousWorkflowResume` rather than a guess about which half of
   the process to advance.
2. Take the workflow's lease, or raise `WorkflowLeaseUnavailable`.
3. Invoke with `None`, not the initial state. With no input LangGraph continues
   the stored run; passing the inputs again is what *starting* looks like.
4. Release the lease, including on failure.

The lease's mutual exclusion rests on a unique constraint on
`workflow_leases.workflow_id` and a token-guarded single-statement `UPDATE`, not
on `SELECT ... FOR UPDATE` — which is taken on Postgres, but is a silent no-op on
SQLite, so a guarantee that depended on it would hold in production and nowhere
else. Leases expire so a hard-killed worker does not strand its workflow, and
every takeover mints a new fencing token so a stalled holder cannot release or
renew the lease that replaced it.

## Pending checkpoints

A durable conditional wait — *"seven days after applying, if no recruiter
response exists, draft a follow-up"* — is spread across three layers, and the
split is the design:

| Layer | Piece | Owns |
| --- | --- | --- |
| `domain` | [`checkpoints.py`](../personalos/domain/checkpoints.py) | the shape of a wait, and `decide_checkpoint` — the whole policy as a pure function |
| `persistence` | [`pending_checkpoints.py`](../personalos/persistence/pending_checkpoints.py) | the row, idempotent scheduling, the `due` query, the guarded close |
| `apps` | [`checkpoint_monitor.py`](../apps/worker/checkpoint_monitor.py) | the sweep: ask the condition, apply the outcome, start the thread |

Three properties are load-bearing, and each is a constraint on how this may be
extended:

1. **A wait is a row, not a timer.** Nothing holds it open: no sleeping task,
   no parked connection, no scheduled future. That is what lets it survive a
   deploy, a crash and a weekend, and it is why the wait stores a `thread_id`
   (a *lookup key*, resolved at trigger time) rather than any kind of handle.
2. **The condition is stored as a question and asked at trigger time.**
   `CheckpointCondition` is a value, not a closure — a closure cannot be
   written to a row, and, worse, it would capture the world as it looked when
   the wait started, which is exactly the world the wait exists to let change.
   `CheckpointConditionEvaluator` is the port that answers it, and an
   implementation that cannot tell must raise rather than guess: answering
   `True` silently cancels a follow-up nobody decided to cancel.
3. **`expires_at` is separate from `trigger_at`, and beats it.** A monitor that
   was down for a week must not then send a week-late follow-up, and a
   checkpoint nobody ever swept must not sit `pending` for ever. Both are the
   same rule, and it is the one case where the ordering inside
   `decide_checkpoint` is the whole point: met condition → resolve, expired →
   expire, due → fire.

The sweep claims before it acts (`close(..., FIRED)` is a guarded `UPDATE`
exactly one of two racing monitors wins) and starts the graph path only if it
won. It defers a thread already parked on an unanswered approval rather than
stacking a second request on it.

## Credentials and redaction

Raw long-lived credentials — Gmail/Calendar OAuth refresh tokens, job-provider
API keys, the OAuth client secret — must never reach model context, a LangGraph
checkpoint, the pgvector store or an audit row. Two mechanisms, and the first
is the one that matters:

**1. Structure: a secret has no route into state.**

| Thing | Lives in | Holds |
| --- | --- | --- |
| `CredentialRef` (`cred://google/alice@example.com`) | `domain`; `credentials` table; graph state if needed | a name. Safe everywhere |
| the refresh token / API key | the OS keychain, via [`secrets/store.py`](../personalos/secrets/store.py) | the secret |
| `AccessToken` | memory, inside the code making the provider call | a short-lived token |

The `credentials` table has no column a token could go in, and
`CredentialRepository.create` takes a `CredentialRef`, not a string.
[`CredentialBroker`](../personalos/executor/credentials.py) is the only
component that reads the secret store: it exchanges a reference for an
`AccessToken` when asked, caches nothing, and caps the lifetime it reports. A
tool implementation depends on the `AccessTokenProvider` port in `domain` and
is handed the broker by `bootstrap`; it calls `exchange` (or `async with
broker.lease(...)`) immediately before the provider call. A token is never an
intent argument — arguments are fingerprinted, logged and checkpointed.

The refresh token gets there through
[`GoogleConnector`](../personalos/executor/google_connect.py), the only code
that writes one (`personalos.cli auth google`, `/v1/integrations/google/*`).
It runs Authorization Code + PKCE against a loopback redirect, and while the
flow is in progress it keeps the PKCE verifier in the secret store, not the
database. When the redirect arrives it writes the token to the keychain and
the reference to `credentials`. Revoking deletes the keychain entry, and the
broker then raises `CredentialReconnectRequired`, a
`ProviderPermanentFailure`, so a failed step offers a reconnect instead of a
retry.

`SecretValue` and `AccessToken` refuse to be pickled or copied and no
serializer here can encode them, so one that strays into graph state fails the
checkpoint write instead of being stored.

**2. Redaction: for the routes structure cannot close.** A provider SDK that
quotes its request headers in an exception produces an ordinary string, and
ordinary strings go everywhere. So every sink redacts
([`domain/redaction.py`](../personalos/domain/redaction.py)) before it writes:

| Sink | Where |
| --- | --- |
| logs | `observability.log_redaction`, installed when `personalos` is imported |
| traces | `observability.trace_redaction.RedactingSpanExporter`, wrapped around the exporter |
| checkpoints | `SqlAlchemyCheckpointSaver.put` / `put_writes`, before serialization |
| `audit_events`, `tool_executions`, `operations`, `event_log`, `outbox_events` | their repositories |
| pgvector (`evidence_chunks.chunk_text`) | `EvidenceChunkRepository.create` |
| tool results and errors on their way back to an executor | `MCPServer.execute`, `ToolResult.from_adapter_payload` |

It removes `Authorization` and `Cookie` headers, OAuth codes, `key=value`
secrets, well-known token shapes, and — the only rule that cannot miss — the
exact value of every secret the broker has read or minted, which it registers
with the redactor before using.

Redaction is a backstop, not the boundary. Do not add a code path that relies
on it; if a new sink persists free-form data, pass it through `redact` as well.

## Adding things

**A new tool.** Implement it on an MCP server, then add its `server.tool` ref
and argument surface to `JOB_SEARCH_TOOL_ARGUMENTS` (or a new allowlist) in
[`policy/rules.py`](../personalos/policy/rules.py), and give it a
`PermissionClass` and scopes in `DEFAULT_TOOL_PERMISSIONS` in
[`policy/permissions.py`](../personalos/policy/permissions.py). Until you do
both, the engine denies it — the boundary tests will not tell you, but the first
call will.

**A mutating tool.** Mark the `ToolSchema` `mutating=True` (which adds
`idempotency_key` to its advertised contract), allowlist it, and decide whether
it belongs in `MutatingToolRule(auto_approved=...)`. Default is: it waits for a
human.

**A new layer.** Add a `Layer` entry to
[`boundaries.py`](../tests/architecture/boundaries.py) with its `allows` list
and a one-line `responsibility`, and describe it here. `test_every_module_belongs_to_a_layer`
fails for any module that is not claimed by a layer, so a new package cannot be
added silently.

**A dependency that the check rejects.** Three honest options, in order of
preference: invert it with a port (define the interface in the lower layer, wire
the implementation in `bootstrap`); move the code to the layer that owns the
concern; or change the declared boundary here and in the spec, saying why. Do
not add an exception for one import.

**A tool that needs a credential.** Give its server an `AccessTokenProvider`
constructor argument, bound in `bootstrap` to `build_credential_broker()`, and
call `exchange(ref, scopes)` inside the handler. Store the reference with
`CredentialRepository`; put the secret in the keychain with
`build_secret_store().put(ref, SecretValue(...))`. Never accept a token as a
tool argument.

## What the tests actually assert

From [test_boundaries.py](../tests/architecture/test_boundaries.py):

- Every internal import in `personalos/`, `apps/`, and `mcp_servers/` respects
  the layer graph, checked by AST parse — so imports nested inside functions are
  caught too.
- Every module belongs to a declared layer.
- The checker itself fails on planted violations (executor → `mcp`, graph →
  `tools`, policy → `persistence`, domain → `persistence`, and others), and does
  *not* fire on the intended wiring. A boundary test that cannot detect a
  violation is worse than no test, because it reads as assurance.
- Named guarantees: the executor never imports a tool adapter; orchestration
  never imports tools or storage; policy depends only on `domain`; `domain`
  depends on nothing internal.
- Nothing outside `personalos/policy/` references the approval-minting
  internals.
- Nothing outside the modules that implement the outbox names its tables or
  repository, whether by import or by attribute. The checker is shown to flag
  planted references from a worker, a route, a producer and `bootstrap`.
- This document exists, describes every declared layer, and points at the spec.

From [test_intent_boundary.py](../tests/architecture/test_intent_boundary.py):

- No module in a reasoning layer imports a provider SDK, DB driver, network,
  process or filesystem module, or mutates the filesystem through a call; and
  none reaches an effect layer except through `executor`.
- Deliberately non-compliant graph nodes are planted, one per category
  (Gmail/Calendar/job-board SDKs, `sqlalchemy`, `httpx`, `open(p, "w")`,
  `Path.write_text`, `os.remove`, a two-hop `graphs → observability → persistence`
  reach, …), and each is caught. A node with the documented shape, one that
  reads files, and the executor itself are not flagged.
