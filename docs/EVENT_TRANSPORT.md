# Event Transport

How asynchronously dispatched events get from the producer that staged them to
the worker that handles them, which guarantees every transport has to give, and
what changes when events travel through the optional Redis broker instead of
straight from the Postgres outbox.

There are two production transports, chosen by configuration:

- **`EVENT_TRANSPORT=postgres`** (the default, and the right one for a
  single-user install): the worker claims events straight from the outbox with
  `SELECT ... FOR UPDATE SKIP LOCKED`.
- **`EVENT_TRANSPORT=redis`**: the outbox is still where every event is
  written and still the source of truth, but a relay in the worker publishes
  each committed row to Redis, and the worker delivers from Redis. It exists
  for a future multi-process or multi-machine setup, and to prove the ports
  are not Postgres-shaped. See [Switching to the Redis broker](#switching-to-the-redis-broker).

The enforced version of this document is spread over three places:

- the ports, [`personalos/domain/event_transport.py`](../personalos/domain/event_transport.py);
- the contract suite every transport passes,
  [`tests/contracts/test_event_transport.py`](../tests/contracts/test_event_transport.py);
- the import rule that keeps the outbox an implementation detail,
  `OUTBOX_INTERNALS` / `OUTBOX_OWNERS` in
  [`tests/architecture/boundaries.py`](../tests/architecture/boundaries.py).

## The shape

```
producer ──stage_event / publish──▶ EventPublisher ┐
                                                   │  transport: the Postgres outbox (default),
worker   ◀──claim / ack / nack / dead_letter────── EventConsumer ┘  Redis (fed by the relay), in-memory in tests
   │
   └─▶ handler(EventEnvelope)  ──▶ IdempotentConsumer (consumed_events, same txn as the effect)
```

With `EVENT_TRANSPORT=redis`:

```
producer ──stage_event (same txn as the mutation)──▶ outbox_events
                                                        │ OutboxRelay: claim → publish → ack
                                                        ▼
worker   ◀──claim / ack / nack / dead_letter────── RedisEventTransport
```

| Piece | Where | Knows the transport? |
| --- | --- | --- |
| `EventEnvelope` | `personalos/domain/events.py` | No. Identical on every transport. |
| `EventPublisher`, `EventConsumer`, `Delivery`, `FailureOutcome`, `classify_failure` | `personalos/domain/event_transport.py` | No. These are the ports. |
| `EventOutbox` (Postgres/SQLite) | `personalos/persistence/event_outbox.py` | Yes. First implementation. |
| `InMemoryEventTransport` | `personalos/events/memory.py` | Yes. Second implementation, for unit tests. |
| `RedisEventTransport` | `personalos/transports/redis_streams.py` | Yes. The broker implementation. |
| `OutboxRelay` | `apps/worker/event_relay.py` | Yes. Moves committed outbox rows to the broker. |
| `OutboxDispatcher` | `apps/worker/outbox_dispatcher.py` | No. It is typed against `EventConsumer`. |
| `EventRouter`, `ApplicationTransitionHandler` | `apps/worker/event_routing.py` | No. They take an `EventEnvelope`. |
| `IdempotentConsumer` (`consumed_events`) | `personalos/persistence/event_inbox.py` | No. It belongs to the effect's database, not to the transport (see below). |
| Wiring | `personalos/bootstrap.py` (`build_event_consumer`, `build_event_broker`, `build_event_backlog`) | Yes. It is the only place that picks a transport, from `settings.event_transport`. |

Graphs never see events directly. They get one as a resume value or as graph
input (`{"event": <envelope>}`) through a `WorkflowCommand` that `EventRouter`
queues.

### Who may touch the outbox tables

Only the modules that implement the outbox may name `OutboxEventModel`,
`ConsumedEventModel` or `OutboxEventRepository`. That covers
`persistence.models` and `persistence.repositories` (where they are defined),
`persistence.event_outbox` (the transport), `persistence.event_inbox` (the
consumer inbox), `persistence.event_failures` (the operator's view of parked
events) and `persistence.workflow_commands` (the workflow-command queue, which
uses the same table under its own lease). The check runs on the AST, so it
covers names imported directly and names reached as an attribute of an imported
module. It runs in `pytest tests/architecture` and in
`python scripts/check_boundaries.py`.

Producers inside `persistence` that write an event in their own transaction go
through `stage_event` (enveloped) or `stage_raw_event` (the older bare-payload
shape some consumers still read). They do not construct the row themselves.

## The contract

Every implementation passes `tests/contracts/test_event_transport.py` unchanged.
That covers four runs: `memory`, `outbox-sqlite`, `outbox-postgres`
(`SKIP LOCKED`, skipped when no Postgres is reachable) and `redis` (a
`redis-server` the tests start when one is installed, otherwise `fakeredis`).
CI provides Postgres and installs `redis-server`, and fails if either run is
skipped. A new transport is added by giving the suite a builder in
`TRANSPORTS`.

**Envelope.** What `claim` hands out compares equal to what was published, field
for field.

**Publish deduplication.** Publishing a `dedupe_key` the transport already holds
stores nothing and returns `Published(duplicate=True)` with the first copy's
`event_id`. The suite only checks an *immediate* re-publish, plus a re-publish
after delivery. That is the minimum a broker with a bounded dedupe window can
meet. It is a courtesy to producers. Correctness comes from the consumer side.

**At-least-once delivery.** `claim` leases one ready event for the consumer's
visibility timeout. If the event is not settled before the lease lapses, it is
delivered again with `attempt + 1`. An acked event is never delivered again. A
lease that lapses `max_attempts` times without being settled dead-letters the
event, so a handler that keeps crashing its worker is eventually given up on.

**Effects happen once because consumers deduplicate.** Handlers are idempotent on
`dedupe_key`, never `event_id`. `IdempotentConsumer` records
`(consumer, dedupe_key)` in `consumed_events` in the same transaction as the
effect. This stays in Postgres whatever carries the events: the record has to
commit atomically with the effect, and the effect is a Postgres write.

**Nack.** `nack(delivery, error)` asks `classify_failure` what to do, so every
transport makes the same decision:

| Error | Outcome |
| --- | --- |
| `ValidationFailed` (poison) | `QUARANTINED` on the first failure, no retry |
| non-retryable `PersonalOSError` (terminal) | `DEAD_LETTERED`, no retry |
| anything else, budget left | `RETRY_SCHEDULED`; claimable again after exponential, jittered backoff, never sooner than the error's `Retry-After` |
| anything else, last attempt | `DEAD_LETTERED` |

An event that is backing off does not hold up the events behind it.

**Explicit dead-letter.** `dead_letter(delivery, reason)` parks the event for an
operator straight away, whatever budget it has left.

**Stale deliveries settle nothing.** Suppose a lease lapsed and another consumer
claimed the event. The old holder's `ack` then returns `False`, its `nack`
returns `CLAIM_LOST`, and its `dead_letter` returns `False`. The current holder
is unaffected. A lapsed lease that nobody has reclaimed can still be settled by
its holder.

**Ordering, which is deliberately weak.** One consumer that claims and settles one
event at a time sees ready events in publish order. Nothing is promised beyond
that. Concurrent consumers interleave, a retry moves an event behind newer ones
until its backoff passes, and a lapsed lease is redelivered whenever it is next
claimed. **Handlers must not depend on order.** If order matters, the handler
works it out from the payload (for example, `ApplicationRepository.update_status`
refuses a transition the lifecycle does not allow from the current status).

**Concurrency.** Racing consumers never hold the same event at once.

**Duplicates change state once.** Publishing the same fact twice, a
redelivery after a worker died between effect and ack, and a stale copy handled
again all end in one state change through the real `IdempotentConsumer`.

**A restart loses nothing.** Each durable transport restarts in the suite: the
database ones drop every connection, the Redis one has its broker killed with
`SIGKILL` and started again over the same data. Events published before come
back, a leased one is redelivered once its lease lapses, and an acked one is
not delivered again.

**Not in the contract** (each one is Postgres-specific today, or an operator
concern):

- Subscription filters. The outbox's `exclude_types` is how the event dispatcher
  stays off `workflow.command` rows. A consumer's filter is fixed when it is
  built.
- Operator requeue (`EventOutbox.requeue`, `InMemoryEventTransport.requeue`).
- Listing parked events (`EventFailureStore`).
- Workflow attribution of a dead-lettered event (`outbox_events.workflow_id`).
- Quarantining an envelope that cannot be read at claim time. A broker adapter
  should do the same when a message fails to deserialize.

## Why Redis, and not NATS JetStream

The backlog left the choice open. Redis was picked for three reasons, each
checked against the contract suite rather than assumed:

1. **The contract runs unchanged.** The contract is lease-based and
   clock-driven: a lease lapses after the visibility timeout, a nack comes back
   after a jittered backoff, a stale holder's ack is refused. JetStream keeps
   all three on the server. `AckWait` and `nak(delay)` run on the server's
   clock, so the suite's hand-moved clock cannot drive them, and a superseded
   delivery's late ack is accepted, which breaks
   `test_a_delivery_reclaimed_by_another_consumer_cannot_be_settled_by_the_first`.
   Redis runs Lua atomically, so each rule is a few lines of script against the
   transport's own clock, with the same lease token the outbox uses.
2. **The ports stay synchronous.** `nats-py` is asyncio-only; the ports and the
   outbox are synchronous. `redis-py` is synchronous and already a dependency
   (the MCP response cache uses it).
3. **One small, familiar server.** A single Redis with an append-only file is
   enough for the multi-process case this is for, and it is a common piece of a
   self-hosted stack. JetStream's strengths (replicated streams, subject
   filters, a native dedupe window) matter more past one machine, and the ports
   leave room for a JetStream adapter later.

## Semantics by transport

| | Postgres outbox (default) | Redis (`RedisEventTransport`) |
| --- | --- | --- |
| **Atomic with the producer's mutation** | Yes. `stage_event` joins the producer's transaction. | Through the outbox. A broker cannot join a Postgres transaction, so producers still `stage_event`, and `OutboxRelay` publishes each row after it commits. |
| **Publish dedupe** | Unique `dedupe_key`, for as long as the row exists (no window). | `<prefix>:dedupe:<key>`, set in the same script as the `XADD`. It lives while the event is unsettled, then `EVENT_BROKER_RETENTION_SECONDS` (7 days) longer: that is the window. |
| **Claim / lease** | `SELECT … FOR UPDATE SKIP LOCKED`, lease = `visibility_timeout` | A Lua script pops the lowest publish sequence from `<prefix>:ready` and records it in `<prefix>:inflight` with the claim time, lease = `visibility_timeout` on the transport's clock. Not `XREADGROUP`/`XAUTOCLAIM`: their idle time is the server's clock, and streams have no delayed redelivery. |
| **`attempt`** | `outbox_events.attempts` | `attempts` in the event's hash, incremented by the claim script |
| **Ack** | Conditional `UPDATE` on `(id, status, claimed_at)` | Script, conditional on `(status, lease token)` |
| **Stale settle refused** | Yes: the claim stamp is the token. | Yes: a lease counter is the token. |
| **Delayed retry (backoff)** | `available_at` | `<prefix>:delayed`, scored by when the backoff ends; the claim script moves due events back to `ready` under their original sequence. |
| **Lapsed-lease budget** | `attempts > max_attempts` dead-letters at claim | The same check, in the claim script |
| **Dead-letter / quarantine** | A status on the row, with `last_error`, `failed_at`, `workflow_id` | A status in the event's hash, plus an entry on the `<prefix>:dead_letter` / `<prefix>:quarantined` stream with the error, the attempts, the workflow (or correlation) id and the envelope |
| **Ordering** | `(created_at, id)`. Contract FIFO holds. | Publish sequence among ready events. Contract FIFO holds, and a retried event keeps its place once its backoff ends, as on the outbox. With one relay and one consumer, a workflow's events arrive in the order they were staged (`test_one_relay_and_one_consumer_keep_a_workflow_s_events_in_order`). |
| **Replay** | None. Dispatched rows stay until retention removes them (30 days by default, [BACKUP_AND_RETENTION.md](BACKUP_AND_RETENTION.md#retention)), but there is no API to replay them, and `event_log` is the durable history. | `XRANGE` over `<prefix>:stream`, trimmed to about `stream_maxlen` (100,000) entries. There is no replay command; a replay is safe because the inbox dedupes it. |
| **Durability of an acked publish** | Postgres commit | The compose service runs `appendonly yes` and `appendfsync always`, so a publish the relay saw succeed is on disk. The tests `SIGKILL` the broker to hold it to that. |
| **Client style** | Sync (SQLAlchemy) | Sync (`redis-py`) |

Times on Redis come from the transport's clock (naive UTC, like the outbox's),
so workers on several machines need synchronized clocks, exactly as the
outbox's leases already require.

### What changes with the broker, and what was done about each

1. **Dedupe gets a window.** On the outbox, a re-publish of the same fact is
   dropped for as long as the row exists. On Redis it is dropped while the
   event is unsettled and for the retention window after. A fact re-published
   after that is delivered again. That is safe because every state-changing
   consumer goes through `IdempotentConsumer` or a deduplicated command
   (`EventRouter`), keyed on `dedupe_key` (and a redelivery of the same
   `event_id` carries the same key). Every handler in `build_outbox_dispatcher`
   is idempotent on `dedupe_key`.
2. **Publishing stays atomic with the mutation, through the outbox.** No
   producer calls the broker. The relay claims a committed row, publishes it,
   and only then marks it dispatched. A broker outage leaves rows waiting in
   the outbox: nothing is lost, and no producer's transaction waits on the
   broker. The relay pings the broker before it claims, so an outage costs no
   row any retry budget. A publish that fails anyway is nacked and comes back
   after a backoff, from a budget of `RELAY_MAX_ATTEMPTS` (100), not a
   delivery's. A relay that dies between publishing and marking the row is
   covered too: the row is relayed again when its lease lapses, and the broker
   drops the second copy as a duplicate.
3. **Ordering** is the contract's weak version on both. Concurrent consumers,
   retries and lapsed leases reorder; handlers must not depend on order.
4. **Replay becomes possible** (`XRANGE`). A replay redelivers effects that have
   already landed, and the inbox dedupes them.
5. **Operator surfaces are split.** `RedisEventTransport.requeue(event_id)`
   puts a broker-parked event back in line with a fresh budget, and
   `parked(status)` lists the dead-letter streams. `EventFailureStore` (the
   `GET /v1/failures/events` API and the UI) still lists only events parked
   *in the outbox*, which on this transport means the relay gave up on them.
   Events parked *in the broker* are not in that view yet: see
   [What is not done](#what-is-not-done).
6. **Workflow attribution of a dead letter** is a hint on Redis: the
   `workflow_id` the payload names, else the correlation id. The outbox looks
   up the registered workflow in the database, and a broker transport cannot.

## Switching to the Redis broker

Configuration only. No producer, graph, node or handler changes, and
`test_switching_the_transport_is_configuration_only` runs the same producer,
the same builders and the same handlers over both transports to check it.

| Setting | Default | Meaning |
| --- | --- | --- |
| `EVENT_TRANSPORT` | `postgres` | `postgres` or `redis` |
| `EVENT_BROKER_URL` | empty (uses `REDIS_URL`) | The broker |
| `EVENT_BROKER_PASSWORD_FILE` | empty | A file holding the broker password, which replaces any in the URL. Read only when the transport is `redis`. |
| `EVENT_BROKER_PREFIX` | `{personalos:events}` | Prefix of every broker key; the braces keep them in one cluster slot |
| `EVENT_BROKER_RETENTION_SECONDS` | `604800` (7 days) | How long a delivered event and its dedupe key stay in the broker |

With compose, `echo EVENT_TRANSPORT=redis >> .env.compose` and
`docker compose --profile broker up -d`. The `broker` profile adds Redis on the
internal network only, with a generated password, the append-only file and a
health check ([CONTAINERS.md](CONTAINERS.md#optional-services)).

What the worker does differently is in `bootstrap`. `build_event_consumer`
hands the dispatcher the broker instead of the outbox, and `build_event_relay`
adds the relay loop. Workflow commands stay on Postgres: they are a command
queue run under workflow leases, not an event stream, and the relay leaves
them out. The consumer inbox (`consumed_events`) stays too: it commits with
the effect.

**Background discovery shares the instance.** With `EVENT_TRANSPORT=redis`
(and `DISCOVERY_STATE=auto`, the default) the job crawl keeps its queue,
board locks and per-host token buckets on the same broker, under its own
prefix, `{personalos:discovery}` (`apps/worker/discovery_state.py`). None of
it is durable state: Postgres decides what is due and who holds a board, so
flushing those keys costs one re-queue on the next sweep. Each board's
seen-set (`:seen:<board>`, `:validators:<board>`) lives there too, and is
mirrored on the `job_postings` and `job_boards` rows: flushing it costs one
crawl that reads the mirror from Postgres instead.

**Posting events.** The job catalog stages `posting.discovered`,
`posting.changed`, `posting.closed` and `posting.reopened`
(`personalos.domain.discovery.PostingEventType`) through `stage_event`, in the
transaction that writes the posting, with `subject_ref`
`job_posting:<uuid>` and a payload of ids, identity, content version and
cross-post key. They are relayed like every other outbox row; a consumer
subscribes by type. The worker's match consumer (`PostingMatchHandler`,
inbox name `posting_matches`) takes all four when `POSTING_MATCHES_ENABLED`.

**Match digests.** `postings.matched` (source `posting_matches`, `subject_ref`
`user:<uuid>`) is staged once per candidate per
`POSTING_MATCH_DIGEST_SECONDS` with the APPLY and MAYBE matches no earlier
digest listed: match and posting ids, title, company, recommendation, score.
No evidence text. Nothing consumes it by default; it starts no run and asks
for no approval.

**Cutting over.** Events still `pending` in the outbox when you switch to
Redis are relayed, not lost. Switching back is safe once the broker's backlog
is zero. An event still in the broker when the worker stops relaying is
delivered only by a worker running with `EVENT_TRANSPORT=redis`.

**Metrics.** The same series on both transports, so the N2 dashboards and
alerts need no change:

- `personalos.outbox.deliveries` and the `outbox_delivery` retries come from
  `OutboxDispatcher`, which is the same code on both.
- `personalos.outbox.backlog`, `personalos.outbox.oldest_pending.age` and
  `personalos.outbox.parked` come from `build_event_backlog`. On Redis that is
  the outbox's rows not yet relayed plus the broker's own, so an outage shows
  up as a growing backlog and fires `OutboxBacklogGrowing`. If the broker
  cannot be read, the gauges count the outbox alone and keep reporting.

## What is not done

- **The failures API and UI do not list events parked in the broker.** Use
  `RedisEventTransport.parked()` and `requeue()` from a shell. Porting
  `EventFailureStore` to read the dead-letter streams is the next step if the
  broker is used in earnest.
- **Subscription filters** (`exclude_types`) are not supported on the broker.
  Nothing needs them: the relay already leaves out workflow commands.
- **Redis Cluster and replication** are untested. Every key shares one hash
  tag, so the scripts stay in one slot. The scripts build per-event keys
  from that prefix instead of declaring them, which a single node and a
  single-slot cluster accept.

## Adding a transport, in short

Implement `EventPublisher` and `EventConsumer` in `personalos/transports/` (an
effect layer: `domain`, `config` and `observability` only), subclass `Delivery`
to carry your receipt, decide nacks with `classify_failure`, report a
`TransportBacklog`, add a builder to the contract suite, and wire it in
`bootstrap`. `RedisEventTransport` is the worked example. If you find yourself importing
`OutboxEventModel` anywhere else, the boundary check will tell you that you are
building the wrong thing.

Trace context rides inside the envelope (`EventEnvelope.trace_context`, a W3C
`traceparent`/`baggage` carrier), so a transport that stores and returns
envelopes whole carries it with nothing extra, and the dispatcher's
`event.deliver` span continues the producer's trace from it. The Postgres
outbox fills it in (`observability.tracing.inject_trace_context()`) when it
stages an envelope the producer left it empty on; a new transport's `publish`
should do the same. The in-memory transport does not, because the `events`
layer imports nothing but `domain`. Do not move the context into broker headers
unless you also read it back from them.
