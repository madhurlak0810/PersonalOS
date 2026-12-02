"""The Redis transport: events published to a Redis stream, leased and settled by Lua scripts.

`RedisEventTransport` is an `EventPublisher` and an `EventConsumer`
(`personalos.domain.event_transport`) with the outbox's semantics, and passes
the same contract suite (`tests/contracts/test_event_transport.py`). In a
deployment it is fed by the outbox relay (`apps.worker.event_relay`): producers
still stage events in `outbox_events` inside their own transaction, the relay
publishes each committed row here and only then marks it dispatched, so a
Redis outage delays events but never loses one and never blocks a producer.

**Why Redis and not NATS JetStream** (docs/EVENT_TRANSPORT.md has the long
form). The contract is lease-based and clock-driven: a lease lapses after the
visibility timeout, a nack is redelivered after a jittered backoff, a stale
holder's ack is refused. JetStream keeps all three on the server -- `AckWait`
and `nak(delay)` run on the server's clock, and a late ack from a superseded
delivery is accepted -- so the suite could not run against it unchanged, and
`nats-py` is asyncio-only behind synchronous ports. Redis runs Lua atomically,
so every one of those rules is a few lines of script against the transport's
own clock, through the synchronous `redis` client the project already
depends on.

**What lives where.** All keys share the hash-tagged `prefix` (default
`{personalos:events}`), so they sit in one slot:

- `<prefix>:stream` -- the stream every published event is `XADD`ed to: the
  durable, replayable log (`XRANGE`), trimmed to roughly `stream_maxlen`.
- `<prefix>:ev:<event_id>` -- a hash per event: the envelope, its publish
  sequence, status, attempts, current lease token, last error.
- `<prefix>:ready` (score: publish sequence), `<prefix>:delayed` (score: when
  a backoff ends) and `<prefix>:inflight` (score: when the lease started) --
  sorted sets that say which events can be claimed, which are backing off and
  which are leased. A stream consumer group cannot do this part: `XAUTOCLAIM`
  measures idle time on the server's clock and streams have no delayed
  redelivery, so backoff would be lost.
- `<prefix>:dedupe:<dedupe_key>` -- the event id a fact was published as. It
  lives as long as the event is unsettled, then `retention` longer: that is
  the publish-dedupe window. Consumers still deduplicate
  (`IdempotentConsumer`), as on every transport.
- `<prefix>:dead_letter` and `<prefix>:quarantined` -- streams that parked
  events are `XADD`ed to, with the error and the workflow they name: the
  dead-letter path an operator reads. `requeue` puts one back in line.

Times are the transport's `clock` (naive UTC, like the outbox's), passed into
each script, so several workers must keep their clocks in sync (NTP) exactly as
they must for the outbox's leases.

Durability is Redis's: run it with `appendonly yes` and `appendfsync always`
(the compose service does) so a publish the relay saw acknowledged survives a
broker crash. A publish lost anyway is not lost to the system: its outbox row
is the source of truth, and an operator can replay it.
"""

import json
import logging
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from personalos.domain.event_transport import (
    Delivery,
    DeliveryFailure,
    FailureOutcome,
    Published,
    TransportBacklog,
    classify_failure,
    lapsed_lease_error,
)
from personalos.domain.events import EventEnvelope
from personalos.domain.failures import describe_exception
from personalos.domain.redaction import redact_text
from personalos.domain.retry_policy import EVENT_DELIVERY, RetryPolicy
from personalos.observability import tracing
from personalos.observability.tracing import Attr

logger = logging.getLogger(__name__)

#: Same lease as the outbox's, so a handler written for one fits the other.
DEFAULT_VISIBILITY_TIMEOUT = timedelta(minutes=5)

#: Every key this transport writes starts with this. The braces are a Redis
#: Cluster hash tag: every key lands in the same slot, so the scripts can
#: touch all of them atomically.
DEFAULT_PREFIX = "{personalos:events}"

#: How long a settled event (and its dedupe key) is kept after it settled.
DEFAULT_RETENTION = timedelta(days=7)

#: Roughly how many entries the event stream keeps (`XADD MAXLEN ~`).
DEFAULT_STREAM_MAXLEN = 100_000

_EPOCH = datetime(1970, 1, 1)

#: Event statuses as stored in each event's hash: the outbox's names.
PENDING = "pending"
IN_PROGRESS = "in_progress"
DISPATCHED = "dispatched"
DEAD_LETTER = "dead_letter"
QUARANTINED = "quarantined"
PARKED = (DEAD_LETTER, QUARANTINED)


# --- Scripts -----------------------------------------------------------------------
#
# Each runs atomically on the server. ARGV[1] is always the key prefix. Times
# are milliseconds since the epoch, from the transport's clock.

_COMMON = """
local p = ARGV[1]
local function ev_key(id) return p .. ':ev:' .. id end

local function is_current(id, lease)
  local f = redis.call('HMGET', ev_key(id), 'status', 'lease')
  return f[1] == 'in_progress' and f[2] == lease
end

local function unschedule(id)
  redis.call('ZREM', p .. ':ready', id)
  redis.call('ZREM', p .. ':delayed', id)
  redis.call('ZREM', p .. ':inflight', id)
end

local function park(id, status, err, now, workflow_id)
  local ev = ev_key(id)
  redis.call('HSET', ev, 'status', status, 'last_error', err, 'failed_at', now,
             'workflow_id', workflow_id)
  redis.call('HDEL', ev, 'lease', 'claimed_at', 'available_at')
  unschedule(id)
  redis.call('ZREM', p .. ':unfinished', id)
  redis.call('SADD', p .. ':parked:' .. status, id)
  local f = redis.call('HMGET', ev, 'type', 'dedupe_key', 'attempts', 'envelope')
  redis.call('XADD', p .. ':' .. status, '*',
             'event_id', id, 'type', f[1], 'dedupe_key', f[2], 'attempts', f[3],
             'error', err, 'workflow_id', workflow_id, 'failed_at', now, 'envelope', f[4])
end

local function ready_again(id)
  local seq = redis.call('HGET', ev_key(id), 'seq')
  if seq then redis.call('ZADD', p .. ':ready', seq, id) end
end
"""

# ARGV: prefix, dedupe_key, event_id, type, envelope_json, now, stream_maxlen
_PUBLISH = _COMMON + """
local dedupe = p .. ':dedupe:' .. ARGV[2]
local existing = redis.call('GET', dedupe)
if existing then return {1, existing} end
local id = ARGV[3]
if redis.call('EXISTS', ev_key(id)) == 1 then return {1, id} end
local seq = redis.call('INCR', p .. ':seq')
local sid = redis.call('XADD', p .. ':stream', 'MAXLEN', '~', ARGV[7], '*',
                       'event_id', id, 'type', ARGV[4], 'dedupe_key', ARGV[2],
                       'envelope', ARGV[5])
redis.call('HSET', ev_key(id), 'envelope', ARGV[5], 'type', ARGV[4], 'dedupe_key', ARGV[2],
           'seq', seq, 'status', 'pending', 'attempts', 0, 'created_at', ARGV[6],
           'stream_id', sid)
redis.call('SET', dedupe, id)
redis.call('ZADD', p .. ':ready', seq, id)
redis.call('ZADD', p .. ':unfinished', ARGV[6], id)
return {0, id}
"""

# ARGV: prefix, now, visibility_ms, max_attempts, lapsed_error
# Returns {event_id, envelope_json, attempt, lease} or false.
_CLAIM = _COMMON + """
local now = tonumber(ARGV[2])
for _, id in ipairs(redis.call('ZRANGEBYSCORE', p .. ':delayed', '-inf', now)) do
  redis.call('ZREM', p .. ':delayed', id)
  ready_again(id)
end
-- A lapsed lease goes back in line but keeps its token, so its holder can
-- still settle it until somebody else claims it.
for _, id in ipairs(redis.call('ZRANGEBYSCORE', p .. ':inflight', '-inf',
                               now - tonumber(ARGV[3]))) do
  redis.call('ZREM', p .. ':inflight', id)
  ready_again(id)
end
while true do
  local top = redis.call('ZRANGE', p .. ':ready', 0, 0)
  if #top == 0 then return false end
  local id = top[1]
  redis.call('ZREM', p .. ':ready', id)
  local ev = ev_key(id)
  if redis.call('EXISTS', ev) == 1 then
    local attempts = redis.call('HINCRBY', ev, 'attempts', 1)
    local lease = redis.call('INCR', p .. ':lease')
    redis.call('HSET', ev, 'status', 'in_progress', 'lease', lease, 'claimed_at', ARGV[2])
    redis.call('HDEL', ev, 'available_at')
    if attempts > tonumber(ARGV[4]) then
      -- Every earlier lease lapsed unsettled: the handler keeps taking its
      -- worker down, or outlives the lease.
      park(id, 'dead_letter', ARGV[5], ARGV[2], '')
    else
      redis.call('ZADD', p .. ':inflight', now, id)
      return {id, redis.call('HGET', ev, 'envelope'), attempts, lease}
    end
  end
end
"""

# ARGV: prefix, event_id, lease, now, retention_seconds
_ACK = _COMMON + """
local id = ARGV[2]
if not is_current(id, ARGV[3]) then return 0 end
local ev = ev_key(id)
redis.call('HSET', ev, 'status', 'dispatched', 'dispatched_at', ARGV[4])
redis.call('HDEL', ev, 'lease', 'claimed_at')
unschedule(id)
redis.call('ZREM', p .. ':unfinished', id)
redis.call('EXPIRE', ev, ARGV[5])
redis.call('EXPIRE', p .. ':dedupe:' .. redis.call('HGET', ev, 'dedupe_key'), ARGV[5])
return 1
"""

# ARGV: prefix, event_id, lease, available_at, error
_RETRY = _COMMON + """
local id = ARGV[2]
if not is_current(id, ARGV[3]) then return 0 end
local ev = ev_key(id)
redis.call('HSET', ev, 'status', 'pending', 'available_at', ARGV[4], 'last_error', ARGV[5])
redis.call('HDEL', ev, 'lease', 'claimed_at')
unschedule(id)
redis.call('ZADD', p .. ':delayed', ARGV[4], id)
return 1
"""

# ARGV: prefix, event_id, lease, status, error, now, workflow_id
_PARK = _COMMON + """
local id = ARGV[2]
if not is_current(id, ARGV[3]) then return 0 end
park(id, ARGV[4], ARGV[5], ARGV[6], ARGV[7])
return 1
"""

# ARGV: prefix, event_id
_REQUEUE = _COMMON + """
local id = ARGV[2]
local ev = ev_key(id)
local f = redis.call('HMGET', ev, 'status', 'created_at', 'dedupe_key')
if f[1] ~= 'dead_letter' and f[1] ~= 'quarantined' then return 0 end
redis.call('SREM', p .. ':parked:' .. f[1], id)
redis.call('HSET', ev, 'status', 'pending', 'attempts', 0)
redis.call('HDEL', ev, 'lease', 'claimed_at', 'available_at', 'failed_at')
redis.call('PERSIST', ev)
redis.call('PERSIST', p .. ':dedupe:' .. f[3])
ready_again(id)
redis.call('ZADD', p .. ':unfinished', f[2], id)
return 1
"""


@dataclass(frozen=True)
class RedisDelivery(Delivery):
    """A delivery from a `RedisEventTransport`."""

    #: The event's id as the transport holds it.
    event_key: str
    #: The lease's token: settling is conditional on it still being current.
    lease: int


class RedisEventTransport:
    """Publishes, claims and settles events in Redis, with the outbox's semantics.

    `client` is a `redis.Redis` (or anything speaking its API, such as
    `fakeredis`). The other arguments mean what they mean for `EventOutbox`.
    `exclude_types` is not supported: the relay that feeds this transport
    already leaves out the outbox rows another consumer owns.
    """

    def __init__(
        self,
        client: Any,
        *,
        prefix: str = DEFAULT_PREFIX,
        visibility_timeout: timedelta = DEFAULT_VISIBILITY_TIMEOUT,
        retry_policy: RetryPolicy = EVENT_DELIVERY,
        max_attempts: int | None = None,
        retention: timedelta = DEFAULT_RETENTION,
        stream_maxlen: int = DEFAULT_STREAM_MAXLEN,
        clock: Callable[[], datetime] = datetime.utcnow,
        rand: Callable[[], float] = random.random,
    ):
        """Wire the client and the delivery rules; registers the scripts (no round trip yet)."""
        if max_attempts is not None:
            retry_policy = retry_policy.with_max_attempts(max_attempts)
        if retention <= timedelta(0):
            raise ValueError("retention must be positive")
        self.client = client
        self.prefix = prefix
        self.visibility_timeout = visibility_timeout
        self.retry_policy = retry_policy
        self.retention = retention
        self.stream_maxlen = stream_maxlen
        self.clock = clock
        self.rand = rand
        # `register_script` reloads a script the server forgot (NOSCRIPT after
        # a restart) on its own.
        self._publish = client.register_script(_PUBLISH)
        self._claim = client.register_script(_CLAIM)
        self._ack = client.register_script(_ACK)
        self._retry = client.register_script(_RETRY)
        self._park_script = client.register_script(_PARK)
        self._requeue = client.register_script(_REQUEUE)

    @property
    def max_attempts(self) -> int:
        """Deliveries an event gets before it is dead-lettered."""
        return self.retry_policy.max_attempts

    def key(self, name: str) -> str:
        """The full Redis key for one of this transport's structures (`stream`, `dead_letter`)."""
        return f"{self.prefix}:{name}"

    def available(self) -> bool:
        """True when the broker answers a `PING` now."""
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    # ------------------------------------------------------------------
    # EventPublisher
    # ------------------------------------------------------------------

    def publish(self, envelope: EventEnvelope) -> Published:
        """Append `envelope` to the stream and make it claimable, unless its fact is already held.

        Returns once Redis has applied the script: with `appendfsync always`,
        once the event is on disk.
        """
        with tracing.span(
            "event.publish",
            {
                Attr.EVENT_TYPE: envelope.type,
                Attr.EVENT_ID: envelope.event_id,
                Attr.CORRELATION_ID: envelope.correlation_id,
            },
        ) as span:
            if not envelope.trace_context:
                envelope = envelope.model_copy(
                    update={"trace_context": tracing.inject_trace_context()}
                )
            duplicate, event_id = self._publish(
                args=[
                    self.prefix,
                    envelope.dedupe_key,
                    str(envelope.event_id),
                    envelope.type,
                    envelope.model_dump_json(),
                    _ms(self.clock()),
                    self.stream_maxlen,
                ]
            )
            duplicate = bool(int(duplicate))
            tracing.set_attributes(
                span, {Attr.EVENT_OUTCOME: "duplicate" if duplicate else "staged"}
            )
            return Published(event_id=UUID(_text(event_id)), duplicate=duplicate)

    # ------------------------------------------------------------------
    # EventConsumer
    # ------------------------------------------------------------------

    def claim(self) -> RedisDelivery | None:
        """Lease the oldest ready event, dead-lettering any whose leases kept lapsing.

        An event whose stored envelope cannot be read is quarantined here, and
        the next one is tried.
        """
        while True:
            claimed = self._claim(
                args=[
                    self.prefix,
                    _ms(self.clock()),
                    _ms_delta(self.visibility_timeout),
                    self.max_attempts,
                    redact_text(lapsed_lease_error(self.max_attempts + 1, self.visibility_timeout)),
                ]
            )
            if not claimed:
                return None
            event_key, raw, attempt, lease = claimed
            event_key, attempt, lease = _text(event_key), int(attempt), int(lease)
            try:
                envelope = EventEnvelope.model_validate_json(raw)
            except ValueError as exc:
                error = describe_exception(exc)
                logger.error(
                    "redis event %s does not meet the event schema; quarantining it: %s",
                    event_key,
                    error,
                )
                self._park_script(
                    args=[
                        self.prefix,
                        event_key,
                        lease,
                        QUARANTINED,
                        redact_text(error),
                        _ms(self.clock()),
                        _workflow_hint_from_raw(raw),
                    ]
                )
                continue
            if attempt > 1:
                logger.warning(
                    "redelivering redis event %s (%s), attempt %d of %d",
                    event_key,
                    envelope.type,
                    attempt,
                    self.max_attempts,
                )
            return RedisDelivery(
                envelope=envelope, attempt=attempt, event_key=event_key, lease=lease
            )

    def ack(self, delivery: Delivery) -> bool:
        """Mark the delivery done. False if its lease had lapsed and someone else claimed it."""
        delivery = _own(delivery)
        settled = self._ack(
            args=[
                self.prefix,
                delivery.event_key,
                delivery.lease,
                _ms(self.clock()),
                max(int(self.retention.total_seconds()), 1),
            ]
        )
        return self._settled(delivery, settled)

    def nack(self, delivery: Delivery, error: BaseException) -> DeliveryFailure:
        """Record a failed delivery: back off and retry, dead-letter, or quarantine.

        `classify_failure` decides which, the same way for every transport.
        """
        delivery = _own(delivery)
        plan = classify_failure(error, delivery.attempt, self.retry_policy, rand=self.rand)
        text = redact_text(plan.error)
        if plan.outcome is FailureOutcome.RETRY_SCHEDULED:
            available_at = self.clock() + timedelta(seconds=plan.delay or 0.0)
            settled = self._retry(
                args=[self.prefix, delivery.event_key, delivery.lease, _ms(available_at), text]
            )
            if not self._settled(delivery, settled):
                return DeliveryFailure(FailureOutcome.CLAIM_LOST, plan.error)
            logger.warning(
                "delivering redis event %s (%s) failed on attempt %d of %d; retrying in %.1fs: %s",
                delivery.event_key,
                delivery.envelope.type,
                delivery.attempt,
                self.max_attempts,
                plan.delay or 0.0,
                text,
            )
            return plan
        status = QUARANTINED if plan.outcome is FailureOutcome.QUARANTINED else DEAD_LETTER
        if not self._park(delivery, status, text):
            return DeliveryFailure(FailureOutcome.CLAIM_LOST, plan.error)
        return plan

    def dead_letter(self, delivery: Delivery, reason: BaseException | str) -> bool:
        """Park a claimed event for an operator now, whatever its retry budget says."""
        text = reason if isinstance(reason, str) else describe_exception(reason)
        return self._park(_own(delivery), DEAD_LETTER, redact_text(text))

    # ------------------------------------------------------------------
    # Operator surfaces (not in the contract)
    # ------------------------------------------------------------------

    def requeue(self, event_id: UUID | str) -> bool:
        """Put a dead-lettered or quarantined event back in line, with a fresh budget."""
        requeued = bool(int(self._requeue(args=[self.prefix, str(event_id)])))
        if requeued:
            logger.info("redis event %s requeued by an operator", event_id)
        return requeued

    def parked(self, status: str = DEAD_LETTER, *, count: int = 100) -> list[dict[str, str]]:
        """The newest entries of the `dead_letter` or `quarantined` stream, newest first."""
        if status not in PARKED:
            raise ValueError(f"status must be one of {PARKED}, not {status!r}")
        entries = self.client.xrevrange(self.key(status), count=count)
        return [
            {_text(k): _text(v) for k, v in fields.items()} | {"entry_id": _text(entry_id)}
            for entry_id, fields in entries
        ]

    def backlog(self) -> TransportBacklog:
        """What is waiting in the broker, shaped like the outbox's backlog, for the gauges."""
        pipe = self.client.pipeline(transaction=False)
        pipe.zcard(self.key("ready"))
        pipe.zcard(self.key("delayed"))
        pipe.zcard(self.key("inflight"))
        pipe.zrange(self.key("unfinished"), 0, 0, withscores=True)
        pipe.scard(self.key(f"parked:{DEAD_LETTER}"))
        pipe.scard(self.key(f"parked:{QUARANTINED}"))
        ready, delayed, inflight, oldest, dead, quarantined = pipe.execute()
        return TransportBacklog(
            waiting={PENDING: int(ready) + int(delayed), IN_PROGRESS: int(inflight)},
            oldest_created_at=_from_ms(oldest[0][1]) if oldest else None,
            parked={DEAD_LETTER: int(dead), QUARANTINED: int(quarantined)},
        )

    def status(self, event_id: UUID | str) -> dict[str, str]:
        """The stored state of one event (empty once it has expired), for tests and operators."""
        stored = self.client.hgetall(self.key(f"ev:{event_id}"))
        return {_text(k): _text(v) for k, v in stored.items() if _text(k) != "envelope"}

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _park(self, delivery: RedisDelivery, status: str, error: str) -> bool:
        settled = self._park_script(
            args=[
                self.prefix,
                delivery.event_key,
                delivery.lease,
                status,
                error,
                _ms(self.clock()),
                _workflow_hint(delivery.envelope),
            ]
        )
        if self._settled(delivery, settled):
            logger.error(
                "%s redis event %s (%s) after %d attempt(s): %s",
                "quarantining" if status == QUARANTINED else "dead-lettering",
                delivery.event_key,
                delivery.envelope.type,
                delivery.attempt,
                error,
            )
            return True
        return False

    @staticmethod
    def _settled(delivery: RedisDelivery, result: Any) -> bool:
        if int(result) == 1:
            return True
        logger.info(
            "redis event %s was claimed again before this consumer settled it", delivery.event_key
        )
        return False


def _own(delivery: Delivery) -> RedisDelivery:
    if not isinstance(delivery, RedisDelivery):
        raise TypeError(
            f"the redis transport cannot settle a {type(delivery).__name__} it did not hand out"
        )
    return delivery


def _ms(moment: datetime) -> str:
    """`moment` (naive UTC) as epoch milliseconds, the unit every score is in."""
    return f"{(moment - _EPOCH).total_seconds() * 1000:.3f}"


def _ms_delta(delta: timedelta) -> str:
    return f"{delta.total_seconds() * 1000:.3f}"


def _from_ms(value: Any) -> datetime:
    return _EPOCH + timedelta(milliseconds=float(value))


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _workflow_hint(envelope: EventEnvelope) -> str:
    """The workflow a parked event names, else its correlation id: for the dead-letter stream."""
    named = envelope.payload.get("workflow_id") if isinstance(envelope.payload, dict) else None
    hint = named or envelope.correlation_id
    return str(hint) if hint else ""


def _workflow_hint_from_raw(raw: Any) -> str:
    try:
        stored = json.loads(raw)
    except (TypeError, ValueError):
        return ""
    if not isinstance(stored, dict):
        return ""
    payload = stored.get("payload")
    named = payload.get("workflow_id") if isinstance(payload, dict) else None
    hint = named or stored.get("correlation_id")
    return str(hint) if hint else ""


__all__ = [
    "DEFAULT_PREFIX",
    "DEFAULT_RETENTION",
    "DEFAULT_VISIBILITY_TIMEOUT",
    "RedisDelivery",
    "RedisEventTransport",
]
