"""The outbox relay, and the broker transport as a worker runs it (docs/EVENT_TRANSPORT.md).

With `EVENT_TRANSPORT=redis`, producers still stage events in the outbox and
the relay (`apps.worker.event_relay.OutboxRelay`) publishes each committed row
to the broker before marking it dispatched. These tests hold that to what the
issue asked of it:

- a broker outage never loses an event and never blocks a producer's commit;
- killing the broker mid-run and bringing it back loses no event and
  duplicates none, once the relay resumes (a real `SIGKILL` when the tests run
  their own `redis-server`, as CI does; an unreachable `fakeredis` otherwise);
- a duplicate delivery changes state once;
- one relay and one consumer keep a workflow's events in the order they
  were staged;
- switching `EVENT_TRANSPORT` is configuration only: the same producer and the
  same handlers, built by the same builders, give the same result.
"""

import asyncio
import re
from datetime import datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import redis
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from apps.worker.event_relay import OutboxRelay, build_event_relay
from apps.worker.outbox_dispatcher import OutboxDispatcher, build_outbox_dispatcher
from personalos.bootstrap import RELAY_MAX_ATTEMPTS, build_event_backlog
from personalos.config import settings
from personalos.domain.event_transport import TransportBacklog
from personalos.domain.events import EventEnvelope, EventType
from personalos.domain.models import ApplicationStatus, OutboxEventStatus
from personalos.persistence.event_inbox import IdempotentConsumer
from personalos.persistence.event_outbox import EventOutbox, stage_event
from personalos.persistence.models import (
    Base,
    ConsumedEventModel,
    EventLogModel,
    OutboxEventModel,
    UserModel,
)
from personalos.persistence.repositories import ApplicationRepository, JobPostingRepository
from personalos.persistence.workflow_commands import WORKFLOW_COMMAND_EVENT
from personalos.transports import RedisEventTransport
from tests.support.redis_broker import drop_prefix, redis_broker, unique_prefix

T0 = datetime(2026, 12, 1, 9, 0)
LEASE = timedelta(minutes=5)
REPO = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self, now: datetime = T0):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


@pytest.fixture
def factory(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'relay.db'}", connect_args={"timeout": 30})
    Base.metadata.create_all(engine)
    yield sessionmaker(autocommit=False, autoflush=False, bind=engine)
    engine.dispose()


@pytest.fixture
def broker():
    return redis_broker()


@pytest.fixture
def prefix(broker):
    prefix = unique_prefix()
    yield prefix
    broker.ensure_up()
    client = broker.client()
    try:
        drop_prefix(client, prefix)
    finally:
        client.close()


@pytest.fixture
def clock():
    return Clock()


def _outbox(factory, clock) -> EventOutbox:
    return EventOutbox(
        factory,
        exclude_types=(WORKFLOW_COMMAND_EVENT,),
        visibility_timeout=LEASE,
        max_attempts=RELAY_MAX_ATTEMPTS,
        clock=clock,
    )


def _transport(broker, prefix, clock) -> RedisEventTransport:
    return RedisEventTransport(
        broker.client(), prefix=prefix, visibility_timeout=LEASE, clock=clock
    )


def _envelope(key: str, **overrides) -> EventEnvelope:
    fields = {
        "type": "test.happened",
        "source": "test",
        "occurred_at": T0,
        "dedupe_key": key,
        "payload": {"n": key},
    }
    return EventEnvelope(**{**fields, **overrides})


def _stage(factory, *envelopes: EventEnvelope) -> None:
    """What a producer does: stage in its own transaction, and commit."""
    session = factory()
    try:
        for envelope in envelopes:
            stage_event(session, envelope)
        session.commit()
    finally:
        session.close()


def _outbox_statuses(factory) -> dict[str, str]:
    session = factory()
    try:
        return {row.dedupe_key: row.status for row in session.query(OutboxEventModel)}
    finally:
        session.close()


class Applied:
    """A consumer whose effect is recorded in `consumed_events`, as production handlers' are."""

    def __init__(self, factory):
        self.factory = factory
        self.inbox = IdempotentConsumer(factory, "relay-test")
        self.order: list[str] = []

    async def __call__(self, envelope: EventEnvelope) -> None:
        if self.inbox.consume(envelope, lambda session, env: None).applied:
            self.order.append(envelope.dedupe_key)

    def count(self) -> int:
        session = self.factory()
        try:
            return session.query(ConsumedEventModel).count()
        finally:
            session.close()


# --- The relay -------------------------------------------------------------------


def test_the_relay_publishes_committed_rows_and_only_then_marks_them_dispatched(
    factory, broker, prefix, clock
):
    transport = _transport(broker, prefix, clock)
    _stage(factory, _envelope("fact:1"), _envelope("fact:2"))
    relay = OutboxRelay(_outbox(factory, clock), transport)

    assert asyncio.run(relay.drain()) == 2

    assert set(_outbox_statuses(factory).values()) == {OutboxEventStatus.DISPATCHED.value}
    assert transport.client.xlen(transport.key("stream")) == 2
    delivered = transport.claim()
    assert delivered.envelope.dedupe_key == "fact:1" and delivered.attempt == 1


def test_workflow_commands_stay_in_the_outbox(factory, broker, prefix, clock):
    transport = _transport(broker, prefix, clock)
    _stage(factory, _envelope("command:1", type=WORKFLOW_COMMAND_EVENT))

    assert asyncio.run(OutboxRelay(_outbox(factory, clock), transport).drain()) == 0
    assert transport.claim() is None


def test_a_broker_outage_blocks_no_producer_and_costs_no_retry_budget(
    factory, broker, prefix, clock
):
    transport = _transport(broker, prefix, clock)
    relay = OutboxRelay(_outbox(factory, clock), transport)
    broker.kill()
    try:
        # The producer commits as if nothing were wrong: it never talks to the broker.
        _stage(factory, _envelope("fact:during-outage"))
        assert asyncio.run(relay.drain()) == 0
        session = factory()
        try:
            row = session.query(OutboxEventModel).one()
            assert (row.status, row.attempts) == (OutboxEventStatus.PENDING.value, 0)
        finally:
            session.close()
    finally:
        broker.restart()

    assert asyncio.run(relay.drain()) == 1
    assert transport.claim().envelope.dedupe_key == "fact:during-outage"


def test_a_publish_that_fails_goes_back_in_the_outbox_s_line(factory, clock):
    class Refusing:
        def publish(self, envelope):
            raise ConnectionError("broker went away mid-publish")

    relay = OutboxRelay(_outbox(factory, clock), Refusing(), available=lambda: True)
    _stage(factory, _envelope("fact:1"))

    assert asyncio.run(relay.process_next())

    session = factory()
    try:
        row = session.query(OutboxEventModel).one()
        assert row.status == OutboxEventStatus.PENDING.value
        assert row.available_at > clock()
    finally:
        session.close()


def test_killing_the_broker_mid_run_loses_no_event_and_duplicates_none(
    factory, broker, prefix, clock
):
    """The acceptance test: kill the broker mid-run, restart it, let the relay resume."""
    transport = _transport(broker, prefix, clock)
    outbox = _outbox(factory, clock)
    relay = OutboxRelay(outbox, transport)
    applied = Applied(factory)
    consumer = OutboxDispatcher(transport, {}, default=applied)
    keys = [f"fact:{n:02d}" for n in range(12)]

    # Some events go all the way through; some reach the broker but no consumer yet.
    _stage(factory, *(_envelope(key) for key in keys[:6]))
    assert asyncio.run(relay.drain()) == 6
    assert asyncio.run(consumer.drain(limit=3)) == 3
    # A consumer takes one more, applies it, and dies with the broker before acking.
    in_flight = transport.claim()
    asyncio.run(applied(in_flight.envelope))
    # The relay publishes one more row but dies before marking it dispatched.
    _stage(factory, *(_envelope(key) for key in keys[6:8]))
    half_relayed = outbox.claim()
    transport.publish(half_relayed.envelope)

    broker.kill()
    # Producers carry on while the broker is down; the relay waits.
    _stage(factory, *(_envelope(key) for key in keys[8:]))
    assert asyncio.run(relay.drain()) == 0
    with pytest.raises(redis.exceptions.ConnectionError):
        asyncio.run(consumer.process_next())

    broker.restart()
    clock.advance(LEASE + timedelta(seconds=1))  # the dead relay's and consumer's leases lapse
    asyncio.run(relay.drain())
    asyncio.run(consumer.drain())

    # Every event reached the broker once, was applied once, and is settled everywhere.
    assert applied.order == sorted(applied.order) and len(applied.order) == len(keys)
    assert applied.count() == len(keys)
    assert set(_outbox_statuses(factory).values()) == {OutboxEventStatus.DISPATCHED.value}
    assert transport.client.xlen(transport.key("stream")) == len(keys)
    assert transport.backlog() == TransportBacklog(
        waiting={"pending": 0, "in_progress": 0},
        oldest_created_at=None,
        parked={"dead_letter": 0, "quarantined": 0},
    )
    assert transport.claim() is None


def test_a_killed_broker_keeps_what_it_acknowledged(factory, broker, prefix, clock):
    if not broker.crashes_for_real:
        pytest.skip("needs a redis-server the tests can SIGKILL")
    transport = _transport(broker, prefix, clock)
    _stage(factory, *(_envelope(f"fact:{n}") for n in range(5)))
    assert asyncio.run(OutboxRelay(_outbox(factory, clock), transport).drain()) == 5

    broker.kill()
    broker.restart()

    seen = []
    while (delivery := transport.claim()) is not None:
        seen.append(delivery.envelope.dedupe_key)
        transport.ack(delivery)
    assert seen == [f"fact:{n}" for n in range(5)]


def test_one_relay_and_one_consumer_keep_a_workflow_s_events_in_order(
    factory, broker, prefix, clock
):
    transport = _transport(broker, prefix, clock)
    workflow = str(uuid4())
    keys = [f"{workflow}:step:{n}" for n in range(6)]
    for key in keys:  # one commit each, as separate producer steps would make them
        _stage(factory, _envelope(key, payload={"workflow_id": workflow}))
    applied = Applied(factory)

    asyncio.run(OutboxRelay(_outbox(factory, clock), transport).drain())
    asyncio.run(OutboxDispatcher(transport, {}, default=applied).drain())

    assert applied.order == keys


def test_the_backlog_gauges_count_the_outbox_and_the_broker_together(
    factory, broker, prefix, clock, monkeypatch
):
    transport = _transport(broker, prefix, clock)
    monkeypatch.setattr("personalos.bootstrap.build_event_broker", lambda: transport)
    _stage(factory, _envelope("fact:relayed"))
    asyncio.run(OutboxRelay(_outbox(factory, clock), transport).drain())
    _stage(factory, _envelope("fact:not-yet-relayed"))

    backlog = build_event_backlog(factory).backlog()

    assert backlog.waiting == {"pending": 2, "in_progress": 0}
    assert backlog.parked == {"dead_letter": 0, "quarantined": 0}
    assert backlog.oldest_created_at is not None


# --- Switching the transport ---------------------------------------------------------


def _make_application(factory) -> UUID:
    session = factory()
    try:
        user = UserModel(email=f"candidate-{uuid4()}@example.com")
        session.add(user)
        session.commit()
        posting = JobPostingRepository(session).create(
            source="linkedin",
            title="Staff Engineer",
            company="Acme",
            description_hash="a" * 64,
            dedupe_key=f"acme:staff-engineer:{uuid4()}",
        )
        return ApplicationRepository(session).create(job_posting_id=posting.id, user_id=user.id).id
    finally:
        session.close()


@pytest.mark.parametrize("transport", ["postgres", "redis"])
def test_switching_the_transport_is_configuration_only(factory, transport, monkeypatch, request):
    """The same producer, handlers and builders; only `EVENT_TRANSPORT` differs."""
    monkeypatch.setattr(settings, "event_transport", transport)
    if transport == "redis":
        broker = request.getfixturevalue("broker")
        prefix = request.getfixturevalue("prefix")
        monkeypatch.setattr(settings, "event_broker_prefix", prefix)
        monkeypatch.setattr("redis.Redis.from_url", lambda *args, **kwargs: broker.client())
    application_id = _make_application(factory)
    request_move = EventEnvelope(
        type=EventType.APPLICATION_TRANSITION_REQUESTED,
        source="api",
        occurred_at=T0,
        subject_ref=f"application:{application_id}",
        dedupe_key=f"move:{application_id}",
        payload={"application_id": str(application_id), "status": "saved", "reason": "liked it"},
    )
    _stage(factory, request_move)

    relay = build_event_relay(factory)
    dispatcher = build_outbox_dispatcher(factory)
    assert (relay is None) == (transport == "postgres")
    expected = RedisEventTransport if transport == "redis" else EventOutbox
    assert type(dispatcher.consumer) is expected

    if relay is not None:
        assert asyncio.run(relay.drain()) == 1
    assert asyncio.run(dispatcher.drain()) == 1
    # Delivered again, as at-least-once allows: the handler applies it once.
    if relay is not None:
        dispatcher.consumer.publish(request_move.model_copy(update={"event_id": uuid4()}))
        asyncio.run(dispatcher.drain())

    session = factory()
    try:
        status = ApplicationRepository(session).get_by_id(application_id).status
        transitions = (
            session.query(EventLogModel)
            .filter(
                EventLogModel.aggregate_id == application_id,
                EventLogModel.event_type == "application.status_changed",
            )
            .count()
        )
    finally:
        session.close()
    assert status == ApplicationStatus.SAVED.value
    assert transitions == 1


def test_no_graph_or_node_knows_which_transport_carries_events():
    """Graphs and nodes take envelopes; the transport is the composition root's choice."""
    # The setting, the broker adapters, a broker client, or the outbox itself.
    pattern = re.compile(
        r"settings\.event_(transport|broker)|EVENT_TRANSPORT|personalos\.transports"
        r"|^\s*(import|from)\s+(redis|nats)\b|event_outbox|EventOutbox",
        re.M,
    )
    offenders = [
        str(path.relative_to(REPO))
        for root in ("personalos/graphs", "personalos/executor")
        for path in (REPO / root).rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_the_backlog_gauges_outlive_a_broker_outage(factory, broker, prefix, clock, monkeypatch):
    transport = _transport(broker, prefix, clock)
    monkeypatch.setattr("personalos.bootstrap.build_event_broker", lambda: transport)
    _stage(factory, _envelope("fact:waiting-for-the-broker"))
    broker.kill()

    backlog = build_event_backlog(factory).backlog()

    assert backlog.waiting["pending"] == 1
