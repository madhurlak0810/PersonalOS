"""The outbox relay: committed outbox rows, published to the event broker.

With `EVENT_TRANSPORT=redis` the outbox stays the source of truth. Producers
keep staging events with `stage_event` inside their own transactions -- a
broker cannot join a Postgres transaction, so they never call it -- and this
loop moves each committed row to the broker:

1. claim the oldest undelivered row from the outbox (the same lease-based
   claim the Postgres transport's dispatcher uses, so any number of relays
   can run);
2. publish its envelope to the broker, which returns once the broker has
   stored it;
3. only then mark the row dispatched.

So a broker outage never loses an event and never blocks a producer: rows
simply wait in the outbox, and the `personalos.outbox.backlog` gauge (and the
`OutboxBacklogGrowing` alert) shows them waiting. The relay checks the broker
before claiming, so an outage costs no row its retry budget; a publish that
fails anyway is nacked and comes back after a backoff, from a budget far
larger than a delivery's (`RELAY_MAX_ATTEMPTS`). A relay that dies between
steps 2 and 3 leaves the row to be relayed again once its lease lapses; the
broker drops the second copy as a duplicate of its `dedupe_key`, and consumers
deduplicate anyway (`IdempotentConsumer`).

Workflow commands are not relayed: they stay a Postgres queue
(`build_event_relay_outbox` leaves them out).
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from opentelemetry.trace import SpanKind

from personalos.bootstrap import build_event_broker, build_event_relay_outbox
from personalos.domain.event_transport import EventConsumer, EventPublisher
from personalos.observability import tracing
from personalos.observability.tracing import Attr
from personalos.persistence.database import SessionLocal

logger = logging.getLogger(__name__)


class OutboxRelay:
    """Publishes committed outbox events to a broker, one claimed row at a time."""

    def __init__(
        self,
        outbox: EventConsumer,
        broker: EventPublisher,
        *,
        available: Callable[[], bool] | None = None,
    ):
        """Relay from `outbox` to `broker`; `available` says whether the broker answers now."""
        self.outbox = outbox
        self.broker = broker
        self.available = available or getattr(broker, "available", None) or (lambda: True)
        self._broker_down = False

    async def process_next(self) -> bool:
        """Relay the oldest undelivered outbox event. False when there was none, or no broker."""
        if not self.available():
            if not self._broker_down:
                logger.warning("the event broker is unreachable; outbox events wait for it")
            self._broker_down = True
            return False
        if self._broker_down:
            logger.info("the event broker is back; relaying the outbox")
            self._broker_down = False
        claimed = self.outbox.claim()
        if claimed is None:
            return False
        envelope = claimed.envelope
        with tracing.attached(tracing.extract_trace_context(envelope.trace_context)):
            with tracing.span(
                "event.relay",
                {
                    Attr.EVENT_TYPE: envelope.type,
                    Attr.EVENT_ID: envelope.event_id,
                    Attr.CORRELATION_ID: envelope.correlation_id,
                    Attr.ATTEMPT: claimed.attempt,
                },
                kind=SpanKind.PRODUCER,
            ) as span:
                try:
                    published = self.broker.publish(envelope)
                except Exception as error:
                    # The broker refused or vanished mid-publish. Not settled
                    # by the broker, so not settled here: back in the outbox's
                    # line, after a backoff.
                    failure = self.outbox.nack(claimed, error)
                    logger.warning(
                        "relaying event %s (%s) failed: %s",
                        envelope.event_id,
                        envelope.type,
                        failure.outcome.value,
                    )
                    tracing.mark_failed(span, error)
                    tracing.set_attributes(span, {Attr.EVENT_OUTCOME: failure.outcome})
                    return True
                self.outbox.ack(claimed)
                outcome = "duplicate" if published.duplicate else "relayed"
                tracing.set_attributes(span, {Attr.EVENT_OUTCOME: outcome})
        return True

    async def drain(self, limit: int | None = None) -> int:
        """Relay until nothing is claimable or the broker is gone (or `limit` rows)."""
        relayed = 0
        while limit is None or relayed < limit:
            if not await self.process_next():
                break
            relayed += 1
        return relayed

    async def run(self, stop: asyncio.Event, *, idle_seconds: float = 1.0) -> None:
        """Relay until `stop` is set, pausing `idle_seconds` when nothing (or no broker) is ready."""
        while not stop.is_set():
            try:
                relayed = await self.process_next()
            except Exception:
                # The outbox's database blinked. The claimed row, if any, is
                # still leased and will come back.
                logger.exception("outbox relay failed; backing off")
                relayed = False
            if not relayed:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=idle_seconds)
                except asyncio.TimeoutError:
                    pass


def build_event_relay(session_factory: Callable[[], Any] = SessionLocal) -> OutboxRelay | None:
    """The relay a worker runs when the configured transport is a broker; `None` for Postgres."""
    broker = build_event_broker()
    if broker is None:
        return None
    return OutboxRelay(build_event_relay_outbox(session_factory), broker)


__all__ = ["OutboxRelay", "build_event_relay"]
