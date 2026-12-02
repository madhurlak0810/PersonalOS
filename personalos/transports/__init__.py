"""Event transports that live outside the database: broker adapters behind the transport ports.

The Postgres outbox (`personalos.persistence.event_outbox`) is the default
transport and stays the source of truth. A broker adapter here implements the
same `EventPublisher` and `EventConsumer` ports
(`personalos.domain.event_transport`), is fed from the outbox by a relay
(`apps.worker.event_relay`), and passes the same contract suite
(`tests/contracts/test_event_transport.py`). See `docs/EVENT_TRANSPORT.md`.

An effect layer: it does network I/O. Nothing in a reasoning layer imports it;
only the composition root (`personalos.bootstrap`) picks a transport.
"""

from .redis_streams import RedisDelivery, RedisEventTransport

__all__ = ["RedisDelivery", "RedisEventTransport"]
