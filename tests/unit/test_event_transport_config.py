"""Choosing the event transport: `EVENT_TRANSPORT` and the broker settings (docs/EVENT_TRANSPORT.md)."""

import pytest
from pydantic import ValidationError

from personalos.bootstrap import build_event_broker, build_event_consumer
from personalos.config import Settings, settings
from personalos.persistence.event_outbox import EventOutbox
from personalos.transports import RedisEventTransport


def test_the_postgres_outbox_is_the_default():
    assert Settings(_env_file=None).event_transport == "postgres"


def test_the_transport_name_is_checked_and_normalized():
    assert Settings(_env_file=None, event_transport=" Redis ").event_transport == "redis"
    with pytest.raises(ValidationError, match="EVENT_TRANSPORT"):
        Settings(_env_file=None, event_transport="nats")


def test_the_broker_url_defaults_to_redis_url():
    configured = Settings(_env_file=None, redis_url="redis://cache:6379/0")

    assert configured.event_broker_connection_url() == "redis://cache:6379/0"


def test_the_broker_password_comes_from_its_file(tmp_path):
    secret = tmp_path / "password"
    secret.write_text("s3cr/et:@\n", encoding="utf-8")
    configured = Settings(
        _env_file=None,
        event_broker_url="redis://redis:6379/0",
        event_broker_password_file=str(secret),
    )

    assert configured.event_broker_connection_url() == "redis://:s3cr%2Fet%3A%40@redis:6379/0"


def test_a_missing_password_file_matters_only_when_the_broker_is_used(tmp_path):
    configured = Settings(_env_file=None, event_broker_password_file=str(tmp_path / "absent"))

    # Building settings does not read it...
    assert configured.event_transport == "postgres"
    # ...connecting to the broker does.
    with pytest.raises(ValueError, match="EVENT_BROKER_PASSWORD_FILE"):
        configured.event_broker_connection_url()


def test_bootstrap_builds_no_broker_for_postgres(monkeypatch):
    monkeypatch.setattr(settings, "event_transport", "postgres")

    assert build_event_broker() is None
    assert isinstance(build_event_consumer(lambda: None), EventOutbox)


def test_bootstrap_builds_the_redis_broker_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "event_transport", "redis")
    monkeypatch.setattr(settings, "event_broker_url", "redis://127.0.0.1:6390/2")
    monkeypatch.setattr(settings, "event_broker_password_file", "")
    monkeypatch.setattr(settings, "event_broker_prefix", "{mine}")

    broker = build_event_broker()  # connects lazily: no server needed to build it

    assert isinstance(broker, RedisEventTransport)
    assert broker.prefix == "{mine}"
    assert isinstance(build_event_consumer(lambda: None), RedisEventTransport)
