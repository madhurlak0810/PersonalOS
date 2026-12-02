"""The compose stack's security posture, checked statically on every test run.

CI's `containers` job checks these against a running stack
(`scripts/smoke_compose.py`); these catch a regression in the files
themselves without Docker. See docs/CONTAINERS.md.
"""

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[2]
COMPOSE = yaml.safe_load((REPO / "docker-compose.yml").read_text())
QUICKSTART = yaml.safe_load((REPO / "compose.quickstart.yml").read_text())
SERVICES = COMPOSE["services"]
DOCKERFILE = (REPO / "Dockerfile").read_text()
UI_DOCKERFILE = (REPO / "ui" / "Dockerfile").read_text()

#: `name:tag@sha256:<64 hex>`: a pinned third-party image.
PINNED = re.compile(r"^[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}$")
#: Images this repository builds.
LOCAL_IMAGE = re.compile(r"^personalos-[\w-]+:\$\{PERSONALOS_IMAGE_TAG:-local\}$")

APP_SERVICES = ("migrate", "api", "worker")


def _ports(service: dict) -> list[str]:
    return [str(p) for p in service.get("ports", [])]


MONITORING = ("prometheus", "alertmanager", "alert-receiver", "grafana")


def test_the_stack_has_every_required_service():
    assert {"postgres", "migrate", "api", "worker", "otel-collector"} <= set(SERVICES)
    assert SERVICES["ollama"]["profiles"] == ["ollama"]
    assert SERVICES["ui"]["profiles"] == ["ui"]
    for name in MONITORING:
        assert SERVICES[name]["profiles"] == ["monitoring"], name


def test_postgres_has_no_host_port_and_only_the_internal_network():
    postgres = SERVICES["postgres"]

    assert "ports" not in postgres
    assert "expose" not in postgres
    assert postgres["networks"] == ["backend"]
    assert COMPOSE["networks"]["backend"]["internal"] is True


def test_postgres_has_no_password_in_the_compose_file():
    environment = SERVICES["postgres"]["environment"]

    assert "POSTGRES_PASSWORD" not in environment
    assert environment["POSTGRES_PASSWORD_FILE"] == "/run/personalos-db/password"


@pytest.mark.parametrize(
    "source", [COMPOSE, QUICKSTART], ids=["docker-compose.yml", "compose.quickstart.yml"]
)
def test_every_published_port_is_on_loopback(source):
    for name, service in source["services"].items():
        for port in _ports(service):
            assert port.startswith("127.0.0.1:"), f"{name} publishes {port}"


def test_only_the_api_ui_and_grafana_publish_ports():
    published = {name for name, service in SERVICES.items() if _ports(service)}

    assert published == {"api", "ui", "grafana"}
    assert _ports(SERVICES["grafana"]) == ["127.0.0.1:${PERSONALOS_GRAFANA_PORT:-3000}:3000"]


def test_the_api_publishes_its_port_on_loopback():
    assert _ports(SERVICES["api"]) == ["127.0.0.1:${PERSONALOS_API_PORT:-8000}:8000"]


def test_the_collector_and_ollama_have_no_host_port():
    assert "ports" not in SERVICES["otel-collector"]
    assert "ports" not in SERVICES["ollama"]


def test_prometheus_alertmanager_and_the_alert_receiver_are_internal_only():
    for name in ("prometheus", "alertmanager", "alert-receiver"):
        assert "ports" not in SERVICES[name], name
        assert SERVICES[name]["networks"] == ["backend"], name


def test_grafana_is_read_only_for_anonymous_viewers_and_does_not_call_home():
    environment = SERVICES["grafana"]["environment"]

    assert environment["GF_AUTH_ANONYMOUS_ORG_ROLE"] == "Viewer"
    assert environment["GF_AUTH_DISABLE_LOGIN_FORM"] == "true"
    assert environment["GF_AUTH_BASIC_ENABLED"] == "false"
    for key in (
        "GF_ANALYTICS_REPORTING_ENABLED",
        "GF_ANALYTICS_CHECK_FOR_UPDATES",
        "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES",
    ):
        assert environment[key] == "false", key
    assert environment["GF_PLUGINS_PREINSTALL_DISABLED"] == "true"


def test_the_monitoring_services_have_health_checks_and_mount_their_config_read_only():
    for name in MONITORING:
        assert "healthcheck" in SERVICES[name], name
    assert "./deploy/prometheus/rules:/etc/prometheus/rules:ro" in SERVICES["prometheus"]["volumes"]
    assert (
        "${PERSONALOS_ALERTMANAGER_CONFIG:-./deploy/alertmanager/alertmanager.yml}"
        ":/etc/alertmanager/alertmanager.yml:ro"
    ) in SERVICES["alertmanager"]["volumes"]
    assert (
        "./deploy/grafana/dashboards:/etc/grafana/dashboards:ro" in SERVICES["grafana"]["volumes"]
    )


def test_third_party_images_are_pinned_by_tag_and_digest():
    for name, service in SERVICES.items():
        if "build" in service:
            image = service.get("image")
            assert image is None or LOCAL_IMAGE.match(image), f"{name}: {image}"
        else:
            assert PINNED.match(service["image"]), f"{name} is not pinned: {service['image']}"


@pytest.mark.parametrize("dockerfile", [DOCKERFILE, UI_DOCKERFILE], ids=["Dockerfile", "ui"])
def test_dockerfile_base_images_are_pinned_by_tag_and_digest(dockerfile):
    bases = re.findall(r"^ARG \w+_IMAGE=(\S+)$", dockerfile, re.MULTILINE)

    assert bases
    for base in bases:
        assert PINNED.match(base), base
    for line in re.findall(r"^FROM (\S+)", dockerfile, re.MULTILINE):
        # Every FROM is a pinned ARG or an earlier stage, never a bare tag.
        assert line.startswith("${") or line in {"runtime", "worker"}, line


def test_the_app_images_run_as_a_non_root_user():
    # Every stage that ends up as an image switches back to the app user.
    assert "USER 10001:10001" in DOCKERFILE
    users = re.findall(r"^USER (\S+)$", DOCKERFILE, re.MULTILINE)
    assert users[-1] == "10001:10001"
    assert re.findall(r"^USER (\S+)$", UI_DOCKERFILE, re.MULTILINE)[-1] == "101"


def test_the_app_containers_are_hardened():
    for name in (*APP_SERVICES, "db-password", "ui", "otel-collector", *MONITORING):
        service = SERVICES[name]
        assert service.get("read_only") is True, name
        assert service.get("cap_drop") == ["ALL"], name
        assert "no-new-privileges:true" in service.get("security_opt", []), name


def test_the_image_build_context_is_an_allow_list():
    lines = [
        line.strip()
        for line in (REPO / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]

    assert lines[0] == "*"
    allowed = {line[1:].rstrip("/") for line in lines if line.startswith("!")}
    assert "tests" not in allowed and "evals" not in allowed
    assert not any(entry.startswith(".env") for entry in allowed)


def test_the_images_refuse_dev_and_test_dependencies_and_drop_the_fakes():
    assert 'if extra in ("dev", "test"):' in DOCKERFILE
    assert "rm -f apps/worker/fake_providers.py personalos/providers/fake.py" in DOCKERFILE


#: A setting that names a secret, as opposed to where one is kept.
SECRET_NAME = re.compile(r"PASSWORD|TOKEN|SECRET|API_KEY")
WHERE_NOT_WHAT = ("_FILE", "_STORE", "_DIR", "_DIRS", "_BACKEND", "_REF", "_ENV")


def _names_a_secret_value(name: str) -> bool:
    return bool(SECRET_NAME.search(name)) and not name.endswith(WHERE_NOT_WHAT)


def test_no_secret_is_set_in_an_image():
    for dockerfile in (DOCKERFILE, UI_DOCKERFILE):
        for name in re.findall(r"\b([A-Z][A-Z0-9_]*)=", dockerfile):
            assert not _names_a_secret_value(name), f"the Dockerfile sets {name}"


def test_no_secret_is_set_in_the_compose_files():
    for source in (COMPOSE, QUICKSTART):
        for service_name, service in source["services"].items():
            for name in service.get("environment") or {}:
                assert not _names_a_secret_value(name), f"{service_name} sets {name}"
    for env_file in ("deploy/compose.defaults.env",):
        for line in (REPO / env_file).read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                name = line.split("=", 1)[0].strip()
                assert not _names_a_secret_value(name), f"{env_file} sets {name}"


def test_the_containers_use_the_file_secret_store_and_keep_references():
    environment = SERVICES["api"]["environment"]

    assert environment["SECRET_STORE_BACKEND"] == "file"
    assert environment["SECRET_STORE_DIR"] == "/var/lib/personalos/secrets"
    assert environment["SECRET_STORE_READ_ONLY_DIRS"] == '["/run/secrets"]'
    assert "SECRET_STORE_BACKEND=file" in DOCKERFILE


def test_health_checks_exist_for_everything_that_can_have_one():
    assert "healthcheck" in SERVICES["postgres"]
    assert "healthcheck" in SERVICES["ollama"]
    # The app and UI images carry their own.
    assert DOCKERFILE.count("HEALTHCHECK") == 2
    assert "worker-health" in DOCKERFILE
    assert "/health" in DOCKERFILE
    assert "HEALTHCHECK" in UI_DOCKERFILE


def _depends(name: str) -> dict:
    return SERVICES[name]["depends_on"]


def test_the_api_and_worker_wait_for_migrations_and_a_healthy_database():
    for name in ("api", "worker"):
        depends = _depends(name)
        assert depends["migrate"]["condition"] == "service_completed_successfully", name
        assert depends["postgres"]["condition"] == "service_healthy", name


def test_migrations_run_once_against_a_healthy_database():
    migrate = SERVICES["migrate"]

    assert migrate["command"] == ["alembic", "upgrade", "head"]
    assert migrate["restart"] == "no"
    assert _depends("migrate")["postgres"]["condition"] == "service_healthy"
    assert _depends("postgres")["db-password"]["condition"] == "service_completed_successfully"


def test_the_ui_waits_for_a_healthy_api():
    assert _depends("ui")["api"]["condition"] == "service_healthy"


def test_state_lives_in_named_volumes():
    volumes = set(COMPOSE["volumes"])

    assert {"postgres-data", "ollama-models", "personalos-secrets", "db-password"} <= volumes
    assert {"prometheus-data", "alertmanager-data", "grafana-data"} <= volumes
    assert "postgres-data:/var/lib/postgresql/data" in SERVICES["postgres"]["volumes"]
    assert "ollama-models:/root/.ollama" in SERVICES["ollama"]["volumes"]


def test_backups_go_to_their_own_volume_outside_the_source_tree():
    """docs/BACKUP_AND_RETENTION.md: never inside /app, the repository's copy."""
    assert "personalos-backups" in COMPOSE["volumes"]
    mount = "${PERSONALOS_BACKUP_DIR:-personalos-backups}:/var/lib/personalos/backups"
    assert mount in SERVICES["worker"]["volumes"]
    assert SERVICES["worker"]["environment"]["BACKUP_DIR"] == "/var/lib/personalos/backups"
    assert "BACKUP_DIR=/var/lib/personalos/backups" in DOCKERFILE
    defaults = (REPO / "deploy" / "compose.defaults.env").read_text()
    assert "BACKUP_SCHEDULE_ENABLED=true" in defaults
    assert "RETENTION_ENABLED=true" in defaults


def test_container_logs_rotate():
    for name, service in SERVICES.items():
        options = service.get("logging", {}).get("options", {})
        assert options.get("max-size") and options.get("max-file"), name


def test_the_quickstart_override_only_swaps_the_worker():
    assert set(QUICKSTART["services"]) == {"worker"}
    worker = QUICKSTART["services"]["worker"]
    assert worker["build"]["target"] == "worker-quickstart"
    assert worker["environment"]["WORKER_GRAPHS"] == (
        "apps.worker.fake_providers:build_worker_graphs"
    )


def test_the_collector_config_is_mounted_and_receives_otlp():
    collector = yaml.safe_load((REPO / "deploy" / "otel" / "collector.yaml").read_text())

    assert collector["receivers"]["otlp"]["protocols"]["http"]["endpoint"].endswith(":4318")
    assert "health_check" in collector["service"]["extensions"]
    assert SERVICES["api"]["environment"]["OTEL_EXPORTER_OTLP_ENDPOINT"] == (
        "http://otel-collector:4318"
    )


def test_the_collector_exposes_metrics_for_prometheus_under_the_catalog_names():
    collector = yaml.safe_load((REPO / "deploy" / "otel" / "collector.yaml").read_text())
    prometheus = yaml.safe_load((REPO / "deploy" / "prometheus" / "prometheus.yml").read_text())

    exporter = collector["exporters"]["prometheus"]
    assert exporter["endpoint"].endswith(":8889")
    # The names every dashboard and rule queries depend on this.
    assert exporter["translation_strategy"] == "UnderscoreEscapingWithSuffixes"
    assert collector["service"]["pipelines"]["metrics"]["exporters"] == ["prometheus"]
    targets = [
        target
        for job in prometheus["scrape_configs"]
        for config in job["static_configs"]
        for target in config["targets"]
    ]
    assert targets == ["otel-collector:8889"]
    defaults = (REPO / "deploy" / "compose.defaults.env").read_text().splitlines()
    assert "METRICS_ENABLED=true" in defaults


# --- The event broker (docs/EVENT_TRANSPORT.md) ------------------------------------


def test_the_event_broker_is_optional_behind_its_own_profile():
    assert SERVICES["redis"]["profiles"] == ["broker"]
    assert SERVICES["broker-password"]["profiles"] == ["broker"]
    # Nothing selects it by default: the Postgres outbox is the default transport.
    for name in APP_SERVICES:
        assert "EVENT_TRANSPORT" not in SERVICES[name].get("environment", {}), name


def test_the_event_broker_is_internal_only():
    redis = SERVICES["redis"]

    assert "ports" not in redis
    assert "expose" not in redis
    assert redis["networks"] == ["backend"]
    assert SERVICES["broker-password"]["network_mode"] == "none"


def test_the_event_broker_requires_a_generated_password_and_keeps_none_in_the_file():
    redis = SERVICES["redis"]
    command = [str(part) for part in redis["command"]]

    # The password comes from the config file the one-shot generates.
    assert command[:2] == ["redis-server", "/run/personalos-broker/redis.conf"]
    assert "--requirepass" not in command
    assert "requirepass" in SERVICES["broker-password"]["command"][-1]
    assert "broker-password:/run/personalos-broker:ro" in redis["volumes"]
    assert SERVICES["api"]["environment"]["EVENT_BROKER_PASSWORD_FILE"] == (
        "/run/personalos-broker/password"
    )
    assert "@" not in SERVICES["api"]["environment"]["EVENT_BROKER_URL"]


def test_the_event_broker_is_durable_hardened_and_health_checked():
    redis = SERVICES["redis"]
    command = [str(part) for part in redis["command"]]

    assert command[command.index("--appendonly") + 1] == "yes"
    assert command[command.index("--appendfsync") + 1] == "always"
    assert "redis-data:/data" in redis["volumes"]
    assert redis["read_only"] is True and redis["cap_drop"] == ["ALL"]
    assert redis["user"] == "999:999"
    assert "redis-cli ping" in " ".join(redis["healthcheck"]["test"])
    for name in ("api", "worker"):
        dependency = SERVICES[name]["depends_on"]["redis"]
        assert dependency == {"condition": "service_healthy", "required": False}, name
