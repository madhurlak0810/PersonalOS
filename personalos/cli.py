"""CLI entry points for PersonalOS."""

import logging
import os

import click
import uvicorn

from personalos.config import settings
from personalos.observability.structured_logging import configure_logging_from_settings
from personalos.persistence import init_db

configure_logging_from_settings()
logger = logging.getLogger(__name__)


def _job_board_providers():
    from personalos.domain.job_boards import BoardProvider

    return list(BoardProvider)


@click.group()
def cli():
    """PersonalOS CLI."""
    pass


@cli.command()
@click.option("--host", default=settings.api_host, help="API host")
@click.option("--port", default=settings.api_port, help="API port")
@click.option("--workers", default=settings.api_workers, help="Number of workers")
@click.option("--reload", is_flag=True, help="Enable auto-reload")
def api(host: str, port: int, workers: int, reload: bool):
    """Run the PersonalOS API server.

    Every route but /health needs the local API token (`auth token` prints
    it); it is created here on first run. With API_AUTH_ENABLED=false the API
    refuses any --host that is not a loopback address.
    """
    from apps.api.auth import UnsafeBindAddress, ensure_safe_bind

    try:
        ensure_safe_bind(host, auth_enabled=settings.api_auth_enabled)
    except UnsafeBindAddress as exc:
        raise click.ClickException(str(exc)) from exc
    if settings.api_auth_enabled:
        from personalos.bootstrap import build_local_api_token

        token = _profile_call(build_local_api_token)
        _, created = _profile_call(token.load_or_create)
        if created:
            click.echo(
                f"Created the API token in {token.store.describe()}; "
                f"print it with `python -m personalos.cli auth token`.",
                err=True,
            )
    # Worker processes re-read settings from the environment; the lifespan
    # in each re-checks the bind against API_HOST.
    os.environ["API_HOST"] = host
    settings.api_host = host
    logger.info(f"Starting PersonalOS API on {host}:{port}")
    init_db()

    uvicorn.run(
        "apps.api.main:app",
        host=host,
        port=port,
        workers=workers if not reload else 1,
        reload=reload,
        # Leave uvicorn's loggers handler-less, so they propagate to the root
        # handler the app installs and come out structured like everything else.
        log_config=None,
    )


@cli.command()
def db_init():
    """Initialize database."""
    logger.info("Initializing database...")
    init_db()
    logger.info("Database initialized successfully")


@cli.command()
@click.option(
    "--graphs",
    default=None,
    help="Graph factory as module:callable (default: WORKER_GRAPHS).",
)
def worker(graphs: str | None):
    """Run the worker: queued workflow runs, outbox delivery and scheduled sweeps."""
    from apps.worker.main import main

    logger.info("Starting PersonalOS worker...")
    main(graphs)


@cli.command("worker-health")
@click.option(
    "--max-age",
    default=None,
    type=click.FloatRange(min=1),
    help="Seconds a heartbeat may be old (default: 3x WORKER_HEARTBEAT_SECONDS).",
)
def worker_health(max_age: float | None):
    """Exit 0 if the worker's heartbeat file is fresh: its container health check."""
    from apps.worker.heartbeat import heartbeat_age

    path = settings.worker_heartbeat_file.strip()
    if not path:
        raise click.ClickException("WORKER_HEARTBEAT_FILE is not set; the worker writes none")
    limit = max_age if max_age is not None else 3 * settings.worker_heartbeat_seconds
    age = heartbeat_age(path)
    if age is None:
        raise click.ClickException(f"no worker heartbeat at {path}")
    if age > limit:
        raise click.ClickException(f"worker heartbeat is {age:.0f}s old (limit {limit:.0f}s)")
    click.echo(f"worker alive (heartbeat {age:.1f}s ago)")


@cli.command()
@click.option("--once", is_flag=True, help="Run a single sweep and exit (for cron).")
def stall_monitor(once: bool):
    """Move applications with no activity past the stall window to STALLED."""
    import asyncio

    from apps.worker.stall_monitor import StalledApplicationMonitor
    from personalos.bootstrap import build_application_lifecycle_store

    monitor = StalledApplicationMonitor(store=build_application_lifecycle_store())
    if once:
        report = monitor.sweep()
        logger.info("Stall sweep: %s stalled, %s skipped", len(report.stalled), len(report.skipped))
        return
    asyncio.run(monitor.run_forever())


def _cli_access(actor_id: str | None = None):
    """Whose data the CLI reads: the API's actor (API_ACTOR) unless `--actor` says.

    The same `ActorScope` the API applies, so the CLI shows exactly what that
    actor's token would see through the API, and nothing of anyone else's.
    """
    from personalos.config import settings
    from personalos.domain.ownership import ActorScope

    return ActorScope.of(actor_id or settings.api_actor)


@cli.command()
@click.argument("workflow_id", type=click.UUID)
@click.option("--json", "as_json", is_flag=True, help="Print the API response body instead.")
@click.option("--actor", "actor_id", default=None, help="Whose workflow: API_ACTOR by default.")
def workflow_status(workflow_id, as_json: bool, actor_id: str | None):
    """Show a workflow: plan, what was done, what is only suggested, what is waiting."""
    from apps.api.routes.workflows import WorkflowStatusResponse, get_workflow_services
    from personalos.cli_views import render_workflow

    services = get_workflow_services()
    access = _cli_access(actor_id)
    snapshot = services.reader.read(workflow_id, access=access)
    if snapshot is None:
        raise click.ClickException(f"workflow '{workflow_id}' not found")
    view = WorkflowStatusResponse.from_snapshot(
        snapshot, services.actions.read(workflow_id, access=access)
    )
    click.echo(view.model_dump_json(indent=2) if as_json else render_workflow(view))


@cli.command()
@click.option("--json", "as_json", is_flag=True, help="Print the API response body instead.")
@click.option("--actor", "actor_id", default=None, help="Whose approvals: API_ACTOR by default.")
def approvals(as_json: bool, actor_id: str | None):
    """List every action waiting for approval, with what approving it would do."""
    from apps.api.routes.approvals import PendingApprovalItem, PendingApprovalsResponse
    from apps.api.routes.workflows import get_workflow_services
    from personalos.cli_views import render_approvals

    items = [
        PendingApprovalItem.from_pending(approval)
        for approval in get_workflow_services().approvals.list_pending(access=_cli_access(actor_id))
    ]
    if as_json:
        click.echo(PendingApprovalsResponse(approvals=items).model_dump_json(indent=2))
    else:
        click.echo(render_approvals(items))


# --- Search profile ---------------------------------------------------------------
#
# The same shapes as `/v1/profile`: a create or update reads a
# `CandidateProfileInput` as JSON, and every read prints the API's response
# body, so `profile show`'s `profile` can be fed back to `profile update`.
# Scoped by `--actor`, the way the API is scoped by the actor its token
# authenticates as (API_ACTOR, `api` by default). The CLI reads the database
# directly, so it runs as whoever can run it.

_actor_option = click.option(
    "--actor",
    "actor_id",
    default="api",
    show_default=True,
    help="Whose profile: the API's token authenticates as API_ACTOR.",
)


def _read_profile_input(source):
    from pydantic import ValidationError

    from personalos.domain.search_profiles import CandidateProfileInput

    try:
        return CandidateProfileInput.model_validate_json(source.read())
    except ValidationError as exc:
        raise click.ClickException(f"invalid profile:\n{exc}") from exc


def _profile_call(call):
    """Run a store call, turning its typed refusals into CLI errors."""
    from personalos.domain.errors import PersonalOSError

    try:
        return call()
    except PersonalOSError as exc:
        raise click.ClickException(exc.message) from exc


@cli.group()
def profile():
    """Create, show and update your job-search profile. Updates add a version."""


@profile.command("create")
@click.argument("source", type=click.File("r"), default="-")
@_actor_option
def profile_create(source, actor_id: str):
    """Write version 1 of the profile, from a JSON file (or stdin)."""
    from apps.api.routes.profiles import get_profile_store
    from personalos.domain.search_profiles import actor_user_id

    body = _read_profile_input(source)
    created = _profile_call(
        lambda: get_profile_store().create(actor_user_id(actor_id), body, display_name=actor_id)
    )
    click.echo(created.model_dump_json(indent=2))


@profile.command("update")
@click.argument("source", type=click.File("r"), default="-")
@_actor_option
def profile_update(source, actor_id: str):
    """Write the next version of the profile, from a JSON file (or stdin)."""
    from apps.api.routes.profiles import get_profile_store
    from personalos.domain.search_profiles import actor_user_id

    body = _read_profile_input(source)
    updated = _profile_call(lambda: get_profile_store().update(actor_user_id(actor_id), body))
    click.echo(updated.model_dump_json(indent=2))


@profile.command("show")
@click.option("--version", "profile_version", type=click.IntRange(min=1), default=None)
@_actor_option
def profile_show(profile_version: int | None, actor_id: str):
    """Print the latest profile version, or the one named by --version."""
    from apps.api.routes.profiles import get_profile_store
    from personalos.domain.search_profiles import actor_user_id

    shown = _profile_call(lambda: get_profile_store().get(actor_user_id(actor_id), profile_version))
    click.echo(shown.model_dump_json(indent=2))


@profile.command("versions")
@_actor_option
def profile_versions(actor_id: str):
    """Print every version of the profile, newest first."""
    from apps.api.routes.profiles import get_profile_store
    from personalos.domain.search_profiles import actor_user_id

    click.echo(get_profile_store().versions(actor_user_id(actor_id)).model_dump_json(indent=2))


# --- Evidence ---------------------------------------------------------------------


@cli.command("ingest-resume")
@click.argument("path")
@click.option(
    "--actor",
    "actor_id",
    default="api",
    show_default=True,
    help="Whose evidence: the API's token authenticates as API_ACTOR.",
)
def ingest_resume(path: str, actor_id: str):
    """Load the resume at PATH (PDF, DOCX, Markdown or text) into the evidence index.

    PATH is read through the sandboxed files tool, so it must be inside
    FILES_ALLOWED_ROOTS; a relative PATH is resolved against the first root,
    not the current directory. Re-running on an unchanged file changes nothing.
    Prints the same body as `POST /v1/evidence/documents`.
    """
    import asyncio

    from personalos.bootstrap import build_resume_ingestor, initialize_mcp_servers
    from personalos.domain.search_profiles import actor_user_id

    init_db()
    initialize_mcp_servers()
    ingestor = _profile_call(lambda: build_resume_ingestor(requested_by="cli:ingest_resume"))
    result = _profile_call(
        lambda: asyncio.run(ingestor.ingest(actor_user_id(actor_id), path, display_name=actor_id))
    )
    click.echo(result.model_dump_json(indent=2))


@cli.command("ingest-projects")
@click.argument("directory", required=False)
@click.option(
    "--github",
    "repos",
    multiple=True,
    metavar="OWNER/NAME",
    help="Also ingest this public repository's README (repeatable). Needs MCP_GITHUB_ENABLED.",
)
@click.option(
    "--actor",
    "actor_id",
    default="api",
    show_default=True,
    help="Whose evidence: the API's token authenticates as API_ACTOR.",
)
def ingest_projects(directory: str | None, repos: tuple[str, ...], actor_id: str):
    """Load project write-ups (Markdown, READMEs) into the evidence index as projects.

    Every Markdown file below DIRECTORY is one project; a README.md is named
    after its directory. DIRECTORY is listed and read through the sandboxed
    files tool, so it must be inside FILES_ALLOWED_ROOTS; a relative DIRECTORY
    is resolved against the first root. With --github, each repository's
    README is read through the read-only GitHub tool. Re-running on unchanged
    write-ups changes nothing. Prints the same body as `POST /v1/evidence/projects`.
    """
    import asyncio

    from personalos.bootstrap import build_project_ingestor, initialize_mcp_servers
    from personalos.domain.search_profiles import actor_user_id
    from personalos.retrieval.project_ingestion import ProjectIngestionReport

    if not directory and not repos:
        raise click.UsageError("name a DIRECTORY, or at least one --github OWNER/NAME")
    init_db()
    initialize_mcp_servers()
    ingestor = _profile_call(lambda: build_project_ingestor(requested_by="cli:ingest_projects"))
    user_id = actor_user_id(actor_id)

    async def run() -> ProjectIngestionReport:
        projects, skipped = [], []
        if directory:
            report = await ingestor.ingest_folder(user_id, directory, display_name=actor_id)
            projects += report.projects
            skipped += report.skipped
        if repos:
            report = await ingestor.ingest_github(user_id, list(repos), display_name=actor_id)
            projects += report.projects
            skipped += report.skipped
        return ProjectIngestionReport(projects=projects, skipped=skipped)

    result = _profile_call(lambda: asyncio.run(run()))
    click.echo(result.model_dump_json(indent=2))


@cli.command("reembed")
@click.option(
    "--provider",
    default=None,
    help="Embedding provider to re-embed with (default: EMBEDDING_PROVIDER).",
)
@click.option("--model", default=None, help="The provider's model (default: EMBEDDING_MODEL).")
@click.option(
    "--model-version",
    "model_version",
    default=None,
    help="Version stored on each row (default: EMBEDDING_MODEL_VERSION, else the model's tag).",
)
@click.option(
    "--base-url", default=None, help="Embedding server URL (default: EMBEDDING_BASE_URL)."
)
@click.option(
    "--only",
    "tables",
    multiple=True,
    type=click.Choice(["evidence", "postings", "messages"]),
    help="Re-embed only these vector tables (repeatable). Default: all three.",
)
@click.option("--batch-size", default=64, show_default=True, type=click.IntRange(min=1))
@click.option("--dry-run", is_flag=True, help="Count what is pending; embed nothing.")
def reembed(
    provider: str | None,
    model: str | None,
    model_version: str | None,
    base_url: str | None,
    tables: tuple[str, ...],
    batch_size: int,
    dry_run: bool,
):
    """Re-embed stored evidence, posting and message vectors with one embedder.

    Rows that already have a vector from the target model and version are
    skipped, so an interrupted run is resumed by running it again. Evidence is
    re-embedded in place, so the evidence ids artifact versions cite do not
    change. Run it before (or right after) switching EMBEDDING_PROVIDER or
    EMBEDDING_MODEL: retrieval only finds rows embedded by the configured model.
    A hosted provider is refused unless CLOUD_INFERENCE_ALLOWED is true.
    """
    import asyncio

    from personalos.bootstrap import build_embedder, build_reembedder
    from personalos.domain.embeddings import VectorTable
    from personalos.models.embedding import CloudInferenceNotAllowed

    init_db()
    try:
        embedder = build_embedder(provider, model=model, version=model_version, base_url=base_url)
    except (ValueError, CloudInferenceNotAllowed) as exc:
        raise click.ClickException(str(exc)) from exc
    reembedder = _profile_call(lambda: build_reembedder(embedder=embedder, batch_size=batch_size))
    selected = [VectorTable(name) for name in tables] or list(VectorTable)
    report = _profile_call(lambda: asyncio.run(reembedder.run(selected, dry_run=dry_run)))
    click.echo(report.model_dump_json(indent=2))


# --- Integrations -----------------------------------------------------------------
#
# `auth google` is the only way a Google refresh token is ever obtained: it
# runs the consent on a loopback listener and files the token in the OS
# keychain. The database, the logs and the output hold only its `cred://`
# reference.


@cli.command("mcp-google")
def mcp_google():
    """Serve the Gmail and Calendar MCP server over stdin/stdout.

    For a parent process to spawn; it opens no port.
    """
    from personalos.bootstrap import serve_google_mcp_stdio

    serve_google_mcp_stdio()


@cli.group()
def auth():
    """Connect, inspect and disconnect integrations."""


@auth.command("token")
@click.option("--rotate", is_flag=True, help="Replace the token; the old one stops working.")
def auth_token(rotate: bool):
    """Print the local API token, creating it on first use.

    Send it as `Authorization: Bearer <token>`. Only the token goes to stdout,
    so `TOKEN=$(python -m personalos.cli auth token)` works. --rotate mints a
    new one; a running API picks it up within seconds, and every stream
    ticket issued under the old one stops working too.
    """
    from personalos.bootstrap import build_local_api_token

    token = _profile_call(build_local_api_token)
    if rotate:
        value = _profile_call(token.rotate)
        click.echo(f"Rotated the API token in {token.store.describe()}.", err=True)
    else:
        value, created = _profile_call(token.load_or_create)
        if created:
            click.echo(f"Created the API token in {token.store.describe()}.", err=True)
    if not settings.api_auth_enabled:
        click.echo("Note: API_AUTH_ENABLED=false, so the API is not checking it.", err=True)
    click.echo(value.reveal())


@auth.command("google")
@click.option("--status", "show_status", is_flag=True, help="Show the connection; change nothing.")
@click.option("--revoke", is_flag=True, help="Revoke at Google and delete the keychain entry.")
@click.option(
    "--enable",
    "enable",
    multiple=True,
    metavar="CAPABILITY",
    help=(
        "Ask for a write capability on top of the existing read-only connection: "
        "gmail.compose, gmail.send or calendar.write. Repeatable."
    ),
)
@click.option("--account", default=None, help="With --revoke: disconnect only this account.")
@click.option("--no-browser", is_flag=True, help="Print the consent URL instead of opening it.")
@click.option("--port", default=0, type=click.IntRange(0, 65535), help="Loopback port (0: any).")
@click.option("--timeout", default=300, type=click.IntRange(min=10), help="Seconds to wait.")
@click.option("--json", "as_json", is_flag=True, help="Print the API response body instead.")
def auth_google(
    show_status: bool,
    revoke: bool,
    enable: tuple[str, ...],
    account: str | None,
    no_browser: bool,
    port: int,
    timeout: int,
    as_json: bool,
):
    """Connect a Google account (read-only by default), show it, or disconnect it.

    With no options, opens Google's consent page for Gmail and Calendar
    read-only access, catches the redirect on 127.0.0.1, and stores the refresh
    token in the OS keychain. Write access (`--enable gmail.send`, ...) is a
    separate consent, asked for only once a read-only connection exists.
    """
    import asyncio
    import webbrowser

    from personalos.bootstrap import build_google_connection_reader, build_google_connector
    from personalos.cli_views import render_integration, render_revocations
    from personalos.domain.integrations import parse_capabilities
    from personalos.domain.ownership import SYSTEM_ACCESS
    from personalos.executor.google_connect import run_loopback_consent

    if sum((show_status, revoke, bool(enable))) > 1:
        raise click.UsageError("use one of --status, --revoke or --enable at a time")
    if account and not revoke:
        raise click.UsageError("--account applies only to --revoke")
    try:
        capabilities = parse_capabilities(enable)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--enable") from exc

    if show_status:
        # The CLI is the install's operator: the install-wide connection is its own.
        status = build_google_connection_reader().status(access=SYSTEM_ACCESS)
        click.echo(status.model_dump_json(indent=2) if as_json else render_integration(status))
        return

    connector = _profile_call(build_google_connector)

    if revoke:
        results = _profile_call(
            lambda: asyncio.run(connector.revoke(account, access=SYSTEM_ACCESS))
        )
        if as_json:
            from apps.api.routes.integrations import GoogleRevokeResponse

            click.echo(GoogleRevokeResponse(results=results).model_dump_json(indent=2))
        else:
            click.echo(render_revocations(results))
        return

    def open_browser(url: str) -> None:
        click.echo("Grant access in your browser. If it did not open, visit:\n", err=True)
        click.echo(f"  {url}\n", err=True)
        if not no_browser:
            webbrowser.open(url)

    _profile_call(
        lambda: asyncio.run(
            run_loopback_consent(
                connector,
                enable=capabilities,
                open_browser=open_browser,
                timeout=timeout,
                port=port,
            )
        )
    )
    status = connector.status(access=SYSTEM_ACCESS)
    click.echo(status.model_dump_json(indent=2) if as_json else render_integration(status))


@auth.command("google-client")
@click.option(
    "--from-json",
    "client_json",
    type=click.File("r"),
    default=None,
    help="The client_secret_*.json downloaded from the Google Cloud console.",
)
def auth_google_client(client_json):
    """Store this deployment's Google OAuth client secret in the OS keychain.

    Create a "Desktop app" OAuth client in the Google Cloud console, then run
    this with its downloaded JSON (or paste the secret when prompted). The
    client id is not secret: put it in `.env` as GOOGLE_OAUTH_CLIENT_ID.
    """
    import json

    from personalos.bootstrap import store_google_oauth_client_secret
    from personalos.domain.credentials import SecretValue

    client_id = None
    if client_json is not None:
        try:
            document = json.load(client_json)
            client = document.get("installed") or document.get("web") or {}
            client_id, secret = client["client_id"], client["client_secret"]
        except (ValueError, KeyError, AttributeError) as exc:
            raise click.ClickException(
                "not a Google OAuth client JSON (expected installed.client_id and client_secret)"
            ) from exc
    else:
        secret = click.prompt("Client secret", hide_input=True)

    ref = _profile_call(lambda: store_google_oauth_client_secret(SecretValue(secret)))
    click.echo(f"Stored the OAuth client secret in the OS keychain at {ref}.")
    configured = settings.google_oauth_client_id
    if client_id and configured != client_id:
        click.echo(f"Now set GOOGLE_OAUTH_CLIENT_ID={client_id} in .env.")
    elif not configured:
        click.echo("Now set GOOGLE_OAUTH_CLIENT_ID in .env to the client's id.")


@cli.group()
def inbox():
    """The Gmail recruiter inbox: which mail is in view, and polling it."""


@inbox.command("status")
def inbox_status():
    """Print the mailbox scope rules and how far the poller has read.

    The rules are the whole of what PersonalOS looks at: mail matching none
    of them is never fetched or stored.
    """
    import json

    from personalos.bootstrap import (
        build_mailbox_cursor_store,
        build_mailbox_scope,
        connected_google_credential,
    )
    from personalos.domain.mailbox import GMAIL_SOURCE

    scope = _profile_call(build_mailbox_scope)
    report: dict = {
        "scope": scope.describe(),
        "enabled": not scope.is_empty and settings.mcp_google_enabled,
        "cursor": None,
    }
    try:
        account = connected_google_credential().name
    except Exception as exc:  # no account connected: say so, do not fail
        report["account"] = None
        report["account_error"] = str(exc)
    else:
        report["account"] = account
        cursor = build_mailbox_cursor_store().get(GMAIL_SOURCE, account)
        if cursor is not None:
            report["cursor"] = {
                "history_id": cursor.history_id,
                "polled_at": cursor.polled_at.isoformat(),
                "scope_current": cursor.scope_fingerprint == scope.fingerprint(),
            }
    click.echo(json.dumps(report, indent=2))


@inbox.command("poll")
def inbox_poll():
    """Poll Gmail once for in-scope mail and publish what is new."""
    import asyncio
    import dataclasses
    import json

    from personalos.bootstrap import build_gmail_recruiter_inbox, register_mcp_servers

    register_mcp_servers()
    poller = _profile_call(build_gmail_recruiter_inbox)
    result = asyncio.run(poller.poll())
    click.echo(json.dumps(dataclasses.asdict(result), indent=2))


# --- Job boards ------------------------------------------------------------------
#
# The registry in `job_boards` (personalos.executor.job_boards), the same one
# `/v1/boards` serves. `add` checks the token against the provider's public
# API before storing it. The CLI reads the database directly, so it acts for
# the install: it may change any board, including ones seeded from the
# environment. `--actor` is who `add` records as having added a board.

_board_providers = click.Choice([provider.value for provider in _job_board_providers()])


def _board_registry():
    from personalos.bootstrap import build_job_board_registry

    return build_job_board_registry()


def _board_row(board) -> str:
    state = "on " if board.enabled else "off"
    crawled = board.last_crawled_at.strftime("%Y-%m-%d %H:%M") if board.last_crawled_at else "never"
    status = board.last_status.value if board.last_status else "-"
    postings = "-" if board.posting_count is None else str(board.posting_count)
    failures = f" ({board.consecutive_failures} failures)" if board.consecutive_failures else ""
    return (
        f"{board.id:>4}  {state}  {board.provider.value:<10}  {board.token:<40}  "
        f"{board.company:<24}  {crawled:<16}  {status}{failures}  {postings}"
    )


@cli.group()
def boards():
    """The job boards searched for postings: add, list, enable, disable, remove, resolve."""


@boards.command("list")
@click.option("--provider", type=_board_providers, default=None, help="Only this provider.")
@click.option("--enabled", "enabled_only", is_flag=True, help="Only enabled boards.")
@click.option("--json", "as_json", is_flag=True, help="Print the API response body instead.")
def boards_list(provider: str | None, enabled_only: bool, as_json: bool):
    """List registered boards, with when each was last read and how that went."""
    from apps.api.routes.boards import JobBoardsResponse

    found = _board_registry().boards(provider=provider, enabled_only=enabled_only)
    if as_json:
        click.echo(JobBoardsResponse(boards=found).model_dump_json(indent=2))
        return
    if not found:
        click.echo("no job boards registered; add one with `boards add` or `boards resolve`")
        return
    click.echo(
        f"{'id':>4}  {'':3}  {'provider':<10}  {'token':<40}  {'company':<24}  "
        f"{'last crawled':<16}  status  postings"
    )
    for board in found:
        click.echo(_board_row(board))


@boards.command("add")
@click.argument("provider", type=_board_providers)
@click.argument("token")
@click.option("--company", default=None, help="Employer name (default: what the board reports).")
@click.option(
    "--crawl-interval",
    "crawl_interval_seconds",
    type=click.IntRange(min=900),
    default=None,
    help="Seconds between reads of this board (default: 6 hours).",
)
@click.option("--disabled", is_flag=True, help="Register it switched off.")
@click.option(
    "--acknowledge-terms",
    is_flag=True,
    help="Workday: I have checked this site's robots.txt and terms of use.",
)
@click.option("--actor", "actor_id", default=None, help="Who is adding it: API_ACTOR by default.")
def boards_add(
    provider: str,
    token: str,
    company: str | None,
    crawl_interval_seconds: int | None,
    disabled: bool,
    acknowledge_terms: bool,
    actor_id: str | None,
):
    """Check a board against its provider's public API, then register it.

    TOKEN is the Greenhouse board token, the Lever site (`eu/<site>` for an
    EU-hosted one), the Ashby board, or `<tenant>.wd<N>.myworkdayjobs.com/<site>`.
    """
    import asyncio

    from pydantic import ValidationError

    from personalos.domain.job_boards import JobBoardInput

    fields = {
        "provider": provider,
        "token": token,
        "company": company,
        "enabled": not disabled,
        "acknowledge_terms": acknowledge_terms,
    }
    if crawl_interval_seconds is not None:
        fields["crawl_interval_seconds"] = crawl_interval_seconds
    try:
        board = JobBoardInput.model_validate(fields)
    except ValidationError as exc:
        raise click.ClickException(f"invalid board:\n{exc}") from exc
    registry = _board_registry()
    added = _profile_call(lambda: asyncio.run(registry.add(board, access=_cli_access(actor_id))))
    click.echo(f"added board {added.id}: {added.provider.value} {added.token} ({added.company})")
    click.echo("The worker searches it from its next start.")


def _board_switch(board_id: int, enabled: bool, acknowledge_terms: bool = False):
    from personalos.domain.ownership import SYSTEM_ACCESS

    registry = _board_registry()
    if enabled:
        return _profile_call(
            lambda: registry.enable(
                board_id, access=SYSTEM_ACCESS, acknowledge_terms=acknowledge_terms
            )
        )
    return _profile_call(lambda: registry.disable(board_id, access=SYSTEM_ACCESS))


@boards.command("enable")
@click.argument("board_id", type=click.IntRange(min=1))
@click.option(
    "--acknowledge-terms",
    is_flag=True,
    help="Workday: I have checked this site's robots.txt and terms of use.",
)
def boards_enable(board_id: int, acknowledge_terms: bool):
    """Turn a board on (by id, from `boards list`)."""
    board = _board_switch(board_id, True, acknowledge_terms)
    click.echo(f"enabled board {board.id}: {board.provider.value} {board.token}")


@boards.command("disable")
@click.argument("board_id", type=click.IntRange(min=1))
def boards_disable(board_id: int):
    """Turn a board off; it stays registered, with its history."""
    board = _board_switch(board_id, False)
    click.echo(f"disabled board {board.id}: {board.provider.value} {board.token}")


@boards.command("remove")
@click.argument("board_id", type=click.IntRange(min=1))
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
def boards_remove(board_id: int, yes: bool):
    """Remove a board from the registry."""
    from personalos.bootstrap import seed_board_names
    from personalos.domain.ownership import SYSTEM_ACCESS

    registry = _board_registry()
    board = registry.store.get(board_id)
    if board is None:
        raise click.ClickException(f"job board {board_id} not found")
    if not yes:
        click.confirm(f"Remove {board.provider.value} board {board.token}?", abort=True)
    removed = _profile_call(lambda: registry.remove(board_id, access=SYSTEM_ACCESS))
    click.echo(f"removed board {removed.id}: {removed.provider.value} {removed.token}")
    setting = seed_board_names().get((removed.provider, removed.token))
    if setting:
        click.echo(
            f"It is still named in {setting}, so the next seed imports it again; "
            f"remove it there, or use `boards disable` to keep it off.",
            err=True,
        )


@boards.command("resolve")
@click.argument("company")
@click.option("--add", "add_confirmed", is_flag=True, help="Ask to add each board found.")
@click.option("--actor", "actor_id", default=None, help="Who is adding: API_ACTOR by default.")
@click.option("--json", "as_json", is_flag=True, help="Print the API response body instead.")
def boards_resolve(company: str, add_confirmed: bool, actor_id: str | None, as_json: bool):
    """Find COMPANY's boards by trying a few slugs against the four public APIs.

    Nothing is added unless you confirm it (with --add). Workday candidates
    are listed but never added from here: check the site's robots.txt and
    terms, then `boards add workday <site> --acknowledge-terms`.
    """
    import asyncio

    from apps.api.routes.boards import BoardCandidatesResponse

    registry = _board_registry()
    candidates = _profile_call(lambda: asyncio.run(registry.resolve(company)))
    if as_json:
        click.echo(
            BoardCandidatesResponse(company=company, candidates=candidates).model_dump_json(
                indent=2
            )
        )
        return
    if not candidates:
        click.echo(f"no board found for '{company}' on Greenhouse, Lever, Ashby or Workday")
        return
    for candidate in candidates:
        click.echo(_candidate_line(candidate))
    if add_confirmed:
        _add_confirmed_candidates(registry, candidates, company, actor_id)


def _candidate_line(candidate) -> str:
    details = []
    if candidate.company_name:
        details.append(candidate.company_name)
    if candidate.posting_count is not None:
        details.append(f"{candidate.posting_count} postings")
    if candidate.registered:
        details.append("already registered")
    if candidate.requires_terms_acknowledgement:
        details.append("needs --acknowledge-terms")
    suffix = f"  ({', '.join(details)})" if details else ""
    return f"{candidate.provider.value:<10}  {candidate.token}  {candidate.url}{suffix}"


def _add_confirmed_candidates(registry, candidates, company: str, actor_id: str | None) -> None:
    """Offer each new, non-Workday candidate; add the ones confirmed."""
    import asyncio

    from personalos.domain.job_boards import JobBoardInput

    for candidate in candidates:
        if candidate.registered or candidate.requires_terms_acknowledgement:
            continue
        if not click.confirm(f"Add {candidate.provider.value} board {candidate.token}?"):
            continue
        board = JobBoardInput(
            provider=candidate.provider,
            token=candidate.token,
            company=candidate.company_name or company,
        )
        added = _profile_call(
            lambda board=board: asyncio.run(registry.add(board, access=_cli_access(actor_id)))
        )
        click.echo(f"added board {added.id}")


@boards.command("seed")
def boards_seed():
    """Import the boards named in GREENHOUSE_BOARDS, LEVER_SITES, ASHBY_BOARDS and WORKDAY_SITES.

    Idempotent: a board already registered is left as it is. The worker runs
    this whenever it builds its job providers. Workday sites are imported
    disabled, until enabled with --acknowledge-terms.
    """
    from personalos.bootstrap import seed_job_boards

    report = _profile_call(seed_job_boards)
    for seed in report.created:
        click.echo(f"imported {seed.provider.value} {seed.token}")
    for entry, reason in report.skipped:
        click.echo(f"skipped {entry}: {reason}", err=True)
    click.echo(f"{len(report.created)} imported, {len(report.existing)} already registered")


# --- Backups, retention and purges ---------------------------------------------
#
# docs/BACKUP_AND_RETENTION.md. Backups are encrypted with a key kept in the
# secret store, never in the database or the backup; restoring on another
# machine needs that key (`backup key export` / `import`) and a fresh Google
# connection (`auth google`), since the database holds only references.


def _print_json(value) -> None:
    import json

    click.echo(json.dumps(value, indent=2, default=str))


@cli.group()
def backup():
    """Create, list, verify and restore encrypted database backups."""


@backup.command("create")
@click.option("--no-rotate", is_flag=True, help="Keep every older backup this time.")
def backup_create(no_rotate: bool):
    """Back up the database now, then rotate (keep BACKUP_KEEP_DAILY / _WEEKLY).

    The backup is read back and decrypted before it is listed. Rows that look
    like credential material are reported by table and row number.
    """
    from personalos.bootstrap import build_backup_service

    service = _profile_call(build_backup_service)
    created = _profile_call(lambda: service.create(rotate=not no_rotate))
    _print_json(created.as_dict())
    if created.credential_findings:
        click.echo(
            f"Warning: {len(created.credential_findings)} row(s) look like credential "
            "material; see docs/BACKUP_AND_RETENTION.md.",
            err=True,
        )


@backup.command("list")
@click.option("--json", "as_json", is_flag=True, help="Print JSON.")
def backup_list(as_json: bool):
    """List the backups in BACKUP_DIR, newest first, and which ones rotation keeps."""
    from personalos.bootstrap import build_restore_service
    from personalos.domain.backups import plan_rotation

    service = _profile_call(build_restore_service)
    backups = service.list()
    plan = plan_rotation(
        {info.name: info.created_at for info in backups},
        keep_daily=service.keep_daily,
        keep_weekly=service.keep_weekly,
    )
    rows = [
        {
            "name": info.name,
            "created_at": info.created_at.isoformat() + "Z",
            "size_bytes": info.size_bytes,
            "alembic_revision": info.alembic_revision,
            "kept_as": [reason.value for reason in plan.keep.get(info.name, ())],
        }
        for info in backups
    ]
    if as_json:
        _print_json({"directory": str(service.directory), "backups": rows})
        return
    click.echo(f"Backups in {service.directory}:")
    if not rows:
        click.echo("  (none)")
    for row in rows:
        kept = ", ".join(row["kept_as"]) or "next rotation removes it"
        click.echo(
            f"  {row['name']}  {row['size_bytes']:>12,} bytes  "
            f"rev {row['alembic_revision'] or '?'}  [{kept}]"
        )


@backup.command("verify")
@click.argument("backup_name", default="latest")
def backup_verify(backup_name: str):
    """Decrypt a whole backup, check its row counts, and scan it for credentials.

    BACKUP_NAME is a file in BACKUP_DIR, a path, or `latest`. Exits non-zero
    if anything that looks like credential material is found.
    """
    from personalos.bootstrap import build_restore_service

    service = _profile_call(build_restore_service)
    contents = _profile_call(lambda: service.verify(backup_name))
    _print_json(
        {
            "backup": backup_name,
            "alembic_revision": contents.trailer.get("alembic_revision"),
            "tables": len(contents.row_counts),
            "rows": sum(contents.row_counts.values()),
            "credential_findings": [
                {"table": table, "row": row} for table, row in contents.credential_findings
            ],
        }
    )
    if contents.credential_findings:
        raise click.ClickException("the backup has rows that look like credential material")


@backup.command("restore")
@click.argument("backup_name")
@click.option(
    "--database-url",
    default=None,
    help="Restore into this database instead of DATABASE_URL's.",
)
@click.option("--replace", is_flag=True, help="Drop the target's tables first.")
@click.option(
    "--no-safety-backup",
    is_flag=True,
    help="With --replace: do not back up the database being replaced first.",
)
@click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
def backup_restore(
    backup_name: str, database_url: str | None, replace: bool, no_safety_backup: bool, yes: bool
):
    """Restore BACKUP_NAME (a file in BACKUP_DIR, a path, or `latest`), then migrate to head.

    Stop the API and worker first. The target must be empty unless --replace,
    which backs the current database up before dropping it. The schema is
    rebuilt from the migrations, the rows are loaded and counted, and the
    database is migrated to head -- the check that the migrations apply to the
    restored data. Afterwards reconnect Google (`auth google`): the backup
    holds only credential references, and the keychain they point to is this
    machine's.
    """
    from personalos.bootstrap import build_restore_service

    service = _profile_call(build_restore_service)
    if replace and not yes:
        click.confirm(
            "This drops every table in the target database before restoring. Continue?",
            abort=True,
        )
    report = _profile_call(
        lambda: service.restore(
            backup_name,
            target_url=database_url,
            replace=replace,
            safety_backup=not no_safety_backup,
        )
    )
    _print_json(report.as_dict())
    click.echo(
        "Restored. Connect Google again (`python -m personalos.cli auth google`) if this "
        "is a new machine: credentials are never in a backup.",
        err=True,
    )


@backup.command("rotate")
@click.option("--dry-run", is_flag=True, help="Say what would be removed; remove nothing.")
def backup_rotate(dry_run: bool):
    """Apply the rotation now: keep BACKUP_KEEP_DAILY days and BACKUP_KEEP_WEEKLY weeks."""
    from personalos.bootstrap import build_restore_service

    plan = _profile_call(build_restore_service).rotate(dry_run=dry_run)
    _print_json(
        {
            "dry_run": dry_run,
            "kept": {name: [r.value for r in reasons] for name, reasons in plan.keep.items()},
            "removed": list(plan.delete),
        }
    )


@backup.group("key")
def backup_key():
    """Export or import the backup encryption key."""


@backup_key.command("export")
def backup_key_export():
    """Print the backup key. Keep it somewhere safe that is not this machine.

    Without it, no backup can be restored. Only the key goes to stdout.
    """
    import base64

    from personalos.bootstrap import load_backup_key

    key = _profile_call(lambda: load_backup_key(create=True))
    click.echo(
        "This key decrypts every backup. Store it in a password manager, not next to them.",
        err=True,
    )
    click.echo(base64.urlsafe_b64encode(key).decode("ascii"))


@backup_key.command("import")
@click.option("--force", is_flag=True, help="Replace a key that is already stored.")
def backup_key_import(force: bool):
    """Store a backup key exported from another machine (read from a hidden prompt)."""
    from personalos.bootstrap import import_backup_key, load_backup_key
    from personalos.domain.backups import BackupKeyMissing

    try:
        load_backup_key(create=False)
        exists = True
    except BackupKeyMissing:
        exists = False
    if exists and not force:
        raise click.ClickException(
            "a backup key is already stored; --force replaces it (backups made with it "
            "will then need it re-imported to be restored)"
        )
    text = click.prompt("Backup key", hide_input=True)
    ref = _profile_call(lambda: import_backup_key(text))
    click.echo(f"Stored the backup key at {ref}.")


@cli.group()
def retention():
    """Apply the data retention policy (RETENTION_*_DAYS)."""


@retention.command("run")
@click.option("--dry-run", is_flag=True, help="Count what has expired; remove nothing.")
def retention_run(dry_run: bool):
    """Remove what has expired now, exactly as the worker's daily sweep does.

    Never removes the audit trail, or evidence a remaining draft cites.
    """
    from personalos.bootstrap import build_retention_sweeper

    report = _profile_call(lambda: build_retention_sweeper().run(dry_run=dry_run))
    _print_json(report.as_dict())


@cli.group()
def purge():
    """Delete your own data on purpose: one application, all email data, or everything.

    Each shows what it would remove and asks you to confirm. The audit trail
    records that a purge happened, its scope and who ran it, never what it removed.
    """


_purge_actor_option = click.option(
    "--actor",
    "actor_id",
    default=None,
    help="Whose data: API_ACTOR by default.",
)
_purge_yes_option = click.option("--yes", is_flag=True, help="Do not ask for confirmation.")
_purge_dry_run_option = click.option(
    "--dry-run", is_flag=True, help="Show what would be removed; remove nothing."
)


def _run_purge(scope, *, actor_id: str | None, yes: bool, dry_run: bool, application_id=None):
    from personalos.bootstrap import build_data_purger
    from personalos.domain.search_profiles import actor_user_id

    actor = actor_id or settings.api_actor
    user_id = actor_user_id(actor)
    purger = build_data_purger()
    preview = _profile_call(
        lambda: purger.preview(scope, user_id=user_id, application_id=application_id)
    )
    if dry_run:
        _print_json(preview.as_dict())
        return
    click.echo(f"This permanently deletes {preview.total} row(s):", err=True)
    for table, count in sorted(preview.removed.items()):
        click.echo(f"  {table}: {count}", err=True)
    if not yes:
        expected = f"purge {scope.value}"
        typed = click.prompt(f"Type '{expected}' to confirm", default="", show_default=False)
        if typed.strip() != expected:
            raise click.ClickException("not confirmed; nothing was deleted")
    report = _profile_call(
        lambda: purger.purge(scope, user_id=user_id, actor=actor, application_id=application_id)
    )
    _print_json(report.as_dict())


@purge.command("application")
@click.argument("application_id", type=click.UUID)
@_purge_actor_option
@_purge_yes_option
@_purge_dry_run_option
def purge_application(application_id, actor_id: str | None, yes: bool, dry_run: bool):
    """Delete one application and everything derived from it.

    Its drafts, recruiter messages, commitments, status history and follow-ups.
    Other applications, the posting and the audit trail are kept.
    """
    from personalos.domain.retention import PurgeScope

    _run_purge(
        PurgeScope.APPLICATION,
        actor_id=actor_id,
        yes=yes,
        dry_run=dry_run,
        application_id=application_id,
    )


@purge.command("email")
@_purge_actor_option
@_purge_yes_option
@_purge_dry_run_option
def purge_email(actor_id: str | None, yes: bool, dry_run: bool):
    """Delete all email-derived data: messages, commitments, reply drafts, inbox events.

    Applications stay. Disconnect Google (`auth google --revoke`) to stop new mail
    being read.
    """
    from personalos.domain.retention import PurgeScope

    _run_purge(PurgeScope.EMAIL, actor_id=actor_id, yes=yes, dry_run=dry_run)


@purge.command("all")
@_purge_actor_option
@_purge_yes_option
@_purge_dry_run_option
def purge_all(actor_id: str | None, yes: bool, dry_run: bool):
    """Delete everything in the database, the audit trail included.

    Only connection references are kept; `auth google --revoke` removes them and
    their keychain entries. Backups are not touched: delete them from BACKUP_DIR.
    """
    from personalos.domain.retention import PurgeScope

    _run_purge(PurgeScope.ALL, actor_id=actor_id, yes=yes, dry_run=dry_run)


@purge.command("outcomes")
@_purge_actor_option
@_purge_yes_option
@_purge_dry_run_option
def purge_outcomes(actor_id: str | None, yes: bool, dry_run: bool):
    """Delete your recommendation ledger: every recommendation, decision and outcome.

    Applications and postings stay. The ledger starts again empty.
    """
    from personalos.domain.retention import PurgeScope

    _run_purge(PurgeScope.OUTCOMES, actor_id=actor_id, yes=yes, dry_run=dry_run)


# --- Recommendation ledger -----------------------------------------------------------
#
# The same shapes as `/v1/outcomes`, scoped by `--actor` the way the API is
# scoped by its token (API_ACTOR by default). Nothing here changes scoring.


def _outcome_query(since, until, kinds, bands, board, company, score_bands, limit=50, offset=0):
    from personalos.domain.job_search import Recommendation
    from personalos.domain.recommendations import OutcomeQuery, RecommendationKind

    return OutcomeQuery(
        since=since,
        until=until,
        kinds=tuple(RecommendationKind(kind) for kind in kinds),
        bands=tuple(Recommendation(band) for band in bands),
        board=board or None,
        company=company or None,
        score_bands=tuple(score_bands),
        limit=limit,
        offset=offset,
    )


def _recommendation_kinds():
    from personalos.domain.recommendations import RecommendationKind

    return [kind.value for kind in RecommendationKind]


def _outcome_kinds():
    from personalos.domain.recommendations import OutcomeKind

    return [kind.value for kind in OutcomeKind]


def _outcome_filters(command):
    """The filters `outcomes report` and `outcomes list` share."""
    options = [
        click.option(
            "--since", type=click.DateTime(), default=None, help="Made at or after (UTC)."
        ),
        click.option("--until", type=click.DateTime(), default=None, help="Made before (UTC)."),
        click.option(
            "--kind",
            "kinds",
            multiple=True,
            type=click.Choice(_recommendation_kinds()),
            help="Only this kind (repeatable).",
        ),
        click.option(
            "--band",
            "bands",
            multiple=True,
            type=click.Choice(["APPLY", "MAYBE", "SKIP"]),
            help="Only this recommendation band (repeatable).",
        ),
        click.option("--board", default=None, help="A board token or a provider."),
        click.option("--company", default=None, help="Only this company."),
        click.option("--score-band", "score_bands", multiple=True, help="As 0.6-0.8 (repeatable)."),
        click.option(
            "--actor", "actor_id", default=None, help="Whose ledger: API_ACTOR by default."
        ),
        click.option(
            "--json", "as_json", is_flag=True, help="Print the API response body instead."
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


@cli.group()
def outcomes():
    """The recommendation ledger: what was recommended, decided and what happened."""


@outcomes.command("report")
@_outcome_filters
@click.option(
    "--min-sample",
    type=click.IntRange(min=1),
    default=None,
    help="Rates need this many submitted (default: OUTCOME_MIN_SAMPLE_SIZE).",
)
def outcomes_report(
    since, until, kinds, bands, board, company, score_bands, actor_id, as_json, min_sample
):
    """Response and interview rates by band, kind, board, score band and component.

    Every rate is shown with its count; below the minimum sample size it says
    "not enough data" instead of a percentage.
    """
    from personalos.bootstrap import build_recommendation_ledger
    from personalos.cli_views import render_outcome_summary

    summary = build_recommendation_ledger().summary(
        _outcome_query(since, until, kinds, bands, board, company, score_bands),
        access=_cli_access(actor_id),
        min_sample_size=min_sample,
    )
    click.echo(summary.model_dump_json(indent=2) if as_json else render_outcome_summary(summary))


@outcomes.command("list")
@_outcome_filters
@click.option("--limit", default=20, show_default=True, type=click.IntRange(1, 200))
@click.option("--offset", default=0, type=click.IntRange(min=0))
def outcomes_list(
    since, until, kinds, bands, board, company, score_bands, actor_id, as_json, limit, offset
):
    """The latest recommendations, newest first, each with its decisions and outcomes."""
    from personalos.bootstrap import build_recommendation_ledger
    from personalos.cli_views import render_timeline

    page = build_recommendation_ledger().page(
        _outcome_query(
            since, until, kinds, bands, board, company, score_bands, limit=limit, offset=offset
        ),
        access=_cli_access(actor_id),
    )
    if as_json:
        click.echo(page.model_dump_json(indent=2))
        return
    if not page.timelines:
        click.echo("No recommendations recorded yet.")
        return
    click.echo("\n".join(render_timeline(item) for item in page.timelines))
    click.echo(f"{page.offset + 1}-{page.offset + len(page.timelines)} of {page.total}")


@outcomes.command("show")
@click.argument("recommendation_id", type=click.UUID)
@click.option("--actor", "actor_id", default=None, help="Whose ledger: API_ACTOR by default.")
@click.option("--json", "as_json", is_flag=True, help="Print the API response body instead.")
def outcomes_show(recommendation_id, actor_id: str | None, as_json: bool):
    """One recommendation's timeline: what it said, what was decided, what happened."""
    from personalos.bootstrap import build_recommendation_ledger
    from personalos.cli_views import render_timeline

    timeline = build_recommendation_ledger().timeline(
        recommendation_id, access=_cli_access(actor_id)
    )
    if timeline is None:
        raise click.ClickException(f"recommendation '{recommendation_id}' not found")
    click.echo(timeline.model_dump_json(indent=2) if as_json else render_timeline(timeline))


@outcomes.command("record")
@click.argument("recommendation_id", type=click.UUID)
@click.argument("outcome", type=click.Choice(_outcome_kinds()))
@click.option(
    "--at", "occurred_at", type=click.DateTime(), default=None, help="When (UTC); now by default."
)
@click.option("--note", default=None, help="A short note: no message text, no secrets.")
@click.option("--actor", "actor_id", default=None, help="Whose ledger: API_ACTOR by default.")
def outcomes_record(recommendation_id, outcome: str, occurred_at, note, actor_id):
    """Record an outcome that happened off-system: a phone screen, a referral's answer."""
    from personalos.bootstrap import build_recommendation_ledger
    from personalos.cli_views import render_timeline
    from personalos.domain.recommendations import OutcomeKind

    access = _cli_access(actor_id)
    timeline = _profile_call(
        lambda: build_recommendation_ledger().record_outcome(
            recommendation_id,
            OutcomeKind(outcome),
            access=access,
            actor=access.actor_id,
            occurred_at=occurred_at,
            note=note,
        )
    )
    click.echo(render_timeline(timeline))


@outcomes.command("decide")
@click.argument("recommendation_id", type=click.UUID)
@click.argument("decision", type=click.Choice(["accepted", "rejected"]))
@click.option("--note", default=None, help="A short note.")
@click.option("--actor", "actor_id", default=None, help="Whose ledger: API_ACTOR by default.")
def outcomes_decide(recommendation_id, decision: str, note, actor_id):
    """Record that you accepted or rejected a recommendation. Accepting is not completing."""
    from personalos.bootstrap import build_recommendation_ledger
    from personalos.cli_views import render_timeline
    from personalos.domain.recommendations import DecisionKind

    access = _cli_access(actor_id)
    timeline = _profile_call(
        lambda: build_recommendation_ledger().decide(
            recommendation_id,
            DecisionKind(decision),
            access=access,
            actor=access.actor_id,
            note=note,
        )
    )
    click.echo(render_timeline(timeline))


@outcomes.command("correct")
@click.argument("recommendation_id", type=click.UUID)
@click.option("--note", required=True, help="What was wrong.")
@click.option("--kind", type=click.Choice(_recommendation_kinds()), default=None)
@click.option("--band", type=click.Choice(["APPLY", "MAYBE", "SKIP"]), default=None)
@click.option("--reasoning", default=None, help="A corrected reasoning summary.")
@click.option("--actor", "actor_id", default=None, help="Whose ledger: API_ACTOR by default.")
def outcomes_correct(recommendation_id, note, kind, band, reasoning, actor_id):
    """Correct a recommendation: a new row that supersedes it. The old one is kept as it was."""
    from personalos.bootstrap import build_recommendation_ledger
    from personalos.cli_views import render_timeline
    from personalos.domain.job_search import Recommendation
    from personalos.domain.recommendations import RecommendationKind

    access = _cli_access(actor_id)
    timeline = _profile_call(
        lambda: build_recommendation_ledger().correct(
            recommendation_id,
            access=access,
            actor=access.actor_id,
            note=note,
            kind=RecommendationKind(kind) if kind else None,
            band=Recommendation(band) if band else None,
            reasoning_summary=reasoning,
        )
    )
    click.echo(render_timeline(timeline))


@outcomes.command("sweep")
def outcomes_sweep():
    """Record ignored recommendations and unanswered applications now, as the worker does."""
    from personalos.bootstrap import build_recommendation_ledger

    _print_json(build_recommendation_ledger().sweep())


if __name__ == "__main__":
    cli()
