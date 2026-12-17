"""The graphs a worker runs unless the deployment names others.

`build_worker_graphs` is the default `settings.worker_graphs`. It compiles the
Supervisor and the Job Search subgraph on the durable Postgres checkpointer
-- one saver shared by both, so a workflow's threads are all found by its
`workflow_id` -- and binds every port that has a real implementation:

- the policy engine backed by `policy_decisions`, and the tool gateway behind it;
- the model gateway configured by `LLM_GATEWAY_CONFIG` (deterministic rules
  when unset) for intent routing, semantic assessment and recruiter mail;
- the persistence stores for profiles, postings, evidence, drafts, recruiter
  events, lifecycle transitions, durable waits and the outbox;
- the embedder `EMBEDDING_PROVIDER` names, the same one `ingest-resume`
  stores evidence vectors with (also the matcher's similarity feature);
- with `POSTING_MATCHES_ENABLED`, the match store as the run's scorer: a
  posting the match consumer already scored is read back, not re-scored;
- the job boards registered in `job_boards` (seeded from `GREENHOUSE_BOARDS`,
  `LEVER_SITES`, `ASHBY_BOARDS` and `WORKDAY_SITES`), through the gateway --
  for health checks: with `DISCOVERY_ENABLED` (the default) a run reads the
  postings the worker's background crawl stored (`posting_source`) and
  calls no board itself. Overriding `providers` without `posting_source`
  means "search these providers live", and turns the store read off;
- Google Calendar, as both the calendar reader and the calendar executor's
  client, once `MCP_GOOGLE_ENABLED` and `CALENDAR_TIME_ZONE` are set;
- the Gmail inbox, as the reader `email.received` runs fetch their message
  through, once `MCP_GOOGLE_ENABLED` and a mailbox scope
  (`GMAIL_RECRUITER_LABELS` / `GMAIL_RECRUITER_QUERIES`) are set;
- Gmail sends, as the executor for approved `send_recruiter_message` and
  `send_email` actions (reconciled against the Sent folder), once
  `MCP_GOOGLE_ENABLED` is set;
- the reply drafter, once the model configuration names a model for
  `reply_drafter` (its default spec does, for any non-`rules` configuration).

The ports with no adapter yet are bound to the `apps.worker.unconfigured`
stand-ins, which fail the step that reaches them with a retryable
`PortNotConfigured` rather than answer with nothing. `WorkerGraphs.unbound_ports`
lists them, and the worker logs that list at startup.

A deployment that wants other graphs names its own factory in `WORKER_GRAPHS`;
one that wants these graphs with a port or two swapped calls this with
`overrides`, keyed by `JobSearchGraph` constructor argument.
"""

import logging
import os
import socket
from collections.abc import Callable, Mapping
from typing import Any

from apps.worker.health_monitor import http_get_ok
from apps.worker.main import (
    WorkerGraphs,
    WorkflowScopedCalendarSubgraph,
    WorkflowScopedCommunicationsSubgraph,
    WorkflowScopedFileSubgraph,
    WorkflowScopedJobSubgraph,
)
from apps.worker.plan_steps import WorkflowScopedStepThreads
from apps.worker.unconfigured import (
    NotConfiguredApplicationStore,
    NotConfiguredApplicationSubmitter,
    NotConfiguredCalendar,
    NotConfiguredDraftWriter,
    NotConfiguredEmbedder,
    NotConfiguredJobBoard,
    NotConfiguredMailbox,
    NotConfiguredReplyDrafter,
    _NotConfigured,
)
from apps.worker.workflow_runner import DurableWorkflowRunner
from personalos.bootstrap import (
    build_application_transitioner,
    build_artifact_packet_builder,
    build_calendar_action_executor,
    build_calendar_graph,
    build_calendar_reader,
    build_communications_graph,
    build_document_overwrite_executor,
    build_durable_checkpointer,
    build_embedder,
    build_event_emitter,
    build_file_task_graph,
    build_gmail_outbound,
    build_gmail_recruiter_inbox,
    build_gmail_send_executor,
    build_gmail_send_reconcilers,
    build_gmail_thread_reader,
    build_google_calendar,
    build_integration_health_store,
    build_job_providers,
    build_model_gateway,
    build_pending_checkpoint_scheduler,
    build_policy_engine,
    build_posting_catalog,
    build_posting_store,
    build_recommendation_ledger,
    build_recruiter_event_store,
    build_reply_drafter,
    build_search_profile_store,
    build_tool_gateway,
    build_tracked_job_matcher,
    build_tracked_match_scorer,
    build_workflow_lease_store,
    build_workflow_thread_registry,
)
from personalos.config import settings
from personalos.domain.errors import PortNotConfigured
from personalos.domain.health import GOOGLE_MCP, HealthCheck
from personalos.domain.job_search import (
    ActionIntent,
    ActionKind,
    ActionReceipt,
    ApprovalDecision,
    JobSearchContractError,
)
from personalos.domain.routing import RouteDomain
from personalos.domain.workflow import (
    CALENDAR_THREAD_NAMESPACE,
    COMMUNICATIONS_THREAD_NAMESPACE,
    FILE_TASK_THREAD_NAMESPACE,
    JOB_SEARCH_THREAD_NAMESPACE,
    SUPERVISOR_THREAD_NAMESPACE,
)
from personalos.graphs.job_search import (
    ExtractingRecruiterClassifier,
    InterruptOnlyApprovalGate,
    JobSearchGraph,
)
from personalos.graphs.plan_steps import SubgraphStepRunner
from personalos.graphs.supervisor import SupervisorGraph
from personalos.mcp.health import MCPServerHealthCheck
from personalos.mcp.manager import get_mcp_manager
from personalos.models.embedding import PrivacyTier
from personalos.persistence.leases import DEFAULT_LEASE_TTL_SECONDS
from personalos.persistence.plan_audit import SqlPlanAuditRecorder

logger = logging.getLogger(__name__)


class ActionKindRouter:
    """Hands each approved action to the executor for its kind.

    What `ToolExecutor` wraps for the kinds `CalendarActionExecutor` passes
    on. A kind with no route is refused rather than guessed at.
    """

    def __init__(self, routes: Mapping[ActionKind, Any]):
        """Take the executor for each action kind."""
        self.routes = dict(routes)

    async def execute(self, intent: ActionIntent, decision: ApprovalDecision) -> ActionReceipt:
        executor = self.routes.get(intent.kind)
        if executor is None:
            raise JobSearchContractError(f"no executor is wired for '{intent.kind.value}' actions")
        return await executor.execute(intent, decision)


def default_job_search_ports(
    session_factory: Callable[[], Any],
) -> tuple[dict[str, Any], dict[str, list[_NotConfigured]]]:
    """`JobSearchGraph` keyword arguments for this build, and the stand-ins among them.

    The second value maps each argument to the `unconfigured` stand-ins bound
    under it, directly or inside an adapter (the calendar client inside the
    action executor), so replacing the argument also drops them from the
    unbound list.
    """
    policy = build_policy_engine(session_factory)
    models = build_model_gateway()
    # One matcher for runs and for tracked alignment, so a run finds the
    # matches the consumer stored (they are keyed by its version).
    matcher: Any = build_tracked_job_matcher(session_factory, gateway=models)
    scorer: Any = (
        build_tracked_match_scorer(matcher, session_factory)
        if settings.posting_matches_enabled
        else matcher
    )
    recruiter_events = build_recruiter_event_store(session_factory)
    extractor = models.recruiter_event_extractor()

    providers: list[Any] = list(build_job_providers(policy=policy, session_factory=session_factory))
    board_stubs: list[_NotConfigured] = []
    # A run reads what the background crawl stored -- once there is a board
    # to crawl. With none, it asks the stand-in instead, so the run says
    # that no board is configured rather than finding nothing in silence.
    posting_source = (
        build_posting_store(session_factory) if settings.discovery_enabled and providers else None
    )
    if not providers:
        board_stubs.append(NotConfiguredJobBoard())
        providers = list(board_stubs)

    writer: Any = models.draft_writer()
    packet_stubs: list[_NotConfigured] = []
    embedder: Any = build_embedder()
    if embedder is None:
        embedder = NotConfiguredEmbedder()
        packet_stubs.append(embedder)
    if writer is None:
        writer = NotConfiguredDraftWriter()
        packet_stubs.append(writer)

    mailbox = NotConfiguredMailbox()
    inbound_reader: Any
    inbound_stubs: list[_NotConfigured] = []
    try:
        inbound_reader = build_gmail_recruiter_inbox(session_factory=session_factory, policy=policy)
    except PortNotConfigured as exc:
        logger.info("the Gmail inbox is not wired: %s", exc)
        inbound_reader = mailbox
        inbound_stubs.append(mailbox)
    calendar: Any
    calendar_stubs: list[_NotConfigured] = []
    try:
        calendar = build_google_calendar(policy=policy)
    except PortNotConfigured as exc:
        logger.info("calendar is not wired: %s", exc)
        calendar = NotConfiguredCalendar()
        calendar_stubs.append(calendar)
    outbound: Any = None
    sender: Any = mailbox
    send_stubs: list[_NotConfigured] = [mailbox]
    try:
        outbound = build_gmail_outbound(policy=policy)
        sender = build_gmail_send_executor(outbound)
        send_stubs = []
    except PortNotConfigured as exc:
        logger.info("Gmail sends are not wired: %s", exc)
    submitter = NotConfiguredApplicationSubmitter()
    action_executor = build_calendar_action_executor(
        calendar,
        session_factory,
        policy=policy,
        fallback=ActionKindRouter(
            {
                ActionKind.SUBMIT_APPLICATION: submitter,
                ActionKind.SEND_RECRUITER_MESSAGE: sender,
                ActionKind.SEND_EMAIL: sender,
                ActionKind.OVERWRITE_DOCUMENT: build_document_overwrite_executor(
                    build_tool_gateway(policy=policy)
                ),
            }
        ),
        reconcilers=build_gmail_send_reconcilers(outbound) if outbound is not None else None,
    )
    application_store = NotConfiguredApplicationStore()
    reply_writer = models.reply_writer()
    reply_drafter: Any
    reply_stubs: list[_NotConfigured] = []
    if reply_writer is None:
        reply_drafter = NotConfiguredReplyDrafter()
        reply_stubs.append(reply_drafter)
    else:
        reply_drafter = build_reply_drafter(
            reply_writer,
            session_factory,
            embedder=None if isinstance(embedder, _NotConfigured) else embedder,
            mailbox=outbound,
            policy=policy,
        )

    ports: dict[str, Any] = {
        "profile_store": build_search_profile_store(session_factory),
        "providers": providers,
        "posting_catalog": build_posting_catalog(session_factory),
        "posting_source": posting_source,
        "scorer": scorer,
        "evidence_checker": scorer,
        "packet_builder": build_artifact_packet_builder(
            writer, embedder, session_factory, policy=policy
        ),
        "approval_gate": InterruptOnlyApprovalGate(),
        "action_executor": action_executor,
        "application_store": application_store,
        "event_emitter": build_event_emitter(session_factory),
        "recruiter_inbox": mailbox,
        "recruiter_classifier": ExtractingRecruiterClassifier(extractor),
        "checkpoint_scheduler": build_pending_checkpoint_scheduler(session_factory=session_factory),
        "recruiter_event_extractor": extractor,
        "application_directory": recruiter_events,
        "recruiter_event_recorder": recruiter_events,
        "reply_drafter": reply_drafter,
        "calendar_reader": calendar,
        "application_transitioner": build_application_transitioner(session_factory=session_factory),
        "inbound_message_reader": inbound_reader,
        # Every verdict, and every follow-up, reply or prep the run proposes,
        # with what the user decided (`outcomes report` reads it).
        "recommendation_ledger": (
            build_recommendation_ledger(session_factory)
            if settings.recommendation_ledger_enabled
            else None
        ),
    }
    stubs = {
        "providers": board_stubs,
        "packet_builder": packet_stubs,
        "action_executor": [*calendar_stubs, submitter, *send_stubs],
        "application_store": [application_store],
        "recruiter_inbox": [mailbox],
        "reply_drafter": reply_stubs,
        "calendar_reader": calendar_stubs,
        "inbound_message_reader": inbound_stubs,
    }
    return ports, stubs


def default_health_checks(ports: Mapping[str, Any]) -> list[HealthCheck]:
    """The health checks of the adapters behind `ports`, as the graphs will use them.

    Read from the final ports, after any override, so a replaced port is not
    checked. Stand-ins have nothing to check. The embedder is checked only
    when it is local: a probe of a hosted one would send text out on a timer.
    The Google MCP server is checked whenever it is enabled.
    """
    candidates: list[Any] = [
        *ports.get("providers", ()),
        ports.get("inbound_message_reader"),
        ports.get("calendar_reader"),
    ]
    embedder = _configured_embedder()
    if embedder is not None and getattr(embedder, "tier", PrivacyTier.LOCAL) is PrivacyTier.LOCAL:
        candidates.append(embedder)
    checks: list[HealthCheck] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate is None or isinstance(candidate, _NotConfigured):
            continue
        if not isinstance(candidate, HealthCheck) or candidate.integration in seen:
            continue
        seen.add(candidate.integration)
        checks.append(candidate)
    if settings.mcp_google_enabled:
        checks.append(MCPServerHealthCheck(get_mcp_manager(), "google", integration=GOOGLE_MCP))
    return checks


def _configured_embedder() -> Any:
    try:
        return build_embedder()
    except Exception as exc:  # noqa: BLE001 - an unusable embedder is reported elsewhere
        logger.info("the embedder is not health-checked: %s", exc)
        return None


def _communications_mailbox(session_factory: Callable[[], Any]) -> Any:
    """The Gmail thread reader, or the mailbox stand-in while Gmail is not configured."""
    try:
        return build_gmail_thread_reader(policy=build_policy_engine(session_factory))
    except PortNotConfigured as exc:
        logger.info("the Communications mailbox is not wired: %s", exc)
        return NotConfiguredMailbox()


def _calendar_graph(
    session_factory: Callable[[], Any], ports: Mapping[str, Any], checkpointer: Any
) -> Any:
    """The compiled Calendar subgraph, or `None` while the calendar is not configured.

    Not wired at all without `CALENDAR_TIME_ZONE` and the Google server: a
    calendar question then gets the Supervisor's clarification rather than an
    answer in some zone nobody chose.
    """
    try:
        reader = build_calendar_reader(policy=build_policy_engine(session_factory))
        return build_calendar_graph(
            calendar=reader,
            action_executor=ports["action_executor"],
            session_factory=session_factory,
            application_directory=ports.get("application_directory"),
            checkpointer=checkpointer,
        ).build()
    except PortNotConfigured as exc:
        logger.info("the Calendar subgraph is not wired: %s", exc)
        return None


def build_worker_graphs(
    session_factory: Callable[[], Any],
    *,
    overrides: Mapping[str, Any] | None = None,
    lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
) -> WorkerGraphs:
    """The Supervisor and the Job Search, File, Communications and Calendar subgraphs, durable.

    The Calendar subgraph is wired only once the calendar is configured. The
    Supervisor can also plan a request across domains (K4): each step runs
    through one of these subgraphs on a step thread of the same workflow, and
    the plan is recorded in the audit trail.

    `overrides` replaces `JobSearchGraph` arguments by name; an argument it
    replaces no longer counts towards `unbound_ports`. `lease_ttl_seconds`
    must match the worker's, as `apps.worker.main.build_worker` explains.
    """
    registry = build_workflow_thread_registry(session_factory)
    checkpointer = build_durable_checkpointer(session_factory, registry)
    ports, stubs = default_job_search_ports(session_factory)
    overrides = dict(overrides or {})
    if "providers" in overrides and "posting_source" not in overrides:
        # Providers handed in are providers to search: the quick start's
        # fake board, a test's recording one. Reading the crawl's store
        # instead would never call them.
        overrides["posting_source"] = None
    for name, port in overrides.items():
        ports[name] = port
        stubs.pop(name, None)

    model_checks = build_model_gateway().health_checks(get=http_get_ok)
    health_checks = [*default_health_checks(ports), *model_checks]

    job_search = JobSearchGraph(**ports, checkpointer=checkpointer).build()
    file_task = build_file_task_graph(
        gateway=build_tool_gateway(policy=build_policy_engine(session_factory)),
        checkpointer=checkpointer,
    ).build()
    communications = build_communications_graph(
        mailbox=_communications_mailbox(session_factory),
        action_executor=ports["action_executor"],
        session_factory=session_factory,
        recruiter_event_extractor=ports.get("recruiter_event_extractor"),
        checkpointer=checkpointer,
    ).build()
    calendar = _calendar_graph(session_factory, ports, checkpointer)
    step_threads = WorkflowScopedStepThreads(registry)
    step_graphs = {
        RouteDomain.JOB: job_search,
        RouteDomain.FILE: file_task,
        RouteDomain.COMMUNICATIONS: communications,
        RouteDomain.CALENDAR: calendar,
    }
    supervisor = SupervisorGraph(
        build_model_gateway().intent_classifier(),
        WorkflowScopedJobSubgraph(job_search, registry, prepare_application=True),
        file_subgraph=WorkflowScopedFileSubgraph(file_task, registry),
        communications_subgraph=WorkflowScopedCommunicationsSubgraph(communications, registry),
        calendar_subgraph=(
            WorkflowScopedCalendarSubgraph(calendar, registry) if calendar is not None else None
        ),
        checkpointer=checkpointer,
        task_planner=build_model_gateway().task_planner(
            repair_attempts=settings.supervisor_plan_repair_attempts
        ),
        step_runners={
            domain: SubgraphStepRunner(graph, domain, binder=step_threads)
            for domain, graph in step_graphs.items()
            if graph is not None
        },
        plan_audit=SqlPlanAuditRecorder(session_factory),
        max_plan_steps=settings.supervisor_max_plan_steps,
    ).build()

    owner = f"worker:{socket.gethostname()}:{os.getpid()}"
    leases = build_workflow_lease_store(session_factory, ttl_seconds=lease_ttl_seconds)
    integrations = build_integration_health_store(session_factory)

    def runner(graph: Any) -> DurableWorkflowRunner:
        return DurableWorkflowRunner(
            graph, registry=registry, leases=leases, owner=owner, integrations=integrations
        )

    return WorkerGraphs(
        runners={
            SUPERVISOR_THREAD_NAMESPACE: runner(supervisor),
            JOB_SEARCH_THREAD_NAMESPACE: runner(job_search),
            FILE_TASK_THREAD_NAMESPACE: runner(file_task),
            COMMUNICATIONS_THREAD_NAMESPACE: runner(communications),
            **({CALENDAR_THREAD_NAMESPACE: runner(calendar)} if calendar is not None else {}),
        },
        unbound_ports=tuple(sorted({stub.port for group in stubs.values() for stub in group})),
        health_checks=tuple(health_checks),
        model_integrations=tuple(check.integration for check in model_checks),
    )


__all__ = [
    "ActionKindRouter",
    "build_worker_graphs",
    "default_health_checks",
    "default_job_search_ports",
]
