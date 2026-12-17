"""The worker process: where every long-running step actually runs.

The API answers in milliseconds because it does nothing slow. `POST /v1/chat`,
`POST /v1/workflows/{id}/resume`, an approval decision and a retry each write a
row and return `202 Accepted`; job discovery, scoring, artifact drafting and
mailbox reads all happen inside a graph run, and graph runs happen here.
Progress reaches the caller through the workflow's progress log, which
`GET /v1/workflows/{id}/events` streams from any API process.

One worker runs three loops side by side, all against the same database:

- **Workflow commands** (`apps.worker.workflow_commands.run_commands`): claim a
  queued start, resume or retry and run it under the workflow's lease.
- **Outbox events** (`apps.worker.outbox_dispatcher.OutboxDispatcher.run`):
  deliver each event to its consumer, which may queue a workflow command.
  With `EVENT_TRANSPORT=redis` a fourth loop, the outbox relay
  (`apps.worker.event_relay.OutboxRelay.run`), publishes committed outbox
  rows to the broker, and the dispatcher delivers from the broker instead.
- **Scheduled sweeps** (`apps.worker.scheduler.Scheduler`): fire follow-up
  checkpoints that came due, stall quiet applications, expire unanswered
  approvals, poll Gmail for in-scope recruiter mail when it is configured,
  and queue the job boards that are due a crawl.
- **Job discovery** (`apps.worker.discovery.CrawlLoop`): crawl the queued
  boards, a few at a time and paced per host, into the posting catalog that
  Job Search runs read (`DISCOVERY_ENABLED`).

**This process remembers nothing a restart would lose.** A claimed command is a
row; a run's progress is its checkpoints; a wait is a `pending_checkpoints` row
with a `trigger_at`. Kill the worker anywhere and start another: the claim goes
stale and is reclaimed, the reclaiming worker sees the run's own checkpoint and
continues from it, and the first sweep finds every wait that came due in the
meantime. Any number of workers may run at once; claims, leases and guarded
writes keep each piece of work to one of them.

Which graphs a worker runs is a deployment decision, made by a factory named in
`settings.worker_graphs` (`module:callable`, taking a session factory and
returning `WorkerGraphs`). The default, `apps.worker.graphs:build_worker_graphs`,
runs the Supervisor and the Job Search subgraph with every port this build has
an adapter for. A worker started with the setting emptied still delivers events
and runs the approval and stall sweeps, and leaves workflow commands queued --
where `GET /v1/workflows/{id}` reports them -- for a worker that can run them.
"""

import asyncio
import importlib
import logging
import signal
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from langgraph.config import get_config

from apps.worker.checkpoint_monitor import CheckpointConditionEvaluator, PendingCheckpointMonitor
from apps.worker.discovery import (
    CrawlLoop,
    Discovery,
    build_discovery,
    prime_discovery_metrics,
)
from apps.worker.event_relay import OutboxRelay, build_event_relay
from apps.worker.health_monitor import GatedSweep, HealthGate, IntegrationHealthMonitor
from apps.worker.heartbeat import Heartbeat
from apps.worker.outbox_dispatcher import OutboxDispatcher, build_outbox_dispatcher
from apps.worker.plan_steps import PlanStepResumer
from apps.worker.scheduler import ScheduledSweep, Scheduler
from apps.worker.stall_monitor import StalledApplicationMonitor
from apps.worker.workflow_commands import COMMAND_OUTCOMES, AfterRun, process_next, run_commands
from apps.worker.workflow_runner import DurableWorkflowRunner
from personalos.bootstrap import (
    build_application_lifecycle_store,
    build_approval_queue,
    build_backup_service,
    build_board_lister,
    build_calendar_subgraph_runner,
    build_checkpoint_condition_evaluator,
    build_communications_subgraph_runner,
    build_file_task_subgraph_runner,
    build_gmail_recruiter_inbox,
    build_integration_health_store,
    build_job_search_subgraph_runner,
    build_match_tracker,
    build_pending_checkpoint_store,
    build_policy_engine,
    build_posting_match_store,
    build_recommendation_ledger,
    build_retention_sweeper,
    build_worker_command_queue,
    build_workflow_thread_registry,
    register_calendar_thread,
    register_communications_thread,
    register_file_task_thread,
    register_job_search_thread,
    register_mcp_servers,
)
from personalos.config import settings
from personalos.domain.errors import PortNotConfigured, ValidationFailed
from personalos.domain.event_transport import FailureOutcome
from personalos.domain.health import GMAIL, HealthCheck
from personalos.domain.progress import ProgressEventType, approval_requested_data
from personalos.domain.workflow import JOB_SEARCH_THREAD_NAMESPACE, WorkflowCommandKind
from personalos.observability import metrics
from personalos.observability.metrics import Metric, RetrySource, WorkflowOutcome
from personalos.observability.metrics_setup import configure_metrics_from_settings
from personalos.observability.structured_logging import configure_logging_from_settings
from personalos.observability.tracing_setup import configure_tracing_from_settings
from personalos.persistence.checkpointer import (
    RUN_STATUS_COMPLETED,
    RUN_STATUS_FAILED,
    RUN_STATUS_RUNNING,
    WorkflowThreadRegistry,
)
from personalos.persistence.database import SessionLocal
from personalos.persistence.leases import DEFAULT_LEASE_TTL_SECONDS
from personalos.persistence.workflow_commands import WorkflowCommandQueue
from personalos.persistence.workflow_progress import WorkflowProgressLog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerGraphs:
    """The graphs one worker can run, as runners keyed by thread kind.

    `runners` maps a thread id's namespace -- `supervisor`, `job_search`, ... --
    to the runner for the graph threads of that kind run on, exactly as
    `apps.worker.workflow_commands.process_next` looks them up. The job search
    runner is also what a fired follow-up checkpoint starts its thread on.
    `evaluator` answers the conditions those checkpoints wait on; by default,
    from the database. `unbound_ports` names the ports the graphs were built
    with a not-configured stand-in for, which the worker logs at startup.
    `health_checks` are the health checks of the adapters the graphs were
    built with, which the worker runs on a schedule; `model_integrations`
    names the model servers model-backed steps run on, so work that needs a
    model waits while its server is down.
    """

    runners: Mapping[str, DurableWorkflowRunner] = field(default_factory=dict)
    evaluator: CheckpointConditionEvaluator | None = None
    unbound_ports: tuple[str, ...] = ()
    health_checks: tuple[HealthCheck, ...] = ()
    model_integrations: tuple[str, ...] = ()
    #: Replaces the adapters the background crawl reads boards with (still
    #: through the tool gateway); the quick start's fixture boards.
    board_lister: Any = None

    @property
    def follow_ups(self) -> DurableWorkflowRunner | None:
        """The runner a fired follow-up checkpoint resumes its thread on."""
        return self.runners.get(JOB_SEARCH_THREAD_NAMESPACE)


#: Composes a worker's graphs over one database.
GraphFactory = Callable[[Callable[[], Any]], WorkerGraphs]


def note_paused_subthread(
    registry: WorkflowThreadRegistry, thread: Any, stored: Any, correlation_id: Any
) -> None:
    """Record `approval_requested` for each interrupt a Supervisor step left a sub-thread at.

    A sub-thread is run from inside the Supervisor's step, not by a
    `DurableWorkflowRunner`, so nothing watched its stream: without this its
    approval leaves no progress event. The progress stream would then not show
    it, and the stall check (`OperationalStateReader`), which tells a workflow
    waiting on a person from a stalled one by that event, would report a
    workflow parked at its approval as stalled until it was answered.
    """
    progress = WorkflowProgressLog(registry.session_factory)
    for task in getattr(stored, "tasks", None) or ():
        for interrupt in getattr(task, "interrupts", None) or ():
            try:
                progress.record(
                    thread.workflow_id,
                    ProgressEventType.APPROVAL_REQUESTED,
                    thread_id=thread.thread_id,
                    correlation_id=correlation_id,
                    data=approval_requested_data(
                        step=getattr(task, "name", None),
                        interrupt_id=getattr(interrupt, "id", None),
                        value=getattr(interrupt, "value", None),
                    ),
                )
            except Exception:
                logger.exception(
                    "progress log refused approval_requested for thread '%s'", thread.thread_id
                )


class WorkflowScopedJobSubgraph:
    """The Supervisor's job-search port, bound per run to that run's own workflow.

    `build_job_search_subgraph_runner` binds a runner to one thread, which fits
    a process that runs one conversation. A worker runs every conversation, so
    this resolves the thread at call time instead: the job search for a
    Supervisor run goes on a job-search thread of the *same* workflow, keyed by
    the workflow id, registered on first use and found again on every later
    call -- including the one a restarted worker makes when it re-runs the
    Supervisor step it died in, which is what lets that call continue the
    search rather than begin it again.

    The candidate is the one the Supervisor thread was registered for; a
    conversation started without one falls back to `default_user_id`, and with
    neither the request is refused rather than searched for nobody.
    """

    def __init__(
        self,
        compiled_subgraph: Any,
        registry: WorkflowThreadRegistry,
        *,
        default_user_id: UUID | None = None,
        prepare_application: bool = False,
    ):
        """Take the compiled job-search graph and the registry its threads are bound in."""
        self.subgraph = compiled_subgraph
        self.registry = registry
        self.default_user_id = default_user_id
        self.prepare_application = prepare_application

    async def __call__(self, task_dag: dict[str, Any], state: Any) -> dict[str, Any]:
        """Run the job search for the Supervisor run currently executing."""
        configurable = get_config().get("configurable") or {}
        supervisor_thread_id = configurable.get("thread_id")
        workflow_id = configurable.get("workflow_id")
        if not supervisor_thread_id or not workflow_id:
            raise ValidationFailed(
                "the job search port was called outside a registered Supervisor run"
            )
        workflow_id = UUID(str(workflow_id))
        user_id = self.registry.user_id_for(supervisor_thread_id) or self.default_user_id
        if user_id is None:
            raise ValidationFailed(
                f"workflow {workflow_id} names no candidate to search for; start the "
                f"conversation with a user_id"
            )
        correlation_id = configurable.get("correlation_id")
        thread = register_job_search_thread(
            user_id=user_id,
            registry=self.registry,
            workflow_id=workflow_id,
            search_key=str(workflow_id),
            actor_id=configurable.get("actor_id") or "system",
            correlation_id=UUID(str(correlation_id)) if correlation_id else None,
        )
        runner = build_job_search_subgraph_runner(
            self.subgraph,
            user_id=user_id,
            thread=thread,
            prepare_application=self.prepare_application,
        )
        # Marked as `DurableWorkflowRunner` marks the threads it runs, since
        # this one is run from inside the Supervisor's step rather than by a
        # runner: the workflow's status is read from every thread's row.
        self.registry.mark_status(thread.thread_id, RUN_STATUS_RUNNING, started=True)
        try:
            result = await runner(task_dag, state)
        except Exception:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_FAILED, finished=True)
            raise
        stored = await self.subgraph.aget_state(thread.config())
        if not stored.next:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_COMPLETED, finished=True)
        else:
            note_paused_subthread(self.registry, thread, stored, correlation_id)
        return result


class WorkflowScopedFileSubgraph:
    """The Supervisor's file port, bound per run to that run's own workflow.

    The file-task analogue of `WorkflowScopedJobSubgraph`: the task goes on a
    `file_task` thread of the *same* workflow, keyed by the workflow id and
    owned by the conversation's candidate, so its approval is that actor's to
    answer and a restarted worker continues it rather than starting over.
    """

    def __init__(
        self,
        compiled_subgraph: Any,
        registry: WorkflowThreadRegistry,
        *,
        default_user_id: UUID | None = None,
    ):
        self.subgraph = compiled_subgraph
        self.registry = registry
        self.default_user_id = default_user_id

    async def __call__(self, task_dag: dict[str, Any], state: Any) -> dict[str, Any]:
        """Run the file task for the Supervisor run currently executing."""
        configurable = get_config().get("configurable") or {}
        supervisor_thread_id = configurable.get("thread_id")
        workflow_id = configurable.get("workflow_id")
        if not supervisor_thread_id or not workflow_id:
            raise ValidationFailed("the file port was called outside a registered Supervisor run")
        workflow_id = UUID(str(workflow_id))
        user_id = self.registry.user_id_for(supervisor_thread_id) or self.default_user_id
        if user_id is None:
            raise ValidationFailed(
                f"workflow {workflow_id} names no candidate whose files to work on; start "
                f"the conversation with a user_id"
            )
        correlation_id = configurable.get("correlation_id")
        thread = register_file_task_thread(
            user_id=user_id,
            registry=self.registry,
            workflow_id=workflow_id,
            task_key=str(workflow_id),
            actor_id=configurable.get("actor_id") or "system",
            correlation_id=UUID(str(correlation_id)) if correlation_id else None,
        )
        runner = build_file_task_subgraph_runner(self.subgraph, user_id=user_id, thread=thread)
        self.registry.mark_status(thread.thread_id, RUN_STATUS_RUNNING, started=True)
        try:
            result = await runner(task_dag, state)
        except Exception:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_FAILED, finished=True)
            raise
        stored = await self.subgraph.aget_state(thread.config())
        if not stored.next:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_COMPLETED, finished=True)
        else:
            note_paused_subthread(self.registry, thread, stored, correlation_id)
        return result


class WorkflowScopedCommunicationsSubgraph:
    """The Supervisor's communications port, bound per run to that run's own workflow.

    As `WorkflowScopedFileSubgraph`: the task runs on a `communications`
    thread of the same workflow, keyed by the workflow id and owned by the
    conversation's candidate, so its send approval is that actor's to answer
    and a restarted worker continues a reply parked at approval.
    """

    def __init__(
        self,
        compiled_subgraph: Any,
        registry: WorkflowThreadRegistry,
        *,
        default_user_id: UUID | None = None,
    ):
        self.subgraph = compiled_subgraph
        self.registry = registry
        self.default_user_id = default_user_id

    async def __call__(self, task_dag: dict[str, Any], state: Any) -> dict[str, Any]:
        """Run the communications task for the Supervisor run currently executing."""
        configurable = get_config().get("configurable") or {}
        supervisor_thread_id = configurable.get("thread_id")
        workflow_id = configurable.get("workflow_id")
        if not supervisor_thread_id or not workflow_id:
            raise ValidationFailed(
                "the communications port was called outside a registered Supervisor run"
            )
        workflow_id = UUID(str(workflow_id))
        user_id = self.registry.user_id_for(supervisor_thread_id) or self.default_user_id
        if user_id is None:
            raise ValidationFailed(
                f"workflow {workflow_id} names no candidate whose mail to work on; start "
                f"the conversation with a user_id"
            )
        correlation_id = configurable.get("correlation_id")
        thread = register_communications_thread(
            user_id=user_id,
            registry=self.registry,
            workflow_id=workflow_id,
            task_key=str(workflow_id),
            actor_id=configurable.get("actor_id") or "system",
            correlation_id=UUID(str(correlation_id)) if correlation_id else None,
        )
        runner = build_communications_subgraph_runner(self.subgraph, user_id=user_id, thread=thread)
        self.registry.mark_status(thread.thread_id, RUN_STATUS_RUNNING, started=True)
        try:
            result = await runner(task_dag, state)
        except Exception:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_FAILED, finished=True)
            raise
        stored = await self.subgraph.aget_state(thread.config())
        if not stored.next:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_COMPLETED, finished=True)
        else:
            note_paused_subthread(self.registry, thread, stored, correlation_id)
        return result


class WorkflowScopedCalendarSubgraph:
    """The Supervisor's calendar port, bound per run to that run's own workflow.

    As `WorkflowScopedCommunicationsSubgraph`: the task runs on a `calendar`
    thread of the same workflow, keyed by the workflow id and owned by the
    conversation's candidate, so its write approvals are that actor's to
    answer and a restarted worker continues a change parked at approval.
    """

    def __init__(
        self,
        compiled_subgraph: Any,
        registry: WorkflowThreadRegistry,
        *,
        default_user_id: UUID | None = None,
    ):
        self.subgraph = compiled_subgraph
        self.registry = registry
        self.default_user_id = default_user_id

    async def __call__(self, task_dag: dict[str, Any], state: Any) -> dict[str, Any]:
        """Run the calendar task for the Supervisor run currently executing."""
        configurable = get_config().get("configurable") or {}
        supervisor_thread_id = configurable.get("thread_id")
        workflow_id = configurable.get("workflow_id")
        if not supervisor_thread_id or not workflow_id:
            raise ValidationFailed(
                "the calendar port was called outside a registered Supervisor run"
            )
        workflow_id = UUID(str(workflow_id))
        user_id = self.registry.user_id_for(supervisor_thread_id) or self.default_user_id
        if user_id is None:
            raise ValidationFailed(
                f"workflow {workflow_id} names no candidate whose calendar to work on; start "
                f"the conversation with a user_id"
            )
        correlation_id = configurable.get("correlation_id")
        thread = register_calendar_thread(
            user_id=user_id,
            registry=self.registry,
            workflow_id=workflow_id,
            task_key=str(workflow_id),
            actor_id=configurable.get("actor_id") or "system",
            correlation_id=UUID(str(correlation_id)) if correlation_id else None,
        )
        runner = build_calendar_subgraph_runner(self.subgraph, user_id=user_id, thread=thread)
        self.registry.mark_status(thread.thread_id, RUN_STATUS_RUNNING, started=True)
        try:
            result = await runner(task_dag, state)
        except Exception:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_FAILED, finished=True)
            raise
        stored = await self.subgraph.aget_state(thread.config())
        if not stored.next:
            self.registry.mark_status(thread.thread_id, RUN_STATUS_COMPLETED, finished=True)
        else:
            note_paused_subthread(self.registry, thread, stored, correlation_id)
        return result


class Worker:
    """Runs workflow commands, outbox deliveries and scheduled sweeps until stopped."""

    def __init__(
        self,
        *,
        commands: WorkflowCommandQueue,
        runners: Mapping[str, DurableWorkflowRunner],
        dispatcher: OutboxDispatcher | None = None,
        scheduler: Scheduler | None = None,
        idle_seconds: float = 1.0,
        relay: OutboxRelay | None = None,
        gate: HealthGate | None = None,
        after_run: AfterRun | None = None,
        heartbeat: Heartbeat | None = None,
        discovery: CrawlLoop | None = None,
    ):
        """Wire the queue and runners, and optionally the dispatcher, scheduler and gate.

        `discovery`, when given, crawls the job boards its sweep (one of the
        scheduler's) queues (`apps.worker.discovery`).

        `heartbeat`, when given, runs beside the other loops so a container
        health check can tell the worker is alive (`apps.worker.heartbeat`).

        `relay`, when given, publishes outbox rows to the event broker the
        dispatcher then delivers from (`apps.worker.event_relay`).

        `gate` is the circuit breaker commands pass through before they run.
        `after_run` follows each command that ran; by default, the
        `PlanStepResumer` that wakes a plan parked on the step thread a
        command just moved.
        """
        self.commands = commands
        self.runners = dict(runners)
        self.dispatcher = dispatcher
        self.relay = relay
        self.scheduler = scheduler
        self.idle_seconds = idle_seconds
        self.gate = gate
        self.heartbeat = heartbeat
        self.discovery = discovery
        self.after_run = (
            after_run if after_run is not None else PlanStepResumer(commands, self.runners)
        )

    async def run(self, stop: asyncio.Event) -> None:
        """Run every loop this worker has until `stop` is set."""
        loops = []
        if self.runners:
            loops.append(
                run_commands(
                    self.commands,
                    self.runners,
                    stop,
                    idle_seconds=self.idle_seconds,
                    gate=self.gate,
                    after_run=self.after_run,
                )
            )
        else:
            logger.warning(
                "this worker has no graphs wired; workflow commands stay queued for a "
                "worker that can run them"
            )
        if self.relay is not None:
            loops.append(self.relay.run(stop, idle_seconds=self.idle_seconds))
        if self.dispatcher is not None:
            loops.append(self.dispatcher.run(stop, idle_seconds=self.idle_seconds))
        if self.scheduler is not None:
            loops.append(self.scheduler.run(stop))
        if self.heartbeat is not None:
            loops.append(self.heartbeat.run(stop))
        if self.discovery is not None:
            loops.append(self.discovery.run(stop))
        logger.info("worker started with %s loop(s)", len(loops))
        await asyncio.gather(*loops)
        logger.info("worker stopped")

    async def drain(self, limit: int | None = None) -> int:
        """Run queued commands until none is claimable (or `limit` ran). Returns how many."""
        ran = 0
        while limit is None or ran < limit:
            if not await process_next(
                self.commands, self.runners, gate=self.gate, after_run=self.after_run
            ):
                break
            ran += 1
        return ran


def build_health_gate(session_factory: Callable[[], Any], graphs: WorkerGraphs) -> HealthGate:
    """The circuit breaker a worker's commands and follow-ups pass through."""
    return HealthGate(
        build_integration_health_store(session_factory),
        model_integrations=graphs.model_integrations,
        retry_after=timedelta(seconds=settings.integration_circuit_retry_seconds),
    )


def build_scheduler(
    session_factory: Callable[[], Any],
    graphs: WorkerGraphs,
    *,
    clock: Callable[[], datetime] | None = None,
    gate: HealthGate | None = None,
    discovery: Discovery | None = None,
) -> Scheduler:
    """The sweeps a worker runs: follow-ups, stalled applications, approval expiry,
    Gmail, integration health, data retention, (when enabled) backups,
    (given `discovery`) the sweep that queues job boards due a crawl, and
    (with `POSTING_MATCHES_ENABLED`) the match refresh and the daily
    `postings.matched` digest.

    The follow-up sweep is left out when no job search graph is wired, since a
    checkpoint it fired would have nothing to run on; the checkpoint stays
    pending, and due, for a worker that has one. The Gmail poll is left out
    until the mailbox is configured (`build_gmail_recruiter_inbox`), and
    skipped while Gmail is down or awaiting a reconnect. The health sweep runs
    the checks of every adapter the graphs were built with, and the Gmail
    inbox's.
    """
    gate = gate or build_health_gate(session_factory, graphs)
    health = gate.store
    clock_kwargs = {"clock": clock} if clock is not None else {}
    registry = build_workflow_thread_registry(session_factory)
    approvals = build_approval_queue(session_factory, registry)
    if clock is not None:
        approvals.clock = clock
    stalls = StalledApplicationMonitor(
        store=build_application_lifecycle_store(session_factory), **clock_kwargs
    )
    sweeps = [
        ScheduledSweep(
            "approval_expiry",
            settings.worker_approval_expiry_sweep_seconds,
            approvals.expire_overdue,
        ),
        ScheduledSweep(
            "stalled_applications",
            settings.application_stall_check_interval_seconds,
            stalls.sweep,
        ),
    ]
    sweeps.extend(_data_lifecycle_sweeps(session_factory))
    sweeps.extend(_posting_match_sweeps(session_factory, clock))
    sweeps.extend(_recommendation_ledger_sweeps(session_factory, clock))
    if discovery is not None:
        sweeps.append(
            ScheduledSweep("job_discovery", settings.discovery_sweep_seconds, discovery.sweep.sweep)
        )
    inbox = _gmail_inbox(session_factory)
    checks: list[HealthCheck] = list(graphs.health_checks)
    if inbox is not None:
        sweeps.append(
            ScheduledSweep(
                "gmail_inbox",
                settings.gmail_poll_interval_seconds,
                GatedSweep(GMAIL, inbox.poll, health),
            )
        )
        if isinstance(inbox, HealthCheck):
            checks.append(inbox)
    if checks:
        monitor_health = IntegrationHealthMonitor(checks, health)
        sweeps.insert(
            0,
            ScheduledSweep(
                "integration_health",
                settings.integration_health_check_seconds,
                monitor_health.sweep,
            ),
        )
    if graphs.follow_ups is not None:
        store = build_pending_checkpoint_store(session_factory)
        if clock is not None:
            store.clock = clock
        monitor = PendingCheckpointMonitor(
            store=store,
            evaluator=graphs.evaluator or build_checkpoint_condition_evaluator(session_factory),
            runner=graphs.follow_ups,
            registry=registry,
            gate=gate,
            **clock_kwargs,
        )
        sweeps.insert(
            0,
            ScheduledSweep(
                "follow_up_checkpoints", settings.worker_checkpoint_sweep_seconds, monitor.sweep
            ),
        )
    # Health first, so every other sweep in a pass sees what it just found.
    sweeps.sort(key=lambda sweep: sweep.name != "integration_health")
    return Scheduler(sweeps)


#: How often the worker looks at whether a backup is due. The backup itself is
#: taken only when the newest one is older than BACKUP_INTERVAL_SECONDS, so a
#: restarted worker does not take one on every start.
BACKUP_CHECK_SECONDS = 3600


def _data_lifecycle_sweeps(session_factory: Callable[[], Any]) -> list[ScheduledSweep]:
    """Retention, and the scheduled backup when it is turned on (docs/BACKUP_AND_RETENTION.md)."""
    sweeps = []
    if settings.retention_enabled:
        sweeps.append(
            ScheduledSweep(
                "data_retention",
                settings.retention_sweep_seconds,
                build_retention_sweeper(session_factory).sweep,
            )
        )
    if settings.backup_schedule_enabled:
        backups = build_backup_service()
        interval = settings.backup_interval_seconds
        sweeps.append(
            ScheduledSweep(
                "database_backup",
                min(BACKUP_CHECK_SECONDS, interval),
                lambda: backups.sweep(min_age_seconds=interval),
            )
        )
    return sweeps


def _posting_match_sweeps(
    session_factory: Callable[[], Any], clock: Callable[[], datetime] | None
) -> list[ScheduledSweep]:
    """Tracked alignment's sweeps: re-score stale matches, and stage the daily digest.

    The digest is a read -- an outbox event, no message to anyone -- so it
    takes no approval. Its interval is also the least time between two
    digests for one candidate, so a worker restarted mid-day does not send a
    second one.
    """
    if not settings.posting_matches_enabled:
        return []
    store = build_posting_match_store(session_factory, clock=clock)
    tracker = build_match_tracker(session_factory, clock=clock)
    interval = settings.posting_match_digest_seconds

    async def refresh() -> dict[str, int]:
        return (await tracker.refresh()).as_dict()

    def digest() -> int:
        return len(store.digest(min_interval=timedelta(seconds=interval)))

    return [
        ScheduledSweep("posting_match_refresh", settings.posting_match_refresh_seconds, refresh),
        ScheduledSweep("posting_match_digest", interval, digest),
    ]


def _recommendation_ledger_sweeps(
    session_factory: Callable[[], Any], clock: Callable[[], datetime] | None
) -> list[ScheduledSweep]:
    """The ledger's sweep: what silence means.

    A recommendation left without a decision past
    RECOMMENDATION_DECISION_WINDOW_DAYS is recorded as ignored, and a
    submission nobody answered within OUTCOME_NO_RESPONSE_DAYS as
    `no_response`. It only records; it changes no scoring.
    """
    if not settings.recommendation_ledger_enabled:
        return []
    ledger = build_recommendation_ledger(session_factory, clock=clock)
    return [
        ScheduledSweep(
            "recommendation_ledger", settings.recommendation_ledger_sweep_seconds, ledger.sweep
        )
    ]


def _gmail_inbox(session_factory: Callable[[], Any]) -> Any:
    """The Gmail inbox poller, when a scope, the Google server and an account are all set."""
    try:
        return build_gmail_recruiter_inbox(session_factory=session_factory)
    except PortNotConfigured as exc:
        logger.info("not polling Gmail: %s", exc)
        return None


def build_worker(
    session_factory: Callable[[], Any] = SessionLocal,
    graphs: WorkerGraphs | None = None,
    *,
    lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
    idle_seconds: float | None = None,
    clock: Callable[[], datetime] | None = None,
) -> Worker:
    """A worker over one database, running `graphs`.

    `lease_ttl_seconds` must match the TTL the runners' lease stores were built
    with: it is how old a claim has to be before this worker treats the worker
    that made it as gone.
    """
    graphs = graphs or WorkerGraphs()
    gate = build_health_gate(session_factory, graphs)
    discovery = (
        build_discovery(
            session_factory,
            clock=clock,
            lister=(
                build_board_lister(
                    policy=build_policy_engine(session_factory), lister=graphs.board_lister
                )
                if graphs.board_lister is not None
                else None
            ),
        )
        if settings.discovery_enabled
        else None
    )
    return Worker(
        commands=build_worker_command_queue(session_factory, lease_ttl_seconds=lease_ttl_seconds),
        runners=graphs.runners,
        dispatcher=build_outbox_dispatcher(session_factory),
        relay=build_event_relay(session_factory),
        scheduler=build_scheduler(
            session_factory, graphs, clock=clock, gate=gate, discovery=discovery
        ),
        discovery=discovery.loop if discovery is not None else None,
        idle_seconds=settings.worker_idle_seconds if idle_seconds is None else idle_seconds,
        gate=gate,
        heartbeat=(
            Heartbeat(settings.worker_heartbeat_file, settings.worker_heartbeat_seconds)
            if settings.worker_heartbeat_file.strip()
            else None
        ),
    )


def load_graph_factory(spec: str) -> GraphFactory:
    """Import the `module:callable` a deployment named as its graph factory."""
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"worker graph factory must be 'module:callable', not '{spec}'")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise ValueError(f"worker graph factory '{spec}' is not callable")
    return factory


def log_wired_graphs(spec: str, graphs: WorkerGraphs) -> None:
    """Say at startup which graphs this worker runs, and which ports they lack."""
    if not graphs.runners:
        logger.warning("no graphs wired%s", f" by '{spec}'" if spec else "")
        return
    logger.info("wired graphs from '%s': %s", spec, ", ".join(sorted(graphs.runners)))
    if graphs.unbound_ports:
        logger.warning(
            "unbound ports (steps that need them fail with a retryable PortNotConfigured): %s",
            ", ".join(graphs.unbound_ports),
        )


def prime_worker_metrics(graphs: WorkerGraphs) -> None:
    """Start the worker's rare-event counters at zero, so a rate over them is 0, not no data.

    Dead letters, retries and failed runs are what the dashboards and alerts
    watch for, and a counter that has never been incremented has no series
    at all. Only label sets the worker can name up front are primed: each
    wired graph's outcomes, each command kind's outcomes, each retry source.
    """
    metrics.prime(
        Metric.WORKFLOW_RUNS,
        (
            {"graph": graph, "outcome": outcome}
            for graph in graphs.runners
            for outcome in WorkflowOutcome
        ),
    )
    metrics.prime(
        Metric.WORKER_COMMANDS,
        (
            {"kind": kind, "outcome": outcome}
            for kind in WorkflowCommandKind
            for outcome in COMMAND_OUTCOMES
        ),
    )
    metrics.prime(Metric.WORKER_RETRIES, ({"source": source} for source in RetrySource))
    metrics.prime(
        Metric.OUTBOX_DELIVERIES,
        ({"event_type": "any", "outcome": outcome} for outcome in (*FailureOutcome, "acked")),
    )
    if settings.discovery_enabled:
        prime_discovery_metrics()


def main(graph_factory: str | None = None) -> None:
    """Run a worker until SIGINT or SIGTERM, finishing the step in hand first.

    A stop lets each loop finish what it is doing and then exit; a run in the
    middle of a step completes that step's checkpoint. A worker killed outright
    loses nothing either -- see the module docstring -- it just takes a lease
    TTL longer for another worker to pick its command up.
    """
    spec = graph_factory if graph_factory is not None else settings.worker_graphs
    configure_tracing_from_settings("personalos-worker")
    configure_metrics_from_settings("personalos-worker")
    register_mcp_servers()
    graphs = load_graph_factory(spec)(SessionLocal) if spec else WorkerGraphs()
    log_wired_graphs(spec, graphs)
    prime_worker_metrics(graphs)
    worker = build_worker(SessionLocal, graphs)

    async def run() -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        await worker.run(stop)

    asyncio.run(run())


__all__ = [
    "GraphFactory",
    "Worker",
    "WorkerGraphs",
    "WorkflowScopedJobSubgraph",
    "WorkflowScopedFileSubgraph",
    "WorkflowScopedCommunicationsSubgraph",
    "WorkflowScopedCalendarSubgraph",
    "build_health_gate",
    "build_scheduler",
    "build_worker",
    "load_graph_factory",
    "log_wired_graphs",
    "main",
    "prime_worker_metrics",
]


if __name__ == "__main__":  # pragma: no cover - the process entry point
    configure_logging_from_settings()
    main()
