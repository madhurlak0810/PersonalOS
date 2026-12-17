"""Plain-text views of a workflow for the CLI: what was suggested, what was done.

Renders the same bodies the API returns (`WorkflowStatusResponse`,
`PendingApprovalItem`), so the terminal and the API can never disagree about
an action's status. The layout is the point:

- **Done** lists `EXECUTED` actions only, each with its receipt and audit link.
- **Waiting for your approval** and **Suggested** say, in their headings, that
  nothing has been sent; an approval shows the target and every material
  consequence -- recipient, subject, reply or new thread, attachments, the
  body diff -- before the reviewer says yes.
- **Denied** and **Failed** say why nothing happened.

Internal graph traffic -- interrupt payloads, node names beyond the plan and
completed steps -- is left out.
"""

from collections.abc import Iterable, Sequence
from datetime import datetime, timezone

from apps.api.routes.approvals import PendingApprovalItem
from apps.api.routes.workflows import WorkflowStatusResponse
from personalos.domain.action_status import ActionStatus, ShortlistItem, WorkflowAction
from personalos.domain.integrations import (
    WRITE_CAPABILITIES,
    IntegrationStatus,
    RevokeResult,
)
from personalos.domain.job_search import ActionPreview
from personalos.domain.recommendations import OutcomeSummary, RecommendationTimeline

#: Section order and headings. Done comes first so it cannot be mistaken for
#: anything further down.
_SECTIONS: tuple[tuple[ActionStatus, str], ...] = (
    (ActionStatus.EXECUTED, "DONE -- executed, with receipts"),
    (ActionStatus.AWAITING_APPROVAL, "WAITING FOR YOUR APPROVAL -- nothing has been sent"),
    (ActionStatus.RECOMMENDED, "SUGGESTED -- not acted on"),
    (ActionStatus.DENIED, "DENIED -- nothing was done"),
    (ActionStatus.FAILED, "FAILED -- did not happen"),
)

_MARK = {
    ActionStatus.EXECUTED: "[x]",
    ActionStatus.AWAITING_APPROVAL: "[?]",
    ActionStatus.RECOMMENDED: "[ ]",
    ActionStatus.DENIED: "[-]",
    ActionStatus.FAILED: "[!]",
}

_INDENT = "      "


def render_workflow(view: WorkflowStatusResponse) -> str:
    """The whole status surface for one workflow, as the CLI prints it."""
    lines = [
        f"Workflow {view.workflow_id}" + (f" ({view.name})" if view.name else ""),
        f"Status: {view.status.value}",
    ]
    if view.current_step:
        lines.append(f"Now at: {view.current_step.step}")
    plan = _unique(step.step for step in view.plan)
    lines.append("Plan: " + (" -> ".join(plan) if plan else "nothing further"))
    completed = _unique(step.step for step in view.completed_steps)
    lines.append("Completed steps: " + (", ".join(completed) if completed else "none"))
    counts = ", ".join(
        f"{view.action_counts.get(status, 0)} {status.value}" for status, _ in _SECTIONS
    )
    lines.append(f"Actions: {counts}")

    for status, heading in _SECTIONS:
        actions = [action for action in view.actions if action.action_status is status]
        if not actions and status is not ActionStatus.EXECUTED:
            continue
        lines += ["", f"{heading} ({len(actions)})"]
        if not actions:
            lines.append("  (nothing has been executed)")
        for action in actions:
            lines += _action_lines(action)

    if view.shortlist:
        lines += ["", f"SHORTLIST -- recommendations, not applications ({len(view.shortlist)})"]
        lines += [_shortlist_line(item) for item in view.shortlist]

    if view.recoverable_failures:
        lines += ["", f"STEP FAILURES -- retryable ({len(view.recoverable_failures)})"]
        lines += [
            f"  {failure.step or 'unknown step'}: {failure.message}"
            for failure in view.recoverable_failures
        ]

    lines += ["", f"Audit trail: {view.audit_url}"]
    return "\n".join(lines)


def render_approvals(items: Sequence[PendingApprovalItem]) -> str:
    """The approval queue: every action waiting on a reviewer, consequences first."""
    if not items:
        return "No approvals waiting. Nothing is pending."
    lines = [f"WAITING FOR YOUR APPROVAL -- nothing has been sent ({len(items)})"]
    for item in items:
        lines += [
            "",
            f"{_MARK[item.action_status]} {item.action_status.value}  {item.action_type}",
            f"{_INDENT}target: {item.target}",
            f"{_INDENT}{item.summary}",
            f"{_INDENT}risk: {item.risk_level} · approval {item.id} ({item.status.value}, "
            f"expires {item.expires_at:%Y-%m-%d %H:%M} UTC)",
        ]
        lines += [f"{_INDENT}- {line}" for line in item.consequences]
        lines += _preview_lines(item.preview)
        lines.append(f"{_INDENT}workflow {item.workflow_id} · action_hash {item.action_hash}")
    return "\n".join(lines)


def _action_lines(action: WorkflowAction) -> list[str]:
    status = action.action_status
    lines = [
        f"  {_MARK[status]} {status.value}  {action.kind.value} -> {action.target}",
        f"{_INDENT}{action.summary}",
    ]
    if action.detail:
        lines.append(f"{_INDENT}{action.detail}")
    if status is ActionStatus.EXECUTED and action.receipt is not None:
        receipt = f"{_INDENT}receipt: {action.receipt.external_reference or 'no reference'}"
        if action.links.operation_id:
            receipt += f" · operation {action.links.operation_id}"
        lines.append(receipt)
        if action.links.audit_event_ids:
            ids = ", ".join(str(event_id) for event_id in action.links.audit_event_ids)
            lines.append(f"{_INDENT}audit entries: {ids}")
        if action.links.audit_url:
            lines.append(f"{_INDENT}audit: {action.links.audit_url}")
    if status is ActionStatus.AWAITING_APPROVAL:
        if action.approval_id:
            expires = (
                f", expires {action.approval_expires_at:%Y-%m-%d %H:%M} UTC"
                if action.approval_expires_at
                else ""
            )
            lines.append(f"{_INDENT}approval {action.approval_id}{expires}")
        lines += [f"{_INDENT}- {line}" for line in action.consequences]
        lines += _preview_lines(action.preview)
    if status in (ActionStatus.DENIED, ActionStatus.FAILED) and action.decided_by:
        lines.append(f"{_INDENT}decided by {action.decided_by}")
    return lines


def _preview_lines(preview: ActionPreview | None) -> list[str]:
    if preview is None:
        return []
    lines = [f"{_INDENT}to: {preview.recipient}"]
    lines.append(
        f"{_INDENT}thread: reply to {preview.in_reply_to}"
        if preview.is_reply
        else f"{_INDENT}thread: new"
    )
    if preview.subject:
        lines.append(f"{_INDENT}subject: {preview.subject}")
    for attachment in preview.attachments:
        digest = f" (sha256 {attachment.sha256[:12]})" if attachment.sha256 else ""
        lines.append(f"{_INDENT}attachment: {attachment.name}{digest}")
    if preview.body_diff:
        lines.append(f"{_INDENT}body diff:")
        lines += [f"{_INDENT}  {line}" for line in preview.body_diff.splitlines()]
    return lines


def _shortlist_line(item: ShortlistItem) -> str:
    if item.action_status is ActionStatus.RECOMMENDED:
        note = "recommended -- not applied"
    elif item.action_status is ActionStatus.EXECUTED:
        note = "application submitted (see DONE)"
    else:
        note = f"submission {item.action_status.value} -- not submitted"
    return (
        f"  {_MARK[item.action_status]} #{item.rank} {item.company} -- {item.title} "
        f"(score {item.score:.2f}): {note}"
    )


def _unique(values: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return list(seen)


def render_integration(status: IntegrationStatus, now: datetime | None = None) -> str:
    """`auth google --status`: account, scopes, consent expiry, and what to do next."""
    now = now or datetime.now(timezone.utc)
    name = status.provider.capitalize()
    lines = [f"{name}: {'connected' if status.connected else 'not connected'}"]
    for account in status.accounts:
        capabilities = [c.value for c in account.capabilities]
        writes = [c.value for c in account.capabilities if c in WRITE_CAPABILITIES]
        lines += [
            f"  account:  {account.account}",
            f"  stored:   {account.credential_ref} (OS keychain)",
            f"  scopes:   {', '.join(_short_scope(s) for s in account.granted_scopes) or '-'}",
            f"  can:      {', '.join(capabilities) or '-'}" + ("" if writes else "  (read-only)"),
            f"  consent:  {_expiry(account.consent_expires_at, now)}",
        ]
    if status.reconnect_required:
        reason = f" ({status.health_reason})" if status.health_reason else ""
        lines.append(f"  reconnect required{reason}: run `personalos.cli auth google`")
    elif not status.connected:
        lines.append("  connect with `python -m personalos.cli auth google`")
    return "\n".join(lines)


def render_revocations(results: Sequence[RevokeResult]) -> str:
    """`auth google --revoke`: what was disconnected, and anything left to do by hand."""
    lines = []
    for result in results:
        lines.append(
            f"Disconnected {result.account}: keychain entry "
            f"{'deleted' if result.secret_deleted else 'NOT deleted'}, "
            f"{'revoked at Google' if result.revoked_at_provider else 'NOT revoked at Google'}."
        )
        if not result.revoked_at_provider:
            detail = f" ({result.provider_error})" if result.provider_error else ""
            lines.append(
                f"  Google could not be told{detail}. Remove access by hand at "
                "https://myaccount.google.com/permissions"
            )
    return "\n".join(lines)


def _short_scope(scope: str) -> str:
    return scope.rsplit("/", 1)[-1]


def _expiry(expires_at: datetime | None, now: datetime) -> str:
    if expires_at is None:
        return "does not expire on a clock (revoke to end it)"
    stamp = expires_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if expires_at <= now:
        return f"EXPIRED {stamp}; reconnect"
    days = (expires_at - now).days
    return f"expires {stamp} (in {days} day{'s' if days != 1 else ''})"


# --- The outcome report -------------------------------------------------------------


def render_outcome_summary(summary: OutcomeSummary) -> str:
    """The report as a table per grouping. Every rate is printed with its count.

    A rate below the minimum sample size prints "not enough data" and its raw
    count; never a percentage on its own.
    """
    lines = [
        f"Outcomes (rates need at least {summary.min_sample_size} submitted; 95% Wilson intervals)",
        "",
    ]
    sections = (
        ("Overall", [summary.total]),
        ("By recommendation band", summary.by_band),
        ("By kind", summary.by_kind),
        ("By board or provider", summary.by_board),
        ("By score band", summary.by_score_band),
        ("By score component", summary.by_component),
    )
    for title, groups in sections:
        if not groups:
            continue
        lines.append(title)
        lines.append(
            f"  {'group':<22} {'recs':>5} {'subm':>5}  {'response rate':<34} "
            f"{'interview rate':<34} median days"
        )
        for group in groups:
            median = (
                f"{group.median_days_to_first_response:.1f} (n={group.responses_timed})"
                if group.median_days_to_first_response is not None
                else "-"
            )
            lines.append(
                f"  {group.group[:22]:<22} {group.recommendations:>5} {group.submitted:>5}  "
                f"{group.response_rate.label:<34} {group.interview_rate.label:<34} {median}"
            )
        lines.append("")
    if summary.hints:
        lines.append("Possible miscalibration (suggestions only; scoring is not changed):")
        lines.extend(f"  - {hint}" for hint in summary.hints)
    return "\n".join(lines).rstrip() + "\n"


def render_timeline(timeline: RecommendationTimeline) -> str:
    """One recommendation: what it said, what was decided, what happened, in order."""
    entry = timeline.recommendation
    header = f"{entry.recommendation_id}  {entry.kind.value}"
    if entry.band is not None:
        header += f" ({entry.band.value}"
        header += f", score {entry.score:.2f})" if entry.score is not None else ")"
    header += f"  [{timeline.status.value}]"
    lines = [header]
    about = [part for part in (entry.company, entry.board or entry.source) if part]
    if about:
        lines.append("  " + " / ".join(about))
    lines.append(f"  made {entry.created_at:%Y-%m-%d %H:%M} UTC")
    if entry.reasoning_summary:
        lines.append(f"  why: {entry.reasoning_summary}")
    if entry.missing_requirements:
        lines.append("  missing: " + "; ".join(entry.missing_requirements))
    lines.append(
        f"  versions: scorer {entry.scorer_version or '-'}, profile "
        f"{entry.profile_version if entry.profile_version is not None else '-'}, evidence "
        f"{(entry.evidence_version or '-')[:12]}"
    )
    if entry.supersedes_id:
        lines.append(f"  corrects {entry.supersedes_id}: {entry.correction_note or ''}")
    if timeline.superseded_by:
        lines.append(f"  corrected by {timeline.superseded_by}")
    for decision in timeline.decisions:
        ran = " (ran)" if decision.executed else ""
        by = f" by {decision.decided_by}" if decision.decided_by else ""
        lines.append(
            f"  {decision.decided_at:%Y-%m-%d %H:%M}  decision: {decision.decision.value}{ran}{by}"
        )
    for outcome in timeline.outcomes:
        note = f" -- {outcome.note}" if outcome.note else ""
        lines.append(
            f"  {outcome.occurred_at:%Y-%m-%d %H:%M}  outcome: {outcome.outcome.value} "
            f"({outcome.source.value}){note}"
        )
    return "\n".join(lines) + "\n"


__all__ = [
    "render_approvals",
    "render_integration",
    "render_outcome_summary",
    "render_revocations",
    "render_timeline",
    "render_workflow",
]
