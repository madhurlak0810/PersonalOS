"""A small, fixed recommendation ledger: enough history for the outcome report to say something.

`seed_ledger(factory)` records, for one actor:

- 8 APPLY recommendations: 6 submitted, 3 of them answered, 2 of those interviews;
- 4 MAYBE recommendations: 3 submitted, 2 answered (below a minimum sample of 5);
- 3 SKIP recommendations: 1 submitted anyway, never answered;
- 1 reply recommendation, accepted.

Every number in the report is therefore known in advance, which is what the
tests assert against. It is also the manual check of the issue -- from a
fresh clone, with no services running:

    python -m tests.fixtures.recommendation_ledger /tmp/ledger.db
    DATABASE_URL=sqlite:////tmp/ledger.db python -m personalos.cli outcomes report

The data is fiction: no posting text, no email, only ids, numbers and enums.
"""

import sys
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from personalos.domain.job_search import Recommendation
from personalos.domain.ownership import ActorScope
from personalos.domain.recommendations import (
    DecisionKind,
    OutcomeKind,
    RecommendationDraft,
    RecommendationKind,
    kind_for_band,
)
from personalos.domain.search_profiles import actor_user_id
from personalos.persistence.models import Base
from personalos.persistence.recommendations import SqlRecommendationLedger

#: When the seeded history starts.
SEED_T0 = datetime(2026, 11, 2, 9, 0)
#: The actor the seed belongs to: the API's default.
SEED_ACTOR = "api"

#: `(band, submitted, answered, interviewed)` per band.
SEED_PLAN: dict[Recommendation, tuple[int, int, int, int]] = {
    Recommendation.APPLY: (8, 6, 3, 2),
    Recommendation.MAYBE: (4, 3, 2, 0),
    Recommendation.SKIP: (3, 1, 0, 0),
}
_SCORES = {Recommendation.APPLY: 0.82, Recommendation.MAYBE: 0.61, Recommendation.SKIP: 0.31}
_BOARDS = ("acme-greenhouse", "globex-lever")


class _Clock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def seed_ledger(
    factory, *, actor: str = SEED_ACTOR, t0: datetime = SEED_T0
) -> dict[Recommendation, list[UUID]]:
    """Record the seed for `actor`. Returns the recommendation ids per band."""
    clock = _Clock(t0)
    ledger = SqlRecommendationLedger(factory, clock=clock)
    # Decisions and outcomes are entered afterwards, as a person would.
    later = SqlRecommendationLedger(factory, clock=lambda: t0 + timedelta(days=60))
    user_id = actor_user_id(actor)
    access = ActorScope.of(actor)
    ids: dict[Recommendation, list[UUID]] = {}
    serial = 0
    for band, (count, submitted, answered, interviewed) in SEED_PLAN.items():
        ids[band] = []
        for index in range(count):
            serial += 1
            clock.now = t0 + timedelta(hours=serial)
            (rec_id,) = ledger.record(
                [
                    RecommendationDraft(
                        user_id=user_id,
                        actor_id=actor,
                        kind=kind_for_band(band),
                        subject_key=f"seed-posting-{serial}",
                        band=band,
                        score=_SCORES[band],
                        components={
                            "skills": _SCORES[band],
                            "similarity": 0.7 if index % 2 == 0 else 0.3,
                        },
                        reasoning_summary=f"{band.value} at {_SCORES[band]:.2f}",
                        evidence_ids=(f"chunk-{serial}",),
                        missing_requirements=("Kubernetes",)
                        if band is not Recommendation.APPLY
                        else (),
                        scorer_version="hybrid-3+seed",
                        profile_version=1,
                        evidence_version="seed-evidence",
                        provider="rules",
                        board=_BOARDS[serial % 2],
                        source="greenhouse" if serial % 2 == 0 else "lever",
                        company=f"Company {serial}",
                    )
                ]
            )
            ids[band].append(rec_id)
            if index >= submitted:
                continue
            submitted_at = clock.now + timedelta(days=1)
            later.decide(rec_id, DecisionKind.ACCEPTED, access=access, actor=actor)
            later.record_outcome(
                rec_id,
                OutcomeKind.APPLICATION_SUBMITTED,
                access=access,
                actor=actor,
                occurred_at=submitted_at,
            )
            if index < answered:
                later.record_outcome(
                    rec_id,
                    OutcomeKind.RECRUITER_RESPONSE,
                    access=access,
                    actor=actor,
                    occurred_at=submitted_at + timedelta(days=2 + index),
                )
            if index < interviewed:
                later.record_outcome(
                    rec_id,
                    OutcomeKind.INTERVIEW,
                    access=access,
                    actor=actor,
                    occurred_at=submitted_at + timedelta(days=7),
                )
    clock.now = t0 + timedelta(hours=serial + 1)
    (reply,) = ledger.record(
        [
            RecommendationDraft(
                user_id=user_id,
                actor_id=actor,
                kind=RecommendationKind.REPLY,
                subject_key="seed-reply-1",
                reasoning_summary="reply owed to a interview_invite message",
                profile_version=1,
                evidence_version="seed-evidence",
            )
        ]
    )
    later.decide(reply, DecisionKind.ACCEPTED, access=access, actor=actor)
    return ids


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(
            "usage: python -m tests.fixtures.recommendation_ledger <sqlite file>", file=sys.stderr
        )
        return 2
    url = argv[0] if "://" in argv[0] else f"sqlite:///{argv[0]}"
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    seed_ledger(sessionmaker(bind=engine, autocommit=False, autoflush=False))
    print(f"Seeded the recommendation ledger in {url}.")
    print(f"  DATABASE_URL={url} python -m personalos.cli outcomes report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
