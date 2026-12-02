# Job Discovery Pipeline: Gap Analysis

Status as of 2026-12-02, on branch `155-phase-n-second-event-transport-optional`.

The goal this document measures against: **a continuous, large-scale pipeline
that pulls postings from Workday, Greenhouse, Ashby and Lever, keeps them in a
store, and tracks which ones align with the candidate's resume, projects and
keywords.**

It covers what exists, what is missing, what Redis should and should not do,
and a phased plan. Every claim about current behaviour cites the code. The
two most important findings were checked by running the code.

## Summary

The read path is solid. Four compliant adapters share one polite HTTP layer,
postings are normalized and deduplicated across boards, and the scorer can
explain every number it gives. The **pipeline around it is missing**:

1. **Discovery only happens inside a workflow run.** Nothing crawls on a
   schedule, so there is no continuous pipeline to speak of.
2. **Resume alignment is mostly blind on real postings.** None of the four
   real adapters extracts requirements (`skills` is empty in every golden
   output), so 65% of the score weight (requirement coverage 0.30 plus
   semantic 0.35) carries no signal about the posting. Measured: one
   strong-fit posting scores **0.50 (MAYBE)** as the adapters deliver it today, and
   **0.86 (APPLY)** with its five requirements extracted. Under the default
   `rules` model config, a real-board posting can never reach APPLY (0.70).
3. **Boards are a hand-written env var**, with no registry, per-board state,
   incremental fetch, closed-posting detection or crawl metrics.
4. **Redis is not in the discovery path at all.** It should become the crawl
   frontier, seen-set and rate limiter. Postgres should stay the store of
   record for postings (see [Where Redis fits](#where-redis-fits)).

Fix point 2 first: it is small, and it decides whether anything else is worth
crawling for.

## What exists today

| Piece | Where | State |
| --- | --- | --- |
| Greenhouse adapter | `personalos/providers/greenhouse.py` | Public Job Board API, one request per board (`?content=true`) |
| Lever adapter | `personalos/providers/lever.py` | Public Postings API, US and EU hosts |
| Ashby adapter | `personalos/providers/ashby.py` | Public Job Postings API |
| Workday adapter | `personalos/providers/workday.py` | Career-site JSON backend, **opt-in per employer**; caps of 5 pages per query and 50 details per site |
| HTTP layer | `personalos/providers/http.py` | Per-adapter pacing (0.5s, 1s for Workday), `Retry-After` honoured, jittered retries, GET plus JSON-query POST only, generic User-Agent |
| Board config | `personalos/config.py` (`greenhouse_boards`, `lever_sites`, `ashby_boards`, `workday_sites`) | Static dicts in env vars |
| Recall filter | `providers/text.py` `matches()` | Any target role or keyword as a lowercase **substring** of title + description |
| Fan-out | `graphs/job_search.py` `search_providers` | Sequential over providers, a failed provider is recorded and skipped, capped at `MAX_POSTINGS_PER_RUN = 500` |
| Normalize, dedupe | `DictPostingNormalizer`, `deduplicate` | Dedupe key = company + title + description hash, so cross-posts collapse |
| Store | `job_postings` (Postgres), `persist_postings` | Written before filtering; unique on `dedupe_key` |
| Posting embeddings | `job_posting_embeddings` (pgvector) | Used by artifact prep, **not by ranking** |
| Evidence | `retrieval/evidence_ingestion.py`, `evidence_chunks` | Resume ingestion with embeddings; a `PROJECT` evidence kind exists |
| Scoring | `retrieval/job_matching.py` `HybridJobMatcher` | location 0.15, level 0.10, employment type 0.10, requirement coverage 0.30, semantic 0.35; APPLY ≥ 0.70, MAYBE ≥ 0.45 |
| Semantic assessor | `models/gateway.py` | `DecliningSemanticAssessor` under the default `rules` config, so semantic = keyword-level fallback |
| Out of scope by policy | `docs/ARCHITECTURE_BOUNDARIES.md` "Job board coverage" | LinkedIn, Indeed, scraping libraries (`jobspy`, `linkedin_api`) are forbidden imports |

## Gaps

Severity: **P0** blocks the goal, **P1** needed for "large pipeline",
**P2** quality and operations.

### P0-1. Real postings carry no requirements, so resume alignment cannot work

- **Evidence.** `HybridJobMatcher.match` scores coverage as
  `covered / stated`, and `stated` comes only from `posting.skills`.
  `DictPostingNormalizer` reads `skills` from the payload keys `skills` or
  `tags`. None of the Greenhouse, Lever, Ashby or Workday adapters emits either
  key, and all 13 normalized outputs in
  `evals/golden/provider_normalization.json` have `"skills": []`. Coverage then
  falls back to `unknown_feature_value` (0.5) for every posting, and with the
  default assessor declining, semantic has no covered requirements to build
  on and comes out 0.
- **Measured.** The same remote "Senior Backend Engineer" posting, against
  resume evidence that names all five of its requirements:

  | `skills` extracted | requirement coverage | semantic | score | recommendation |
  | --- | --- | --- | --- | --- |
  | none (what adapters produce) | 0.5 | 0.0 | 0.50 | MAYBE |
  | 5 | 1.0 | 0.6 | 0.86 | APPLY |

- **Fix.** A deterministic **requirement extractor** in the normalizer, a
  pure function in `domain` or `retrieval`:
  1. Split the description into "Requirements / Qualifications / What you'll
     bring" sections by heading. Greenhouse and Ashby give HTML with headings;
     Lever gives `lists[]` already split by section, which the adapter
     currently flattens.
  2. Match against a versioned skills vocabulary (languages, frameworks,
     clouds, data stores, practices), with aliases (`k8s` → `kubernetes`,
     `postgres` → `postgresql`, `golang` → `go`).
  3. Tag each requirement as `required` or `preferred` by section, so a
     missing preferred skill does not count like a missing required one.

  Keep it deterministic so it stays golden-testable. An LLM extractor can sit
  behind the existing `SemanticAssessor` port for configs that have a model.
- **Done when.** Golden outputs carry non-empty `skills`, and a new golden case
  shows a strong-fit posting reaching APPLY under the `rules` config.

### P0-2. No continuous discovery

- **Evidence.** The only caller of `JobBoardProvider.search` is the
  `search_providers` node, inside a Job Search workflow run that a chat or API
  request starts. The worker's `ScheduledSweep`s (`apps/worker/main.py`) cover
  checkpoints, stalls, Gmail, approvals, backups and retention. None of them
  discovers jobs.
- **Effect.** No "pipeline": postings arrive only when someone asks. A new
  posting is found whenever the next run happens, or never.
- **Fix.** A `DiscoverySweep` in the worker that, per board, enqueues a crawl
  task on an interval (default 6 hours, jittered), and a crawl loop that
  drains the queue (see [Target architecture](#target-architecture)).
  Discovery runs apart from scoring: the sweep stores and scores postings and
  never starts the apply flow on its own. Applying still goes through the
  approval interrupt.

### P0-3. Alignment is not tracked over time

- **Evidence.** Scores, shortlists and evidence checks live in the workflow
  run's state (`JobSearchState`). There is no table of per-posting match
  results, no "new matches since last time", and no view of the matches
  outside a run.
- **Fix.**
  1. A `posting_matches` table: `(user_id, posting_id, profile_version,
     evidence_version, scorer_version)` → score, components, recommendation,
     covered and missing requirements, `scored_at`.
  2. Re-score only when the posting's content hash or one of the versions
     changes.
  3. A `GET /v1/postings/matches` route, a UI tab, and a daily digest event
     (`postings.matched`) with new APPLY/MAYBE matches. The digest is a read,
     not an outward-facing write, so it needs no approval.

### P1-1. Board registry instead of env dicts

- **Evidence.** Boards are `dict[str, str]` settings. There is no record of
  when a board was last crawled, whether it answered, how many postings it
  had, or that its token is still valid. Adding 200 companies means editing
  one huge env var.
- **Fix.** A `job_boards` table: `provider`, `token` (or Workday
  `tenant/site`), `company`, `enabled`, `crawl_interval`, `last_crawled_at`,
  `last_status`, `consecutive_failures`, `posting_count`, `etag`, `added_by`.
  The env vars become a seed. Add CLI and API commands to add and remove
  boards, and **validate a board on add** with one call to its public API
  (a 200 from `boards-api.greenhouse.io/v1/boards/<token>`, and so on).
- **Company → board resolution.** Help the user find a company's ATS token by
  checking the four public APIs for candidate slugs (`stripe`, `stripe-inc`,
  …). This is a handful of reads against documented APIs, not scraping. Do
  not crawl company career pages or search engines to discover boards (see
  [Compliance](#compliance-and-scope)).

### P1-2. Every crawl re-downloads everything

- **Evidence.** `GreenhouseProvider.search` fetches every job with content on
  every board on every run. Workday costs a detail request per candidate. No
  adapter sends `If-None-Match`/`If-Modified-Since`, keeps a seen-set, or
  skips postings whose `updated_at` has not changed.
- **Fix.**
  - Per board, keep an `ETag`/`Last-Modified` and send conditional requests
    where the API supports them.
  - Keep a seen-set of `(board, source_job_id) → updated_at/content hash`.
    Fetch details (Workday) and re-normalize only for new or changed postings.
  - For Greenhouse, list without `content=true`, then fetch content only for
    new or changed ids.

### P1-3. No posting lifecycle

- **Evidence.** `job_postings` has `discovered_at` and `updated_at`, but no
  `last_seen_at` or `closed_at`. `get_job` exists on every adapter but nothing
  calls it to re-check liveness. Retention (`persistence/retention.py`) does
  not cover `job_postings`.
- **Effect.** Closed roles stay "open" forever and keep showing up as matches.
  The table grows without bound.
- **Fix.** Set `last_seen_at` on each crawl that lists a posting, and mark it
  `closed_at` when it is missing from two consecutive successful crawls of
  its board (one missing listing can be a board blip). Purge closed postings
  older than N days that no application references, and add them to the
  retention policy.

### P1-4. Fan-out and caps do not scale

- **Evidence.** `search_providers` loops over providers one after another,
  and each adapter loops over its boards one after another. A run is capped
  at 500 postings after fetching, so the work is spent before the cap
  discards it. Workday is capped at 5 pages per query and 50 details per site.
- **Fix.** Move crawling out of the graph into the worker's crawl loop:
  - **Concurrent across boards, paced per host.** Many Greenhouse boards share
    one API host, so the limit is per host, not per board.
  - **Caps per board per crawl**, not per run.
  - **The graph's `search_providers` reads from the store** (postings seen in
    the last N days that pass the profile filter) instead of calling boards
    live. This also makes runs fast and repeatable.

### P1-5. Crawl observability

- **Evidence.** The metric catalog (`personalos/observability/metrics.py`) has
  no discovery series.
- **Fix.** Add these series, with a "Discovery" dashboard row and a "board
  failing for 24h" alert in the N2 style:
  - `personalos.discovery.fetches{provider,outcome}`
  - `personalos.discovery.postings{provider,change=new|updated|closed}`
  - `personalos.discovery.board.lag` (age of the oldest board due for a crawl)
  - `personalos.discovery.matches{recommendation}`

### P2-1. Keyword recall is crude

- **Evidence.** `matches()` is `any(term in haystack)` on lowercased text, so
  `"ml"` matches `"html"`, `"go"` matches `"good"`, and synonyms are missed
  (`"SRE"` vs `"site reliability"`). There are no negative keywords
  ("clearance required", "on-site only").
- **Fix.** Word-boundary matching (`_contains_phrase` already exists in
  `job_matching.py`), the same alias table as P0-1, title normalization
  (strip levels and suffixes before comparing roles), and `excluded_keywords`
  on `SearchProfile`.

### P2-2. Project alignment is thin

- **Evidence.** `EvidenceSourceType.PROJECT` exists, but the only ingestion
  path is `ResumeIngestor` (one resume file). There is no project ingestion
  from a folder, a README or a GitHub repo, and no project-level summary
  ("built X with A, B, C").
- **Fix.**
  - A `ProjectIngestor` that reads project write-ups (Markdown/README) from
    the allowed file roots and chunks them as `PROJECT` evidence. It stays
    read-only through the sandboxed files tool.
  - Extract each project's stack with the P0-1 vocabulary, so coverage can
    cite a project as well as a resume line.
  - Report "aligned projects" (which projects cover which requirements) on
    each match. That is the input artifact prep needs anyway.

### P2-3. Semantic similarity is computed but not used for ranking

- **Evidence.** Postings and evidence are both embedded (`job_posting_embeddings`,
  `evidence_chunks`) with the same embedder, but ranking never compares them.
  Under `rules` the semantic component is keyword fallback only.
- **Fix.** A `similarity` feature: the top-k cosine between the posting
  embedding and the evidence chunks, through pgvector, with no LLM needed. Give
  it part of the semantic weight when no assessor model is configured. It
  must stay *grounded*: report which chunks drove it, as the matcher does for
  requirements.

### P2-4. Dedupe is brittle to edits

- **Evidence.** The dedupe key includes a hash of the description, so an
  employer fixing a typo creates a new `job_postings` row, and the same role
  with different text on two boards does not collapse.
- **Fix.** Identity = `(provider, board, source_job_id)` for "same posting",
  plus a separate fuzzy cross-board key (company + normalized title +
  location) for "probably the same role". Keep content versions
  (`content_hash`, `updated_at`) on the row instead of minting new rows.

## Where Redis fits

The request is to "pull and store on Redis". That fits the **crawl state**,
not the **postings of record**:

| Concern | Redis | Postgres |
| --- | --- | --- |
| Crawl queue (which board to fetch next) | **Yes.** Sorted set scored by next-due time, the same pattern as `RedisEventTransport`'s `delayed` set | |
| Per-host rate limiting across workers | **Yes.** Token bucket in Lua, shared by every worker | |
| Seen-set / content hashes for incremental fetch | **Yes.** Hash per board: `source_job_id → updated_at:content_hash` | Mirrored on the row |
| Raw response cache (short TTL) | **Yes**, for retries and debugging | |
| Board crawl locks | **Yes.** `SET NX PX`, so two workers never crawl one board at once | |
| Postings, matches, applications | | **Yes.** Applications reference postings by foreign key, matching needs pgvector, and backups, retention, purge and audit all cover Postgres and none cover Redis |

Storing postings only in Redis would lose the `applications.job_posting_id`
link, pgvector similarity, encrypted backups and the retention and purge
rules ([BACKUP_AND_RETENTION.md](BACKUP_AND_RETENTION.md)). Redis holds the
pipeline's *working state*, all of it rebuildable from Postgres and the
boards. Losing it costs one full re-crawl, not data.

The `broker` compose profile and `EVENT_TRANSPORT=redis` work (N4) already
provide an authenticated, internal-only, AOF-backed Redis. Discovery should
use the same instance under its own key prefix (`{personalos:discovery}`),
and work without Redis by falling back to an in-process queue and limiter, as
the event transport falls back to the outbox.

## Target architecture

```
DiscoverySweep (worker, every minute)
   │ due boards from job_boards (Postgres) → ZADD crawl queue (Redis)
   ▼
Crawl loop (worker, N concurrent)
   │ pop due board · SET NX board lock · per-host token bucket (Redis)
   │ list postings (conditional request) → diff against seen-set (Redis)
   │ fetch details only for new/changed · normalize · extract requirements (P0-1)
   ▼
Posting catalog (Postgres): upsert job_postings, last_seen_at, close missing
   │ stage_event(posting.discovered / posting.changed / posting.closed)  ← outbox
   ▼
Match consumer (event handler, IdempotentConsumer)
   │ HybridJobMatcher + similarity feature against resume and project evidence
   ▼
posting_matches (Postgres) ──▶ digest event, /v1/postings/matches, UI
   │
   └─ Job Search run reads matches from the store; apply still goes through approval
```

New postings travel as ordinary outbox events, so with `EVENT_TRANSPORT=redis`
they reach the match consumer through the Redis broker for free. Nothing about
the graphs or the approval path changes.

## Compliance and scope

Keep the current stance. The goal says "web crawler", and that is how it can
be met:

- **Read only documented public APIs**, plus Workday's career-site JSON
  **opt-in per employer**, after a person has checked that site's
  `robots.txt` and terms. A generic HTML crawler of career pages, search
  engines or aggregators is out: it breaks the "no scraping" rule in
  `ARCHITECTURE_BOUNDARIES.md`, and LinkedIn and Indeed stay forbidden imports.
- Stay polite at scale. Keep the per-host pacing, add jitter to crawl
  schedules, and never crawl a board more often than its interval (default
  6 hours). Keep the generic User-Agent.
- Posting text stays untrusted data. The new extractor and the digest pass it
  as quoted values, and `tests/adversarial/test_posting_prompt_injection.py`
  extends to them.

## Plan

Each phase can ship on its own.

| Phase | Scope | Gaps closed | Done when |
| --- | --- | --- | --- |
| **D1. Make matching see real postings** | Requirement extractor + skills vocabulary with aliases; Lever `lists[]` kept by section; word-boundary recall; `excluded_keywords` | P0-1, P2-1 | Golden outputs have `skills`; a strong-fit golden case reaches APPLY under `rules`; recall false-positive cases (`ml`/`html`) pass |
| **D2. Board registry and continuous crawl** | `job_boards` table and CLI/API with validation; `DiscoverySweep`; crawl loop with Redis queue, locks, per-host limiter (in-process fallback); per-board caps | P0-2, P1-1, P1-4 | 100 configured boards crawl on schedule with two workers, no board crawled twice at once, no host above its pace |
| **D3. Incremental fetch and lifecycle** | Seen-set and conditional requests; `last_seen_at`/`closed_at`; stable identity + content versions; retention for closed postings | P1-2, P1-3, P2-4 | A second crawl of an unchanged board makes one list request and zero detail requests; a removed posting is closed after two crawls |
| **D4. Tracked alignment** | `posting_matches`, re-score on version change, match consumer on `posting.*` events, similarity feature, `ProjectIngestor`, `/v1/postings/matches`, digest, UI tab | P0-3, P2-2, P2-3 | New matching postings show in the API within one crawl interval, each with cited resume or project evidence |
| **D5. Operations** | Discovery metrics, dashboard row, board-failing alert, runbook | P1-5 | Metrics contract test covers the new series; the alert fires in the observability smoke test |

D1 is first because it is small and it decides whether everything after it is
worth doing.

## Open questions

1. **Lever.** The request said "clever"; this document assumes Lever. Is any
   other ATS meant (SmartRecruiters and Recruitee also have public posting
   APIs and would fit the same adapter shape)?
2. **Scale target.** How many boards: 50, 500, 5,000? That sets the crawl
   interval and worker concurrency, and whether Redis is required or optional
   for discovery.
3. **Digest channel.** Is the UI and API enough, or should the digest reach
   email? An email would be an outward-facing write, so it would need an
   approval rule or a standing grant.
4. **Projects.** Where do project write-ups live (a folder of Markdown,
   GitHub READMEs)? GitHub would be a new read-only provider behind the tool
   gateway.
