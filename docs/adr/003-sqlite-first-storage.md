# ADR-003: SQLite-first storage behind repository protocols

- **Status**: accepted
- **Date**: 2026-06

## Context

The platform needs durable events, jobs, audit records and media on a
single box with zero operational overhead, but the blueprint targets
Postgres/NATS/S3 for scale-out.

## Decision

Ship standard-library SQLite implementations (`SqliteEventRepository`,
`SqliteJobStore`, `SqliteAuditRepository`, `LocalMediaStorage`) behind
the `vision_contracts`-adjacent repository protocols. WAL mode, explicit
SQL and additive `_MIGRATIONS` keep the schema honest; the API process
and the worker process share one data directory.

## Consequences

- One file per concern (`events.db`, `jobs.db`, `audit.db`) — trivial
  backup (`backup_to`) and inspection.
- Every new contract field must be threaded through explicit SQL
  (column, migration, INSERT, row mapping) or it silently drops — a
  mistake made twice and now covered by round-trip tests.
- Postgres later = new classes implementing the same protocols; no
  service code changes.
