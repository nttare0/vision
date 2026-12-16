# ADR-002: Single bearer token for API auth (RBAC deferred)

- **Status**: accepted
- **Date**: 2026-06

## Context

The headless API guards every data route with `Authorization: Bearer
$VISION_API_TOKEN`. A review asked about tenancy/RBAC; the blueprint
also lists OIDC and multi-user ownership as Phase 4 items.

## Decision

Keep one shared bearer token per deployment. RBAC, per-token scoping and
OIDC are explicitly deferred until there is a real multi-user need; the
documented posture is "one trusted operator per deployment, network-level
access control in front".

## Consequences

- Simple to deploy and audit (one secret, rotation = restart).
- No per-user audit attribution — audit rows record `api-token` as actor.
- When RBAC lands it will replace `_auth_dependency` in one place; route
  handlers already receive identity via `Depends`, so the seam exists.
