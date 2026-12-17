# ADR-002: Bearer-token API auth (roles shipped, OIDC deferred)

- **Status**: accepted (amended 2026-12 — multi-token roles shipped)
- **Date**: 2026-06

## Context

The headless API guards every data route with `Authorization: Bearer
$VISION_API_TOKEN`. A review asked about tenancy/RBAC; the blueprint
also lists OIDC and multi-user ownership as Phase 4 items.

## Decision

Keep bearer tokens (no sessions, no cookies). The original single shared
token evolved into **RBAC v1** (2026-12): a registry of scoped tokens —
`reader` / `writer` / `admin` — configured via `VISION_API_TOKENS`,
with `VISION_API_TOKEN` retained as the single admin token. Full
multi-user identity, per-token quotas and OIDC remain deferred until
there is a real multi-user need; the documented posture is "scoped
tokens per workload, network-level access control in front".

## Consequences

- Simple to deploy and audit: a small, explicit token list; rotation =
  update the env var and restart.
- Audit rows identify the token **by name** on successful actions and
  403s (`name` field, `default` for the legacy token); 401 rejections
  record the fixed actor `api-token` so a presented credential is never
  written anywhere. There are no user accounts by design.
- RBAC v1 shipped through the single `_auth_dependency` seam: routes
  declare the method, the registry maps token → role, and the audit
  trail enforces `admin`. Tenant isolation, OIDC, per-token quotas and
  distributed identity stay deferred until a real multi-user need
  appears (documented in `docs/security.md`).
