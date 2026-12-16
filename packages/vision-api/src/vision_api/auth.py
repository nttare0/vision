"""API token registry and role model (RBAC v1).

One deployment, several scoped bearer tokens:

- ``reader`` — safe methods only (``GET``/``HEAD``)
- ``writer`` — readers plus submissions (``POST``/``PUT``/``PATCH``)
- ``admin``   — everything, including the audit trail

``VISION_API_TOKEN`` keeps working as a single admin token; the new
``VISION_API_TOKENS`` env var takes a JSON list of
``{"token": "...", "role": "reader", "name": "ci"}`` entries. Tokens are
never logged; rejections record the reason (and the token's *name* when
the token itself was valid but the role was not).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

VALID_ROLES = ("admin", "writer", "reader")

_SAFE_METHODS = frozenset({"GET", "HEAD"})
_WRITE_METHODS = _SAFE_METHODS | {"POST", "PUT", "PATCH"}


@dataclass(frozen=True)
class TokenRecord:
    """One configured credential and what it may do."""

    token: str
    name: str = "default"
    role: str = "admin"


@dataclass(frozen=True)
class TokenIdentity:
    """The authenticated caller — attached to requests, used in audits."""

    name: str
    role: str


def role_allows(role: str, *, method: str, path: str) -> bool:
    """Whether ``role`` may perform ``method`` on ``path``.

    The audit trail is admin-only; everything else follows the method
    ladder above.
    """
    if path.startswith("/api/v1/audit"):
        return role == "admin"
    if role == "admin":
        return True
    if role == "writer":
        return method in _WRITE_METHODS
    if role == "reader":
        return method in _SAFE_METHODS
    return False  # unknown roles are rejected at parse time


def parse_tokens(env: Mapping[str, str]) -> list[TokenRecord]:
    """Build the token registry from the environment.

    Raises ``ValueError`` on malformed config, unknown roles, duplicate
    tokens — and when no token is configured at all (the API refuses to
    start unauthenticated).
    """
    records: list[TokenRecord] = []

    legacy = (env.get("VISION_API_TOKEN") or "").strip()
    if legacy:
        records.append(TokenRecord(token=legacy, name="default", role="admin"))

    raw = (env.get("VISION_API_TOKENS") or "").strip()
    if raw:
        try:
            entries = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "VISION_API_TOKENS must be a JSON list of "
                '{"token", "role", "name"} objects'
            ) from exc
        if not isinstance(entries, list):
            raise ValueError("VISION_API_TOKENS must be a JSON list")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"VISION_API_TOKENS[{index}] must be an object")
            token = str(entry.get("token") or "").strip()
            if not token:
                raise ValueError(
                    f"VISION_API_TOKENS[{index}] needs a non-empty 'token'"
                )
            role = str(entry.get("role") or "admin").strip().lower()
            if role not in VALID_ROLES:
                raise ValueError(
                    f"VISION_API_TOKENS[{index}] role {role!r} is unknown; "
                    f"use one of {', '.join(VALID_ROLES)}"
                )
            name = str(entry.get("name") or f"token-{index}").strip()
            records.append(TokenRecord(token=token, name=name, role=role))

    if not records:
        raise ValueError(
            "at least one API token required (VISION_API_TOKEN or "
            "VISION_API_TOKENS) — refusing to start an unauthenticated API"
        )

    seen: set[str] = set()
    for record in records:
        if record.token in seen:
            raise ValueError(f"duplicate API token configured for {record.name!r}")
        seen.add(record.token)
    return records


def tokens_from_config(
    api_token: str | None, tokens: Sequence[TokenRecord] | None
) -> list[TokenRecord]:
    """Merge the legacy single-token argument with an explicit registry."""
    records = list(tokens or ())
    if api_token:
        records.insert(0, TokenRecord(token=api_token, name="default", role="admin"))
    if not records:
        raise ValueError(
            "api_token is required — refusing to start an unauthenticated API"
        )
    return records
