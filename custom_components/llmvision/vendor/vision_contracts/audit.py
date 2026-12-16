"""Security and administrative audit records (blueprint: AuditLog)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AuditLog(BaseModel):
    """One audited action: who did what to which resource, and when."""

    audit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    actor_id: str
    action: str
    resource: str
    occurred_at: datetime = Field(default_factory=_utcnow)
    detail: dict[str, str] | None = None

    model_config = {"frozen": True}

    @field_validator("actor_id", "action", "resource")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value
