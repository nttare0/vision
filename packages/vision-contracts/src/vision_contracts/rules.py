"""Configurable camera rules (blueprint Phase 2, gap M3).

A rule binds one camera to one deterministic condition — a detection
entering/leaving a normalized region, or crossing a line — with a
cooldown. The engine turns transitions into canonical events; these
contracts are what the API stores and validates.
"""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from .geometry import Region

__all__ = ["RuleConfig", "RuleKind", "RuleLine"]

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SEVERITIES = ("debug", "info", "warning", "critical")


class RuleKind(str, Enum):
    """What a rule detects — each maps to one ``event_type``."""

    ZONE_ENTRY = "zone_entry"
    ZONE_EXIT = "zone_exit"
    LINE_CROSS = "line_cross"


class RuleLine(BaseModel):
    """Normalized line segment (0..1) with named crossing directions.

    Mirrors ``vision_core.lines.CountingLine`` so the engine can reuse
    its geometry while the contract stays dependency-free.
    """

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)
    forward: str = "forward"
    backward: str = "backward"

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _valid_segment(self) -> "RuleLine":
        if (self.x1, self.y1) == (self.x2, self.y2):
            raise ValueError("line endpoints must be distinct")
        if not self.forward or not self.backward:
            raise ValueError("direction names must be non-empty")
        if self.forward == self.backward:
            raise ValueError("forward and backward names must differ")
        return self


class RuleConfig(BaseModel):
    """One camera rule: condition, scope, and emission policy."""

    rule_id: str
    camera_id: str
    name: str
    kind: RuleKind
    region: Region | None = None
    line: RuleLine | None = None
    # Only detections with this label count; None = any label.
    label: str | None = None
    domain: str = "universal"
    severity: str = "warning"
    # 0 = no cooldown (emit on every qualifying transition); any other
    # value must be >= 1.0 s (the engine's minimum window and the
    # event-id time-bucket width). Sub-second values are rejected.
    cooldown_s: float = Field(default=60.0, ge=0.0)
    enabled: bool = True

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _kind_shape(self) -> "RuleConfig":
        if not _SAFE_ID.match(self.rule_id):
            raise ValueError(
                "rule_id must start with an alphanumeric and contain only "
                "letters, digits, '.', '_' or '-'"
            )
        if not (self.cooldown_s == 0.0 or self.cooldown_s >= 1.0):
            raise ValueError(
                "cooldown_s must be 0 (no cooldown) or at least 1.0 "
                f"second, got {self.cooldown_s}"
            )
        if not _SAFE_ID.match(self.camera_id):
            raise ValueError(
                "camera_id must start with an alphanumeric and contain only "
                "letters, digits, '.', '_' or '-'"
            )
        if not self.name.strip():
            raise ValueError("name must not be empty")
        if self.severity not in _SEVERITIES:
            raise ValueError(f"severity must be one of {_SEVERITIES}")
        if self.kind in (RuleKind.ZONE_ENTRY, RuleKind.ZONE_EXIT):
            if self.region is None:
                raise ValueError(f"{self.kind.value} rules require a region")
            if self.line is not None:
                raise ValueError(f"{self.kind.value} rules must not set a line")
        else:
            if self.line is None:
                raise ValueError("line_cross rules require a line")
            if self.region is not None:
                raise ValueError("line_cross rules must not set a region")
        return self
