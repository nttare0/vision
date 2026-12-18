"""Configurable zone/line rule engine (blueprint V-06, gap M3).

Turns per-frame detections into canonical events on state transitions:
a region entry/exit, or a line crossing (direction from geometry, never
an LLM). State lives in memory and is reloaded per camera session;
event ids are deterministic (``rule:{rule_id}:{kind}:w{bucket}``) so a
restart re-emits into the same row instead of duplicating — the same
idempotency contract as camera observation windows.

Primitives are reused, not re-implemented: ``Region.contains`` for
zones and ``vision_core.lines.crossing_direction`` for lines.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from vision_contracts import (
    Event,
    Provenance,
    RuleConfig,
    RuleKind,
    Severity,
)

from .lines import CountingLine, crossing_direction
from .storage import EventRepository, MediaStorage

logger = logging.getLogger("vision_core.rules")

__all__ = ["RuleEngine"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _centroid(detection) -> tuple[float, float]:
    box = detection.bbox
    return (box.x + box.width / 2.0, box.y + box.height / 2.0)


class RuleEngine:
    """Stateful evaluator for one camera's rules.

    ``evaluate`` is called once per frame from the session hook. It
    advances every enabled rule's state, emits (and persists) an event
    per transition that passes the rule's cooldown, and bumps the
    camera's health counters. Disabled rules are ignored entirely.
    """

    def __init__(
        self,
        *,
        camera_id: str,
        rules: list[RuleConfig],
        events: EventRepository,
        provenance: Provenance,
        media: MediaStorage | None = None,
        status=None,
    ) -> None:
        self._camera_id = camera_id
        self._events = events
        self._provenance = provenance
        self._media = media
        self._status = status
        self._rules: list[RuleConfig] = []
        self._lines: dict[str, CountingLine] = {}
        self._inside: dict[str, bool] = {}
        self._prev: dict[str, tuple[float, float] | None] = {}
        self._last_emit: dict[str, float] = {}
        self.load(rules)

    def load(self, rules: list[RuleConfig]) -> None:
        """Swap the active rule set, preserving state of surviving rules.

        Called at session start and whenever a rule changes over HTTP,
        so edits apply to a running camera without a restart.
        """
        keep_ids = {r.rule_id for r in rules}
        self._rules = [r for r in rules if r.camera_id == self._camera_id]
        self._lines = {
            r.rule_id: CountingLine(
                name=r.rule_id,
                x1=r.line.x1,
                y1=r.line.y1,
                x2=r.line.x2,
                y2=r.line.y2,
                forward=r.line.forward,
                backward=r.line.backward,
            )
            for r in self._rules
            if r.line is not None
        }
        # Drop state for rules that disappeared; keep the rest.
        for key in [k for k in self._inside if k not in keep_ids]:
            del self._inside[key]
        for key in [k for k in self._prev if k not in keep_ids]:
            del self._prev[key]
        for key in [k for k in self._last_emit if k.split(":", 1)[0] not in keep_ids]:
            del self._last_emit[key]

    async def evaluate(
        self, frame, detections, *, now: datetime | None = None
    ) -> list[Event]:
        """Advance all rules with one frame's detections; persist emissions."""
        ts = now or _utcnow()
        emitted: list[Event] = []
        for rule in self._rules:
            if not rule.enabled:
                continue
            matching = [
                d
                for d in detections
                if rule.label is None or d.label == rule.label
            ]
            event: Event | None = None
            if rule.kind in (RuleKind.ZONE_ENTRY, RuleKind.ZONE_EXIT):
                event = await self._eval_zone(rule, matching, ts)
            else:
                event = await self._eval_line(rule, matching, ts)
            if event is None:
                continue
            key = f"{rule.rule_id}:{rule.kind.value}"
            if not self._allow(key, ts):
                continue
            self._last_emit[key] = ts.timestamp()
            await self._persist(rule, event, frame)
            emitted.append(event)
        return emitted

    # ------------------------------------------------------------------ #
    # Per-kind transitions (state always advances; cooldown gates emit)
    # ------------------------------------------------------------------ #

    async def _eval_zone(
        self, rule: RuleConfig, matching: list, ts: datetime
    ) -> Event | None:
        region = rule.region
        if region is None:  # contract guarantees this; be explicit for types
            return None
        inside_now = any(region.contains(_centroid(d)) for d in matching)
        was_inside = self._inside.get(rule.rule_id, False)
        self._inside[rule.rule_id] = inside_now
        if rule.kind is RuleKind.ZONE_ENTRY:
            if not (inside_now and not was_inside):
                return None
            n_inside = sum(1 for d in matching if region.contains(_centroid(d)))
            return self._event(
                rule,
                ts,
                summary=f"{rule.label or 'object'} entered zone '{rule.name}'",
                metrics={"entries": 1, "inside": n_inside},
                detections=matching,
            )
        # ZONE_EXIT: the zone becoming empty is the transition.
        if not (was_inside and not inside_now):
            return None
        return self._event(
            rule,
            ts,
            summary=f"{rule.label or 'object'} left zone '{rule.name}'",
            metrics={"exits": 1, "inside": 0},
            detections=matching,
        )

    async def _eval_line(
        self, rule: RuleConfig, matching: list, ts: datetime
    ) -> Event | None:
        if not matching:
            return None  # keep last known position
        current = _centroid(matching[0])
        previous = self._prev.get(rule.rule_id)
        self._prev[rule.rule_id] = current
        if previous is None:
            return None
        direction = crossing_direction(self._lines[rule.rule_id], previous, current)
        if direction is None:
            return None
        return self._event(
            rule,
            ts,
            summary=(
                f"{rule.label or 'object'} crossed line '{rule.name}' "
                f"({direction})"
            ),
            metrics={"crossings": 1, direction: 1},
            detections=matching,
        )

    # ------------------------------------------------------------------ #
    # Emission plumbing
    # ------------------------------------------------------------------ #

    def _allow(self, key: str, ts: datetime) -> bool:
        last = self._last_emit.get(key)
        if last is None:
            return True
        # ``max(..., 1.0)`` pairs with the id bucket granularity: at most
        # one stored event per rule+kind per cooldown-sized bucket.
        cooldown = max(self._cooldown_for(key), 1.0)
        return ts.timestamp() - last >= cooldown

    def _cooldown_for(self, key: str) -> float:
        rule_id = key.split(":", 1)[0]
        for rule in self._rules:
            if rule.rule_id == rule_id:
                return rule.cooldown_s
        return 60.0

    def _event(
        self,
        rule: RuleConfig,
        ts: datetime,
        *,
        summary: str,
        metrics: dict[str, float | int],
        detections: list,
    ) -> Event:
        # Deterministic per (rule, kind, cooldown-sized time bucket) —
        # replay overwrites the same row, matching event id contracts.
        bucket = int(ts.timestamp() // max(rule.cooldown_s, 1.0))
        return Event(
            event_id=f"rule:{rule.rule_id}:{rule.kind.value}:w{bucket}",
            source_id=self._camera_id,
            domain=rule.domain,
            event_type=rule.kind.value,
            started_at=ts,
            severity=Severity(rule.severity),
            summary=summary,
            metrics=metrics,
            detections=list(detections),
            provenance=self._provenance,
        )

    async def _persist(self, rule: RuleConfig, event: Event, frame) -> None:
        # Evidence keyframe: best-effort, one JPEG per emitted event.
        if self._media is not None and frame is not None:
            bucket = event.event_id.rsplit("w", 1)[-1]
            ref = f"asset://rules/{self._camera_id}/{rule.rule_id}/{bucket}.jpg"
            try:
                await self._media.put(ref, frame.data)
                event.asset_refs.append(ref)
            except Exception:  # noqa: BLE001 - evidence is best-effort
                logger.warning(
                    "camera %s: rule keyframe store failed", self._camera_id
                )
        try:
            await self._events.add(event)
        except Exception:  # noqa: BLE001 - health, not crash
            logger.warning(
                "camera %s: rule event persist failed (%s)",
                self._camera_id,
                event.event_id,
                exc_info=True,
            )
            return
        if self._status is not None:
            self._status.events_emitted += 1
            self._status.last_event_at = event.started_at
