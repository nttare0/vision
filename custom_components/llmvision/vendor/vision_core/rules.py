"""Configurable zone/line rule engine (blueprint V-06, gap M3).

Turns per-frame detections into canonical events on state transitions:
a region entry/exit, or a line crossing (direction from geometry, never
an LLM). State lives in memory and is reloaded per camera session;
event ids are deterministic (``rule:{rule_id}:{kind}[:t{track}]:w{bucket}``)
so a restart re-emits into the same row instead of duplicating — the
same idempotency contract as camera observation windows.

Per-track analytics (V-14): when detections carry ``track_id`` (the
camera path attaches ByteTrack ids), previous centroids and zone
membership are keyed by ``(rule_id, track_id)`` — concurrent objects
produce independent, direction-correct transitions instead of only the
first detection driving the rule. Track state older than
``TRACK_STATE_TTL`` is dropped every frame so lost tracks cannot
accumulate. Detections **without** track ids keep the original
aggregate semantics (one occupancy boolean / one previous centroid per
rule) — no identity continuity is implied where the tracker provides
none.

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

# Seconds of inactivity after which per-track state is dropped (V-14).
# Bounded memory for lost/occluded tracks; the tracker itself retires
# ids much faster, so a reappearance after the TTL is a new track.
TRACK_STATE_TTL = 60.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _centroid(detection) -> tuple[float, float]:
    box = detection.bbox
    return (box.x + box.width / 2.0, box.y + box.height / 2.0)


class RuleEngine:
    """Stateful evaluator for one camera's rules.

    ``evaluate`` is called once per frame from the session hook. It
    advances every enabled rule's state, emits (and persists) events
    per transition that passes the rule's cooldown (per track when
    track ids are present), and bumps the camera's health counters.
    Disabled rules are ignored entirely.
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
        # (rule_id, track_id) -> state; track_id "" = untracked/legacy
        self._inside: dict[tuple[str, str], bool] = {}
        self._prev: dict[tuple[str, str], tuple[float, float]] = {}
        self._seen: dict[tuple[str, str], float] = {}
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
        for inside_key in [k for k in self._inside if k[0] not in keep_ids]:
            del self._inside[inside_key]
        for prev_key in [k for k in self._prev if k[0] not in keep_ids]:
            del self._prev[prev_key]
        for seen_key in [k for k in self._seen if k[0] not in keep_ids]:
            del self._seen[seen_key]
        for emit_key in [
            k for k in self._last_emit if k.split(":", 1)[0] not in keep_ids
        ]:
            del self._last_emit[emit_key]

    async def evaluate(
        self, frame, detections, *, now: datetime | None = None
    ) -> list[Event]:
        """Advance all rules with one frame's detections; persist emissions."""
        ts = now or _utcnow()
        self._expire(ts)
        emitted: list[Event] = []
        for rule in self._rules:
            if not rule.enabled:
                continue
            matching = [
                d
                for d in detections
                if rule.label is None or d.label == rule.label
            ]
            if rule.kind in (RuleKind.ZONE_ENTRY, RuleKind.ZONE_EXIT):
                transitions = self._zone_transitions(rule, matching, ts)
            else:
                transitions = self._line_transitions(rule, matching, ts)
            for event, track in transitions:
                key = f"{rule.rule_id}:{rule.kind.value}"
                if track:
                    key = f"{key}:t{track}"
                if not self._allow(key, ts):
                    continue
                self._last_emit[key] = ts.timestamp()
                await self._persist(rule, event, frame, track=track)
                emitted.append(event)
        return emitted

    # ------------------------------------------------------------------ #
    # Per-track transitions (state always advances; cooldown gates emit)
    # ------------------------------------------------------------------ #

    def _zone_transitions(
        self, rule: RuleConfig, matching: list, ts: datetime
    ) -> list[tuple[Event, str | None]]:
        region = rule.region
        if region is None:  # contract guarantees this; be explicit for types
            return []
        transitions: list[tuple[Event, str | None]] = []

        # Tracked objects: membership per (rule, track) — each object
        # entering/leaving emits independently (V-14).
        tracked = [d for d in matching if d.track_id]
        untracked = [d for d in matching if not d.track_id]
        inside_tracked = 0
        inside_untracked = 0
        for det in tracked:
            state_key = (rule.rule_id, det.track_id)
            inside_now = region.contains(_centroid(det))
            was_inside = self._inside.get(state_key, False)
            self._inside[state_key] = inside_now
            self._seen[state_key] = ts.timestamp()
            if inside_now:
                inside_tracked += 1
            if rule.kind is RuleKind.ZONE_ENTRY:
                if not (inside_now and not was_inside):
                    continue
                event = self._event(
                    rule,
                    ts,
                    summary=f"{rule.label or 'object'} entered zone '{rule.name}'",
                    metrics={"entries": 1, "inside": 0},
                    detections=[det],
                    track=det.track_id,
                )
            else:  # ZONE_EXIT
                if not (was_inside and not inside_now):
                    continue
                event = self._event(
                    rule,
                    ts,
                    summary=f"{rule.label or 'object'} left zone '{rule.name}'",
                    metrics={"exits": 1, "inside": 0},
                    detections=[det],
                    track=det.track_id,
                )
            transitions.append((event, det.track_id))

        # Untracked fallback: original aggregate occupancy semantics —
        # no identity is implied without track ids (V-14). Runs on every
        # frame (an EMPTY frame is the transition to "outside").
        state_key = (rule.rule_id, "")
        inside_untracked = sum(
            1 for d in untracked if region.contains(_centroid(d))
        )
        inside_now = inside_untracked > 0
        was_inside = self._inside.get(state_key, False)
        self._inside[state_key] = inside_now
        self._seen[state_key] = ts.timestamp()
        if rule.kind is RuleKind.ZONE_ENTRY:
            if inside_now and not was_inside:
                event = self._event(
                    rule,
                    ts,
                    summary=f"{rule.label or 'object'} entered zone '{rule.name}'",
                    metrics={"entries": 1, "inside": inside_untracked},
                    detections=untracked,
                )
                transitions.append((event, None))
        elif was_inside and not inside_now:
            event = self._event(
                rule,
                ts,
                summary=f"{rule.label or 'object'} left zone '{rule.name}'",
                metrics={"exits": 1, "inside": 0},
                detections=untracked,
            )
            transitions.append((event, None))

        # True occupancy metric: every object inside now — tracked
        # (per-track) plus the legacy untracked bucket.
        inside_total = inside_tracked + inside_untracked
        fixed: list[tuple[Event, str | None]] = []
        for event, track in transitions:
            metrics = dict(event.metrics)
            metrics["inside"] = inside_total
            fixed.append((event.model_copy(update={"metrics": metrics}), track))
        return fixed

    def _line_transitions(
        self, rule: RuleConfig, matching: list, ts: datetime
    ) -> list[tuple[Event, str | None]]:
        line = self._lines.get(rule.rule_id)
        if line is None:
            return []
        transitions: list[tuple[Event, str | None]] = []

        # Per-track previous centroids — every tracked object's crossing
        # is evaluated with its own history (V-14).
        tracked = [d for d in matching if d.track_id]
        untracked = [d for d in matching if not d.track_id]
        for det in tracked:
            state_key = (rule.rule_id, det.track_id)
            current = _centroid(det)
            previous = self._prev.get(state_key)
            self._prev[state_key] = current
            self._seen[state_key] = ts.timestamp()
            if previous is None:
                continue
            direction = crossing_direction(line, previous, current)
            if direction is None:
                continue
            event = self._event(
                rule,
                ts,
                summary=(
                    f"{rule.label or 'object'} crossed line '{rule.name}' "
                    f"({direction})"
                ),
                metrics={"crossings": 1, direction: 1},
                detections=[det],
                track=det.track_id,
            )
            transitions.append((event, det.track_id))

        # Untracked fallback: the original single-history behaviour.
        if untracked:
            state_key = (rule.rule_id, "")
            current = _centroid(untracked[0])
            previous = self._prev.get(state_key)
            self._prev[state_key] = current
            self._seen[state_key] = ts.timestamp()
            if previous is not None:
                direction = crossing_direction(line, previous, current)
                if direction is not None:
                    event = self._event(
                        rule,
                        ts,
                        summary=(
                            f"{rule.label or 'object'} crossed line '{rule.name}' "
                            f"({direction})"
                        ),
                        metrics={"crossings": 1, direction: 1},
                        detections=untracked,
                    )
                    transitions.append((event, None))
        return transitions

    def _expire(self, ts: datetime) -> None:
        """Drop per-track state untouched for TRACK_STATE_TTL (V-14)."""
        if not self._seen:
            return
        cutoff = ts.timestamp() - TRACK_STATE_TTL
        stale = [k for k, seen in self._seen.items() if seen < cutoff]
        for key in stale:
            self._seen.pop(key, None)
            self._inside.pop(key, None)
            self._prev.pop(key, None)

    # ------------------------------------------------------------------ #
    # Emission plumbing
    # ------------------------------------------------------------------ #

    def _allow(self, key: str, ts: datetime) -> bool:
        cooldown = self._cooldown_for(key)
        if cooldown <= 0.0:
            # cooldown_s = 0 means "no cooldown" (contract documents it);
            # the event-id bucket stays 1 s wide for idempotent replay.
            return True
        last = self._last_emit.get(key)
        if last is None:
            return True
        # ``max(..., 1.0)`` pairs with the id bucket granularity: at most
        # one stored event per (rule, kind[, track]) per cooldown-sized
        # bucket.
        cooldown = max(cooldown, 1.0)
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
        track: str | None = None,
    ) -> Event:
        # Deterministic per (rule, kind[, track], cooldown-sized time
        # bucket) — replay overwrites the same row, matching event id
        # contracts; distinct tracks never share a row (V-14).
        bucket = int(ts.timestamp() // max(rule.cooldown_s, 1.0))
        tid = f":t{track}" if track else ""
        if track:
            summary = f"{summary} [track {track}]"
        return Event(
            event_id=f"rule:{rule.rule_id}:{rule.kind.value}{tid}:w{bucket}",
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

    async def _persist(
        self, rule: RuleConfig, event: Event, frame, *, track: str | None = None
    ) -> None:
        # Evidence keyframe: best-effort, one JPEG per emitted event.
        # The ref includes the track segment when present so concurrent
        # events in one bucket never overwrite each other (V-14).
        if self._media is not None and frame is not None:
            bucket = event.event_id.rsplit("w", 1)[-1]
            name = f"{track}-{bucket}" if track else bucket
            ref = f"asset://rules/{self._camera_id}/{rule.rule_id}/{name}.jpg"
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
