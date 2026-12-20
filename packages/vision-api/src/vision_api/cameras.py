"""Camera registry HTTP surface (blueprint V-03).

CRUD for registered cameras plus explicit lifecycle actions
(``start``/``stop``). Every mutation is audited when the app was built
with an audit repository; health comes straight from the manager's
in-memory status — it is runtime truth, never persisted.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel

from vision_contracts import AuditLog, CameraConfig, CameraState, CameraStatus
from vision_core.cameras import (
    CameraDisabled,
    CameraManager,
    CameraNotFound,
    redact_url,
)

from .auth import TokenIdentity


class CameraView(BaseModel):
    """Registry row merged with observed runtime health."""

    camera_id: str
    name: str
    url: str
    location: str
    enabled: bool
    auto_start: bool = False
    fps: float
    transport: str
    state: str
    last_frame_at: datetime | None = None
    last_error: str | None = None
    frames_processed: int = 0
    detections_total: int = 0
    restarts: int = 0
    events_emitted: int = 0
    last_event_at: datetime | None = None
    started_at: datetime | None = None


def _view(config: CameraConfig, cam_status: CameraStatus) -> CameraView:
    return CameraView(
        camera_id=config.camera_id,
        name=config.name,
        url=redact_url(config.url),  # credentials never leave the API (V-12)
        location=config.location,
        enabled=config.enabled,
        auto_start=config.auto_start,
        fps=config.fps,
        transport=config.transport,
        state=cam_status.state.value,
        last_frame_at=cam_status.last_frame_at,
        last_error=cam_status.last_error,
        frames_processed=cam_status.frames_processed,
        detections_total=cam_status.detections_total,
        restarts=cam_status.restarts,
        events_emitted=cam_status.events_emitted,
        last_event_at=cam_status.last_event_at,
        started_at=cam_status.started_at,
    )


class CameraAttention(BaseModel):
    """One camera that needs a human's eyes (V-08)."""

    camera_id: str
    state: str
    reason: str  # "error" | "stale-frame"
    last_error: str | None = None
    last_frame_at: datetime | None = None


class FleetHealth(BaseModel):
    """Aggregated camera health — the data a dashboard renders."""

    generated_at: datetime
    totals: dict[str, int]
    counters: dict[str, int]
    attention: list[CameraAttention]


def fleet_health(
    entries: list[tuple[CameraConfig, CameraStatus]],
    *,
    now: datetime | None = None,
) -> FleetHealth:
    """Aggregate registry + runtime status into a fleet snapshot.

    ``attention`` flags cameras that are in ``error`` state, or
    ``running`` without a frame inside the staleness budget
    (``max(5 s, 3 / fps)`` — three expected frame intervals, floored
    so slow cameras aren't spammed). Deterministic order.
    """
    now = now or datetime.now(timezone.utc)
    totals = {
        "total": len(entries),
        "disabled": 0,
        "stopped": 0,
        "starting": 0,
        "running": 0,
        "error": 0,
        # intended auto-start fleet size (V-15): compare against the
        # starting/running counts to watch recovery progress
        "auto_start": 0,
    }
    counters = {
        "frames_processed": 0,
        "detections_total": 0,
        "restarts": 0,
        "events_emitted": 0,
    }
    attention: list[CameraAttention] = []
    for config, st in entries:
        totals[st.state.value] = totals.get(st.state.value, 0) + 1
        if config.auto_start:
            totals["auto_start"] += 1
        counters["frames_processed"] += st.frames_processed
        counters["detections_total"] += st.detections_total
        counters["restarts"] += st.restarts
        counters["events_emitted"] += st.events_emitted
        reason: str | None = None
        if st.state is CameraState.ERROR:
            reason = "error"
        elif st.state is CameraState.RUNNING:
            stale_after = max(5.0, 3.0 / config.fps)
            age = (
                (now - st.last_frame_at).total_seconds()
                if st.last_frame_at is not None
                else float("inf")
            )
            if age > stale_after:
                reason = "stale-frame"
        if reason is not None:
            attention.append(
                CameraAttention(
                    camera_id=config.camera_id,
                    state=st.state.value,
                    reason=reason,
                    last_error=st.last_error,
                    last_frame_at=st.last_frame_at,
                )
            )
    attention.sort(key=lambda a: a.camera_id)
    return FleetHealth(
        generated_at=now,
        totals=totals,
        counters=counters,
        attention=attention,
    )


def register_camera_routes(app, *, manager: CameraManager, audit=None, auth) -> None:
    """Attach ``/api/v1/cameras`` to ``app``.

    ``auth`` is the app's token dependency (mutations are admin/writer
    territory — the RBAC layer decides per method+path); ``audit`` is the
    optional audit repository.
    """
    router = APIRouter(prefix="/api/v1/cameras", tags=["cameras"])

    async def _existing(camera_id: str) -> tuple[CameraConfig, CameraStatus]:
        found = await manager.get(camera_id)
        if found is None:
            raise HTTPException(status_code=404, detail="camera not found")
        return found

    @router.post("", response_model=CameraView, status_code=status.HTTP_201_CREATED)
    async def create_camera(
        config: CameraConfig, identity: TokenIdentity = Depends(auth)
    ) -> CameraView:
        if await manager.get(config.camera_id) is not None:
            raise HTTPException(status_code=409, detail="camera already exists")
        cam_status = await manager.register(config)
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="camera.create",
                    resource=f"camera:{config.camera_id}",
                    detail={"enabled": str(config.enabled)},
                )
            )
        return _view(config, cam_status)

    @router.get("", response_model=list[CameraView])
    async def list_cameras(
        _identity: TokenIdentity = Depends(auth),
    ) -> list[CameraView]:
        return [
            _view(config, cam_status)
            for config, cam_status in await manager.list()
        ]

    @router.get("/health", response_model=FleetHealth)
    async def camera_fleet_health(
        _identity: TokenIdentity = Depends(auth),
    ) -> FleetHealth:
        """Fleet-wide health snapshot for dashboards (V-08)."""
        return fleet_health(await manager.list())

    @router.get("/{camera_id}", response_model=CameraView)
    async def get_camera(
        camera_id: str, _identity: TokenIdentity = Depends(auth)
    ) -> CameraView:
        return _view(*await _existing(camera_id))

    @router.put("/{camera_id}", response_model=CameraView)
    async def update_camera(
        camera_id: str,
        config: CameraConfig,
        identity: TokenIdentity = Depends(auth),
    ) -> CameraView:
        if config.camera_id != camera_id:
            raise HTTPException(
                status_code=422, detail="camera_id in body must match the URL"
            )
        await _existing(camera_id)
        cam_status = await manager.register(config)
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="camera.update",
                    resource=f"camera:{camera_id}",
                    detail={"enabled": str(config.enabled)},
                )
            )
        return _view(config, cam_status)

    @router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_camera(
        camera_id: str, identity: TokenIdentity = Depends(auth)
    ) -> Response:
        if not await manager.remove(camera_id):
            raise HTTPException(status_code=404, detail="camera not found")
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="camera.delete",
                    resource=f"camera:{camera_id}",
                )
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post("/{camera_id}/start", response_model=CameraView)
    async def start_camera(
        camera_id: str, identity: TokenIdentity = Depends(auth)
    ) -> CameraView:
        try:
            cam_status = await manager.start(camera_id)
        except CameraNotFound:
            raise HTTPException(status_code=404, detail="camera not found") from None
        except CameraDisabled:
            raise HTTPException(status_code=409, detail="camera is disabled") from None
        config, _ = await _existing(camera_id)
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="camera.start",
                    resource=f"camera:{camera_id}",
                )
            )
        return _view(config, cam_status)

    @router.post("/{camera_id}/stop", response_model=CameraView)
    async def stop_camera(
        camera_id: str, identity: TokenIdentity = Depends(auth)
    ) -> CameraView:
        try:
            cam_status = await manager.stop(camera_id)
        except CameraNotFound:
            raise HTTPException(status_code=404, detail="camera not found") from None
        config, _ = await _existing(camera_id)
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="camera.stop",
                    resource=f"camera:{camera_id}",
                )
            )
        return _view(config, cam_status)

    app.include_router(router)
