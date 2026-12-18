"""Camera registry HTTP surface (blueprint V-03).

CRUD for registered cameras plus explicit lifecycle actions
(``start``/``stop``). Every mutation is audited when the app was built
with an audit repository; health comes straight from the manager's
in-memory status — it is runtime truth, never persisted.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel

from vision_contracts import AuditLog, CameraConfig, CameraStatus
from vision_core.cameras import CameraDisabled, CameraManager, CameraNotFound

from .auth import TokenIdentity


class CameraView(BaseModel):
    """Registry row merged with observed runtime health."""

    camera_id: str
    name: str
    url: str
    location: str
    enabled: bool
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
        url=config.url,
        location=config.location,
        enabled=config.enabled,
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
