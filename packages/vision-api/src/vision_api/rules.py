"""Configurable camera rules HTTP surface (blueprint V-06, gap M3).

CRUD for zone/line rules under ``/api/v1/rules``. Every mutation
reloads the camera's live rule engine, so edits apply to a running
session without a restart. Mutations are audited when the app was
built with an audit repository.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status

from vision_contracts import AuditLog, RuleConfig
from vision_core.cameras import CameraManager
from vision_core.storage import RuleRepository

from .auth import TokenIdentity


def register_rule_routes(
    app,
    *,
    repo: RuleRepository,
    manager: CameraManager,
    audit=None,
    auth,
) -> None:
    """Attach ``/api/v1/rules`` to ``app``.

    ``auth`` is the app's token dependency (mutations are admin/writer
    territory — the RBAC layer decides per method+path); ``audit`` is
    the optional audit repository.
    """
    router = APIRouter(prefix="/api/v1/rules", tags=["rules"])

    async def _require_camera(camera_id: str) -> None:
        if await manager.get(camera_id) is None:
            raise HTTPException(status_code=404, detail="camera not found")

    async def _existing(rule_id: str) -> RuleConfig:
        found = await repo.get(rule_id)
        if found is None:
            raise HTTPException(status_code=404, detail="rule not found")
        return found

    async def _audit(identity: TokenIdentity, action: str, rule: RuleConfig) -> None:
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action=action,
                    resource=f"rule:{rule.rule_id}",
                    detail={"camera_id": rule.camera_id, "kind": rule.kind.value},
                )
            )

    @router.post("", response_model=RuleConfig, status_code=status.HTTP_201_CREATED)
    async def create_rule(
        rule: RuleConfig, identity: TokenIdentity = Depends(auth)
    ) -> RuleConfig:
        await _require_camera(rule.camera_id)
        if await repo.get(rule.rule_id) is not None:
            raise HTTPException(status_code=409, detail="rule already exists")
        await repo.upsert(rule)
        await manager.reload_rules(rule.camera_id)
        await _audit(identity, "rule.create", rule)
        return rule

    @router.get("", response_model=list[RuleConfig])
    async def list_rules(
        camera_id: str | None = None,
        _identity: TokenIdentity = Depends(auth),
    ) -> list[RuleConfig]:
        return await repo.list(camera_id=camera_id)

    @router.get("/{rule_id}", response_model=RuleConfig)
    async def get_rule(
        rule_id: str, _identity: TokenIdentity = Depends(auth)
    ) -> RuleConfig:
        return await _existing(rule_id)

    @router.put("/{rule_id}", response_model=RuleConfig)
    async def update_rule(
        rule_id: str,
        rule: RuleConfig,
        identity: TokenIdentity = Depends(auth),
    ) -> RuleConfig:
        if rule.rule_id != rule_id:
            raise HTTPException(
                status_code=422, detail="rule_id in body must match the URL"
            )
        await _existing(rule_id)
        await _require_camera(rule.camera_id)
        await repo.upsert(rule)
        await manager.reload_rules(rule.camera_id)
        await _audit(identity, "rule.update", rule)
        return rule

    @router.delete("/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_rule(
        rule_id: str, identity: TokenIdentity = Depends(auth)
    ) -> Response:
        rule = await _existing(rule_id)
        await repo.delete(rule_id)
        await manager.reload_rules(rule.camera_id)
        await _audit(identity, "rule.delete", rule)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    app.include_router(router)
