"""Local-filesystem media storage behind ``asset://`` URIs.

The first of the blueprint's media-storage adapters (HA media folders,
edge disks, later S3-compatible object stores). Paths are confined to a
root directory — traversal and absolute paths are rejected.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path


class MediaStorageError(ValueError):
    """Invalid URI or storage operation."""


class LocalMediaStorage:
    """Store bytes under a root directory; URIs are ``asset://<relative path>``."""

    scheme = "asset://"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, uri: str) -> Path:
        if not uri.startswith(self.scheme):
            raise MediaStorageError(f"unsupported media uri: {uri}")
        relative = uri[len(self.scheme) :]
        if not relative or relative.startswith("/") or ".." in relative.split("/"):
            raise MediaStorageError(f"invalid media uri: {uri}")
        candidate = (self.root / relative).resolve()
        if self.root != candidate and self.root not in candidate.parents:
            raise MediaStorageError(f"uri escapes storage root: {uri}")
        return candidate

    @staticmethod
    def new_uri(prefix: str = "frames") -> str:
        """Mint a fresh unique URI under ``prefix``."""
        return f"asset://{prefix}/{uuid.uuid4().hex}"

    async def put(self, uri: str, data: bytes) -> None:
        if not uri.startswith(self.scheme):
            raise MediaStorageError(f"unsupported media uri: {uri}")
        target = self._resolve(uri)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: never leave a half-written asset behind.
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    async def get(self, uri: str) -> bytes:
        target = self._resolve(uri)
        try:
            return target.read_bytes()
        except FileNotFoundError as exc:
            raise MediaStorageError(f"asset not found: {uri}") from exc

    async def delete(self, uri: str) -> bool:
        target = self._resolve(uri)
        try:
            target.unlink()
        except FileNotFoundError:
            return False
        return True

    async def exists(self, uri: str) -> bool:
        return self._resolve(uri).is_file()

    def usage_bytes(self) -> int:
        """Total bytes stored under the root (upload quota accounting)."""
        return sum(
            f.stat().st_size for f in self.root.rglob("*") if f.is_file()
        )
