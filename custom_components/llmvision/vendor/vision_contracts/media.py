"""Media references and frame contracts."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MediaReference(BaseModel):
    """Pointer to media bytes; the core never assumes a storage backend."""

    uri: str
    content_type: str | None = None

    model_config = {"frozen": True}


class Frame(BaseModel):
    """Immutable reference to one captured frame."""

    frame_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    captured_at: datetime = Field(default_factory=_utcnow)
    sequence: int = 0
    width: int | None = None
    height: int | None = None
    media_ref: MediaReference

    model_config = {"frozen": True}


class MediaSniff(BaseModel):
    """Result of a magic-byte content sniff — the bytes decide, never a header."""

    kind: Literal["image", "video", "unknown"]
    ext: str | None = None
    content_type: str | None = None

    model_config = {"frozen": True}


def sniff_media(data: bytes) -> MediaSniff:
    """Classify raw bytes as image, video or unknown from magic bytes only.

    Deliberately signature-based (no decoding): the API uses it to fall
    back to video validation when image decoding fails, and the worker
    uses it to route an asset to the image or the video path. Unknown
    content is returned as-is — callers decide what to reject.
    """
    if len(data) < 12:
        return MediaSniff(kind="unknown")
    # Images ------------------------------------------------------------- #
    if data[:3] == b"\xff\xd8\xff":
        return MediaSniff(kind="image", ext="jpg", content_type="image/jpeg")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return MediaSniff(kind="image", ext="png", content_type="image/png")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return MediaSniff(kind="image", ext="webp", content_type="image/webp")
    if data[:4] == b"GIF8":
        return MediaSniff(kind="image", ext="gif", content_type="image/gif")
    if data[:2] == b"BM":
        return MediaSniff(kind="image", ext="bmp", content_type="image/bmp")
    # Videos ------------------------------------------------------------- #
    if data[4:8] == b"ftyp":  # ISO BMFF: mp4/mov
        if data[8:12] == b"qt  ":
            return MediaSniff(kind="video", ext="mov", content_type="video/quicktime")
        return MediaSniff(kind="video", ext="mp4", content_type="video/mp4")
    if data[:4] == b"\x1a\x45\xdf\xa3":  # EBML: webm or matroska
        head = data[:64]
        if b"webm" in head:
            return MediaSniff(kind="video", ext="webm", content_type="video/webm")
        return MediaSniff(kind="video", ext="mkv", content_type="video/x-matroska")
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return MediaSniff(kind="video", ext="avi", content_type="video/x-msvideo")
    if data[0] == 0x47 and len(data) > 188 and data[188] == 0x47:
        # MPEG-TS: 0x47 sync byte every 188 bytes.
        return MediaSniff(kind="video", ext="ts", content_type="video/mp2t")
    return MediaSniff(kind="unknown")
