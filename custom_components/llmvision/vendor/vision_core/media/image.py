"""Generic image decode / resize / convert — framework-free.

These helpers are the "media processing" half of the blueprint's media
split (§5.3): acquisition (HA cameras, Frigate, RTSP) stays in source
adapters, transformation lives here so it is unit-testable without a
running Home Assistant instance.
"""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

_FORMAT_CONTENT_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
}

# Formats the transform pipeline can re-encode losslessly-ish.
_TRANSFORMABLE = {"JPEG", "PNG", "WEBP"}


class MediaError(ValueError):
    """Invalid or unsupported media input (never retryable transport)."""


@dataclass(frozen=True)
class DecodedImage:
    """A decoded image plus its encoded payload and metadata."""

    data: bytes
    content_type: str
    width: int
    height: int
    fmt: str

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height else 0.0

    def to_b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")


def decode_image(raw: bytes) -> DecodedImage:
    """Decode image bytes and return them with format/size metadata."""
    if not raw:
        raise MediaError("empty image data")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            fmt = (im.format or "").upper()
            width, height = im.size
    except UnidentifiedImageError as exc:
        raise MediaError("unrecognized image data") from exc
    except OSError as exc:
        raise MediaError(f"corrupt image data: {exc}") from exc
    if width <= 0 or height <= 0:
        raise MediaError("image has invalid dimensions")
    return DecodedImage(
        data=raw,
        content_type=_FORMAT_CONTENT_TYPES.get(fmt, "application/octet-stream"),
        width=width,
        height=height,
        fmt=fmt or "UNKNOWN",
    )


def decode_image_b64(data_b64: str, mime_type: str | None = None) -> DecodedImage:
    """Decode a base64 image (optionally behind a ``data:`` URI prefix)."""
    if not data_b64:
        raise MediaError("empty base64 image data")
    payload = data_b64
    if payload.startswith("data:"):
        try:
            payload = payload.split(",", 1)[1]
        except IndexError as exc:
            raise MediaError("malformed data URI") from exc
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MediaError("invalid base64 image data") from exc
    decoded = decode_image(raw)
    if mime_type and not mime_type.startswith("image/"):
        raise MediaError(f"unsupported media type: {mime_type}")
    return decoded


def _open_transformable(img: DecodedImage) -> Image.Image:
    if img.fmt not in _TRANSFORMABLE:
        raise MediaError(f"cannot transform {img.fmt or 'unknown'} images")
    im = Image.open(io.BytesIO(img.data))
    im.load()
    return ImageOps.exif_transpose(im)


def _encode(im: Image.Image, fmt: str, quality: int) -> DecodedImage:
    buf = io.BytesIO()
    save_kwargs = {"quality": quality} if fmt == "JPEG" else {}
    if fmt == "JPEG" and im.mode not in ("RGB", "L"):
        im = _flatten_alpha(im)
    im.save(buf, format=fmt, **save_kwargs)
    data = buf.getvalue()
    return DecodedImage(
        data=data,
        content_type=_FORMAT_CONTENT_TYPES[fmt],
        width=im.width,
        height=im.height,
        fmt=fmt,
    )


def _flatten_alpha(im: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white before saving JPEG."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return im.convert("RGB")


def resize_image(
    img: DecodedImage, *, max_width: int, max_height: int, quality: int = 90
) -> DecodedImage:
    """Shrink-to-fit within a bounding box, preserving aspect ratio.

    Never upscales. Returns the input unchanged (same object) when it
    already fits — no needless re-encode.
    """
    if max_width <= 0 or max_height <= 0:
        raise MediaError("bounding box must be positive")
    if img.width <= max_width and img.height <= max_height:
        return img
    scale = min(max_width / img.width, max_height / img.height)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    im = _open_transformable(img)
    resized = im.resize(new_size, Image.Resampling.LANCZOS)
    return _encode(resized, img.fmt, quality)


def convert_image(
    img: DecodedImage, *, fmt: str = "JPEG", quality: int = 85
) -> DecodedImage:
    """Re-encode into another format (alpha flattened for JPEG)."""
    fmt = fmt.upper()
    if fmt not in _TRANSFORMABLE:
        raise MediaError(f"cannot encode {fmt} images")
    if img.fmt == fmt:
        return img  # already in the target format; bytes stay stable
    im = _open_transformable(img)
    return _encode(im, fmt, quality)


def prepare_for_provider(
    img: DecodedImage,
    *,
    max_width: int = 1280,
    max_height: int = 1280,
    quality: int = 85,
) -> DecodedImage:
    """Canonical pipeline: shrink-to-fit, then normalize to JPEG."""
    shrunk = resize_image(
        img, max_width=max_width, max_height=max_height, quality=quality
    )
    return convert_image(shrunk, fmt="JPEG", quality=quality)
