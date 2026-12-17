"""Annotation renderer: draw detection boxes and labels onto a frame."""

from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

from vision_contracts import Detection

BOX_WIDTH_RATIO = 400  # line width ≈ frame_size / 400 (min 2 px)


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):  # older Pillow: fixed bitmap font
        return ImageFont.load_default()


def annotate(data: bytes, detections: list[Detection]) -> bytes:
    """Draw boxes + labels (+ track ids) on frame bytes → PNG bytes.

    Deterministic: identical input bytes and detections produce
    identical output (no timestamps, stable label text), so the
    annotated asset is content-addressable.
    """
    image = Image.open(io.BytesIO(data)).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    line = max(2, min(width, height) // BOX_WIDTH_RATIO)
    font = _font(max(10, min(width, height) // 40))
    font_size = getattr(font, "size", None) or max(10, min(width, height) // 40)
    for det in detections:
        x1 = det.bbox.x * width
        y1 = det.bbox.y * height
        x2 = x1 + det.bbox.width * width
        y2 = y1 + det.bbox.height * height
        draw.rectangle([x1, y1, x2, y2], outline=(0, 220, 60), width=line)
        label = f"{det.label} {det.confidence:.2f}"
        if det.track_id is not None:
            label += f" #{det.track_id}"
        # Text box above the frame edge when there is no room inside.
        text_y = y1 - font_size - 4 if y1 >= font_size + 6 else y1 + 4
        bbox = draw.textbbox((x1 + 2, text_y), label, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0))
        draw.text((x1 + 2, text_y), label, fill=(255, 255, 255), font=font)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()
