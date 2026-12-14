"""Deterministic image comparison (shared domain infrastructure).

Region-wise mean absolute difference on grayscale, normalized to 0..1:
retail shelf/planogram checks and industrial equipment-state monitoring
share exactly this math so their scores are comparable and auditable.
"""

from __future__ import annotations

from PIL import Image, ImageChops, ImageStat
from vision_contracts import Region

__all__ = ["region_mean_diff"]


def _region_box(region: Region, size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    left = min(int(region.x * width), width - 1)
    upper = min(int(region.y * height), height - 1)
    right = min(max(int((region.x + region.width) * width), left + 1), width)
    lower = min(max(int((region.y + region.height) * height), upper + 1), height)
    return (left, upper, right, lower)


def region_mean_diff(
    reference: Image.Image,
    current: Image.Image,
    *,
    region: Region | None = None,
    size: tuple[int, int] = (64, 64),
) -> float:
    """Mean absolute difference for a region (or the whole frame), 0..1.

    Both frames are grayscaled and resized to ``size`` first, so differing
    source resolutions compare fairly.
    """
    if size[0] < 1 or size[1] < 1:
        raise ValueError("size must be positive")
    ref = reference.convert("L").resize(size)
    cur = current.convert("L").resize(size)
    if region is not None:
        box = _region_box(region, size)
        ref, cur = ref.crop(box), cur.crop(box)
    diff = ImageChops.difference(ref, cur)
    return ImageStat.Stat(diff).mean[0] / 255.0
