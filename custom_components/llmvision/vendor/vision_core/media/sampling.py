"""Scene-change sampling and frame batching over decoded images.

Pure functions over in-memory images — no codecs, no camera drivers.
Video keyframe extraction lives with the FFmpeg source adapter (later);
histogram-based scene change works on any image sequence today.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from PIL import Image
import io

from .image import DecodedImage, MediaError


def _histogram(img: DecodedImage) -> list[float]:
    with Image.open(io.BytesIO(img.data)) as im:
        hist = im.convert("L").histogram()
    total = sum(hist) or 1
    return [h / total for h in hist]


def similarity(a: DecodedImage, b: DecodedImage) -> float:
    """Histogram similarity in ``[0, 1]`` (1 = identical distribution)."""
    ha, hb = _histogram(a), _histogram(b)
    distance = sum(abs(x - y) for x, y in zip(ha, hb)) / 2.0
    return max(0.0, min(1.0, 1.0 - distance))


def scene_change_scores(images: Sequence[DecodedImage]) -> list[float]:
    """Similarity of each frame to its predecessor; first frame scores 1.0."""
    if not images:
        return []
    scores = [1.0]
    for prev, cur in zip(images, images[1:]):
        scores.append(similarity(prev, cur))
    return scores


def select_changed(
    images: Sequence[DecodedImage], *, threshold: float = 0.75
) -> list[int]:
    """Indices of frames whose similarity to the previous frame is below threshold.

    The first frame is always selected (it has no predecessor).
    """
    if not 0.0 <= threshold <= 1.0:
        raise MediaError("threshold must be within [0, 1]")
    if not images:
        return []
    selected = [0]
    for index, score in enumerate(scene_change_scores(images)[1:], start=1):
        if score < threshold:
            selected.append(index)
    return selected


def chunked(items: Iterable, size: int) -> list[list]:
    """Split an iterable into consecutive batches of ``size``."""
    if size <= 0:
        raise MediaError("batch size must be positive")
    batch: list = []
    out: list[list] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            out.append(batch)
            batch = []
    if batch:
        out.append(batch)
    return out
