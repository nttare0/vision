"""Media processing: decode, resize, convert, scene-change sampling, batching."""

from .image import (
    DecodedImage,
    MediaError,
    convert_image,
    decode_image,
    decode_image_b64,
    prepare_for_provider,
    resize_image,
)
from .sampling import chunked, scene_change_scores, select_changed, similarity

__all__ = [
    "DecodedImage",
    "MediaError",
    "chunked",
    "convert_image",
    "decode_image",
    "decode_image_b64",
    "prepare_for_provider",
    "resize_image",
    "scene_change_scores",
    "select_changed",
    "similarity",
]
