"""Tests for vision-core media processing (decode/resize/convert/sampling)."""

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_core.media import (  # noqa: E402
    DecodedImage,
    MediaError,
    chunked,
    convert_image,
    decode_image,
    decode_image_b64,
    prepare_for_provider,
    resize_image,
    scene_change_scores,
    select_changed,
    similarity,
)


def _image_bytes(
    fmt: str = "PNG", size: tuple[int, int] = (40, 20), color=(255, 0, 0), mode="RGB"
) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format=fmt)
    return buf.getvalue()


class TestDecode:
    def test_decode_png(self):
        img = decode_image(_image_bytes())
        assert img.width == 40 and img.height == 20
        assert img.fmt == "PNG"
        assert img.content_type == "image/png"
        assert img.to_b64() and decode_image_b64(img.to_b64()).width == 40

    def test_decode_jpeg(self):
        img = decode_image(_image_bytes(fmt="JPEG"))
        assert img.fmt == "JPEG"
        assert img.content_type == "image/jpeg"

    def test_decode_empty_rejected(self):
        with pytest.raises(MediaError):
            decode_image(b"")

    def test_decode_garbage_rejected(self):
        with pytest.raises(MediaError):
            decode_image(b"this is not an image")

    def test_decode_b64_and_data_uri(self):
        raw = _image_bytes()
        import base64

        b64 = base64.b64encode(raw).decode()
        assert decode_image_b64(b64).fmt == "PNG"
        assert decode_image_b64(f"data:image/png;base64,{b64}").fmt == "PNG"

    def test_decode_b64_invalid(self):
        with pytest.raises(MediaError):
            decode_image_b64("!!!not-base64!!!")

    def test_decode_b64_empty(self):
        with pytest.raises(MediaError):
            decode_image_b64("")

    def test_non_image_mime_rejected(self):
        import base64

        b64 = base64.b64encode(_image_bytes()).decode()
        with pytest.raises(MediaError):
            decode_image_b64(b64, mime_type="video/mp4")

    def test_aspect_ratio(self):
        img = decode_image(_image_bytes(size=(40, 20)))
        assert img.aspect_ratio == pytest.approx(2.0)


class TestResize:
    def test_fits_returns_same_object(self):
        img = decode_image(_image_bytes(size=(40, 20)))
        assert resize_image(img, max_width=100, max_height=100) is img

    def test_shrinks_preserving_aspect(self):
        img = decode_image(_image_bytes(size=(400, 200)))
        out = resize_image(img, max_width=100, max_height=100)
        assert out.width == 100 and out.height == 50
        assert out.aspect_ratio == pytest.approx(2.0)

    def test_never_upscales(self):
        img = decode_image(_image_bytes(size=(10, 5)))
        out = resize_image(img, max_width=1000, max_height=1000)
        assert out is img  # already fits; no upscale, no re-encode

    def test_invalid_box_rejected(self):
        img = decode_image(_image_bytes())
        with pytest.raises(MediaError):
            resize_image(img, max_width=0, max_height=10)

    def test_untransformable_format_rejected(self):
        img = decode_image(_image_bytes(fmt="GIF"))
        with pytest.raises(MediaError):
            resize_image(img, max_width=10, max_height=10)


class TestConvert:
    def test_png_to_jpeg(self):
        img = decode_image(_image_bytes())
        out = convert_image(img, fmt="JPEG")
        assert out.fmt == "JPEG"
        assert out.content_type == "image/jpeg"

    def test_rgba_to_jpeg_flattens_alpha(self):
        img = decode_image(_image_bytes(mode="RGBA"))
        out = convert_image(img, fmt="JPEG")
        assert out.fmt == "JPEG"
        assert Image.open(io.BytesIO(out.data)).mode == "RGB"

    def test_same_format_is_stable(self):
        img = decode_image(_image_bytes(fmt="JPEG"))
        assert convert_image(img, fmt="JPEG") is img

    def test_unknown_target_rejected(self):
        img = decode_image(_image_bytes())
        with pytest.raises(MediaError):
            convert_image(img, fmt="TIFF")


class TestPrepareForProvider:
    def test_large_png_becomes_bounded_jpeg(self):
        img = decode_image(_image_bytes(size=(4000, 2000)))
        out = prepare_for_provider(img, max_width=1280, max_height=1280)
        assert out.fmt == "JPEG"
        assert out.width <= 1280 and out.height <= 1280
        assert out.aspect_ratio == pytest.approx(2.0, rel=0.02)

    def test_small_jpeg_unchanged(self):
        img = decode_image(_image_bytes(fmt="JPEG", size=(64, 64)))
        assert prepare_for_provider(img) is img


class TestSampling:
    def test_identical_similarity_is_one(self):
        img = decode_image(_image_bytes())
        assert similarity(img, img) == pytest.approx(1.0)

    def test_opposite_extremes_near_zero(self):
        black = decode_image(_image_bytes(color=(0, 0, 0)))
        white = decode_image(_image_bytes(color=(255, 255, 255)))
        assert similarity(black, white) == pytest.approx(0.0)

    def test_scores_start_at_one(self):
        imgs = [decode_image(_image_bytes(color=c)) for c in ((255, 0, 0), (255, 0, 0), (0, 0, 255))]
        scores = scene_change_scores(imgs)
        assert len(scores) == 3
        assert scores[0] == 1.0
        assert scores[1] == pytest.approx(1.0)
        assert scores[2] < 0.75

    def test_empty_sequence(self):
        assert scene_change_scores([]) == []
        assert select_changed([]) == []

    def test_select_changed_picks_first_and_changes(self):
        imgs = [
            decode_image(_image_bytes(color=(255, 0, 0))),
            decode_image(_image_bytes(color=(255, 0, 0))),
            decode_image(_image_bytes(color=(0, 0, 255))),
        ]
        assert select_changed(imgs, threshold=0.75) == [0, 2]

    def test_threshold_validation(self):
        with pytest.raises(MediaError):
            select_changed([], threshold=1.5)

    def test_chunked(self):
        assert chunked(range(5), 2) == [[0, 1], [2, 3], [4]]
        assert chunked([], 3) == []
        with pytest.raises(MediaError):
            chunked([1], 0)


class TestDecodeEdgeCases:
    def test_data_uri_without_comma_is_malformed(self):
        with pytest.raises(MediaError, match="malformed data URI"):
            decode_image_b64("data:image/png;base64")

    def test_truncated_png_raises_media_error(self):
        # valid PNG magic + broken header → identified but unreadable
        corrupt = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x01\x02\x03"
        with pytest.raises(MediaError):
            decode_image(corrupt)
