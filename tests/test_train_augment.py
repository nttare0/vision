"""Trainer augmentation: flip + crop geometry (V-21).

The augmentation has to keep *exact* ground truth — the evaluation
rests on boxes being right — and it must be able to produce an
object-free crop, because that is the sample that teaches background
suppression (the false positives measured in docs/evaluation.md are
background responses, not duplicate boxes).

Torch is a training-only dependency; these tests skip where it is
absent (CI), and run wherever the trainer can run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train_labelled_detector as trainer  # noqa: E402


class ScriptedRng:
    """Deterministic stand-in for ``np.random.Generator``.

    ``random()`` consumes the next scripted draw; ``uniform(a, b)``
    consumes the next value as a *fraction* of the range, so callers
    can express "crop at the top-left corner" directly.
    """

    def __init__(self, *, randoms=(), uniforms=()) -> None:
        self._randoms = list(randoms)
        self._uniforms = list(uniforms)

    def random(self) -> float:
        return self._randoms.pop(0) if self._randoms else 1.0

    def uniform(self, low: float, high: float) -> float:
        frac = self._uniforms.pop(0) if self._uniforms else 0.0
        return low + (high - low) * frac


def _tensor(value: float = 0.5) -> "torch.Tensor":
    return torch.full((3, trainer.INPUT_SIZE, trainer.INPUT_SIZE), value)


def _box(x, y, w, h, label="person") -> dict:
    return {"xywh": [x, y, w, h], "label": label}


class TestFlip:
    def test_flip_mirrors_boxes(self):
        boxes = [_box(0.1, 0.2, 0.3, 0.4)]
        _img, out = trainer._augment(_tensor(), boxes, ScriptedRng(randoms=[0.0]))
        assert out[0]["xywh"] == pytest.approx([0.6, 0.2, 0.3, 0.4])
        assert out[0]["label"] == "person"

    def test_flip_keeps_tensor_shape(self):
        img, _ = trainer._augment(_tensor(), [_box(0.1, 0.1, 0.2, 0.2)], ScriptedRng(randoms=[0.0]))
        assert img.shape == (3, trainer.INPUT_SIZE, trainer.INPUT_SIZE)

    def test_no_boxes_skips_flip(self):
        img, out = trainer._augment(_tensor(), [], ScriptedRng(randoms=[0.0, 1.0]))
        assert out == []
        assert img.shape == (3, trainer.INPUT_SIZE, trainer.INPUT_SIZE)


class TestCrop:
    def test_full_crop_keeps_boxes_inside(self):
        # scale 1.0, offset 0 → identity crop
        rng = ScriptedRng(randoms=[1.0, 0.0], uniforms=[1.0, 0.0, 0.0])
        boxes = [_box(0.2, 0.3, 0.1, 0.2)]
        img, out = trainer._augment(_tensor(), boxes, rng)
        assert img.shape == (3, trainer.INPUT_SIZE, trainer.INPUT_SIZE)
        assert out[0]["xywh"] == pytest.approx([0.2, 0.3, 0.1, 0.2], abs=1e-5)

    def test_crop_rescales_boxes_into_the_crop(self):
        # Smallest crop (scale 0.6) at the origin: an object at
        # (0.25, 0.25, 0.1, 0.1) becomes (0.25, 0.25, 0.1, 0.1) / 0.6.
        rng = ScriptedRng(randoms=[1.0, 0.0], uniforms=[0.0, 0.0, 0.0])
        img, out = trainer._augment(
            _tensor(), [_box(0.25, 0.25, 0.1, 0.1)], rng
        )
        assert img.shape == (3, trainer.INPUT_SIZE, trainer.INPUT_SIZE)
        expected = 0.25 / 0.6
        size = 0.1 / 0.6
        assert out[0]["xywh"] == pytest.approx(
            [expected, expected, size, size], abs=1e-5
        )

    def test_crop_can_leave_no_objects(self):
        # Object at the top-left, crop the bottom-right half → the crop
        # is a pure background sample (the "stay quiet" signal).
        rng = ScriptedRng(randoms=[1.0, 0.0], uniforms=[0.0, 1.0, 1.0])
        _img, out = trainer._augment(_tensor(), [_box(0.0, 0.0, 0.1, 0.1)], rng)
        assert out == []

    def test_box_straddling_the_crop_edge_is_clipped(self):
        # Crop the left 60 %: a box running past the edge is clipped to
        # the frame, never negative and never outside 0..1.
        rng = ScriptedRng(randoms=[1.0, 0.0], uniforms=[0.0, 0.0, 0.0])
        _img, out = trainer._augment(_tensor(), [_box(0.4, 0.2, 0.4, 0.2)], rng)
        assert len(out) == 1
        x, y, w, h = out[0]["xywh"]
        assert x == pytest.approx(0.4 / 0.6, abs=1e-5)
        assert y == pytest.approx(0.2 / 0.6, abs=1e-5)
        assert x + w == pytest.approx(1.0, abs=1e-6)  # clipped at the edge
        assert w > 0.0 and h > 0.0

    def test_box_mostly_outside_is_dropped(self):
        # Only a ~1 % sliver of the crop remains → dropped as unusable.
        rng = ScriptedRng(randoms=[1.0, 0.0], uniforms=[0.0, 0.0, 0.0])
        _img, out = trainer._augment(_tensor(), [_box(0.597, 0.2, 0.2, 0.2)], rng)
        assert out == []


class TestDeterminism:
    def test_same_script_same_result(self):
        boxes = [_box(0.1, 0.1, 0.2, 0.2), _box(0.6, 0.6, 0.2, 0.2, "cup")]
        script = dict(randoms=[0.0, 0.0], uniforms=[0.8, 0.3, 0.2])
        first = trainer._augment(_tensor(), list(boxes), ScriptedRng(**script))
        second = trainer._augment(_tensor(), list(boxes), ScriptedRng(**script))
        assert first[1] == second[1]
        assert torch.equal(first[0], second[0])
