"""labelled-v2 builder: determinism, exact GT, splits, conditions (V-17).

The set exists so no production claim rests on the five-image smoke
set — these tests pin the properties the evaluation relies on.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_labelled_set_v2 as builder  # noqa: E402


class TestRenderImage:
    def test_deterministic_across_calls(self):
        a_img, a_boxes = builder.render_image(3, "night")
        b_img, b_boxes = builder.render_image(3, "night")
        assert a_img.size == (builder.CANVAS, builder.CANVAS)
        assert list(a_img.getdata()) == list(b_img.getdata())
        assert a_boxes == b_boxes

    def test_every_scene_condition_has_valid_boxes(self):
        labels = set(builder.CLASSES)
        for scene in range(builder.N_SCENES):
            for condition in builder.CONDITIONS:
                _, boxes = builder.render_image(scene, condition)
                assert boxes, f"{scene}/{condition} produced no boxes"
                for box in boxes:
                    assert box["label"] in labels
                    x, y, w, h = box["xywh"]
                    assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
                    assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                    # 1e-5 tolerance: boxes are rounded to 6 decimals
                    assert x + w <= 1.0 + 1e-5 and y + h <= 1.0 + 1e-5

    def test_conditions_share_layouts_for_pairing(self):
        # day/night/blur/occlusion are transforms of ONE layout
        _, day = builder.render_image(5, "day")
        for cond in ("night", "blur", "occlusion"):
            _, other = builder.render_image(5, cond)
            assert other == day, f"{cond} layout diverged from day"

    def test_night_is_visibly_darker_than_day(self):
        import numpy as np

        day, _ = builder.render_image(2, "day")
        night, _ = builder.render_image(2, "night")
        assert np.asarray(night).mean() < np.asarray(day).mean() * 0.6

    def test_crowd_condition_has_many_objects(self):
        counts = [
            len(builder.render_image(s, "crowd")[1])
            for s in range(builder.N_SCENES)
        ]
        assert min(counts) >= 5


class TestSplits:
    def test_train_and_eval_scenes_are_disjoint_and_complete(self):
        train = set(builder.TRAIN_SCENES)
        eval_ = set(builder.EVAL_SCENES)
        assert train and eval_
        assert not train & eval_
        assert train | eval_ == set(range(builder.N_SCENES))

    def test_sequences_have_track_ids(self):
        for name in builder.SEQUENCE_NAMES:
            frames = builder._render_sequence(name)
            assert len(frames) >= 4
            for _, boxes in frames:
                assert boxes and all("track" in b for b in boxes)


class TestCheckMode:
    def test_annotations_stable_json(self, tmp_path, monkeypatch):
        # building twice yields byte-identical annotations (seeded)
        import json

        first = json.dumps(
            {
                "images": [
                    {
                        "id": f"s{s}_{c}",
                        "boxes": builder.render_image(s, c)[1],
                    }
                    for s in (0, 1)
                    for c in builder.CONDITIONS
                ]
            },
            sort_keys=True,
        )
        second = json.dumps(
            {
                "images": [
                    {
                        "id": f"s{s}_{c}",
                        "boxes": builder.render_image(s, c)[1],
                    }
                    for s in (0, 1)
                    for c in builder.CONDITIONS
                ]
            },
            sort_keys=True,
        )
        assert first == second
