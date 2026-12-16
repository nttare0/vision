"""Detection pipeline: bytes → detections (+ optional ByteTrack ids)."""

from __future__ import annotations

import io
from collections import Counter

from PIL import Image

from vision_contracts import Detection

from .detector import OnnxDetector
from .tracker import ByteTracker


class DetectionPipeline:
    """Frame bytes in, contract detections out — the worker's ONNX path."""

    def __init__(self, detector: OnnxDetector, tracker: ByteTracker | None = None) -> None:
        self.detector = detector
        self.tracker = tracker

    @property
    def model_name(self) -> str:
        return self.detector.model_name

    def verify(self) -> dict:
        """Eager startup check — see ``OnnxDetector.verify``."""
        return self.detector.verify()

    def detect(self, data: bytes, *, frame_id: str) -> list[Detection]:
        """Decode image bytes, run inference, attach track ids."""
        try:
            image = Image.open(io.BytesIO(data))
        except Exception as exc:  # noqa: BLE001 - any decode failure is a MediaError-class problem
            raise ValueError("media is not a decodable image") from exc
        detections = self.detector.detect(image, frame_id=frame_id)
        if self.tracker is not None:
            detections = self.tracker.update(detections, frame_id=frame_id)
        return detections

    @staticmethod
    def annotate(data: bytes, detections: list[Detection]) -> bytes:
        """Render boxes + labels onto the frame → PNG bytes."""
        from .annotate import annotate as _annotate

        return _annotate(data, detections)

    @staticmethod
    def summarize(detections: list[Detection]) -> str:
        """One-line count summary for the event (deterministic ordering)."""
        if not detections:
            return "no objects detected"
        counts = Counter(d.label for d in detections)
        parts = [f"{label} ×{count}" for label, count in sorted(counts.items())]
        return "detected: " + ", ".join(parts)
