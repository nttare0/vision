"""ONNX Runtime detector: any exported detection model, selected by layout."""

from __future__ import annotations

import threading
from pathlib import Path

from PIL import Image

from vision_contracts import BoundingBox, Detection

from .decoder import RawDetection, decode_detr, decode_yolo
from .labels import COCO_LABELS
from .preprocess import LetterboxMeta, letterbox, unletterbox_cxcywh

LAYOUTS = ("yolo", "detr")


class OnnxDetector:
    """Run a local ``.onnx`` detection model over a frame.

    ``layout`` selects the output head: ``yolo`` (``[1, 4+nc, N]`` raw
    scores, class-aware NMS applied here) or ``detr`` (set prediction —
    ``scores``/``labels``/``boxes`` outputs, matched by name, no NMS).
    The session loads lazily on first use so importing is cheap.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        layout: str = "yolo",
        labels: list[str] | None = None,
        input_size: int | None = None,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        providers: list[str] | None = None,
        nms_class_agnostic: bool = False,
    ) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be within 0..1")
        self.model_path = path
        self.layout = layout
        self.labels = labels if labels is not None else list(COCO_LABELS)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        # Multi-label heads (independent sigmoids) emit one box per
        # plausible class; class-agnostic NMS keeps the best label per
        # cluster instead of counting duplicates as false positives.
        self.nms_class_agnostic = nms_class_agnostic
        self._providers = providers
        self._session = None
        self._input_name: str | None = None
        self._input_size = input_size
        self._output_names: tuple[str, ...] | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self.model_path.name

    def verify(self) -> dict:
        """Open the model now and check it is usable; return a summary.

        Startup check: the file must exist (``__init__``), the ONNX
        session must load, the input must be a fixed-size image tensor
        (``[1, 3, H, W]``, or square with ``input_size`` passed), and the
        outputs must match the configured layout. Raises with a clear
        message when the model cannot be used, so a bad mount or export
        fails at boot instead of at the first detection job.
        """
        try:
            session = self._ensure_session()
        except Exception as exc:  # noqa: BLE001 - surfaced as a config error
            # drop the half-initialised session so a fixed config can retry
            self._session = None
            raise RuntimeError(
                f"ONNX model {self.model_path} cannot be opened: {exc}"
            ) from exc
        inputs = session.get_inputs()
        if not inputs:
            raise RuntimeError(f"ONNX model {self.model_path.name} has no inputs")
        shape = inputs[0].shape
        if len(shape) != 4:
            raise RuntimeError(
                f"unsupported input shape {shape!r} for {self.model_path.name} "
                "- expected [1, 3, H, W]"
            )
        if self._input_size is None:  # pragma: no cover - guarded above
            raise RuntimeError(
                f"model input size is dynamic for {self.model_path.name}"
                " - pass input_size explicitly"
            )
        outputs = session.get_outputs()
        if not outputs:
            raise RuntimeError(f"ONNX model {self.model_path.name} has no outputs")
        if self.layout == "detr":
            # validates the named outputs the decoder needs
            self._pick_detr_outputs(session)
        return {
            "model": str(self.model_path),
            "layout": self.layout,
            "input_size": int(self._input_size),
            "input_shape": [int(d) if isinstance(d, int) else str(d) for d in shape],
            "outputs": [o.name for o in outputs],
        }

    def _ensure_session(self):
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.log_severity_level = 3  # warnings+ only
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=self._providers or ["CPUExecutionProvider"],
                )
                inp = self._session.get_inputs()[0]
                self._input_name = inp.name
                if self._input_size is None:
                    shape = inp.shape  # e.g. [1, 3, 320, 320]
                    if len(shape) == 4 and isinstance(shape[2], int):
                        self._input_size = int(shape[2])
                    else:
                        raise ValueError(
                            "model input size is dynamic — pass input_size explicitly"
                        )
                self._output_names = tuple(
                    o.name for o in self._session.get_outputs()
                )
        return self._session

    def _pick_detr_outputs(self, session) -> tuple[str, str, str]:
        """Map session outputs to (scores, labels, boxes) by name/shape."""
        infos = {o.name: o for o in session.get_outputs()}
        names = list(infos)

        def find(*hints: str) -> str | None:
            for hint in hints:
                for n in names:
                    if hint in n.lower():
                        return n
            return None

        scores = find("score", "logit")
        labels = find("label")
        boxes = find("box")
        missing = [
            what
            for what, got in (("scores", scores), ("labels", labels), ("boxes", boxes))
            if got is None
        ]
        if missing:
            raise ValueError(
                f"cannot identify DETR outputs {missing} among {names}"
            )
        return scores, labels, boxes  # type: ignore[return-value]

    def detect(self, image: Image.Image, *, frame_id: str) -> list[Detection]:
        """Run detection on one frame → contract detections (frame space)."""
        session = self._ensure_session()
        assert (
            self._input_name is not None
            and self._input_size is not None
            and self._output_size_ok()
        )
        tensor, meta = letterbox(image.convert("RGB"), self._input_size)
        if self.layout == "yolo":
            (prediction,) = session.run(None, {self._input_name: tensor})
            # YOLO exports sometimes emit the batch dim; decode handles both.
            raw = decode_yolo(
                prediction,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                class_names=self.labels,
                input_size=self._input_size,
                class_agnostic_nms=self.nms_class_agnostic,
            )
        else:
            scores_n, labels_n, boxes_n = self._pick_detr_outputs(session)
            scores, labels, boxes = session.run(
                [scores_n, labels_n, boxes_n], {self._input_name: tensor}
            )
            raw = decode_detr(
                scores, labels, boxes, conf_threshold=self.conf_threshold
            )
        return [self._to_detection(r, frame_id, meta) for r in raw]

    def _output_size_ok(self) -> bool:
        return self._input_size is not None

    def _to_detection(
        self, raw: RawDetection, frame_id: str, meta: LetterboxMeta
    ) -> Detection:
        x, y, w, h = unletterbox_cxcywh(raw.cx, raw.cy, raw.width, raw.height, meta)
        if not 0 <= raw.label_index < len(self.labels):
            label = f"class_{raw.label_index}"
        else:
            label = self.labels[raw.label_index]
        return Detection(
            frame_id=frame_id,
            label=label,
            confidence=min(max(raw.confidence, 0.0), 1.0),
            bbox=BoundingBox(x=x, y=y, width=w, height=h),
        )
