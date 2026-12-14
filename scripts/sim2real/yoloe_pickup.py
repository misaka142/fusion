"""One-class YOLOE-11 segmentation for stationary pickup acquisition only."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .generator_numpy_runtime import TensorRT85EngineWrapper


class CartonMasks:
    """Use a frozen 'shipping box' export. No PyTorch or text encoder on the G1."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".engine":
            engine = TensorRT85EngineWrapper(path)
            name, = engine.input_names
            shape = engine.host_Bufs[name].shape
            self._run = lambda x: list(engine.run({name: x}).values())
        elif path.suffix == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            inp, = session.get_inputs()
            shape = inp.shape
            self._run = lambda x: session.run(None, {inp.name: x})
        else:
            raise ValueError("Expected a frozen YOLOE .onnx or raw TensorRT .engine")
        if (len(shape) != 4 or tuple(shape[:2]) != (1, 3) or shape[2] != shape[3]
                or not isinstance(shape[-1], int) or shape[-1] <= 0):
            raise ValueError("Expected static square YOLOE input [1, 3, S, S]")
        self.size = shape[-1]
        self(np.zeros((240, 424, 3), dtype=np.uint8))  # Validate and warm up before takeover.

    def __call__(self, rgb: np.ndarray) -> list[np.ndarray]:
        h, w = rgb.shape[:2]
        scale = self.size / max(h, w)
        nw, nh = round(w * scale), round(h * scale)
        x, y = (self.size - nw) // 2, (self.size - nh) // 2
        square = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        square[y:y + nh, x:x + nw] = cv2.resize(rgb, (nw, nh))
        tensor = np.ascontiguousarray(square.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        pred, proto = sorted(self._run(tensor), key=lambda out: out.ndim)
        if (pred.shape[:2] != (1, 37) or pred.ndim != 3 or proto.shape[:2] != (1, 32)
                or proto.ndim != 4 or not np.isfinite(pred).all() or not np.isfinite(proto).all()):
            raise ValueError("Expected finite one-class YOLOE-11 segmentation outputs with nms=False")
        rows = pred[0].T.astype(np.float32)
        threshold = 0.25
        rows = rows[rows[:, 4] > threshold]
        if not len(rows):
            return []
        boxes = rows[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] * 0.5
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), threshold, 0.5)
        planes = proto[0].astype(np.float32, copy=False)
        masks = []
        for i in np.asarray(keep).reshape(-1):
            left, top, bw, bh = boxes[i]
            plane = np.einsum("i,ihw->hw", rows[i, 5:], planes)
            # Undo letterboxing before thresholding logits on the native depth grid.
            logits = cv2.resize(plane, (self.size, self.size))[y:y + nh, x:x + nw]
            logits = cv2.resize(logits, (w, h))
            x1, x2 = np.clip(np.rint((np.array([left, left + bw]) - x) * w / nw), 0, w).astype(int)
            y1, y2 = np.clip(np.rint((np.array([top, top + bh]) - y) * h / nh), 0, h).astype(int)
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = logits[y1:y2, x1:x2] > 0
            masks.append(mask)
        return masks
