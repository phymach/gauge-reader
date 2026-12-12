"""Model output -> gauge readings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import GaugeSpec, load_gauges
from .reading import KEYPOINT_NAMES, compute_reading

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GAUGES = ROOT / "configs" / "gauges.yaml"
NMS_IOU = 0.45  # shared with coreml_meta.decode_raw and the Swift decoder


@dataclass
class GaugeReading:
    gauge: str
    value: float | None
    unit: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    kpts: list[tuple[float, float, float]]
    reason: str | None = None


def readings_from_arrays(boxes_xyxy: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                         kpts: np.ndarray, gauges: dict[str, GaugeSpec],
                         conf_thres: float = 0.25, kpt_thres: float = 0.5) -> list[GaugeReading]:
    """Turn post-NMS detections into readings, sorted left to right.

    boxes_xyxy (N,4), scores (N,), classes (N,), kpts (N,4,3) as x, y, visibility.
    """
    specs = list(gauges.values())
    out: list[GaugeReading] = []
    for box, score, cls, k in zip(boxes_xyxy, scores, classes, kpts):
        if score < conf_thres:
            continue
        spec = specs[int(cls)]
        vis = k[:, 2]
        low = [KEYPOINT_NAMES[i] for i in range(4) if vis[i] < kpt_thres]
        value = None if low else compute_reading(k[:, :2].tolist(), spec)
        out.append(GaugeReading(
            gauge=spec.name,
            value=value,
            unit=spec.unit,
            confidence=float(min(score, vis.min())),
            bbox_xyxy=tuple(float(v) for v in box),
            kpts=[tuple(float(v) for v in p) for p in k],
            reason=f"low_keypoint_confidence:{low[0]}" if low else None,
        ))
    out.sort(key=lambda r: r.bbox_xyxy[0])
    return out


_MODELS: dict[str, object] = {}


def read_image(model_path: str, image, gauges_path: str | Path = DEFAULT_GAUGES,
               conf_thres: float = 0.25, kpt_thres: float = 0.5) -> list[GaugeReading]:
    """Run the .pt model on an image path or BGR array."""
    from ultralytics import YOLO

    model = _MODELS.get(model_path)
    if model is None:
        model = _MODELS[model_path] = YOLO(model_path)
    res = model.predict(image, device="cpu", verbose=False, conf=min(conf_thres, 0.1), iou=NMS_IOU)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    return readings_from_arrays(
        res.boxes.xyxy.numpy(), res.boxes.conf.numpy(), res.boxes.cls.numpy(),
        res.keypoints.data.numpy(), load_gauges(gauges_path), conf_thres, kpt_thres,
    )
