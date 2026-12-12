"""Core ML metadata and the reference decoder for the exported model's raw output.

The exported model (nms=False) outputs (1, 4 + nc + 12, A):
rows 0-3 box cx, cy, w, h in input pixels (640), rows 4..4+nc class scores (0-1),
then for each keypoint x, y (input pixels) and visibility (0-1).
The Swift decoder in ios/GaugeReaderKit mirrors decode_raw.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .config import GaugeSpec, gauges_to_json
from .infer import NMS_IOU
from .reading import KEYPOINT_NAMES

OUTPUT_LAYOUT = ("[1, 4+nc+12, A]: cx,cy,w,h (640px), class scores, "
                 "then per-keypoint x,y,vis (center, tip, min, max)")


def build_metadata(gauges: dict[str, GaugeSpec], model_version: str) -> dict[str, str]:
    return {
        "gauges": gauges_to_json(gauges),
        "keypoints": json.dumps(KEYPOINT_NAMES),
        "version": model_version,
        "description": "Dial gauge reader: YOLO-pose box + 4 keypoints; reading by angle interpolation.",
        "output_layout": OUTPUT_LAYOUT,
    }


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def decode_raw(output: np.ndarray, nc: int, conf_thres: float, iou_thres: float = NMS_IOU):
    """Raw (1, C, A) -> (boxes_xyxy (N,4), scores (N,), classes (N,), kpts (N,4,3)), class-aware greedy NMS."""
    p = np.asarray(output, np.float32)[0].T  # (A, C)
    cls_scores = p[:, 4:4 + nc]
    classes = cls_scores.argmax(1)
    scores = cls_scores.max(1)
    keep = scores >= conf_thres
    p, classes, scores = p[keep], classes[keep], scores[keep]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    kpts = p[:, 4 + nc:].reshape(-1, 4, 3)

    order = np.argsort(-scores, kind="stable")
    selected: list[int] = []
    while len(order):
        i = order[0]
        selected.append(int(i))
        rest = order[1:]
        same = classes[rest] == classes[i]
        suppress = same & (_iou(boxes[i], boxes[rest]) > iou_thres)
        order = rest[~suppress]
    idx = np.array(selected, int)
    return (boxes[idx].reshape(-1, 4), scores[idx].reshape(-1), classes[idx].reshape(-1),
            kpts[idx].reshape(-1, 4, 3))


def letterbox(image_bgr: np.ndarray, size: int = 640):
    """Resize keeping aspect ratio and pad (centered, gray 114) to size x size.

    Returns (image, scale, (pad_x, pad_y)); input point p maps to p * scale + pad.
    """
    h, w = image_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (size - nw) / 2, (size - nh) / 2
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = int(round(pad_y - 0.1)), int(round(pad_x - 0.1))
    out[top:top + nh, left:left + nw] = resized
    return out, scale, (float(left), float(top))


def unletterbox_points(pts: np.ndarray, scale: float, pad: tuple[float, float]) -> np.ndarray:
    return (np.asarray(pts, float) - np.asarray(pad)) / scale


def readings_from_raw(output: np.ndarray, scale: float, pad: tuple[float, float],
                      gauges: dict[str, GaugeSpec], conf_thres: float = 0.25,
                      kpt_thres: float = 0.5, iou_thres: float = NMS_IOU):
    """Raw letterboxed model output -> GaugeReading list in original image coordinates."""
    from .infer import readings_from_arrays

    boxes, scores, classes, kpts = decode_raw(output, len(gauges), conf_thres, iou_thres)
    if len(boxes):
        boxes = unletterbox_points(boxes.reshape(-1, 2), scale, pad).reshape(-1, 4)
        kpts = kpts.astype(float).copy()
        kpts[..., :2] = unletterbox_points(kpts[..., :2].reshape(-1, 2), scale, pad).reshape(-1, 4, 2)
    return readings_from_arrays(boxes, scores, classes, kpts, gauges, conf_thres, kpt_thres)
