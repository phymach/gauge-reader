import numpy as np
import pytest

from conftest import pt
from gauge_reader.config import GaugeSpec
from gauge_reader.infer import readings_from_arrays

GAUGES = {"thermometer_0_100c": GaugeSpec("thermometer_0_100c", 0.0, 100.0, "°C", "cw")}


def _det(cx, tip_deg, vis=(0.9, 0.9, 0.9, 0.9)):
    c = (cx, 100.0)
    pts = [c, pt(tip_deg, c=c), pt(135, c=c), pt(45, c=c)]
    k = np.array([[x, y, v] for (x, y), v in zip(pts, vis)], np.float32)
    box = np.array([cx - 60, 40, cx + 60, 160], np.float32)
    return box, k


def _arrays(dets, scores):
    boxes = np.array([d[0] for d in dets], np.float32).reshape(-1, 4)
    kpts = np.array([d[1] for d in dets], np.float32).reshape(-1, 4, 3)
    return boxes, np.array(scores, np.float32), np.zeros(len(dets), np.int64), kpts


def test_empty():
    assert readings_from_arrays(*_arrays([], []), GAUGES) == []


def test_low_score_dropped():
    assert readings_from_arrays(*_arrays([_det(100, 270)], [0.1]), GAUGES) == []


def test_low_tip_visibility():
    r = readings_from_arrays(*_arrays([_det(100, 270, vis=(0.9, 0.2, 0.9, 0.9))], [0.9]), GAUGES)
    assert len(r) == 1 and r[0].value is None and r[0].reason == "low_keypoint_confidence:tip"


def test_two_gauges():
    # right gauge listed first in the arrays; output must be left-to-right
    r = readings_from_arrays(*_arrays([_det(400, 337.5), _det(100, 202.5)], [0.8, 0.9]), GAUGES)
    assert [g.value for g in r] == [pytest.approx(25.0, abs=0.01), pytest.approx(75.0, abs=0.01)]
    assert r[0].unit == "°C" and r[0].gauge == "thermometer_0_100c"


def test_confidence_is_min_of_score_and_visibility():
    r = readings_from_arrays(*_arrays([_det(100, 270, vis=(0.9, 0.7, 0.95, 0.9))], [0.8]), GAUGES)
    assert r[0].confidence == pytest.approx(0.7)


def test_nms_iou_same_on_every_path():
    """Python eval (ultralytics predict), the Core ML reference decoder and Swift must share one IoU threshold."""
    import inspect
    import re
    from pathlib import Path

    from gauge_reader import coreml_meta, infer

    assert infer.NMS_IOU == 0.45
    assert inspect.signature(coreml_meta.decode_raw).parameters["iou_thres"].default == infer.NMS_IOU
    assert inspect.signature(coreml_meta.readings_from_raw).parameters["iou_thres"].default == infer.NMS_IOU
    assert "iou=NMS_IOU" in inspect.getsource(infer.read_image)
    swift = (Path(__file__).resolve().parents[1] / "ios/GaugeReaderKit/Sources/GaugeReaderKit/Decoder.swift").read_text(encoding="utf-8")
    assert re.search(r"iouThreshold: Float = 0\.45", swift)
