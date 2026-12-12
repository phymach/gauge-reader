import json

import numpy as np
import pytest

from gauge_reader.config import load_gauges
from gauge_reader.coreml_meta import build_metadata, decode_raw, letterbox, unletterbox_points
from test_config import ROOT

NC = 1


def _raw(anchors):
    """anchors: list of (cx, cy, w, h, score, kpts[4x3]) -> (1, 17, A)."""
    out = np.zeros((1, 4 + NC + 12, len(anchors)), np.float32)
    for i, (cx, cy, w, h, s, k) in enumerate(anchors):
        out[0, :4, i] = [cx, cy, w, h]
        out[0, 4, i] = s
        out[0, 5:, i] = np.asarray(k, np.float32).reshape(-1)
    return out


K = [[100, 100, 0.9], [100, 50, 0.9], [70, 130, 0.9], [130, 130, 0.9]]


def test_metadata_keys():
    meta = build_metadata(load_gauges(ROOT / "configs" / "gauges.yaml"), "1.0.0")
    assert set(meta) >= {"gauges", "keypoints", "version", "description", "output_layout"}
    assert json.loads(meta["gauges"])[0]["name"] == "thermometer_0_100c"
    assert json.loads(meta["keypoints"]) == ["center", "tip", "min", "max"]
    assert all(isinstance(v, str) for v in meta.values())


def test_decode_raw_single():
    raw = _raw([(10, 10, 4, 4, 0.01, K), (100, 90, 80, 60, 0.9, K), (300, 300, 4, 4, 0.02, K)])
    boxes, scores, classes, kpts = decode_raw(raw, NC, conf_thres=0.25)
    assert boxes.shape == (1, 4) and kpts.shape == (1, 4, 3)
    assert boxes[0].tolist() == pytest.approx([60, 60, 140, 120])
    assert scores[0] == pytest.approx(0.9) and classes[0] == 0
    np.testing.assert_allclose(kpts[0], K, rtol=1e-6)


def test_decode_raw_nms():
    overlap = _raw([(100, 100, 100, 100, 0.9, K), (105, 100, 100, 100, 0.8, K)])
    assert len(decode_raw(overlap, NC, 0.25)[0]) == 1
    apart = _raw([(100, 100, 100, 100, 0.9, K), (400, 100, 100, 100, 0.8, K)])
    assert len(decode_raw(apart, NC, 0.25)[0]) == 2


def test_decode_raw_empty():
    boxes, scores, classes, kpts = decode_raw(_raw([(100, 100, 50, 50, 0.1, K)]), NC, 0.25)
    assert boxes.shape == (0, 4) and scores.shape == (0,) and classes.shape == (0,) and kpts.shape == (0, 4, 3)


def test_letterbox_roundtrip():
    img = np.zeros((1000, 478, 3), np.uint8)
    out, scale, pad = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    p = np.array([[478.0, 1000.0], [0.0, 0.0]])
    p640 = p * scale + np.array(pad)
    np.testing.assert_allclose(unletterbox_points(p640, scale, pad), p, atol=1e-6)


def test_readings_from_raw_maps_back_to_image():
    from gauge_reader.coreml_meta import readings_from_raw

    gauges = load_gauges(ROOT / "configs" / "gauges.yaml")
    raw = _raw([(320, 320, 200, 200, 0.9, [[320, 320, 0.9], [320, 220, 0.9], [250, 390, 0.9], [390, 390, 0.9]])])
    scale, pad = 0.5, (10.0, 0.0)  # 1260x1280 image letterboxed to 640
    r = readings_from_raw(raw, scale, pad, gauges)
    assert len(r) == 1
    np.testing.assert_allclose(r[0].bbox_xyxy, [(220 - 10) / 0.5, 440, (420 - 10) / 0.5, 840], atol=1e-4)
    assert r[0].kpts[0][:2] == pytest.approx(((320 - 10) / 0.5, 640))
    assert r[0].value == pytest.approx(50.0, abs=0.01)


@pytest.mark.slow
def test_raw_decode_matches_ultralytics():
    """Decoding the raw head output (what Core ML returns) agrees with ultralytics' own pipeline."""
    import os

    import cv2
    import torch
    from ultralytics import YOLO

    from gauge_reader.coreml_meta import readings_from_raw
    from gauge_reader.infer import read_image

    model_path = os.environ.get("GAUGE_MODEL", str(ROOT / "runs" / "pose" / "gauge" / "weights" / "best.pt"))
    if not os.path.exists(model_path):
        pytest.skip("no trained model; set GAUGE_MODEL")
    gauges = load_gauges(ROOT / "configs" / "gauges.yaml")
    yolo = YOLO(model_path)
    imgsz = int(yolo.overrides.get("imgsz", 640))  # Core ML is exported at the training size
    net = yolo.model.float().eval()
    imgs = sorted((ROOT / "datasets").glob("gauge*/images/val/*.jpg"))[:5]
    assert imgs
    for p in imgs:
        img = cv2.imread(str(p))
        lb, scale, pad = letterbox(img, imgsz)
        x = torch.from_numpy(lb[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            raw = net(x)[0].numpy()
        mine = readings_from_raw(raw, scale, pad, gauges, conf_thres=0.25)
        ref = read_image(model_path, img, conf_thres=0.25)
        assert len(mine) == len(ref), p.name
        for a, b in zip(mine, ref):
            np.testing.assert_allclose(a.bbox_xyxy, b.bbox_xyxy, atol=1.0)
            if a.value is not None and b.value is not None:
                assert a.value == pytest.approx(b.value, abs=0.01), p.name
