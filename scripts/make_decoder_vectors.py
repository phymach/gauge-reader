"""Write decoder test vectors for the Swift package from the Python reference decoder.

Each case: raw model output (C x A, row-major), the model input size, the camera image size,
and the expected readings in image coordinates. Letterbox follows Vision's .scaleFit:
scale = min(S/w, S/h), centered, pad not rounded.
"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gauge_reader.config import load_gauges  # noqa: E402
from gauge_reader.coreml_meta import readings_from_raw  # noqa: E402

OUT_DIR = ROOT / "ios" / "GaugeReaderKit" / "Tests" / "GaugeReaderKitTests" / "Resources"


def gauge_anchor(cx, cy, r, tip_deg, score=0.9, vis=(0.9, 0.9, 0.9, 0.9)):
    def pt(deg, rr):
        a = math.radians(deg)
        return cx + rr * math.cos(a), cy + rr * math.sin(a)
    pts = [(cx, cy), pt(tip_deg, r * 0.8), pt(135, r * 0.7), pt(45, r * 0.7)]
    col = [cx, cy, 2 * r, 2 * r, score]
    for (x, y), v in zip(pts, vis):
        col += [x, y, v]
    return col


def raw_from(anchors, n_total=8):
    cols = list(anchors) + [[0, 0, 1, 1, 0.01] + [0] * 12] * (n_total - len(anchors))
    return np.array(cols, np.float32).T[None]  # (1, 17, A)


def case(name, anchors, input_size, image_wh, gauges):
    raw = raw_from(anchors)
    w, h = image_wh
    scale = min(input_size / w, input_size / h)
    pad = ((input_size - w * scale) / 2, (input_size - h * scale) / 2)
    readings = readings_from_raw(raw, scale, pad, gauges)
    return {
        "name": name,
        "input_size": input_size,
        "image_size": [w, h],
        "channels": int(raw.shape[1]),
        "anchors": int(raw.shape[2]),
        "raw": [round(float(v), 5) for v in raw[0].reshape(-1)],
        "expected": [{
            "gauge": r.gauge,
            "value": r.value,
            "reason": r.reason,
            "confidence": r.confidence,
            "bbox_xyxy": list(r.bbox_xyxy),
            "keypoints": [list(k) for k in r.kpts],
        } for r in readings],
    }


def main():
    gauges = load_gauges(ROOT / "configs" / "gauges.yaml")
    cases = [
        case("empty", [], 320, (320, 320), gauges),
        case("single_square", [gauge_anchor(160, 160, 100, 270)], 320, (320, 320), gauges),
        case("two_gauges", [gauge_anchor(240, 160, 60, 337.5, 0.8), gauge_anchor(80, 160, 60, 202.5)],
             320, (320, 320), gauges),
        case("overlap_suppressed", [gauge_anchor(160, 160, 100, 270, 0.9), gauge_anchor(165, 160, 100, 250, 0.7)],
             320, (320, 320), gauges),
        case("low_tip_visibility", [gauge_anchor(160, 160, 100, 270, vis=(0.9, 0.2, 0.9, 0.9))],
             320, (320, 320), gauges),
        case("landscape_1920x1080", [gauge_anchor(200, 150, 50, 300)], 320, (1920, 1080), gauges),
        case("portrait_1080x1920_640", [gauge_anchor(320, 400, 120, 180)], 640, (1080, 1920), gauges),
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "decoder_vectors.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copy(ROOT / "tests" / "vectors" / "reading_vectors.json", OUT_DIR / "reading_vectors.json")
    print(f"wrote {len(cases)} decoder cases -> {OUT_DIR}")


if __name__ == "__main__":
    main()
