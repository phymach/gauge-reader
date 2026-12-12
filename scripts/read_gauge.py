"""Read gauges in an image with the trained .pt model.

python scripts/read_gauge.py --model runs/pose/gauge/weights/best.pt --image photo.jpg [--save out.jpg]
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gauge_reader.infer import DEFAULT_GAUGES, read_image  # noqa: E402

COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255)]  # center, tip, min, max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--gauges", default=str(DEFAULT_GAUGES))
    ap.add_argument("--save", help="write an annotated copy of the image here")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read image: {a.image}")
    readings = read_image(a.model, img, a.gauges)
    if not readings:
        print("no gauge found")
    for i, r in enumerate(readings):
        val = f"{r.value:.1f} {r.unit}" if r.value is not None else f"-- ({r.reason})"
        print(f"[{i}] {r.gauge}: {val}  conf={r.confidence:.2f}")
        if a.save:
            x1, y1, x2, y2 = map(int, r.bbox_xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for (x, y, _), col in zip(r.kpts, COLORS):
                cv2.circle(img, (int(x), int(y)), 5, col, -1)
            cv2.putText(img, val, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if a.save:
        cv2.imwrite(a.save, img)


if __name__ == "__main__":
    main()
