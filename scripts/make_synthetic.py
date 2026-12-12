"""Generate a synthetic YOLO-pose dataset of dial thermometers.

python scripts/make_synthetic.py --out datasets/gauge --train 2000 --val 300 --seed 0
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gauge_reader.config import load_gauges  # noqa: E402
from gauge_reader.synth import render_sample, to_yolo_lines  # noqa: E402


def write_split(out: Path, split: str, n: int, seed: int, spec, class_id: int, size: int):
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with open(out / f"values_{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "n_gauges", "values"])
        for i in range(n):
            smp = render_sample(rng, spec, size=size)
            name = f"{split}_{i:05d}"
            cv2.imwrite(str(img_dir / f"{name}.jpg"), smp.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (lbl_dir / f"{name}.txt").write_text("\n".join(to_yolo_lines(smp, class_id)), encoding="utf-8")
            # values ordered left to right, matching infer.read_image output order
            vals = [inst.value for inst in sorted(smp.instances, key=lambda s: s.bbox_xyxy[0])]
            w.writerow([f"{name}.jpg", len(vals), ";".join(f"{v:.4f}" for v in vals)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/gauge")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--gauge", default="thermometer_0_100c")
    ap.add_argument("--gauges", default=str(ROOT / "configs" / "gauges.yaml"))
    a = ap.parse_args()
    gauges = load_gauges(a.gauges)
    spec = gauges[a.gauge]
    class_id = list(gauges).index(a.gauge)
    out = Path(a.out)
    write_split(out, "train", a.train, a.seed, spec, class_id, a.size)
    write_split(out, "val", a.val, a.seed + 1_000_000, spec, class_id, a.size)
    print(f"done: {a.train} train / {a.val} val -> {out}")


if __name__ == "__main__":
    main()
