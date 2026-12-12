"""Evaluate reading accuracy on a synthetic split.

python scripts/evaluate.py --model runs/pose/gauge/weights/best.pt --data datasets/gauge --split val
Reading error is measured on single-gauge images; 0- and 2-gauge images only check the gauge count.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def summarize(errors: list[float | None]) -> dict:
    n = len(errors)
    got = np.array([e for e in errors if e is not None], float)
    return {
        "n": n,
        "median_abs_error": float(np.median(got)) if len(got) else None,
        "p90_abs_error": float(np.percentile(got, 90)) if len(got) else None,
        "max_abs_error": float(got.max()) if len(got) else None,
        "miss_rate": (n - len(got)) / n if n else 0.0,
    }


def main():
    from gauge_reader.infer import read_image

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="datasets/gauge")
    ap.add_argument("--split", default="val")
    ap.add_argument("--name", default="gauge")
    a = ap.parse_args()
    data = Path(a.data)
    errors: list[float | None] = []
    count_ok = count_total = 0
    worst: list[tuple[float, str]] = []
    with open(data / f"values_{a.split}.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n = int(row["n_gauges"])
            truth = [float(v) for v in row["values"].split(";") if v]
            readings = read_image(a.model, str(data / "images" / a.split / row["filename"]))
            if n != 1:
                count_total += 1
                count_ok += len(readings) == n
                continue
            vals = [r.value for r in readings if r.value is not None]
            if len(readings) != 1 or not vals:
                errors.append(None)
                worst.append((float("inf"), row["filename"]))
            else:
                e = abs(vals[0] - truth[0])
                errors.append(e)
                worst.append((e, row["filename"]))
    s = summarize(errors)
    s["multi_or_empty_count_accuracy"] = count_ok / count_total if count_total else None
    s["worst"] = [w[1] for w in sorted(worst, reverse=True)[:10]]
    print(json.dumps(s, indent=1))
    out = ROOT / "runs" / "eval" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
