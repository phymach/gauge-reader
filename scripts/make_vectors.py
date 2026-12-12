"""Write tests/vectors/reading_vectors.json: shared Python/Swift test cases for compute_reading."""
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gauge_reader.config import GaugeSpec  # noqa: E402
from gauge_reader.reading import compute_reading  # noqa: E402

C = (100.0, 100.0)


def pt(deg, r=50.0, c=C):
    a = math.radians(deg)
    return [c[0] + r * math.cos(a), c[1] + r * math.sin(a)]


def main():
    cw = GaugeSpec("cw", 0.0, 100.0, "°C", "cw")
    ccw = GaugeSpec("ccw", 0.0, 100.0, "°C", "ccw")
    fixed = [
        ("midpoint", 270, 135, 45, cw),
        ("min", 135, 135, 45, cw),
        ("max", 45, 135, 45, cw),
        ("quarter", 202.5, 135, 45, cw),
        ("gap_near_min", 120, 135, 45, cw),
        ("gap_near_max", 60, 135, 45, cw),
        ("wrap_not_jump", 134, 135, 45, cw),
        ("ccw_mid", 270, 45, 135, ccw),
    ]
    cases = []
    for name, t, mn, mx, spec in fixed:
        k = [list(C), pt(t), pt(mn), pt(mx)]
        cases.append({"name": name, "kpts": k, "spec": asdict(spec), "expected": compute_reading(k, spec)})
    rng = np.random.default_rng(0)
    for i in range(5):
        c = rng.uniform(50, 500, 2).tolist()
        mn = float(rng.uniform(110, 160))
        sweep = float(rng.uniform(240, 300))
        t = mn + float(rng.uniform(0, sweep))
        spec = GaugeSpec(f"rand{i}", float(rng.uniform(-50, 0)), float(rng.uniform(10, 500)), "u", "cw")
        k = [c, pt(t, rng.uniform(20, 80), c), pt(mn, 60, c), pt(mn + sweep, 60, c)]
        cases.append({"name": f"random_{i}", "kpts": k, "spec": asdict(spec), "expected": compute_reading(k, spec)})
    out = ROOT / "tests" / "vectors" / "reading_vectors.json"
    out.write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
