"""Check the .mlpackage against the .pt model on the same images.  ** Run on macOS. **

python scripts/verify_coreml.py --mlpackage ThermometerModel.mlpackage --weights best.pt \
    --images tests/assets/reference_thermometer.png datasets/gauge/images/val/val_0000*.jpg
Passes when every reading differs by <= 0.5 between Core ML and PyTorch.
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.stderr.write("Core ML prediction needs macOS. Run this on your Mac.\n"
                     "Core ML 推論需要 macOS，請在 Mac 上執行。\n")
    sys.exit(2)

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gauge_reader.config import GaugeSpec  # noqa: E402
from gauge_reader.coreml_meta import letterbox, readings_from_raw  # noqa: E402
from gauge_reader.infer import read_image  # noqa: E402


def main():
    import coremltools as ct
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--mlpackage", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--tolerance", type=float, default=0.5)
    a = ap.parse_args()

    ml = ct.models.MLModel(a.mlpackage)
    meta = dict(ml.user_defined_metadata)
    print("metadata:", json.dumps(meta, indent=1, ensure_ascii=False))
    gauges = {d["name"]: GaugeSpec(**d) for d in json.loads(meta["gauges"])}
    spec = ml.get_spec()
    in_name = spec.description.input[0].name
    out_name = spec.description.output[0].name
    size = spec.description.input[0].type.imageType.width

    failures = 0
    for path in a.images:
        img = cv2.imread(path)
        if img is None:
            print(f"skip (unreadable): {path}")
            continue
        lb, scale, pad = letterbox(img, size)
        raw = ml.predict({in_name: Image.fromarray(lb[..., ::-1])})[out_name]
        mine = readings_from_raw(raw, scale, pad, gauges)
        ref = read_image(a.weights, img)
        cm = [r.value for r in mine]
        pt = [r.value for r in ref]
        ok = len(cm) == len(pt) and all(
            (x is None and y is None) or (x is not None and y is not None and abs(x - y) <= a.tolerance)
            for x, y in zip(cm, pt))
        failures += not ok
        fmt = lambda vs: [None if v is None else round(v, 2) for v in vs]  # noqa: E731
        print(f"{'OK  ' if ok else 'FAIL'} {Path(path).name}: coreml={fmt(cm)} pytorch={fmt(pt)}")
    print("PASS" if failures == 0 else f"{failures} image(s) differ")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
