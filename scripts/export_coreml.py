"""Convert the trained .pt model to a Core ML model package for iOS.  ** Run on macOS. **

python scripts/export_coreml.py --weights best.pt --gauges configs/gauges.yaml --imgsz 320 --out ThermometerModel.mlpackage

coremltools has no Windows build (saving an mlprogram fails there with "BlobWriter not loaded").
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.stderr.write("coremltools needs macOS (or Linux). Copy best.pt to your Mac and run this there.\n"
                     "coremltools 需要 macOS 或 Linux，請在 Mac 上執行。\n")
    sys.exit(2)

import argparse  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gauge_reader.config import load_gauges  # noqa: E402
from gauge_reader.coreml_meta import build_metadata  # noqa: E402


def main():
    import coremltools as ct
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--gauges", default=str(ROOT / "configs" / "gauges.yaml"))
    ap.add_argument("--imgsz", type=int, default=320, help="must match training imgsz")
    ap.add_argument("--out", default="ThermometerModel.mlpackage")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--fp32", action="store_true", help="keep FP32 weights (default FP16)")
    a = ap.parse_args()

    gauges = load_gauges(a.gauges)
    model = YOLO(a.weights)
    names = [model.names[i] for i in sorted(model.names)]
    if names != list(gauges):
        sys.exit(f"class names in weights {names} do not match gauges config {list(gauges)}")

    # nms=False: Ultralytics' Core ML NMS pipeline only supports detect models; NMS runs in Swift.
    exported = Path(model.export(format="coreml", imgsz=a.imgsz, half=not a.fp32, nms=False))

    ml = ct.models.MLModel(str(exported))
    spec_type = ml.get_spec().WhichOneof("Type")
    if spec_type != "mlProgram":
        sys.exit(f"expected an mlProgram model, got {spec_type}")
    for k, v in build_metadata(gauges, a.version).items():
        ml.user_defined_metadata[k] = v
    ml.author = "gauge-reader"
    ml.short_description = "Dial gauge reader (YOLO pose: box + center, tip, min, max)"
    ml.version = a.version

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    ml.save(str(out))
    print(f"saved {out}")
    print("inputs :", [(i.name, i.type.WhichOneof('Type')) for i in ml.get_spec().description.input])
    print("outputs:", [o.name for o in ml.get_spec().description.output])


if __name__ == "__main__":
    main()
