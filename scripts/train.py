"""Train the YOLO-pose gauge model (CPU).

python scripts/train.py --data data/gauge.yaml --model yolo11n-pose.pt --epochs 40 --imgsz 320 --batch 16 --name gauge
Weights end up in runs/pose/<name>/weights/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _resolved_data(data: str, out_dir: Path) -> str:
    """Ultralytics resolves a relative `path` against its own datasets dir; make it relative to the yaml."""
    p = Path(data).resolve()
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    ds = Path(cfg["path"])
    if not ds.is_absolute():
        cfg["path"] = str((p.parent / ds).resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{p.stem}.resolved.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(out)


def train(data: str, model: str, epochs: int, imgsz: int, batch: int, name: str,
          fraction: float = 1.0, project: str | None = None) -> Path:
    from ultralytics import YOLO

    project = project or str(ROOT / "runs" / "pose")
    yolo = YOLO(model)
    yolo.train(
        data=_resolved_data(data, Path(project)),
        epochs=epochs, imgsz=imgsz, batch=batch, name=name, project=project,
        fraction=fraction, device="cpu", workers=0, exist_ok=True,
        fliplr=0.0, mosaic=1.0, degrees=10.0, perspective=0.0005,
        plots=False, verbose=False,
    )
    wdir = Path(yolo.trainer.save_dir) / "weights"
    best = wdir / "best.pt"
    return best if best.exists() else wdir / "last.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "gauge.yaml"))
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="gauge")
    ap.add_argument("--fraction", type=float, default=1.0)
    a = ap.parse_args()
    print(train(a.data, a.model, a.epochs, a.imgsz, a.batch, a.name, a.fraction))


if __name__ == "__main__":
    main()
