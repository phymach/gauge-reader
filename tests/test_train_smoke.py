from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_one_epoch(tmp_path):
    from scripts.train import train

    smoke = ROOT / "datasets" / "gauge_smoke"
    if not smoke.exists():
        pytest.skip("run: python scripts/make_synthetic.py --out datasets/gauge_smoke --train 20 --val 5")
    cfg = yaml.safe_load((ROOT / "data" / "gauge.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(smoke)
    data = tmp_path / "smoke.yaml"
    data.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    best = train(str(data), "yolo11n-pose.pt", epochs=1, imgsz=320, batch=4, name="pytest_smoke",
                 project=str(tmp_path / "runs"))
    assert best.exists() and best.name in ("best.pt", "last.pt")
