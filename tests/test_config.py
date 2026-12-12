import json
from pathlib import Path

import pytest

from gauge_reader.config import GaugeSpec, gauges_to_json, load_gauges

ROOT = Path(__file__).resolve().parents[1]


def test_load_default_config():
    g = load_gauges(ROOT / "configs" / "gauges.yaml")
    assert list(g) == ["thermometer_0_100c"]
    assert g["thermometer_0_100c"] == GaugeSpec("thermometer_0_100c", 0.0, 100.0, "°C", "cw")


def test_bad_direction(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("gauges:\n  x: {min_value: 0, max_value: 1, unit: u, direction: up}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_gauges(p)


def test_min_not_below_max(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("gauges:\n  x: {min_value: 5, max_value: 5, unit: u}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_gauges(p)


def test_json_roundtrip():
    g = load_gauges(ROOT / "configs" / "gauges.yaml")
    back = [GaugeSpec(**d) for d in json.loads(gauges_to_json(g))]
    assert back == list(g.values())
