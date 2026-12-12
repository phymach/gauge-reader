import pytest

from conftest import C, pt
from gauge_reader.config import GaugeSpec
from gauge_reader.reading import compute_reading

CW = GaugeSpec("t", 0.0, 100.0, "°C", "cw")
CCW = GaugeSpec("t", 0.0, 100.0, "°C", "ccw")


def kp(tip_deg, min_deg=135, max_deg=45, tip_r=50.0):
    return [C, pt(tip_deg, tip_r), pt(min_deg), pt(max_deg)]


def test_midpoint():
    assert compute_reading(kp(270), CW) == pytest.approx(50.0, abs=0.01)


def test_endpoints():
    assert compute_reading(kp(135), CW) == pytest.approx(0.0, abs=0.01)
    assert compute_reading(kp(45), CW) == pytest.approx(100.0, abs=0.01)


def test_quarter():
    assert compute_reading(kp(202.5), CW) == pytest.approx(25.0, abs=0.01)


def test_gap_clamps_near_min():
    assert compute_reading(kp(120), CW) == 0.0


def test_gap_clamps_near_max():
    assert compute_reading(kp(60), CW) == 100.0


def test_wraparound_not_jump():
    assert compute_reading(kp(134), CW) == 0.0


def test_ccw():
    assert compute_reading(kp(270, min_deg=45, max_deg=135), CCW) == pytest.approx(50.0, abs=0.01)


def test_tip_length_irrelevant():
    assert compute_reading(kp(240, tip_r=20), CW) == pytest.approx(compute_reading(kp(240), CW), abs=1e-9)
