import json
from pathlib import Path

import pytest

from gauge_reader.config import GaugeSpec
from gauge_reader.reading import compute_reading

VEC = Path(__file__).parent / "vectors" / "reading_vectors.json"


def test_vectors_match():
    cases = json.loads(VEC.read_text(encoding="utf-8"))
    assert len(cases) >= 13
    for c in cases:
        got = compute_reading(c["kpts"], GaugeSpec(**c["spec"]))
        assert got == pytest.approx(c["expected"], abs=1e-6), c["name"]
