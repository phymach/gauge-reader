import numpy as np

from gauge_reader.config import GaugeSpec
from gauge_reader.reading import compute_reading
from gauge_reader.synth import render_sample, to_yolo_lines

SPEC = GaugeSpec("thermometer_0_100c", 0.0, 100.0, "°C", "cw")


def _instances(n_seeds=50, **kw):
    for s in range(n_seeds):
        smp = render_sample(np.random.default_rng(s), SPEC, **kw)
        for inst in smp.instances:
            yield s, smp, inst


def test_reading_from_labels_matches_value():
    # Perspective bends angles a little, so keypoint geometry cannot reproduce the
    # true value exactly: each sample within 1.0, median within 0.3 (of 100).
    errs = []
    for s, _, inst in _instances(n_gauges=1):
        if any(v == 0 for _, _, v in inst.kpts):
            continue
        got = compute_reading([(x, y) for x, y, _ in inst.kpts], SPEC)
        assert abs(got - inst.value) < 1.0, (s, got, inst.value)
        errs.append(abs(got - inst.value))
    assert len(errs) >= 40
    assert float(np.median(errs)) < 0.3


def test_keypoints_inside_bbox():
    for s, _, inst in _instances():
        x1, y1, x2, y2 = inst.bbox_xyxy
        for x, y, v in inst.kpts:
            if v > 0:
                assert x1 - 2 <= x <= x2 + 2 and y1 - 2 <= y <= y2 + 2, s


def test_yolo_line_format():
    for s, smp, _ in _instances(10, n_gauges=2):
        lines = to_yolo_lines(smp, class_id=0)
        assert len(lines) == len(smp.instances) == 2
        for line in lines:
            f = line.split()
            assert len(f) == 17 and f[0] == "0"
            vals = [float(v) for i, v in enumerate(f[1:]) if i < 4 or (i - 4) % 3 != 2]
            assert all(0.0 <= v <= 1.0 for v in vals), (s, line)


def test_gauge_count_distribution():
    counts = [len(render_sample(np.random.default_rng(s), SPEC).instances) for s in range(200)]
    assert set(counts) <= {0, 1, 2}
    assert 0 in counts and 2 in counts and counts.count(1) > 120


def test_image_shape():
    smp = render_sample(np.random.default_rng(3), SPEC, size=640)
    assert smp.image.shape == (640, 640, 3) and smp.image.dtype == np.uint8


def test_deterministic():
    a = render_sample(np.random.default_rng(7), SPEC)
    b = render_sample(np.random.default_rng(7), SPEC)
    assert np.array_equal(a.image, b.image)
