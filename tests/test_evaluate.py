import pytest

from scripts.evaluate import summarize


def test_summarize():
    s = summarize([1.0, 2.0, 3.0, None])
    assert s["median_abs_error"] == pytest.approx(2.0)
    assert s["miss_rate"] == pytest.approx(0.25)
    assert s["n"] == 4


def test_summarize_all_missed():
    s = summarize([None, None])
    assert s["miss_rate"] == 1.0 and s["median_abs_error"] is None
