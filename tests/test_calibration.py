from __future__ import annotations

import pytest

from vericlause.calibration import recommend_threshold


def test_separable_uses_midpoint_of_the_gap() -> None:
    # numbers from the verified Milestone 1 run
    report = recommend_threshold([1.64, 3.2, 5.98], [-3.5, -6.0, -4.1])
    assert report.separable and report.threshold == pytest.approx(-0.93)
    assert report.margin == pytest.approx(5.14)


def test_overlap_is_precision_first() -> None:
    report = recommend_threshold([0.5, 3.0], [1.0, -2.0])
    assert not report.separable and report.threshold == pytest.approx(1.01)
    assert "overlap" in report.note


def test_requires_both_classes() -> None:
    with pytest.raises(ValueError):
        recommend_threshold([], [-3.0])
    with pytest.raises(ValueError):
        recommend_threshold([2.0], [])
