import math

import pytest

from llmbench.stats import iqr, median, quantile, summarize


def test_five_values_quartiles_are_order_statistics():
    xs = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert median(xs) == 3.0
    assert quantile(xs, 0.25) == 2.0
    assert quantile(xs, 0.75) == 4.0
    assert iqr(xs) == 2.0


def test_even_count_interpolates_like_numpy_default():
    # numpy.percentile([1, 2, 3, 4], [25, 50, 75]) == [1.75, 2.5, 3.25]
    xs = [4, 1, 3, 2]
    assert quantile(xs, 0.25) == pytest.approx(1.75)
    assert median(xs) == pytest.approx(2.5)
    assert quantile(xs, 0.75) == pytest.approx(3.25)
    assert iqr(xs) == pytest.approx(1.5)


def test_three_values_iqr_is_half_the_range():
    assert iqr([10.0, 12.0, 20.0]) == pytest.approx(5.0)


def test_single_value_and_extremes():
    assert median([7]) == 7
    assert iqr([7]) == 0
    assert quantile([1, 9], 0.0) == 1
    assert quantile([1, 9], 1.0) == 9


def test_missing_values_are_ignored():
    assert median([None, 3.0, float("nan"), 1.0, 2.0]) == 2.0


def test_empty_and_invalid():
    assert summarize([]) is None
    assert summarize([None, math.nan]) is None
    with pytest.raises(ValueError):
        quantile([], 0.5)
    with pytest.raises(ValueError):
        quantile([1, 2], 1.5)


def test_summary_fields():
    s = summarize([3, 1, 2, 5, 4])
    assert s is not None
    assert (s.n, s.median, s.q1, s.q3, s.min, s.max) == (5, 3, 2, 4, 1, 5)
    assert s.iqr == 2
    assert s.to_dict()["iqr"] == 2
