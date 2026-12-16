import numpy as np
import pytest

from satellitic.analysis import TemporalStatisticsOperator, TemporalStatisticsError


def test_nonuniform_sampling_distinguishes_frame_and_time_percentages():
    op = TemporalStatisticsOperator([0, 50, 100], max_gap_s=20)
    # Above threshold only during the long final interval's latter half.
    r = op.evaluate([0, 1, 11], [0, 0, 10], threshold=5)
    assert r.frame_percentage == pytest.approx(33.3333333333)
    assert r.time_percentage == pytest.approx(45.4545454545)
    assert r.valid_duration_s == pytest.approx(11.0)
    assert r.percentiles_time['50.0'] == 0.0


def test_gap_is_not_interpolated_or_counted_as_observed_time():
    op = TemporalStatisticsOperator([50], max_gap_s=2)
    r = op.evaluate([0, 1, 20, 21], [0, 10, 10, 0], threshold=5)
    assert r.gap_count == 1
    assert r.gap_duration_s == pytest.approx(19)
    assert r.valid_duration_s == pytest.approx(2)
    assert r.time_percentage == pytest.approx(50)
    assert r.coverage_percentage == pytest.approx(2 / 21 * 100)


def test_crossing_between_samples_is_integrated_linearly():
    op = TemporalStatisticsOperator([50], max_gap_s=10)
    r = op.evaluate([0, 10], [0, 10], threshold=2.5)
    assert r.frame_percentage == 50
    assert r.time_percentage == pytest.approx(75)


def test_time_weighted_inverted_cdf_percentiles_are_reproducible():
    op = TemporalStatisticsOperator([0, 25, 50, 75, 100], max_gap_s=10)
    args = ([0, 1, 10], [0, 10, 10])
    a = op.evaluate(*args)
    b = op.evaluate(*args)
    assert a.percentiles_time == b.percentiles_time
    assert a.percentiles_frame['50.0'] == 10
    assert a.percentiles_time['50.0'] == 10


def test_invalid_timestamps_and_gap_configuration_are_rejected():
    with pytest.raises(TemporalStatisticsError):
        TemporalStatisticsOperator(max_gap_s=0)
    with pytest.raises(TemporalStatisticsError):
        TemporalStatisticsOperator().evaluate([0, 0], [1, 2])


def test_single_frame_has_frame_statistics_but_no_time_statistics():
    r = TemporalStatisticsOperator([50]).evaluate([12], [4], threshold=3)
    assert r.frame_percentage == 100
    assert r.time_percentage is None
    assert r.valid_duration_s == 0
