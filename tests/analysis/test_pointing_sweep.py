import numpy as np
import pytest

from satellitic.analysis.pointing_sweep import (
    PointingSweepError, sweep_receiver_pointing,
)


def test_sweep_finds_peak_direction_and_refines_it():
    # One interferer arrives from az=37°, el=24°. A narrow symmetric pattern
    # should be maximised when the FS receive boresight is aligned with it.
    pattern = {"type": "grid", "azimuth_deg": [0, 90, 180, 270],
               "elevation_deg": [-90, 0, 90],
               "gain_dbi": [[-30]*4, [0]*4, [-30]*4]}
    result = sweep_receiver_pointing(
        pattern, [37.0], [24.0], [-100.0],
        azimuth_range_deg=(0, 360), elevation_range_deg=(0, 60),
        azimuth_step_deg=2, elevation_step_deg=2,
        refine_levels=2, refine_factor=5, top_k=2,
    )
    assert abs(result.diagnostics["best_azimuth_deg"] - 37.0) < 1.0
    assert abs(result.diagnostics["best_elevation_deg"] - 24.0) < 1.0
    assert result.diagnostics["candidate_count"] > result.diagnostics["coarse_candidate_count"]


def test_isotropic_pattern_is_orientation_invariant():
    result = sweep_receiver_pointing(
        {"type": "isotropic"}, [10, 190], [20, 40], [-100, -110],
        azimuth_range_deg=(0, 360), elevation_range_deg=(0, 90),
        azimuth_step_deg=90, elevation_step_deg=45, refine_levels=0,
    )
    assert np.allclose(result.coarse_score_dbw, result.coarse_score_dbw[0])


def test_sweep_rejects_empty_valid_population():
    with pytest.raises(PointingSweepError, match="No finite eligible"):
        sweep_receiver_pointing({"type": "isotropic"}, [0], [10], [np.nan])


def test_sweep_uses_linear_power_for_simultaneous_aggregation():
    # Two equal interferers aggregate to +3.0103 dB over either individual.
    result = sweep_receiver_pointing(
        {"type": "isotropic"}, [0, 180], [30, 30], [-100, -100],
        azimuth_range_deg=(0, 360), elevation_range_deg=(0, 60),
        azimuth_step_deg=180, elevation_step_deg=60, refine_levels=0,
    )
    assert np.allclose(result.coarse_score_dbw, -96.98970004336)


def test_time_weighted_objective_uses_timestamps_and_reports_worst_time():
    pattern = {"type": "isotropic"}
    common = dict(
        pattern=pattern,
        incoming_azimuth_deg=[[0.0], [0.0], [0.0]],
        incoming_elevation_deg=[[30.0], [30.0], [30.0]],
        received_power_without_rx_gain_dbw=[[-100.0], [-90.0], [-100.0]],
        azimuth_range_deg=(0.0, 360.0), elevation_range_deg=(0.0, 60.0),
        azimuth_step_deg=180.0, elevation_step_deg=60.0,
        objective_percentile=51.0, refine_levels=0,
    )
    time_weighted = sweep_receiver_pointing(
        **common, timestamps_s=[0.0, 1.0, 100.0], objective_time_basis="time")
    frame_weighted = sweep_receiver_pointing(
        **common, timestamps_s=[0.0, 1.0, 100.0], objective_time_basis="frame")
    assert time_weighted.score_dbw[0] == pytest.approx(-90.0)
    assert frame_weighted.score_dbw[0] == pytest.approx(-100.0)
    assert time_weighted.diagnostics["worst_timestamp_s"] == pytest.approx(1.0)
    assert time_weighted.diagnostics["worst_frame_interference_dbw"] == pytest.approx(-90.0)
    assert time_weighted.diagnostics["temporal_statistics"]["valid_duration_s"] == pytest.approx(100.0)


def test_chunked_memmap_sweep_matches_in_memory_result(tmp_path):
    n_time, n_links = 23, 7
    rng = np.random.default_rng(42)
    arrays = [rng.uniform(0, 360, (n_time, n_links)),
              rng.uniform(-5, 70, (n_time, n_links)),
              rng.uniform(-130, -90, (n_time, n_links))]
    arrays[2][::4, 2] = np.nan
    paths = []
    mapped = []
    for name, array in zip(('az', 'el', 'p'), arrays):
        path = tmp_path / f'{name}.f64'
        array.astype(np.float64).tofile(path)
        paths.append(path)
        mapped.append(np.memmap(path, dtype=np.float64, mode='r', shape=array.shape))
    timestamps = np.cumsum(rng.uniform(0.5, 2.0, n_time))
    kwargs = dict(pattern={'type': 'isotropic'}, azimuth_range_deg=(0, 360),
                  elevation_range_deg=(0, 80), azimuth_step_deg=90,
                  elevation_step_deg=20, objective_percentile=75,
                  refine_levels=1, top_k=2, timestamps_s=timestamps)
    memory = sweep_receiver_pointing(kwargs['pattern'], *arrays, **{k:v for k,v in kwargs.items() if k != 'pattern'}, time_chunk_size=100)
    disk = sweep_receiver_pointing(kwargs['pattern'], *mapped, **{k:v for k,v in kwargs.items() if k != 'pattern'}, time_chunk_size=3)
    assert np.allclose(memory.azimuth_deg, disk.azimuth_deg)
    assert np.allclose(memory.elevation_deg, disk.elevation_deg)
    assert np.allclose(memory.score_dbw, disk.score_dbw)
    assert disk.diagnostics['time_chunk_size'] == 3


def test_vectorized_candidate_scoring_matches_scalar_reference():
    from satellitic.analysis.pointing_sweep import _relative_angles
    from satellitic.analysis.radio import antenna_gain_dbi, db_to_linear, linear_to_db
    from satellitic.analysis.statistics import TemporalStatisticsOperator

    rng = np.random.default_rng(20261217)
    az = rng.uniform(0.0, 360.0, (17, 5))
    el = rng.uniform(-5.0, 75.0, (17, 5))
    power = rng.uniform(-125.0, -85.0, (17, 5))
    power[::5, 2] = np.nan
    timestamps = np.cumsum(rng.uniform(0.2, 3.0, len(az)))
    pattern = {
        'type': 'grid', 'azimuth_deg': [0.0, 90.0, 180.0, 270.0],
        'elevation_deg': [-10.0, 20.0, 50.0, 80.0],
        'gain_dbi': [[-20.0, -10.0, -20.0, -10.0],
                     [-5.0, 0.0, -5.0, 0.0],
                     [0.0, 10.0, 0.0, 10.0],
                     [-10.0, -5.0, -10.0, -5.0]],
    }
    result = sweep_receiver_pointing(
        pattern, az, el, power, azimuth_range_deg=(0.0, 180.0),
        elevation_range_deg=(0.0, 90.0), azimuth_step_deg=90.0,
        elevation_step_deg=45.0, objective_percentile=73.0,
        refine_levels=0, timestamps_s=timestamps, candidate_batch_size=3,
        time_chunk_size=4)
    temporal = TemporalStatisticsOperator((73.0,))
    expected = {}
    for boresight_az in (0.0, 90.0, 180.0):
        for boresight_el in (0.0, 45.0, 90.0):
            raz, rel = _relative_angles(az, el, boresight_az, boresight_el)
            gain = antenna_gain_dbi(pattern, raz, rel)
            valid = np.isfinite(az) & np.isfinite(el) & np.isfinite(power)
            aggregate_w = np.sum(np.where(valid, db_to_linear(power + gain), 0.0), axis=1)
            aggregate_dbw = np.where(aggregate_w > 0.0, linear_to_db(aggregate_w), np.nan)
            expected[(boresight_az, boresight_el)] = temporal.evaluate(
                timestamps, aggregate_dbw).percentiles_time['73.0']
    actual = {(float(a), float(e)): float(v) for a, e, v in zip(
        result.coarse_azimuth_deg, result.coarse_elevation_deg, result.coarse_score_dbw)}
    assert actual.keys() == expected.keys()
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], abs=1e-10)
