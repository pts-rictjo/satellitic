import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from satellitic.analysis.frames import (
    FrameAdapterError, TrajectoryFrameAdapter,
)


def _source(mode='ssb_icrf', *, position='m', velocity='m/s', time='s'):
    frame = {
        'origin_particle_index': -1,
        'origin_particle_name': 'solar_system_barycenter' if mode == 'ssb_icrf' else 'inertial_origin',
        'origin_position_m': [0.0, 0.0, 0.0],
        'origin_velocity_m_s': [0.0, 0.0, 0.0],
        'axes': 'inertial_cartesian',
    }
    return SimpleNamespace(
        metadata={'coordinate_frame': frame, 'position_unit': position,
                  'velocity_unit': velocity, 'time_unit': time,
                  'epoch_jd': 2460000.5, 'epoch_time_scale': 'TDB'},
        ledger={'coordinate_frame': frame, 'units': {'position': position,
                 'velocity': velocity, 'time': time},
                'run_parameters': {'coordinate_frame': mode,
                                   'epoch_tdb_jd': 2460000.5,
                                   'epoch_time_scale': 'TDB'}},
    )


def test_ssb_frame_and_body_relative_state():
    adapter = TrajectoryFrameAdapter(_source())
    p = np.array([[[10., 0, 0], [13., 4, 0]], [[20., 0, 0], [25., 0, 0]]])
    v = p * 0.1
    rp, rv = adapter.body_centred_inertial(p, v, np.array([2, 9]), 2)
    np.testing.assert_allclose(rp[:, 0], 0)
    np.testing.assert_allclose(rp[:, 1], [[3, 4, 0], [5, 0, 0]])
    np.testing.assert_allclose(rv[:, 0], 0)


def test_unknown_frame_warns_and_fails_closed():
    src = _source('unlisted')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        adapter = TrajectoryFrameAdapter(src)
    assert caught and 'Unrecognized trajectory coordinate frame' in str(caught[0].message)
    with pytest.raises(FrameAdapterError, match='unrecognized'):
        adapter.body_centred_inertial(np.zeros((1, 1, 3)), None, [0], 0)
    with pytest.raises(FrameAdapterError):
        TrajectoryFrameAdapter(src, unknown_frame='error')


def test_units_are_not_silently_converted():
    with pytest.raises(FrameAdapterError, match='position unit'):
        TrajectoryFrameAdapter(_source(position='km'))


def test_metadata_ledger_frame_mismatch_rejected():
    src = _source()
    src.ledger['coordinate_frame'] = dict(src.ledger['coordinate_frame'], axes='rotating')
    with pytest.raises(FrameAdapterError, match='disagree'):
        TrajectoryFrameAdapter(src)


def test_body_fixed_requires_explicit_orientation():
    adapter = TrajectoryFrameAdapter(_source())
    with pytest.raises(FrameAdapterError, match='Orientation model is missing'):
        adapter.body_fixed(np.zeros((1, 1, 3)), [0.0], orientation={})
    out = adapter.body_fixed(
        np.array([[[1., 0., 0.]]]), [0.0],
        orientation={'spin_axis_inertial': [0, 0, 1],
                     'prime_meridian_reference_inertial': [1, 0, 0],
                     'angular_rate_rad_s': 0.0,
                     'prime_meridian_angle_rad': 0.0,
                     'reference_epoch_jd': 2460000.5,
                     'reference_epoch_time_scale': 'TDB'},
    )
    np.testing.assert_allclose(out, [[[1., 0., 0.]]])


def test_body_fixed_requires_absolute_epoch_and_matching_time_scale():
    src = _source()
    src.metadata.pop('epoch_jd')
    src.metadata.pop('epoch_time_scale')
    src.ledger['run_parameters'].pop('epoch_tdb_jd')
    src.ledger['run_parameters'].pop('epoch_time_scale')
    adapter = TrajectoryFrameAdapter(src)
    orientation = {'spin_axis_inertial': [0, 0, 1],
                   'prime_meridian_reference_inertial': [1, 0, 0],
                   'angular_rate_rad_s': 0.0,
                   'prime_meridian_angle_rad': 0.0, 'reference_epoch_jd': 2460000.5,
                   'reference_epoch_time_scale': 'TDB'}
    with pytest.raises(FrameAdapterError, match='no absolute epoch'):
        adapter.body_fixed(np.zeros((1, 1, 3)), [0.0], orientation=orientation)


def test_body_fixed_rejects_mismatched_epoch_scale():
    adapter = TrajectoryFrameAdapter(_source())
    orientation = {'spin_axis_inertial': [0, 0, 1],
                   'prime_meridian_reference_inertial': [1, 0, 0],
                   'angular_rate_rad_s': 0.0,
                   'prime_meridian_angle_rad': 0.0, 'reference_epoch_jd': 2460000.5,
                   'reference_epoch_time_scale': 'UTC'}
    with pytest.raises(FrameAdapterError, match='different time scales'):
        adapter.body_fixed(np.zeros((1, 1, 3)), [0.0], orientation=orientation)


def test_body_fixed_uses_explicit_prime_meridian_reference():
    adapter = TrajectoryFrameAdapter(_source())
    orientation = {'spin_axis_inertial': [0, 0, 1],
                   'prime_meridian_reference_inertial': [1, 0, 0],
                   'angular_rate_rad_s': 0.0,
                   'prime_meridian_angle_rad': np.pi / 2,
                   'reference_epoch_jd': 2460000.5,
                   'reference_epoch_time_scale': 'TDB'}
    out = adapter.body_fixed(np.array([[[0., 1., 0.]]]), [0.0], orientation=orientation)
    np.testing.assert_allclose(out, [[[1., 0., 0.]]], atol=1e-12)
