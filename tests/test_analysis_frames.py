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


def test_iau_provider_uses_celestial_to_terrestrial_matrices(monkeypatch):
    import sys
    from types import SimpleNamespace
    from satellitic.analysis.earth_orientation import Iau2006EarthOrientationProvider

    angle = np.pi / 2
    rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    calls = {}

    def c2t06a(tt1, tt2, ut11, ut12, xp, yp):
        calls.update(tt1=tt1.copy(), tt2=tt2.copy(), ut11=ut11.copy(),
                     ut12=ut12.copy(), xp=xp.copy(), yp=yp.copy())
        return np.broadcast_to(rot, (len(tt1), 3, 3)).copy()

    monkeypatch.setitem(sys.modules, 'erfa', SimpleNamespace(c2t06a=c2t06a))
    provider = Iau2006EarthOrientationProvider(
        epoch_tdb_jd=2460000.5, epoch_tt_jd=2460000.5003725,
        epoch_ut1_jd=2460000.49995, xp_arcsec=0.1, yp_arcsec=-0.2,
    )
    vectors = np.array([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]])
    out = provider.inertial_to_itrf(vectors, np.array([0.0, 1000.0]))
    np.testing.assert_allclose(out[0, 0], [0.0, -1.0, 0.0])
    np.testing.assert_allclose(out[1, 0], [1.0, 0.0, 0.0])
    assert calls['tt2'][1] - calls['tt2'][0] == pytest.approx(1000.0 / 86400.0)
    assert calls['xp'][0] == pytest.approx(np.deg2rad(0.1 / 3600.0))


def test_iau_provider_accepts_frame_specific_time_and_eop_arrays(monkeypatch):
    import sys
    from types import SimpleNamespace
    from satellitic.analysis.earth_orientation import Iau2006EarthOrientationProvider
    captured = {}
    def c2t06a(tt1, tt2, ut11, ut12, xp, yp):
        captured["tt"] = tt1 + tt2
        captured["ut1"] = ut11 + ut12
        captured["xp"] = xp
        captured["yp"] = yp
        return np.broadcast_to(np.eye(3), (len(tt1), 3, 3)).copy()
    monkeypatch.setitem(sys.modules, "erfa", SimpleNamespace(c2t06a=c2t06a))
    provider = Iau2006EarthOrientationProvider(
        epoch_tdb_jd=2460000.5, epoch_tt_jd=2460000.50037,
        epoch_ut1_jd=2460000.49995,
        frame_tt_jd=[2460000.50037, 2460000.512],
        frame_ut1_jd=[2460000.49995, 2460000.51158],
        xp_arcsec=[0.1, 0.11], yp_arcsec=[-0.2, -0.21],
    )
    out = provider.inertial_to_itrf(np.ones((2, 1, 3)), [0.0, 1000.0])
    np.testing.assert_allclose(out, np.ones((2, 1, 3)))
    np.testing.assert_allclose(captured["tt"], [2460000.50037, 2460000.512])
    np.testing.assert_allclose(captured["yp"], np.deg2rad(np.array([-0.2, -0.21]) / 3600.0))


def test_iau_provider_rejects_bad_eop_dimensions(monkeypatch):
    import sys
    from types import SimpleNamespace
    from satellitic.analysis.earth_orientation import Iau2006EarthOrientationProvider, EarthOrientationError
    monkeypatch.setitem(sys.modules, 'erfa', SimpleNamespace(c2t06a=lambda *a: np.broadcast_to(np.eye(3), (2, 3, 3))))
    provider = Iau2006EarthOrientationProvider(
        epoch_tdb_jd=2460000.5, epoch_tt_jd=2460000.50037,
        epoch_ut1_jd=2460000.49995, xp_arcsec=[0.1, 0.2, 0.3], yp_arcsec=0.0,
    )
    with pytest.raises(EarthOrientationError, match='xp_arcsec'):
        provider.inertial_to_itrf(np.zeros((2, 1, 3)), [0.0, 1.0])


def test_iau_adapter_checks_provider_epoch():
    from satellitic.analysis.frames import FrameAdapterError
    adapter = TrajectoryFrameAdapter(_source())

    class Provider:
        epoch_tdb_jd = 2460000.6
        def inertial_to_itrf(self, vectors, times):
            return vectors

    with pytest.raises(FrameAdapterError, match='must match'):
        adapter.body_fixed_iau(np.zeros((1, 1, 3)), [0.0], orientation_provider=Provider())


def test_wgs84_station_geometry_and_local_axes():
    from satellitic.analysis.earth_orientation import station_geometry_wgs84, itrf_los_to_az_el
    station = station_geometry_wgs84(0.0, 0.0, 0.0)
    np.testing.assert_allclose(station.ecef_m, [6378137.0, 0.0, 0.0], atol=1e-8)
    az, el = itrf_los_to_az_el(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), station)
    np.testing.assert_allclose(az, [0.0, 90.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(el, [0.0, 0.0, 90.0], atol=1e-12)


def test_iau_provider_reports_optional_dependency_when_erfa_missing(monkeypatch):
    import sys
    from satellitic.analysis.earth_orientation import Iau2006EarthOrientationProvider
    monkeypatch.delitem(sys.modules, 'erfa', raising=False)
    provider = Iau2006EarthOrientationProvider(
        epoch_tdb_jd=2460000.5, epoch_tt_jd=2460000.50037,
        epoch_ut1_jd=2460000.49995,
    )
    # The test environment intentionally has no pyerfa installed.
    with pytest.raises(ImportError, match=r'satellitic\[earth-orientation\]'):
        provider.inertial_to_itrf(np.zeros((1, 1, 3)), [0.0])
