import numpy as np
import pytest
from satellitic.analysis import (
    antenna_gain_dbi, spectral_overlap_hz, spectral_coupling_bins, free_space_path_loss_db,
    received_power_dbw, pfd_dbw_m2, thermal_noise_dbw,
    aggregate_interference_dbw, interference_ratios,
    ground_link_geometry, apply_pyitu_attenuation, RadioError,
)


def test_enu_cardinal_directions():
    g = ground_link_geometry(np.array([0., 1., 0.]), np.zeros(3), 0., 0.)
    assert g.azimuth_deg == pytest.approx(90.)
    assert g.elevation_deg == pytest.approx(0.)
    assert g.distance_m == pytest.approx(1.)


def test_antenna_constant_and_grid_wrap():
    assert antenna_gain_dbi({'type':'constant','gain_dbi':12}, 0, 0) == pytest.approx(12)
    p = {'type':'grid','azimuth_deg':[0,180], 'elevation_deg':[-90,90],
         'gain_dbi':[[0,10],[0,10]]}
    assert antenna_gain_dbi(p, 0, 0) == pytest.approx(0)
    assert antenna_gain_dbi(p, 180, 0) == pytest.approx(10)


def test_spectral_rectangular_overlap():
    assert spectral_overlap_hz({'frequency_hz':10e9,'bandwidth_hz':100e6},
                               {'frequency_hz':10.05e9,'bandwidth_hz':100e6}) == pytest.approx(50e6)


def test_mask_overlap_psd_and_filter_gain():
    tx={'frequency_hz':10e9,'emission_mask':[{'offset_hz':0,'bin_width_hz':10e6,'psd_dbw_per_hz':-100}]}
    rx={'frequency_hz':10e9,'filter_mask':[{'offset_hz':0,'bin_width_hz':5e6,'gain_db':-3}]}
    assert spectral_overlap_hz(tx,rx) == pytest.approx(5e6*10**(-10)*10**(-0.3))


def test_link_budget_pfd_and_noise():
    loss = free_space_path_loss_db(1000, 1e9)
    assert loss == pytest.approx(92.4478, abs=0.01)
    assert received_power_dbw(0, 0, 0, 1000, 1e9) == pytest.approx(-loss)
    assert pfd_dbw_m2(0, 0, 1000) == pytest.approx(-10*np.log10(4*np.pi*1e6))
    assert thermal_noise_dbw(1e6) == pytest.approx(-143.975, abs=0.02)


def test_interference_linear_aggregation_and_ratios():
    agg = aggregate_interference_dbw(np.array([0., 0.]))
    assert agg == pytest.approx(3.0103, abs=1e-3)
    ratios = interference_ratios(agg, -100, -80)
    assert ratios['in_db'] == pytest.approx(103.0103, abs=1e-3)
    assert ratios['is_db'] == pytest.approx(83.0103, abs=1e-3)


def test_pyitu_adapter_requires_valid_nonnegative_loss():
    f = lambda **kw: np.asarray(2.5)
    assert apply_pyitu_attenuation(f, frequency_hz=1e9, elevation_deg=30) == pytest.approx(2.5)
    with pytest.raises(RadioError):
        apply_pyitu_attenuation(lambda **kw: -1, frequency_hz=1e9, elevation_deg=30)


@pytest.mark.pyitu
def test_pyitu_p676_and_p838_adapters_when_pyitu_available():
    pytest.importorskip('pyitu')
    from satellitic.analysis import pyitu_p676_batch, pyitu_p838_rain_specific_attenuation
    result = pyitu_p676_batch(10.0, np.array([[800.0, 700.0]]),
                              np.array([[5.0, 3.0]]), np.array([[280.0, 270.0]]),
                              np.array([[1.0, 1.0]]))
    assert result.attenuation_db.shape == (1,)
    assert result.attenuation_db[0] > 0
    gamma = pyitu_p838_rain_specific_attenuation(20.0, 25.0, polarization='H')
    assert np.asarray(gamma).item() > 0


def test_inertial_body_fixed_rotation_inverse_convention():
    from satellitic.analysis import inertial_to_body_fixed
    # Body-fixed x rotated +90 degrees about +z becomes inertial +y.
    got = inertial_to_body_fixed(np.array([[0., 1., 0.]]), [0.],
                                 spin_axis_inertial=[0, 0, 1],
                                 angular_rate_rad_s=np.pi/2,
                                 prime_meridian_angle_rad=np.pi/2)
    assert got[0] == pytest.approx([1., 0., 0.])


def test_partial_spectral_mask_configuration_is_rejected():
    with pytest.raises(RadioError, match='must be supplied together'):
        spectral_overlap_hz(
            {'frequency_hz': 10e9, 'bandwidth_hz': 20e6,
             'emission_mask': [{'offset_hz': 0, 'bin_width_hz': 10e6,
                                'psd_dbw_per_hz': -100}]},
            {'frequency_hz': 10e9, 'bandwidth_hz': 20e6},
        )


def test_radio_link_api_applies_reusable_ngso_gso_avoidance_mask():
    from satellitic.analysis import apply_ngso_gso_avoidance

    # Observer at the origin; one candidate shares the GSO direction and one
    # is separated by more than the configured five-degree exclusion angle.
    candidates = np.asarray([[[1.0, 0.0, 0.0], [1.0, 0.2, 0.0]]])
    comparisons = np.asarray([[[10.0, 0.0, 0.0]]])
    observers = np.zeros((1, 1, 3))
    initial = np.ones((1, 1, 2), dtype=bool)
    filtered, diagnostics = apply_ngso_gso_avoidance(
        initial, candidates, comparisons, observers, 5.0,
        candidate_chunk_size=1, backend='numpy',
    )
    np.testing.assert_array_equal(filtered, [[[False, True]]])
    np.testing.assert_array_equal(diagnostics.keep_mask, filtered)
    assert diagnostics.backend == 'numpy'


def test_spectral_coupling_bins_preserve_each_overlap_frequency():
    tx = {'frequency_hz': 10e9, 'emission_mask': [
        {'offset_hz': -5e6, 'bin_width_hz': 2e6, 'psd_dbw_per_hz': -100},
        {'offset_hz': 5e6, 'bin_width_hz': 2e6, 'psd_dbw_per_hz': -110},
    ]}
    rx = {'frequency_hz': 10e9, 'filter_mask': [
        {'offset_hz': -5e6, 'bin_width_hz': 2e6, 'gain_db': 0},
        {'offset_hz': 5e6, 'bin_width_hz': 2e6, 'gain_db': -3},
    ]}
    bins = spectral_coupling_bins(tx, rx, quadrature_order=3)
    nodes, weights = np.polynomial.legendre.leggauss(3)
    expected_frequencies = np.concatenate((9.995e9 + 1e6*nodes, 10.005e9 + 1e6*nodes))
    assert [b['center_frequency_hz'] for b in bins] == pytest.approx(expected_frequencies)
    expected_power = np.concatenate((
        1e6*weights*10**-10,
        1e6*weights*10**-11*10**-0.3,
    ))
    assert [b['integrated_power_w'] for b in bins] == pytest.approx(expected_power)
    assert sum(b['integrated_power_w'] for b in bins) == pytest.approx(
        2e6*10**-10 + 2e6*10**-11*10**-0.3)


def test_overlapping_bins_are_rejected_to_prevent_double_counting():
    tx = {'frequency_hz': 10e9, 'emission_mask': [
        {'offset_hz': 0, 'bin_width_hz': 10e6, 'psd_dbw_per_hz': -100},
        {'offset_hz': 1e6, 'bin_width_hz': 10e6, 'psd_dbw_per_hz': -100},
    ]}
    rx = {'frequency_hz': 10e9, 'filter_mask': [
        {'offset_hz': 0, 'bin_width_hz': 20e6, 'gain_db': 0},
    ]}
    with pytest.raises(RadioError, match='must not overlap'):
        spectral_coupling_bins(tx, rx)


def test_fixed_local_enu_receive_pointing_centres_antenna_pattern():
    from satellitic.analysis.link_pipeline import _boresight_relative_enu_angles
    az, el = _boresight_relative_enu_angles(
        np.asarray([90.0, 0.0, 180.0]), np.asarray([10.0, 10.0, 10.0]),
        {'type': 'fixed', 'frame': 'local_enu', 'azimuth_deg': 90.0, 'elevation_deg': 10.0},
    )
    assert az[0] == pytest.approx(0.0)
    assert el[0] == pytest.approx(0.0)
    assert az[1] < -80.0
    assert az[2] > 80.0
    assert el[1] == pytest.approx(el[2])


def test_receive_pointing_rejects_unimplemented_models_explicitly():
    from satellitic.analysis.link_pipeline import _boresight_relative_enu_angles, RadioLinkError
    with pytest.raises(RadioLinkError, match='Only fixed antenna pointing'):
        _boresight_relative_enu_angles(0.0, 10.0, {'type': 'random', 'frame': 'local_enu'})
