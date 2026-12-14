import json
import struct
import numpy as np

from satellitic.analysis import AnalysisScenario, StudyRecipe, VisibilityAnalyzer, TrajectorySource


def _write_fixture(tmp_path, earth_offset=(1.2e5, -3.4e5, 5.6e5), dtype=np.float32):
    # Deliberately offset the Earth from the simulation origin. The satellite
    # state is also absolute in that same simulation frame.
    earth = np.array(earth_offset, dtype=dtype)
    radius = 6378137.0
    sat = earth + np.array([radius + 600e3, 0.0, 0.0], dtype=dtype)
    positions = np.stack([earth, sat])[None, :, :]
    path = tmp_path / 'mini.trj'
    flags = 1 | 2
    n, nt, dt = 2, 1, 10.0
    with path.open('wb') as f:
        f.write(b'TRJX')
        version = 3 if np.dtype(dtype) == np.dtype(np.float64) else 2
        if version == 3:
            flags |= 1 << 5
        field_dtype = '<f8' if version == 3 else '<f4'
        f.write(struct.pack('<iiiid', version, flags, n, nt, dt))
        f.write(np.asarray([1, 3], dtype=np.uint8).tobytes())
        f.write(positions.astype(field_dtype).tobytes())
        f.write(np.zeros_like(positions, dtype=field_dtype).tobytes())
    meta = {
        'particle_count': 2,
        'particles': [{'index': 0, 'name': 'Earth'}, {'index': 1, 'name': 'SAT-1'}],
        'position_unit': 'm'
    }
    ledger = {
        'particle_count': 2,
        'units': {'position': 'm'},
        'particles': [
            {'index': 0, 'name': 'Earth', 'type': 'Planet'},
            {'index': 1, 'name': 'SAT-1', 'type': 'Satellite'}
        ],
        'interaction_ledger': {
            'satellite_parent_links': [
                {'parent_name': 'Earth', 'parent_index': 0, 'satellite_indices': [1]}
            ]
        }
    }
    (tmp_path / 'mini.meta.json').write_text(json.dumps(meta))
    (tmp_path / 'mini.ledger.json').write_text(json.dumps(ledger))
    scenario = {
        'schema': 'satellitic.scenario', 'schema_version': 1,
        'scenario': {'name': 'test'},
        'simulation': {'trajectory': 'mini.trj'},
        'environment': {
            'primary_body': 'Earth', 'body_shape': 'sphere', 'reference_radius_m': radius,
            'body_orientation': {
                'model': 'uniform_rotation', 'spin_axis_inertial': [0, 0, 1],
                'angular_rate_rad_s': 0.0, 'prime_meridian_angle_rad': 0.0
            }
        },
        'selection': {'satellite_parent': 'Earth', 'satellite_ids': ['SAT-1']},
        'ground_points': [
            {'id': 'G0', 'longitude_deg': 0, 'latitude_deg': 0, 'receiver_station_ids': ['RX0']},
            {'id': 'G90', 'longitude_deg': 90, 'latitude_deg': 0, 'receiver_station_ids': ['RX90']}
        ],
        'stations': {
            'RX0': {'receiver': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
            'RX90': {'receiver': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
            'TX': {'transmitter': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}}
        },
        'satellite_station_assignments': {'SAT-1': ['TX']}
    }
    study = {
        'schema': 'satellitic.study', 'schema_version': 1,
        'study': {'name': 'nco-test'},
        'visibility': {'service_elevation_min_deg': 10, 'victim_visibility_min_deg': 0},
        'geometry': {'max_position_quantization_m': 2.0},
        'execution': {'chunk_frames': 1, 'realizations': 5, 'assignment_sampling': 'per_frame', 'seed': 1}
    }
    return path, scenario, study


def test_trajectory_reader_reads_frame_interleaved_fields(tmp_path):
    path, _, _ = _write_fixture(tmp_path)
    source = TrajectorySource(path)
    batch = next(source.iter_batches(1))
    assert batch.positions_m.shape == (1, 2, 3)
    assert batch.velocities_m_s.shape == (1, 2, 3)
    np.testing.assert_allclose(batch.positions_m[0, 1] - batch.positions_m[0, 0],
                               [6378137 + 600000, 0, 0], rtol=1e-6, atol=0.1)


def test_visibility_and_nco_use_planet_relative_positions(tmp_path):
    _, scenario_data, study_data = _write_fixture(tmp_path)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    result = VisibilityAnalyzer(scenario, study).run()
    assert result['frames'] == 1
    assert result['statistics']['n_visible'][0]['mean'] == 1.0
    assert result['statistics']['n_cofreq_active'][0]['mean'] == 1.0
    assert result['statistics']['n_visible'][1]['mean'] == 0.0
    assert result['statistics']['n_cofreq_active'][1]['mean'] == 0.0


def test_random_target_is_retained_for_downstream_beam_geometry(tmp_path):
    _, scenario_data, study_data = _write_fixture(tmp_path)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    analyzer = VisibilityAnalyzer(scenario, study)
    batch = next(analyzer.iter_results())
    assert batch.selected_target_index.shape == (5, 1, 1)
    assert np.all(batch.selected_target_index[:, 0, 0] == 0)


def test_large_absolute_float32_coordinates_are_rejected(tmp_path):
    _, scenario_data, study_data = _write_fixture(tmp_path, earth_offset=(1.2e11, -3.4e10, 5.6e10))
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    import pytest
    with pytest.raises(ValueError, match='precision is insufficient'):
        VisibilityAnalyzer(scenario, study).run()


def test_large_absolute_float64_coordinates_are_accepted(tmp_path):
    _, scenario_data, study_data = _write_fixture(
        tmp_path, earth_offset=(1.2e11, -3.4e10, 5.6e10), dtype=np.float64
    )
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    result = VisibilityAnalyzer(scenario, study).run()
    assert result['frames'] == 1
    assert result['estimated_relative_position_quantization_m'] < 2.0


def test_study_execution_precision_auto_and_explicit_float64(tmp_path):
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float32)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario = AnalysisScenario.from_json(scenario_data)

    automatic = StudyRecipe.from_json(study_data)
    analyzer = VisibilityAnalyzer(scenario, automatic)
    assert analyzer.trajectory.position_dtype == np.dtype('<f4')
    assert analyzer.trajectory.execution_precision == 'float32'

    study_data['execution']['precision'] = 'float64'
    explicit = StudyRecipe.from_json(study_data)
    analyzer64 = VisibilityAnalyzer(scenario, explicit)
    assert analyzer64.trajectory.position_dtype == np.dtype('<f4')
    assert analyzer64.trajectory.execution_precision == 'float64'
    result = analyzer64.run()
    assert result['trajectory_storage_precision'] == 'float32'
    assert result['execution_precision'] == 'float64'


def test_study_rejects_unknown_execution_precision():
    import pytest
    study = {
        'schema': 'satellitic.study', 'schema_version': 1,
        'visibility': {'service_elevation_min_deg': 10},
        'execution': {'precision': 'float16'},
    }
    with pytest.raises(ValueError, match='execution.precision'):
        StudyRecipe.from_json(study)


def test_schema_v2_satellite_group_resolves_from_ledger_and_metadata(tmp_path):
    _, scenario_data, study_data = _write_fixture(tmp_path)
    scenario_data['schema_version'] = 2
    scenario_data['terrestrial_points'] = scenario_data.pop('ground_points')
    scenario_data['satellite_groups'] = {
        'earth_satellites': {
            'description': 'All satellites orbiting Earth',
            'selection': {'parent': 'Earth', 'types': ['Satellite']}
        }
    }
    scenario_data['selection'] = {'satellite_group': 'earth_satellites'}
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    analyzer = VisibilityAnalyzer(scenario, study)
    np.testing.assert_array_equal(analyzer.satellite_indices, [1])
    assert analyzer.satellite_names == ['SAT-1']
    result = analyzer.run()
    assert result['frames'] == 1


def test_satellite_group_supports_ids_include_exclude_and_where(tmp_path):
    path, _, _ = _write_fixture(tmp_path)
    source = TrajectorySource(path)
    indices = source.resolve_satellite_group({
        'selection': {'parent': 'Earth', 'include': ['SAT-1'], 'exclude': [],
                      'where': {'type': 'Satellite'}}
    })
    np.testing.assert_array_equal(indices, [1])
    summary = source.sidecar_summary()
    assert summary['storage_precision'] == 'float32'
    assert summary['satellite_parents'] == ['Earth']


def test_schema_v2_accepts_reserved_radio_and_protection_sections(tmp_path):
    _, scenario_data, _ = _write_fixture(tmp_path)
    scenario_data['schema_version'] = 2
    scenario_data['terrestrial_points'] = scenario_data.pop('ground_points')
    scenario_data['radio_systems'] = {'test_tx': {'role': 'transmitter'}}
    scenario_data['antennas'] = {'omni': {'pattern': 'isotropic'}}
    scenario_data['propagation'] = {'models': {'gaseous': {'model': 'itu.p676'}}}
    scenario_data['clutter'] = {'model': 'none'}
    scenario_data['monte_carlo'] = {'variables': []}
    scenario_data['protection_criteria'] = [
        {'id': 'is', 'type': 'interference_to_signal', 'time_percentage': 0.1},
        {'id': 'capacity', 'type': 'capacity_degradation', 'time_percentage': 1.0},
    ]
    scenario_data['links'] = [{'id': 'wanted_1'}]
    scenario = AnalysisScenario.from_json(scenario_data)
    assert scenario.propagation['models']['gaseous']['model'] == 'itu.p676'
    assert [x['type'] for x in scenario.protection_criteria] == [
        'interference_to_signal', 'capacity_degradation'
    ]


def test_preflight_report_exposes_resolved_group_and_sidecar_inventory(tmp_path):
    _, scenario_data, study_data = _write_fixture(tmp_path)
    scenario_data['satellite_groups'] = {
        'population': {'selection': {'parent': 'Earth', 'ids': ['SAT-1']}}
    }
    scenario_data['selection'] = {'satellite_group': 'population'}
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    analyzer = VisibilityAnalyzer(AnalysisScenario.from_json(scenario_data),
                                 StudyRecipe.from_json(study_data))
    report = analyzer.preflight_report()
    assert report['satellite_group'] == 'population'
    assert report['selected_satellite_ids'] == ['SAT-1']
    assert report['trajectory']['metadata_loaded'] is True
    assert report['trajectory']['ledger_loaded'] is True


def test_geometry_baseline_runs_without_any_radio_configuration(tmp_path):
    from satellitic.analysis import BaselineAnalyzer
    _, scenario_data, _ = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations'] = {}
    scenario_data.pop('satellite_station_assignments', None)
    scenario_data['ground_points'] = [
        {'id': 'G0', 'longitude_deg': 0, 'latitude_deg': 0},
        {'id': 'G90', 'longitude_deg': 90, 'latitude_deg': 0},
    ]
    scenario_data['baseline'] = {
        'minimum_elevation_deg': 10,
        'visibility_elevation_deg': 0,
    }
    scenario = AnalysisScenario.from_json(scenario_data)
    result = BaselineAnalyzer(scenario, chunk_frames=1).run()
    assert result['analysis'] == 'geometric_baseline'
    assert result['satellite_count'] == 1
    assert result['statistics']['nco'][0]['mean'] == 1.0
    assert result['statistics']['nvis'][0]['mean'] == 1.0
    assert result['statistics']['nco'][1]['mean'] == 0.0
    assert result['statistics']['nvis'][1]['mean'] == 0.0
    assert result['statistics']['nco'][0]['percentiles']['p50'] == 1
    assert result['statistics']['nvis'][0]['maximum'] == 1


def test_geometry_baseline_visibility_threshold_defaults_to_service_threshold(tmp_path):
    from satellitic.analysis import BaselineAnalyzer
    _, scenario_data, _ = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations'] = {}
    scenario_data.pop('satellite_station_assignments', None)
    scenario_data['ground_points'] = [
        {'id': 'G0', 'longitude_deg': 0, 'latitude_deg': 0},
    ]
    scenario_data['baseline'] = {'minimum_elevation_deg': 89.0}
    result = BaselineAnalyzer(AnalysisScenario.from_json(scenario_data)).run()
    assert result['elevation_thresholds_deg']['visibility_elevation'] == 89.0
    # The fixture satellite is directly overhead (90 degrees elevation).
    assert result['statistics']['nco'][0]['mean'] == 1.0
    assert result['statistics']['nvis'][0]['mean'] == 1.0
