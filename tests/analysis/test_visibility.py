import json
import struct
import numpy as np
import pytest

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
    frame = {'origin_particle_index': -1, 'origin_particle_name': 'inertial_origin',
             'origin_position_m': [0.0, 0.0, 0.0], 'origin_velocity_m_s': [0.0, 0.0, 0.0],
             'axes': 'inertial_cartesian', 'domain_shape': 'unbounded', 'domain_parameters': None}
    meta = {
        'particle_count': 2,
        'particles': [{'index': 0, 'name': 'Earth'}, {'index': 1, 'name': 'SAT-1'}],
        'coordinate_frame': frame, 'position_unit': 'm', 'velocity_unit': 'm/s', 'time_unit': 's'
    }
    ledger = {
        'particle_count': 2,
        'coordinate_frame': frame, 'run_parameters': {'coordinate_frame': 'inertial'},
        'units': {'position': 'm', 'velocity': 'm/s', 'time': 's'},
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


def test_satellite_group_name_contains_is_case_insensitive(tmp_path):
    path, _, _ = _write_fixture(tmp_path)
    source = TrajectorySource(path)
    indices = source.resolve_satellite_group({
        'selection': {'parent': 'Earth', 'types': ['Satellite'], 'name_contains': 'sat-'}
    })
    np.testing.assert_array_equal(indices, [1])


def _write_ngso_gso_fixture(tmp_path):
    radius = 6378137.0
    positions = np.asarray([[
        [0.0, 0.0, 0.0],
        [radius + 600e3, 0.0, 0.0],       # NGSO-A: same apparent direction as GSO
        [radius + 600e3, 100e3, 0.0],     # NGSO-B: outside a 5 degree avoidance cone
        [radius + 35786e3, 0.0, 0.0],    # GSO-1
    ]], dtype='<f8')
    path = tmp_path / 'avoidance.trj'
    flags = 1 | 2 | (1 << 5)
    with path.open('wb') as f:
        f.write(b'TRJX')
        f.write(struct.pack('<iiiid', 3, flags, 4, 1, 10.0))
        f.write(np.asarray([1, 3, 3, 3], dtype=np.uint8).tobytes())
        f.write(positions.tobytes())
        f.write(np.zeros_like(positions).tobytes())
    particles = [
        {'index': 0, 'name': 'Earth', 'type': 'Planet'},
        {'index': 1, 'name': 'NGSO-A', 'type': 'Satellite'},
        {'index': 2, 'name': 'NGSO-B', 'type': 'Satellite'},
        {'index': 3, 'name': 'GSO-1', 'type': 'Satellite'},
    ]
    (tmp_path / 'avoidance.meta.json').write_text(json.dumps({'particle_count': 4, 'particles': particles}))
    ledger = {
        'particle_count': 4, 'units': {'position': 'm'}, 'particles': particles,
        'interaction_ledger': {'satellite_parent_links': [
            {'parent_name': 'Earth', 'parent_index': 0, 'satellite_indices': [1, 2, 3]}
        ]}
    }
    (tmp_path / 'avoidance.ledger.json').write_text(json.dumps(ledger))
    scenario = {
        'schema': 'satellitic.scenario', 'schema_version': 2,
        'scenario': {'name': 'NGSO-GSO avoidance test'},
        'simulation': {'trajectory': str(path)},
        'environment': {
            'primary_body': 'Earth', 'body_shape': 'sphere', 'reference_radius_m': radius,
            'body_orientation': {'model': 'uniform_rotation', 'spin_axis_inertial': [0, 0, 1],
                                 'angular_rate_rad_s': 0.0, 'prime_meridian_angle_rad': 0.0}
        },
        'selection': {'satellite_group': 'ngso'},
        'terrestrial_points': [
            {'id': 'GS0', 'longitude_deg': 0, 'latitude_deg': 0},
            {'id': 'GS90', 'longitude_deg': 90, 'latitude_deg': 0},
        ],
        'satellite_groups': {
            'ngso': {'selection': {'parent': 'Earth', 'types': ['Satellite'], 'name_contains': 'NGSO'}},
            'gso': {'selection': {'parent': 'Earth', 'types': ['Satellite'], 'name_contains': 'GSO-1'}}
        },
        'baseline': {'minimum_elevation_deg': 0, 'visibility_elevation_deg': 0,
                     'ngso_gso_avoidance': {'angle_deg': 5.0, 'gso_group': 'gso',
                                            'candidate_chunk_size': 1}}
    }
    return scenario


def test_baseline_ngso_gso_avoidance_is_per_terrestrial_point_and_frame(tmp_path):
    from satellitic.analysis import BaselineAnalyzer
    scenario_data = _write_ngso_gso_fixture(tmp_path)
    analyzer = BaselineAnalyzer(AnalysisScenario.from_json(scenario_data), chunk_frames=1)
    batch = next(analyzer.iter_results())
    # NGSO-A is inside the 5-degree cone; NGSO-B remains outside it.
    np.testing.assert_array_equal(batch.avoidance_keep_mask[0, 0], [False, True])
    np.testing.assert_array_equal(batch.avoidance_keep_mask[0, 1], [True, True])
    np.testing.assert_array_equal(batch.nco[0], [1, 0])
    result = analyzer.run()
    assert result['ngso_gso_avoidance']['enabled'] is True
    assert result['ngso_gso_avoidance']['gso_satellite_count'] == 1
    assert result['statistics']['nvis'][0]['mean'] == 1.0
    assert result['statistics']['ngso_excluded_by_avoidance'][0]['mean'] == 1.0
    assert result['statistics']['ngso_excluded_by_avoidance'][1]['mean'] == 0.0


def test_satellite_group_include_cannot_bypass_name_tag(tmp_path):
    path, _, _ = _write_fixture(tmp_path)
    source = TrajectorySource(path)
    indices = source.resolve_satellite_group({
        'selection': {'parent': 'Earth', 'types': ['Satellite'],
                      'name_contains': 'OTHER', 'include': ['SAT-1']}
    })
    assert indices.size == 0


def _write_interleaved_population_fixture(tmp_path):
    """TRJ columns deliberately interleave selected and unrelated populations."""
    radius = 6378137.0
    positions = np.asarray([[
        [0.0, 0.0, 0.0],                    # 0 Earth
        [radius + 600e3, 0.0, 0.0],          # 1 NGSO-A
        [0.0, radius + 100e3, 0.0],         # 2 Moon (unselected)
        [radius + 600e3, 100e3, 0.0],       # 3 NGSO-B
        [radius + 35786e3, 0.0, 0.0],       # 4 GSO-1
        [2.3e7, 0.0, 0.0],                 # 5 Mars
        [2.3e7 + 900e3, 0.0, 100e3],       # 6 Mars satellite (unselected)
    ]], dtype='<f8')
    path = tmp_path / 'interleaved.trj'
    flags = 1 | 2 | (1 << 5)
    with path.open('wb') as f:
        f.write(b'TRJX')
        f.write(struct.pack('<iiiid', 3, flags, 7, 1, 10.0))
        f.write(np.asarray([1, 3, 2, 3, 3, 1, 3], dtype=np.uint8).tobytes())
        f.write(positions.tobytes())
        f.write(np.zeros_like(positions).tobytes())
    particles = [
        {'index': 0, 'name': 'Earth', 'type': 'Planet', 'type_id': 1},
        {'index': 1, 'name': 'NGSO-A', 'type': 'Satellite', 'type_id': 3},
        {'index': 2, 'name': 'Moon', 'type': 'Moon', 'type_id': 2},
        {'index': 3, 'name': 'NGSO-B', 'type': 'Satellite', 'type_id': 3},
        {'index': 4, 'name': 'GSO-1', 'type': 'Satellite', 'type_id': 3},
        {'index': 5, 'name': 'Mars', 'type': 'Planet', 'type_id': 1},
        {'index': 6, 'name': 'MARS-SAT', 'type': 'Satellite', 'type_id': 3},
    ]
    frame = {'origin_particle_index': -1, 'origin_particle_name': 'inertial_origin',
             'origin_position_m': [0.0, 0.0, 0.0], 'origin_velocity_m_s': [0.0, 0.0, 0.0],
             'axes': 'inertial_cartesian', 'domain_shape': 'unbounded', 'domain_parameters': None}
    (tmp_path / 'interleaved.meta.json').write_text(json.dumps({
        'particle_count': 7, 'particles': particles, 'coordinate_frame': frame,
        'position_unit': 'm', 'velocity_unit': 'm/s', 'time_unit': 's'}))
    ledger = {
        'particle_count': 7, 'coordinate_frame': frame,
        'run_parameters': {'coordinate_frame': 'inertial'},
        'units': {'position': 'm', 'velocity': 'm/s', 'time': 's'}, 'particles': particles,
        'interaction_ledger': {'satellite_parent_links': [
            {'parent_name': 'Earth', 'parent_index': 0, 'satellite_indices': [1, 3, 4]},
            {'parent_name': 'Mars', 'parent_index': 5, 'satellite_indices': [6]},
        ]}
    }
    (tmp_path / 'interleaved.ledger.json').write_text(json.dumps(ledger))
    return path, positions


def test_trajectory_batch_reads_only_requested_global_particle_columns(tmp_path):
    path, positions = _write_interleaved_population_fixture(tmp_path)
    source = TrajectorySource(path)
    batch = next(source.iter_batches(1, particle_indices=np.asarray([4, 1], dtype=np.int64)))
    np.testing.assert_array_equal(batch.particle_indices, [4, 1])
    np.testing.assert_array_equal(batch.positions_m[0], positions[0, [4, 1]])
    assert batch.positions_m.shape == (1, 2, 3)


def test_baseline_group_indices_map_to_global_trj_columns_not_subset_offsets(tmp_path):
    from satellitic.analysis import BaselineAnalyzer
    path, _ = _write_interleaved_population_fixture(tmp_path)
    scenario_data = {
        'schema': 'satellitic.scenario', 'schema_version': 2,
        'scenario': {'name': 'interleaved-index-audit'},
        'simulation': {'trajectory': str(path)},
        'environment': {
            'primary_body': 'Earth', 'body_shape': 'sphere', 'reference_radius_m': 6378137.0,
            'body_orientation': {'model': 'uniform_rotation', 'spin_axis_inertial': [0, 0, 1],
                                 'angular_rate_rad_s': 0.0, 'prime_meridian_angle_rad': 0.0}
        },
        'selection': {'satellite_group': 'ngso'},
        'terrestrial_points': [{'id': 'GS0', 'longitude_deg': 0, 'latitude_deg': 0}],
        'satellite_groups': {
            'ngso': {'selection': {'parent': 'Earth', 'name_contains': 'NGSO'}},
            'gso': {'selection': {'parent': 'Earth', 'name_contains': 'GSO-1'}},
        },
        'baseline': {'minimum_elevation_deg': 0, 'visibility_elevation_deg': 0,
                     'ngso_gso_avoidance': {'angle_deg': 5.0, 'gso_group': 'gso',
                                            'candidate_chunk_size': 1, 'backend': 'numpy'}}
    }
    analyzer = BaselineAnalyzer(AnalysisScenario.from_json(scenario_data), chunk_frames=1)
    np.testing.assert_array_equal(analyzer.satellite_indices, [1, 3])
    np.testing.assert_array_equal(analyzer.gso_indices, [4])
    # The unrelated Moon (2), Mars (5), and Mars satellite (6) are not read.
    np.testing.assert_array_equal(analyzer._trajectory_read_indices, [0, 1, 3, 4])
    batch = next(analyzer.trajectory.iter_batches(
        1, particle_indices=analyzer._trajectory_read_indices
    ))
    np.testing.assert_array_equal(batch.particle_indices, [0, 1, 3, 4])
    result = analyzer.run()
    assert result['satellite_count'] == 2
    assert result['ngso_gso_avoidance']['gso_satellite_count'] == 1
    assert result['statistics']['ngso_excluded_by_avoidance'][0]['mean'] == 1.0


def test_jax_avoidance_matches_numpy_reference_for_padded_chunks():
    import pytest
    pytest.importorskip('jax')
    from satellitic.analysis.visibility import _ngso_gso_avoidance_keep_mask
    rng = np.random.default_rng(42)
    candidates = rng.normal(size=(2, 17, 3)).astype(np.float64) * 1.0e6
    gsos = rng.normal(size=(2, 5, 3)).astype(np.float64) * 2.0e7
    grounds = np.zeros((2, 3, 3), dtype=np.float64)
    # Keep every LOS non-zero and compare multiple frames/stations.
    grounds[:, :, 0] = 6.4e6
    ref = _ngso_gso_avoidance_keep_mask(
        candidates, gsos, grounds, 4.5, candidate_chunk_size=6, backend='numpy'
    )
    got = _ngso_gso_avoidance_keep_mask(
        candidates, gsos, grounds, 4.5, candidate_chunk_size=6, backend='jax'
    )
    np.testing.assert_array_equal(got, ref)


def test_visibility_analyzer_reads_only_selected_satellite_columns(tmp_path):
    from satellitic.analysis import StudyRecipe, VisibilityAnalyzer
    path, _ = _write_interleaved_population_fixture(tmp_path)
    scenario_data = {
        'schema': 'satellitic.scenario', 'schema_version': 2,
        'scenario': {'name': 'visibility-index-audit'},
        'simulation': {'trajectory': str(path)},
        'environment': {
            'primary_body': 'Earth', 'body_shape': 'sphere', 'reference_radius_m': 6378137.0,
            'body_orientation': {'model': 'uniform_rotation', 'spin_axis_inertial': [0, 0, 1],
                                 'angular_rate_rad_s': 0.0, 'prime_meridian_angle_rad': 0.0}
        },
        'selection': {'satellite_group': 'ngso'},
        'terrestrial_points': [{'id': 'GS0', 'longitude_deg': 0, 'latitude_deg': 0,
                                'receiver_station_ids': ['RX0']}],
        'satellite_groups': {'ngso': {'selection': {'parent': 'Earth', 'name_contains': 'NGSO'}}},
        'stations': {
            'RX0': {'receiver': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
            'TXA': {'transmitter': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
            'TXB': {'transmitter': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
        },
        'satellite_station_assignments': {'NGSO-A': ['TXA'], 'NGSO-B': ['TXB']},
    }
    study_data = {
        'schema': 'satellitic.study', 'schema_version': 1,
        'study': {'name': 'sparse-read-test'},
        'visibility': {'service_elevation_min_deg': 0, 'victim_visibility_min_deg': 0},
        'geometry': {'max_position_quantization_m': 2.0},
        'execution': {'chunk_frames': 1, 'realizations': 1, 'assignment_sampling': 'per_frame', 'seed': 1},
    }
    analyzer = VisibilityAnalyzer(AnalysisScenario.from_json(scenario_data),
                                  StudyRecipe.from_json(study_data))
    np.testing.assert_array_equal(analyzer.satellite_indices, [1, 3])
    np.testing.assert_array_equal(analyzer._trajectory_read_indices, [0, 1, 3])
    result = next(analyzer.iter_results())
    assert result.elevation_deg.shape == (1, 1, 2)


def test_ledger_parent_index_mismatch_is_rejected(tmp_path):
    import pytest
    from satellitic.analysis.trajectory import TrajectoryError
    path, _, _ = _write_fixture(tmp_path)
    ledger_path = path.with_suffix('.ledger.json')
    ledger = json.loads(ledger_path.read_text())
    ledger['interaction_ledger']['satellite_parent_links'][0]['parent_index'] = 1
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(TrajectoryError, match='parent_index'):
        TrajectorySource(path)


def test_satellite_group_uses_trj_header_type_when_sidecar_type_is_absent(tmp_path):
    path, _, _ = _write_fixture(tmp_path)
    meta_path = path.with_suffix('.meta.json')
    ledger_path = path.with_suffix('.ledger.json')
    for sidecar in (meta_path, ledger_path):
        data = json.loads(sidecar.read_text())
        for particle in data.get('particles', []):
            if particle.get('index') == 1:
                particle.pop('type', None)
                particle.pop('type_id', None)
        sidecar.write_text(json.dumps(data))
    source = TrajectorySource(path)
    np.testing.assert_array_equal(
        source.resolve_satellite_group({'selection': {'parent': 'Earth'}}), [1]
    )


def test_avoidance_angle_boundary_is_retained_and_inside_is_excluded():
    from satellitic.analysis.visibility import _ngso_gso_avoidance_keep_mask
    angle = np.deg2rad(5.0)
    candidates = np.asarray([[[1.0e6, 0.0, 0.0],
                              [1.0e6*np.cos(angle), 1.0e6*np.sin(angle), 0.0],
                              [1.0e6*np.cos(angle*0.999), 1.0e6*np.sin(angle*0.999), 0.0]]])
    gso = np.asarray([[[2.0e7, 0.0, 0.0]]])
    ground = np.zeros((1, 1, 3))
    for backend in ('numpy', 'jax'):
        keep = _ngso_gso_avoidance_keep_mask(
            candidates, gso, ground, 5.0, candidate_chunk_size=2, backend=backend
        )
        np.testing.assert_array_equal(keep[0, 0], [False, True, False])


def test_visibility_radio_link_pipeline_applies_shared_avoidance_with_sparse_global_indices(tmp_path):
    """The radio eligibility mask uses the same global-index mapping as baseline."""
    from satellitic.analysis import RadioLinkAnalyzer
    path, _ = _write_interleaved_population_fixture(tmp_path)
    scenario_data = {
        'schema': 'satellitic.scenario', 'schema_version': 2,
        'scenario': {'name': 'radio-link-avoidance-index-test'},
        'simulation': {'trajectory': str(path)},
        'environment': {
            'primary_body': 'Earth', 'body_shape': 'sphere', 'reference_radius_m': 6378137.0,
            'body_orientation': {'model': 'uniform_rotation', 'spin_axis_inertial': [0, 0, 1],
                                 'angular_rate_rad_s': 0.0, 'prime_meridian_angle_rad': 0.0}
        },
        'selection': {'satellite_group': 'ngso'},
        'terrestrial_points': [
            {'id': 'GS0', 'longitude_deg': 0, 'latitude_deg': 0, 'receiver_station_ids': ['RX']}
        ],
        'stations': {
            'RX': {'receiver': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
            'TX': {'transmitter': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
        },
        'satellite_station_assignments': {'NGSO-A': ['TX'], 'NGSO-B': ['TX']},
        'baseline': {'ngso_gso_avoidance': {
            'angle_deg': 5.0, 'gso_group': 'gso', 'candidate_chunk_size': 1, 'backend': 'numpy'
        }},
        'links': [{
            'id': 'ngso-interference', 'type': 'satellite_to_ground', 'role': 'interference',
            'satellite_group': 'ngso', 'transmitter_station_id': 'TX',
            'receiver_station_id': 'RX', 'ground_point_ids': ['GS0']
        }],
        'satellite_groups': {
            'ngso': {'selection': {'parent': 'Earth', 'types': ['Satellite'], 'name_contains': 'NGSO'}},
            'gso': {'selection': {'parent': 'Earth', 'types': ['Satellite'], 'name_contains': 'GSO-1'}},
        },
    }
    study_data = {
        'schema': 'satellitic.study', 'schema_version': 1,
        'study': {'name': 'radio-link-avoidance'},
        'visibility': {'service_elevation_min_deg': 10, 'victim_visibility_min_deg': 0},
        'geometry': {'max_position_quantization_m': 1.0},
        'execution': {'chunk_frames': 1, 'realizations': 2, 'seed': 3},
        'ngso_gso_avoidance': {
            'angle_deg': 5.0, 'gso_group': 'gso',
            'candidate_chunk_size': 1, 'backend': 'numpy',
        },
    }
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    analyzer = VisibilityAnalyzer(scenario, study)
    np.testing.assert_array_equal(analyzer.satellite_indices, [1, 3])
    np.testing.assert_array_equal(analyzer.gso_indices, [4])
    np.testing.assert_array_equal(analyzer._trajectory_read_indices, [0, 1, 3, 4])

    batch = next(analyzer.iter_results())
    # Geometric visibility is preserved for both NGSO satellites.
    np.testing.assert_array_equal(batch.n_visible[0], [2])
    np.testing.assert_array_equal(batch.n_service_eligible[0], [2])
    # NGSO-A is inside the GSO exclusion cone; NGSO-B remains radio eligible.
    np.testing.assert_array_equal(batch.avoidance_keep_mask[0, 0], [False, True])
    np.testing.assert_array_equal(batch.n_cofreq_direct_eligible[0], [1])
    np.testing.assert_array_equal(batch.n_cofreq_possible[0], [1])
    np.testing.assert_array_equal(batch.n_cofreq_active[:, 0, 0], [1, 1])

    report = analyzer.preflight_report()['ngso_gso_avoidance']
    assert report['enabled'] is True
    assert report['gso_satellite_count'] == 1
    assert 'visibility and service eligibility remain unchanged' in report['scope']

    # The same geometric avoidance cone is service-only by default. It must
    # not imply that the NGSO transmitter has stopped radiating elsewhere.
    radio_batch = next(RadioLinkAnalyzer(scenario, study).iter_results())
    assert not radio_batch.avoidance_mask[0, 0, 0]
    assert radio_batch.interference_eligible_mask[0, 0, 0]
    assert radio_batch.radio_eligible_mask[0, 0, 0]
    radio_preflight = RadioLinkAnalyzer(scenario, study).preflight_report()
    assert radio_preflight['ngso_gso_avoidance']['effect'] == 'service_only'

    # Suppression is available, but must be an explicit physical assumption.
    scenario_data['baseline']['ngso_gso_avoidance']['effect'] = 'transmitter_suppression'
    suppressed_scenario = AnalysisScenario.from_json(scenario_data)
    suppressed = next(RadioLinkAnalyzer(suppressed_scenario, study).iter_results())
    assert not suppressed.interference_eligible_mask[0, 0, 0]


def test_radio_link_pipeline_uses_resolved_global_indices_and_computes_budget(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({'power_dbw': 30.0})
    scenario_data['stations']['RX0']['receiver'].update({'noise_figure_db': 3.0})
    scenario_data['satellites'] = {'SAT-1': {'radio_systems': ['TX_SYS']}}
    scenario_data['radio_systems'] = {
        'TX_SYS': {'role': 'transmitter', 'station_id': 'TX'},
        'RX_SYS': {'role': 'receiver', 'station_id': 'RX0'},
    }
    scenario_data['links'] = [{
        'id': 'sat_to_rx0', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_radio_system_id': 'TX_SYS', 'receiver_radio_system_id': 'RX_SYS',
        'ground_point_ids': ['G0']
    }, {
        'id': 'wanted_to_rx0', 'type': 'satellite_to_ground', 'role': 'wanted',
        'transmitter_radio_system_id': 'TX_SYS', 'receiver_radio_system_id': 'RX_SYS',
        'ground_point_ids': ['G0']
    }]
    scenario_data['protection_criteria'] = [
        {'id': 'in_limit', 'type': 'interference_to_noise', 'threshold_db': -10.0, 'time_percentage': 1.0},
        {'id': 'is_limit', 'type': 'interference_to_signal', 'threshold_db': 10.0, 'time_percentage': 1.0},
    ]
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    analyzer = RadioLinkAnalyzer(scenario, study)
    report = analyzer.preflight_report()
    assert report['global_trj_read_indices'] == [0, 1]
    batch = next(analyzer.iter_results())
    assert batch.satellite_indices.tolist() == [1]
    assert batch.visible_mask.shape == (1, 2, 1)
    assert batch.radio_eligible_mask[0, 0, 0]
    assert np.isfinite(batch.received_power_dbw[0, 0, 0])
    assert np.isfinite(batch.interference_dbw[0, 0])
    assert np.isfinite(batch.in_db[0, 0])
    assert np.isfinite(batch.is_db[0, 0])
    # The second point is not a receiver for this link and must not receive power.
    assert not np.isfinite(batch.received_power_dbw[0, 1, 0])
    summary = analyzer.run()
    assert [x['status'] for x in summary['protection_criteria']] == ['evaluated', 'evaluated']
    # A single frame has no measurable elapsed-time coverage.
    assert summary['protection_criteria'][1]['ground_points'][0]['passed'] is None
    assert summary['protection_criteria'][1]['ground_points'][0]['frame_exceedance_percentage'] == 0.0



def test_radio_link_separates_wanted_service_from_interference_visibility(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({'power_dbw': 30.0})
    # The satellite is authorised to serve G90, not G0. It is nevertheless
    # geometrically visible from G0 and can therefore interfere with RX0.
    scenario_data['satellite_allowed_ground_points'] = {'SAT-1': ['G90']}
    scenario_data['links'] = [
        {'id': 'interferer', 'type': 'satellite_to_ground', 'role': 'interference',
         'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
         'ground_point_ids': ['G0']},
        {'id': 'wanted', 'type': 'satellite_to_ground', 'role': 'wanted',
         'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
         'ground_point_ids': ['G0']},
    ]
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    batch = next(RadioLinkAnalyzer(scenario, study).iter_results())
    assert batch.visible_mask[0, 0, 0]
    assert not batch.service_mask[0, 0, 0]
    assert batch.interference_eligible_mask[0, 0, 0]
    assert not batch.wanted_eligible_mask[0, 0, 0]
    assert batch.radio_eligible_mask[0, 0, 0]
    assert np.isfinite(batch.interference_dbw[0, 0])
    assert batch.wanted_signal_dbw[0, 0] == -np.inf


def test_radio_link_pipeline_keeps_ngso_and_gso_global_indices_separate(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer
    path, _ = _write_interleaved_population_fixture(tmp_path)
    scenario_data = {
        'schema': 'satellitic.scenario', 'schema_version': 2,
        'scenario': {'name': 'radio-interleaved-index-audit'},
        'simulation': {'trajectory': str(path)},
        'environment': {'primary_body': 'Earth', 'body_shape': 'sphere',
            'reference_radius_m': 6378137.0,
            'body_orientation': {'model': 'uniform_rotation', 'spin_axis_inertial': [0,0,1],
                'angular_rate_rad_s': 0.0, 'prime_meridian_angle_rad': 0.0}},
        'selection': {'satellite_group': 'ngso'},
        'satellite_groups': {
            'ngso': {'selection': {'parent': 'Earth', 'types': ['Satellite'], 'name_contains': 'NGSO'}},
            'gso': {'selection': {'parent': 'Earth', 'types': ['Satellite'], 'name_contains': 'GSO-1'}},
        },
        'terrestrial_points': [{'id': 'G0', 'longitude_deg': 0.0, 'latitude_deg': 0.0,
            'receiver_station_ids': ['RX']}],
        'stations': {
            'TX': {'transmitter': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6, 'power_dbw': 20.0}},
            'RX': {'receiver': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6}},
        },
        'links': [{'id': 'ngso-to-rx', 'type': 'satellite_to_ground', 'role': 'interference',
            'satellite_group': 'ngso', 'transmitter_station_id': 'TX',
            'receiver_station_id': 'RX', 'ground_point_ids': ['G0']}],
        'baseline': {'ngso_gso_avoidance': {'angle_deg': 1.0, 'gso_group': 'gso', 'backend': 'numpy'}},
    }
    study_data = {'schema': 'satellitic.study', 'schema_version': 1,
        'study': {'name': 'interleaved-radio'},
        'visibility': {'service_elevation_min_deg': 0.0, 'victim_visibility_min_deg': 0.0},
        'execution': {'chunk_frames': 1, 'realizations': 1, 'assignment_sampling': 'per_frame', 'seed': 1}}
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    analyzer = RadioLinkAnalyzer(scenario, study)
    preflight = analyzer.preflight_report()
    assert preflight['global_trj_read_indices'] == [0, 1, 3, 4]
    assert preflight['link_satellite_indices']['ngso-to-rx'] == [1, 3]
    assert preflight['gso_comparison_indices'] == [4]
    batch = next(analyzer.iter_results())
    assert batch.satellite_indices.tolist() == [1, 3]
    assert batch.diagnostics['read_global_indices'] == [0, 1, 3, 4]
    # NGSO-A is aligned with the GSO source as seen from G0 and is excluded;
    # NGSO-B remains independently eligible.
    assert not batch.avoidance_mask[0, 0, 0]
    assert batch.avoidance_mask[0, 0, 1]


def test_radio_link_pipeline_requires_and_applies_explicit_propagation_adapter(tmp_path):
    import pytest
    from satellitic.analysis import RadioLinkAnalyzer, RadioLinkError
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({'power_dbw': 30.0})
    scenario_data['links'] = [{
        'id': 'sat_to_rx0', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
        'ground_point_ids': ['G0'], 'propagation_model': 'test_loss'
    }]
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    with pytest.raises(RadioLinkError, match='not injected'):
        next(RadioLinkAnalyzer(scenario, study).iter_results())
    calls = []
    def model(**kwargs):
        calls.append(kwargs)
        return np.full_like(kwargs['elevation_deg'], 3.0, dtype=float)
    result = next(RadioLinkAnalyzer(scenario, study, propagation_models={'test_loss': model}).iter_results())
    assert calls and calls[0]['frequency_hz'] == 10e9
    assert np.isfinite(result.received_power_dbw[0, 0, 0])
    assert result.diagnostics['read_global_indices'] == [0, 1]


def test_compiled_radio_study_runner_binds_profile_and_returns_manifest(tmp_path):
    from satellitic.analysis import RadioStudyRunner, PropagationOutput
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({'power_dbw': 30.0})
    scenario_data['links'] = [{
        'id': 'sat_to_rx0', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
        'ground_point_ids': ['G0'], 'propagation_profile': 'test_gas'
    }]
    scenario = AnalysisScenario.from_json(scenario_data)
    study_data['schema_version'] = 2
    scenario_data['protection_criteria'] = [
        {'id': 'legacy_limit', 'type': 'interference_to_noise', 'threshold_db': -100.0, 'time_percentage': 0.0}
    ]
    study_data['protection'] = {'criteria': [
        {'id': 'study_limit', 'type': 'interference_to_noise', 'threshold_db': 100.0, 'time_percentage': 100.0}
    ]}
    study_data['statistics'] = {'metrics': ['I/N'], 'percentiles': [90]}
    study_data['propagation'] = {
        'profiles': {'test_gas': {'model': 'custom.test-gas', 'mode': 'deterministic'}},
        'assignments': {}
    }
    study = StudyRecipe.from_json(study_data)

    def adapter(*, profile, context, **kwargs):
        geometry = kwargs['geometry']
        assert geometry.distance_m.shape == kwargs['elevation_deg'].shape
        assert geometry.satellite_position_relative_m.shape[-1] == 3
        assert geometry.ground_position_body_fixed_m.shape == (3,)
        return PropagationOutput(
            attenuation_db=np.full_like(kwargs['elevation_deg'], 3.0),
            model=profile.model, mode=profile.mode, edition=profile.edition,
            diagnostics={'test_adapter': True},
        )

    runner = RadioStudyRunner(
        scenario, study, propagation_adapters={'test_gas': adapter},
        model_registry=lambda _: (_ for _ in ()).throw(KeyError()),
    )
    preflight = runner.preflight_report()
    assert preflight['study_plan']['link_propagation_assignments'] == {'sat_to_rx0': 'test_gas'}
    assert preflight['study_plan']['protection_criteria_count'] == 1
    result = runner.run()
    assert result.status == 'radio_link_analysis_complete'
    assert result.analysis['frames'] == 1
    assert [x['id'] for x in result.analysis['protection_criteria']] == ['study_limit']
    assert result.analysis['statistics']['requested_percentiles'] == [90]
    assert 'is_db' not in result.analysis['statistics']
    assert result.manifest['study_plan']['propagation']['profiles']['test_gas']['model'] == 'custom.test-gas'


def test_radio_link_integrates_frequency_dependent_spectral_propagation(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer, free_space_path_loss_db
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({
        'emission_mask': [
            {'offset_hz': -4e6, 'bin_width_hz': 2e6, 'psd_dbw_per_hz': -100.0},
            {'offset_hz': 4e6, 'bin_width_hz': 2e6, 'psd_dbw_per_hz': -100.0},
        ]
    })
    scenario_data['stations']['RX0']['receiver'].update({
        'filter_mask': [
            {'offset_hz': -4e6, 'bin_width_hz': 2e6, 'gain_db': 0.0},
            {'offset_hz': 4e6, 'bin_width_hz': 2e6, 'gain_db': 0.0},
        ]
    })
    scenario_data['links'] = [{
        'id': 'spectral-interferer', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
        'ground_point_ids': ['G0'], 'propagation_model': 'frequency_selective'
    }]
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    calls = []

    def frequency_selective_model(**kwargs):
        frequency = float(kwargs['frequency_hz'])
        calls.append((frequency, np.asarray(kwargs['distance_m']).copy()))
        loss = 0.0 if frequency < 10e9 else 20.0
        return np.full_like(kwargs['elevation_deg'], loss, dtype=float)

    analyzer = RadioLinkAnalyzer(
        scenario, study, propagation_models={'frequency_selective': frequency_selective_model}
    )
    spectral_preflight = analyzer.preflight_report()['spectral_coupling']['spectral-interferer']
    assert spectral_preflight['method'] == 'mask_integrated_gauss_legendre'
    assert spectral_preflight['quadrature_order'] == 3
    assert spectral_preflight['frequency_component_count'] == 6
    result = next(analyzer.iter_results())
    nodes, weights = np.polynomial.legendre.leggauss(3)
    expected_frequencies = np.concatenate((9.996e9 + 1e6*nodes, 10.004e9 + 1e6*nodes))
    assert [x[0] for x in calls] == pytest.approx(expected_frequencies)
    distance = calls[0][1]
    component_power_w = np.concatenate((1e6*weights*10**-10, 1e6*weights*10**-10))
    expected_w = 0.0
    for frequency, power_w in zip(expected_frequencies, component_power_w):
        loss_db = 0.0 if frequency < 10e9 else 20.0
        expected_w += power_w * 10**(-free_space_path_loss_db(distance, frequency)/10) * 10**(-loss_db/10)
    expected_dbw = 10*np.log10(expected_w)
    assert result.received_power_dbw[0, 0, 0] == pytest.approx(expected_dbw, abs=1e-8)


@pytest.mark.pyitu
def test_radio_link_uses_batched_pyitu_adapter_for_spectral_mask(tmp_path):
    pytest.importorskip('pyitu')
    from satellitic.analysis import (
        RadioLinkAnalyzer, PropagationAdapter, PropagationProfile, PyITUP676BatchAdapter,
    )
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({
        'emission_mask': [
            {'offset_hz': -4e6, 'bin_width_hz': 2e6, 'psd_dbw_per_hz': -100.0},
            {'offset_hz': 4e6, 'bin_width_hz': 2e6, 'psd_dbw_per_hz': -100.0},
        ]
    })
    scenario_data['stations']['RX0']['receiver'].update({
        'filter_mask': [
            {'offset_hz': -4e6, 'bin_width_hz': 2e6, 'gain_db': 0.0},
            {'offset_hz': 4e6, 'bin_width_hz': 2e6, 'gain_db': 0.0},
        ]
    })
    scenario_data['links'] = [{
        'id': 'p676-spectral', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
        'ground_point_ids': ['G0'], 'propagation_model': 'p676'
    }]
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    provider_calls = []

    def ray_provider(**kwargs):
        provider_calls.append(kwargs)
        return {
            'pressure_dry_hpa': np.asarray([[[800.0, 500.0]]]),
            'vapour_pressure_hpa': np.asarray([[[10.0, 1.0]]]),
            'temperature_k': np.asarray([[[280.0, 250.0]]]),
            'segment_length_km': np.asarray([[[1.0, 1.0]]]),
        }

    profile = PropagationProfile(
        id='p676', model='itu-r-p.676-13-annex-1', edition='13', backend='numpy'
    )
    adapter = PropagationAdapter(profile, PyITUP676BatchAdapter(ray_provider))
    batch = next(RadioLinkAnalyzer(
        scenario, study, propagation_models={'p676': adapter}
    ).iter_results())
    assert len(provider_calls) == 1
    assert np.isfinite(batch.received_power_dbw[0, 0, 0])
    records = batch.diagnostics['propagation']
    assert len(records) == 6
    assert sorted(x['frequency_hz'] for x in records) == pytest.approx(
        sorted([9.996e9 + 1e6*x for x in np.polynomial.legendre.leggauss(3)[0]]
               + [10.004e9 + 1e6*x for x in np.polynomial.legendre.leggauss(3)[0]])
    )


def test_user_supplied_elevation_pfd_mask_bypasses_mask_assessment_and_is_reported(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer, ElevationPFDMask
    mask = ElevationPFDMask.from_config({"points": [
        {"elevation_deg": 0, "pfd_dbw_m2_mhz": -130},
        {"elevation_deg": 90, "pfd_dbw_m2_mhz": -110},
    ]})
    np.testing.assert_allclose(mask.evaluate([0, 45, 90]), [-130, -120, -110])

    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({'power_dbw': 30.0})
    scenario_data['links'] = [{
        'id': 'masked-link', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
        'ground_point_ids': ['G0']
    }]
    study_data['protection'] = {'pfd_mask': {'points': [
        {'elevation_deg': 0, 'pfd_dbw_m2_mhz': -180},
        {'elevation_deg': 90, 'pfd_dbw_m2_mhz': -180},
    ]}}
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    analyzer = RadioLinkAnalyzer(scenario, study)
    result = analyzer.run()
    assert result['mask_assessment']['status'] == 'skipped_user_mask_supplied'
    assert result['pfd_mask']['source'] == 'user_supplied'
    batch = next(analyzer.iter_results())
    assert np.isfinite(batch.received_power_dbw[0, 0, 0])
    unmasked_study_data = dict(study_data)
    unmasked_study_data.pop('protection')
    unmasked = RadioLinkAnalyzer(scenario, StudyRecipe.from_json(unmasked_study_data))
    unmasked_batch = next(unmasked.iter_results())
    assert batch.received_power_dbw[0, 0, 0] < unmasked_batch.received_power_dbw[0, 0, 0]


def test_radio_link_pipeline_integrates_deterministic_receiver_pointing_sweep(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    # Three frames with one-frame chunks exercise append order across spool files.
    earth = np.asarray([1.2e5, -3.4e5, 5.6e5], dtype='<f8')
    satellite = earth + np.asarray([6378137.0 + 600e3, 0.0, 0.0], dtype='<f8')
    positions = np.tile(np.stack([earth, satellite])[None, :, :], (3, 1, 1))
    flags = 1 | 2 | (1 << 5)
    with (tmp_path / 'mini.trj').open('wb') as trajectory_file:
        trajectory_file.write(b'TRJX')
        trajectory_file.write(struct.pack('<iiiid', 3, flags, 2, 3, 10.0))
        trajectory_file.write(np.asarray([1, 3], dtype=np.uint8).tobytes())
        trajectory_file.write(positions.tobytes())
        trajectory_file.write(np.zeros_like(positions).tobytes())
    scenario_data['stations']['TX']['transmitter'].update({'power_dbw': 30.0})
    scenario_data['stations']['RX0']['antenna'] = {
        'pattern': {'type': 'constant', 'gain_dbi': 0.0}}
    scenario_data['links'] = [{
        'id': 'interferer', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0', 'ground_point_ids': ['G0']}]
    scenario = AnalysisScenario.from_json(scenario_data)
    scratch = tmp_path / 'pointing-scratch'
    scratch.mkdir()
    study_data['pointing_sweep'] = {
        'enabled': True, 'azimuth_range_deg': [0.0, 360.0],
        'elevation_range_deg': [0.0, 90.0], 'azimuth_step_deg': 90.0,
        'elevation_step_deg': 45.0, 'objective_percentile': 100.0,
        'refine_levels': 0, 'time_chunk_size': 1,
        'temporary_directory': str(scratch)}
    study = StudyRecipe.from_json(study_data)
    analyzer = RadioLinkAnalyzer(scenario, study)
    batch = next(analyzer.iter_results())
    assert batch.pointing_sweep is not None
    result = batch.pointing_sweep['G0']
    assert result['status'] == 'ok'
    assert result['worst_case_in_db'] == pytest.approx(batch.in_db[0, 0])
    assert result['objective_percentile'] == 100.0
    assert len(result['evaluated_orientations']) == 12
    summary = analyzer.run()
    assert summary['pointing_sweep']['worst_batch_result_by_ground_point']['G0']['status'] == 'ok'
    assert summary['pointing_sweep']['storage']['backend'] == 'temporary_memmap'
    assert summary['pointing_sweep']['storage']['temporary_storage_bytes'] > 0
    assert summary['frames'] == 3
    assert summary['pointing_sweep']['batch_count'] == 3
    assert list(scratch.iterdir()) == []  # scratch files are removed after the global pass


def test_radio_link_performance_profile_separates_geometry_and_propagation(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['stations']['TX']['transmitter'].update({'power_dbw': 30.0})
    scenario_data['links'] = [{
        'id': 'profiled-link', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
        'ground_point_ids': ['G0'], 'propagation_model': 'profiled_loss'
    }]
    study_data['performance'] = {'profiling': True}
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    calls = []

    def model(**kwargs):
        calls.append(kwargs)
        return np.full_like(kwargs['elevation_deg'], 2.5, dtype=np.float64)

    summary = RadioLinkAnalyzer(
        scenario, study, propagation_models={'profiled_loss': model}
    ).run()
    profile = summary['performance_profile']
    assert profile['enabled'] is True
    assert profile['stages']['geometry_ground_transform']['calls'] == 1
    assert profile['stages']['geometry_satellite_ground_links']['calls'] == 1
    assert profile['stages']['propagation_adapter']['calls'] == 1
    assert profile['stages']['link_budget_and_power_accumulation']['calls'] == 1
    assert calls and profile['stages']['propagation_adapter']['seconds'] >= 0.0


def test_radio_link_performance_profile_is_opt_in(tmp_path):
    from satellitic.analysis import RadioLinkAnalyzer
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['links'] = [{
        'id': 'unprofiled-link', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_station_id': 'TX', 'receiver_station_id': 'RX0',
        'ground_point_ids': ['G0']
    }]
    summary = RadioLinkAnalyzer(
        AnalysisScenario.from_json(scenario_data), StudyRecipe.from_json(study_data)
    ).run()
    assert summary['performance_profile'] is None


def test_station_groups_share_radio_configuration_for_satellites_and_ground_points(tmp_path):
    """A group-level radio template is applied to all trajectory/ground members."""
    from satellitic.analysis import RadioLinkAnalyzer
    path, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['schema_version'] = 2
    scenario_data['simulation']['trajectory'] = str(path)
    scenario_data['selection'] = {'satellite_parent': 'Earth'}
    scenario_data['stations'] = {}
    scenario_data['satellite_station_assignments'] = {}
    scenario_data['terrestrial_points'] = [
        {'id': 'G0', 'longitude_deg': 0, 'latitude_deg': 0, 'height_m': 20},
        {'id': 'G90', 'longitude_deg': 0, 'latitude_deg': 0, 'height_m': 30},
    ]
    scenario_data['station_groups'] = {
        'system_A': {
            'type': 'satellite',
            'selection': {'parent': 'Earth', 'name_prefix': 'SAT-'},
        },
        'fs_network': {
            'type': 'terrestrial',
            'point_ids': ['G0', 'G90'],
        },
    }
    scenario_data['radio_defaults'] = {
        'transmitter': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6},
        'receiver': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6},
        'antenna': {'type': 'constant', 'gain_dbi': 0.0},
    }
    scenario_data['station_groups']['system_A']['radio_defaults'] = {
        'transmitter': {'power_dbw': 30.0},
        'antenna': {'gain_dbi': 5.0},
    }
    scenario_data['station_groups']['fs_network']['radio_defaults'] = {
        'receiver': {'noise_figure_db': 3.0},
        'antenna': {'gain_dbi': 25.0},
    }
    scenario_data['radio_systems'] = {
        'A_TX': {
            'role': 'transmitter', 'station_group_id': 'system_A',
            'transmitter': {},
        },
        'FS_RX': {
            'role': 'receiver', 'station_group_id': 'fs_network',
            'receiver': {},
        },
    }
    scenario_data['links'] = [{
        'id': 'A-to-FS-network', 'type': 'satellite_to_ground', 'role': 'interference',
        'transmitter_group_id': 'system_A', 'transmitter_radio_system_id': 'A_TX',
        'receiver_group_id': 'fs_network', 'receiver_radio_system_id': 'FS_RX',
    }]
    scenario = AnalysisScenario.from_json(scenario_data)
    study = StudyRecipe.from_json(study_data)
    analyzer = RadioLinkAnalyzer(scenario, study)
    assert analyzer.candidate_names == ['SAT-1']
    assert len(analyzer._resolved) == 1
    _, _, txid, rxid, tx, rx, point_idx = analyzer._resolved[0]
    assert txid == '__group__:system_A:A_TX'
    assert rxid == '__group__:fs_network:FS_RX'
    assert tx['power_dbw'] == 30.0
    assert rx['noise_figure_db'] == 3.0
    np.testing.assert_array_equal(point_idx, [0, 1])
    batch = next(analyzer.iter_results())
    assert batch.received_power_dbw.shape == (1, 2, 1)
    assert np.isfinite(batch.received_power_dbw[0, 0, 0])
    assert np.isfinite(batch.received_power_dbw[0, 1, 0])


def test_station_group_rejects_unknown_terrestrial_members(tmp_path):
    path, scenario_data, _ = _write_fixture(tmp_path)
    scenario_data['schema_version'] = 2
    scenario_data['simulation']['trajectory'] = str(path)
    scenario_data['station_groups'] = {
        'bad_ground_group': {'type': 'terrestrial', 'point_ids': ['DOES_NOT_EXIST']}
    }
    from satellitic.analysis import ScenarioError
    with pytest.raises(ScenarioError, match='unknown terrestrial points'):
        AnalysisScenario.from_json(scenario_data)


def test_itu_antenna_model_does_not_silently_fall_back_to_isotropic():
    from satellitic.analysis.link_pipeline import _pattern, RadioLinkError
    with pytest.raises(RadioLinkError, match='no pyitu antenna adapter'):
        _pattern({'antenna': {'model': 'itu-r-f.1245-3', 'diameter_m': 0.6}})


def test_global_and_individual_radio_systems_work_without_station_groups(tmp_path):
    """Global defaults and per-station overrides do not require group membership."""
    _, scenario_data, study_data = _write_fixture(tmp_path, dtype=np.float64)
    scenario_data['simulation']['trajectory'] = str(tmp_path / 'mini.trj')
    scenario_data['satellites'] = {'SAT-1': {'radio_systems': ['TX_SYS']}}
    scenario_data['radio_defaults'] = {
        'transmitter': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6, 'power_dbw': 10.0},
        'receiver': {'frequency_hz': 10e9, 'bandwidth_hz': 10e6, 'noise_figure_db': 7.0},
        'antenna': {'type': 'constant', 'gain_dbi': 0.0},
    }
    scenario_data['stations']['TX']['transmitter'] = {'power_dbw': 30.0}
    scenario_data['stations']['TX']['antenna'] = {'type': 'constant', 'gain_dbi': 12.0}
    scenario_data['stations']['RX0']['receiver'] = {'noise_figure_db': 3.0}
    scenario_data['radio_systems'] = {
        'TX_SYS': {'role': 'transmitter', 'station_id': 'TX'},
        'RX_SYS': {'role': 'receiver', 'station_id': 'RX0'},
    }
    scenario_data['links'] = [{
        'id': 'standalone-station-link', 'type': 'satellite_to_ground',
        'transmitter_radio_system_id': 'TX_SYS', 'receiver_radio_system_id': 'RX_SYS',
        'ground_point_ids': ['G0'],
    }]
    scenario = AnalysisScenario.from_json(scenario_data)
    assert scenario.station_groups == {}
    assert scenario.stations['TX']['transmitter'] == {
        'frequency_hz': 10e9, 'bandwidth_hz': 10e6, 'power_dbw': 30.0,
    }
    assert scenario.stations['RX0']['receiver'] == {
        'frequency_hz': 10e9, 'bandwidth_hz': 10e6, 'noise_figure_db': 3.0,
    }
    assert scenario.stations['TX']['antenna']['gain_dbi'] == 12.0
    assert scenario.radio_systems['TX_SYS']['station_id'] == 'TX'
    assert scenario.radio_systems['RX_SYS']['station_id'] == 'RX0'
    from satellitic.analysis import RadioLinkAnalyzer
    analyzer = RadioLinkAnalyzer(scenario, StudyRecipe.from_json(study_data))
    assert analyzer.candidate_names == ['SAT-1']
    batch = next(analyzer.iter_results())
    assert np.isfinite(batch.received_power_dbw[0, 0, 0])
