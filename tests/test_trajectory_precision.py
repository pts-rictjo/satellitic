import struct

import numpy as np

from satellitic.iotools import TrajectoryManager
from satellitic.analysis import TrajectorySource


def _write(manager, path, precision="float64"):
    positions = np.array(
        [[1.4960000000000e11, -3.4e10, 5.6e10],
         [1.49600006378137e11, -3.4e10, 5.6e10]],
        dtype=np.float64,
    )
    velocities = np.array([[0.0, 29780.123456789, 0.0],
                           [0.0, 29780.987654321, 0.0]], dtype=np.float64)
    masses = np.array([5.9722e24, 1200.125], dtype=np.float64)
    writer = manager(
        str(path), particle_types=np.array([1, 3], dtype=np.uint8),
        particle_names=["Earth", "SAT-1"], dt_frame=10.0,
        version=3, precision=precision,
        flags=(TrajectoryManager.FLAG_POS | TrajectoryManager.FLAG_VEL |
               TrajectoryManager.FLAG_MASS),
    )
    writer.write_step(positions, velocities, masses)
    writer.close()
    return positions, velocities, masses


def test_trjx_v3_float64_roundtrip_and_analysis_reader(tmp_path):
    path = tmp_path / "precision64.trj"
    positions, velocities, masses = _write(TrajectoryManager, path)

    with path.open("rb") as f:
        assert f.read(4) == b"TRJX"
        version, flags, n, nt, dt = struct.unpack("<iiiid", f.read(24))
    assert version == 3
    assert flags & TrajectoryManager.FLAG_FLOAT64
    assert (n, nt, dt) == (2, 1, 10.0)

    source = TrajectorySource(path)
    assert source.position_dtype == np.dtype("<f8")
    batch = next(source.iter_batches(1))
    np.testing.assert_array_equal(batch.positions_m[0], positions)
    np.testing.assert_array_equal(batch.velocities_m_s[0], velocities)
    np.testing.assert_array_equal(batch.masses_kg[0], masses)

    reader = TrajectoryManager(str(path))
    reader.open_for_read()
    assert reader.get_frame(0).dtype == np.dtype("<f8")
    np.testing.assert_array_equal(reader.get_frame(0), positions)
    np.testing.assert_array_equal(reader.get_frame(0, "vel"), velocities)
    np.testing.assert_array_equal(reader.get_frame(0, "mass"), masses)
    steps, _, _, _, _ = reader.read_trj(str(path))
    np.testing.assert_array_equal(steps[0]["r"], positions)
    np.testing.assert_array_equal(steps[0]["v"], velocities)
    memmap_fields, _, _, _, _ = reader.read_trj_memmap_v2(str(path))
    np.testing.assert_array_equal(memmap_fields["r"][0], positions)
    np.testing.assert_array_equal(memmap_fields["v"][0], velocities)


def test_trjx_v3_float32_is_selectable(tmp_path):
    path = tmp_path / "precision32.trj"
    _write(TrajectoryManager, path, precision="float32")
    source = TrajectorySource(path)
    assert source.version == 3
    assert source.position_dtype == np.dtype("<f4")


def test_trjx_v2_remains_readable(tmp_path):
    path = tmp_path / "legacy_v2.trj"
    positions = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    writer = TrajectoryManager(
        str(path), particle_types=np.array([1], dtype=np.uint8),
        dt_frame=1.0, version=2, flags=TrajectoryManager.FLAG_POS,
    )
    writer.write_step(positions)
    writer.close()

    source = TrajectorySource(path)
    assert source.version == 2
    assert source.position_dtype == np.dtype("<f4")
    np.testing.assert_allclose(next(source.iter_batches(1)).positions_m[0], positions)


def test_float64_mixed_fields_with_odd_particle_count_and_frame_types(tmp_path):
    path = tmp_path / "mixed_fields.trj"
    n = 3
    flags = (TrajectoryManager.FLAG_POS | TrajectoryManager.FLAG_VEL |
             TrajectoryManager.FLAG_MASS | TrajectoryManager.FLAG_TYPE)
    writer = TrajectoryManager(
        str(path), particle_types=np.array([1, 3, 5], dtype=np.uint8),
        dt_frame=2.0, version=3, precision="float64", flags=flags,
    )
    positions = np.arange(9, dtype=np.float64).reshape(3, 3)
    velocities = positions + 100.25
    masses = np.array([1.5, 2.5, 3.5], dtype=np.float64)
    frame_types = np.array([1, 3, 5], dtype=np.uint8)
    for i in range(2):
        writer.write_step(positions + i, velocities + i, masses + i, frame_types)
    writer.close()

    source = TrajectorySource(path)
    batches = list(source.iter_batches(2))
    np.testing.assert_array_equal(batches[0].positions_m[0], positions)
    np.testing.assert_array_equal(batches[0].positions_m[1], positions + 1)
    np.testing.assert_array_equal(batches[0].velocities_m_s[1], velocities + 1)
    np.testing.assert_array_equal(batches[0].masses_kg[1], masses + 1)
    np.testing.assert_array_equal(batches[0].frame_types[1], frame_types)

    reader = TrajectoryManager(str(path))
    reader.open_for_read()
    np.testing.assert_array_equal(reader.get_frame(1, "vel"), velocities + 1)
    np.testing.assert_array_equal(reader.get_frame(1, "mass"), masses + 1)
    np.testing.assert_array_equal(reader.get_frame(1, "type"), frame_types)

    memmap_result, _, _, _, _ = reader.read_trj_memmap_v2(str(path))
    np.testing.assert_array_equal(memmap_result["r"][1], positions + 1)
    np.testing.assert_array_equal(memmap_result["type"][1], frame_types)



def test_trjx_batched_writer_is_byte_identical_to_frame_writer(tmp_path):
    n_frames, n_particles = 5, 3
    flags = (
        TrajectoryManager.FLAG_POS | TrajectoryManager.FLAG_VEL |
        TrajectoryManager.FLAG_MASS | TrajectoryManager.FLAG_TYPE
    )
    positions = np.arange(n_frames * n_particles * 3, dtype=np.float64).reshape(
        n_frames, n_particles, 3
    ) + 1.25e11
    velocities = positions / 1.0e7
    masses = np.array([1.5, 2.5, 3.5], dtype=np.float64)
    frame_types = np.tile(np.array([1, 3, 5], dtype=np.uint8), (n_frames, 1))

    common = dict(
        particle_types=np.array([1, 3, 5], dtype=np.uint8),
        particle_names=["Earth", "SAT-1", "SAT-2"],
        dt_frame=12.5,
        version=3,
        precision="float64",
        flags=flags,
    )
    repeated_path = tmp_path / "repeated.trj"
    repeated = TrajectoryManager(str(repeated_path), **common)
    for i in range(n_frames):
        repeated.write_step(
            positions[i], velocities[i], masses, frame_types[i]
        )
    repeated.close()

    batch_path = tmp_path / "batch.trj"
    batched = TrajectoryManager(str(batch_path), **common)
    batched.write_batch(positions, velocities, masses, frame_types)
    batched.close()

    assert repeated_path.read_bytes() == batch_path.read_bytes()

    reader = TrajectoryManager(str(batch_path))
    reader.open_for_read()
    assert reader.Nt == n_frames
    for i in range(n_frames):
        np.testing.assert_array_equal(reader.get_frame(i), positions[i])
        np.testing.assert_array_equal(reader.get_frame(i, "vel"), velocities[i])
        np.testing.assert_array_equal(reader.get_frame(i, "mass"), masses)
        np.testing.assert_array_equal(reader.get_frame(i, "type"), frame_types[i])


def test_trjx_batched_writer_supports_positions_only_float32(tmp_path):
    n_frames, n_particles = 3, 2
    positions = np.arange(n_frames * n_particles * 3, dtype=np.float64).reshape(
        n_frames, n_particles, 3
    )
    common = dict(
        particle_types=np.array([1, 3], dtype=np.uint8),
        dt_frame=1.0,
        version=3,
        precision="float32",
        flags=TrajectoryManager.FLAG_POS,
    )
    repeated_path = tmp_path / "positions_repeated.trj"
    repeated = TrajectoryManager(str(repeated_path), **common)
    for frame in positions:
        repeated.write_step(frame)
    repeated.close()

    batch_path = tmp_path / "positions_batch.trj"
    batched = TrajectoryManager(str(batch_path), **common)
    batched.write_batch(positions)
    batched.close()
    assert repeated_path.read_bytes() == batch_path.read_bytes()


def test_trjx_v3_float32_roundtrip_all_reader_paths(tmp_path):
    path = tmp_path / "precision32_all_fields.trj"
    flags = (TrajectoryManager.FLAG_POS | TrajectoryManager.FLAG_VEL |
             TrajectoryManager.FLAG_MASS | TrajectoryManager.FLAG_TYPE)
    positions = np.array([[1.25e6, -2.5e6, 3.75e6], [7.0e6, 8.0e6, 9.0e6]], dtype=np.float64)
    velocities = positions / 1000.0
    masses = np.array([5.0e24, 1250.5], dtype=np.float64)
    types = np.array([1, 3], dtype=np.uint8)
    writer = TrajectoryManager(
        str(path), particle_types=np.array([1, 3], dtype=np.uint8),
        dt_frame=5.0, version=3, precision="float32", flags=flags,
    )
    writer.write_step(positions, velocities, masses, types)
    writer.close()

    source = TrajectorySource(path)
    assert source.position_dtype == np.dtype("<f4")
    assert source.execution_dtype == np.dtype("<f4")
    batch = next(source.iter_batches(1))
    assert batch.positions_m.dtype == np.dtype("<f4")
    assert batch.velocities_m_s.dtype == np.dtype("<f4")
    assert batch.masses_kg.dtype == np.dtype("<f4")
    np.testing.assert_array_equal(batch.positions_m[0], positions.astype(np.float32))
    np.testing.assert_array_equal(batch.velocities_m_s[0], velocities.astype(np.float32))
    np.testing.assert_array_equal(batch.masses_kg[0], masses.astype(np.float32))
    np.testing.assert_array_equal(batch.frame_types[0], types)

    reader = TrajectoryManager(str(path))
    reader.open_for_read()
    assert reader.get_frame(0).dtype == np.dtype("<f4")
    assert np.dtype(reader.get_frame_jax(0).dtype) == np.dtype("float32")
    np.testing.assert_array_equal(reader.get_frame(0), positions.astype(np.float32))
    np.testing.assert_array_equal(reader.get_frame(0, "vel"), velocities.astype(np.float32))
    np.testing.assert_array_equal(reader.get_frame(0, "mass"), masses.astype(np.float32))
    np.testing.assert_array_equal(reader.get_frame(0, "type"), types)
    steps, _, _, _, _ = reader.read_trj(str(path))
    np.testing.assert_array_equal(steps[0]["r"], positions.astype(np.float32))
    memmap_fields, _, _, _, _ = reader.read_trj_memmap_v2(str(path))
    assert memmap_fields["r"].dtype == np.dtype("<f4")
    np.testing.assert_array_equal(memmap_fields["r"][0], positions.astype(np.float32))


def test_trajectory_execution_precision_is_resolved_once_and_can_be_overridden(tmp_path):
    path = tmp_path / "precision_policy.trj"
    _write(TrajectoryManager, path, precision="float32")

    automatic = TrajectorySource(path)
    assert automatic.requested_precision == "auto"
    assert automatic.position_dtype == np.dtype("<f4")
    assert automatic.execution_precision == "float32"
    assert automatic.effective_precision_dtype == np.dtype("<f4")

    promoted = TrajectorySource(path, precision="float64")
    assert promoted.position_dtype == np.dtype("<f4")
    assert promoted.execution_dtype == np.dtype("<f8")
    assert promoted.effective_precision_dtype == np.dtype("<f4")
    promoted_batch = next(promoted.iter_batches(1))
    assert promoted_batch.positions_m.dtype == np.dtype("<f8")

    downcast = TrajectorySource(path, precision="float32")
    assert downcast.execution_dtype == np.dtype("<f4")


def test_invalid_trajectory_execution_precision_is_rejected(tmp_path):
    path = tmp_path / "invalid_precision.trj"
    _write(TrajectoryManager, path, precision="float32")
    import pytest
    with pytest.raises(ValueError, match="precision must be"):
        TrajectorySource(path, precision="float16")


def test_legacy_visibility_kernel_preserves_float32_and_float64_inputs():
    from satellitic.visibility import visibility_percentiles

    for dtype in (np.float32, np.float64):
        result = visibility_percentiles(
            ground_points=np.asarray([[0.0, 0.0]], dtype=dtype),
            satellite_points=np.asarray([[0.0, 0.0, 500_000.0]], dtype=dtype),
        )
        assert np.dtype(result["elevation_deg"].dtype) == np.dtype(dtype)


def test_trj1_legacy_input_is_float32_and_auto_selects_float32(tmp_path):
    path = tmp_path / "legacy_trj1.trj"
    positions = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    writer = TrajectoryManager(
        str(path), particle_types=np.asarray([1, 3], dtype=np.uint8),
        dt_frame=1.0, version=1, precision="float64",
    )
    writer.write_step(positions)
    writer.close()

    source = TrajectorySource(path)
    assert source.version == 1
    assert source.position_dtype == np.dtype("<f4")
    assert source.execution_precision == "float32"
    np.testing.assert_array_equal(
        next(source.iter_batches(1)).positions_m[0], positions.astype(np.float32)
    )
