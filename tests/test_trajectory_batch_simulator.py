import numpy as np

from satellitic.constants import solarsystem
from satellitic.iotools import TrajectoryManager
from satellitic.main_simulator import main_simulator


def test_main_simulator_batched_snapshots_match_single_frame_output(tmp_path):
    run_parameters = {
        "dt": 0.1,
        "Nframes": 3,
        "steps_per_frame": 2,
        "write positions": True,
        "write velocities": True,
    }
    common = {
        "system_topology": solarsystem,
        "coordinate_frame": "ssb_icrf",
        "bWriteTrajectory": True,
        "bVerbose": False,
        "return_details": True,
    }

    single_path = tmp_path / "single.trj"
    batch_path = tmp_path / "batch.trj"
    single = main_simulator(
        **common,
        trajectory_filename=str(single_path),
        ledger_filename=str(tmp_path / "single.ledger.json"),
        run_parameters={**run_parameters, "trajectory_batch_frames": 1},
    )
    batched = main_simulator(
        **common,
        trajectory_filename=str(batch_path),
        ledger_filename=str(tmp_path / "batch.ledger.json"),
        run_parameters={**run_parameters, "trajectory_batch_frames": 2},
    )

    np.testing.assert_array_equal(single["state"].r, batched["state"].r)
    np.testing.assert_array_equal(single["state"].v, batched["state"].v)
    assert single["frames_written"] == batched["frames_written"] == 4

    single_reader = TrajectoryManager(str(single_path))
    single_reader.open_for_read()
    batch_reader = TrajectoryManager(str(batch_path))
    batch_reader.open_for_read()
    assert single_reader.Nt == batch_reader.Nt == 4
    np.testing.assert_array_equal(single_reader.positions, batch_reader.positions)
    np.testing.assert_array_equal(single_reader.velocities, batch_reader.velocities)
