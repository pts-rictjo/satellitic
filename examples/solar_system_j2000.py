"""Build the J2000 major-body Solar System and attach existing LEO systems."""
from satellitic import load_solar_system, compare_states_to_horizons
from satellitic.constants import systems_5Cs142dE
from satellitic.main_simulator import main_simulator
import numpy as np


if __name__ == "__main__":
    solar = load_solar_system()  # JD(TDB) 2451545.0
    systems = {key: systems_5Cs142dE[key] for key in ("A", "B", "D")}

    details = main_simulator(
        run_parameters={
            "dt": 0.5,
            "Nframes": 100,
            "steps_per_frame": 100,
            "write positions": True,
            "write velocities": True,
        },
        **solar.build_kwargs(),
        satellite_topology={"Earth": systems},
        coordinate_frame="ssb_icrf",
        return_details=True,
    )
    solar.write("solar_system_j2000_initial_conditions.json")

    # Compare only the standard major bodies; artificial constellation objects
    # are not targets in the packaged Horizons topology.
    state = details["state"]
    _, _, _, _, particle_names = details["built_simulation"].run_system.phase_state()
    simulated = {
        str(name): {
            "position_m": np.asarray(state.r)[i].tolist(),
            "velocity_m_s": np.asarray(state.v)[i].tolist(),
        }
        for i, name in enumerate(particle_names)
        if str(name) in solar.system_topology
    }
    final_epoch = solar.metadata["epoch_tdb_jd"] + details["simulated_time_s"] / 86400.0
    comparison = compare_states_to_horizons(simulated, final_epoch)
    print("Earth position error [m]:", comparison["comparisons"]["Earth"]["position_error_m"])
