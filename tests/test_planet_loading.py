from load_planet_profile import load_planet_profile

earth = load_planet_profile(
    "Earth",
    epoch_tdb_jd=2451545.0
)

kwargs = earth.build_kwargs()

print(kwargs)


import numpy as np
from satellitic.constants import systems_5Cs142dE

selection		= ['A','B','D']
systems = { s_:systems_5Cs142dE[s_] for s_ in selection }
print ( systems )

from satellitic_local.simulator import jax_chunked_simulator as jax_chunked_simulator_local

# Och sedan använda profilen i simulatorn :
from satellitic_local.main_simulator import main_simulator

details = main_simulator(
    run_parameters={
        "dt": 10.0,
        "Nframes": 1000,
        "steps_per_frame": 10000,
    },
    **earth.build_kwargs(),
    satellite_topology={
        "Earth": systems
    },
    coordinate_frame="ssb_icrf",
    bWriteTrajectory=True,
    bVerbose=False,
    return_details=True,
)

print(details)
print(details['state'].r)
print( np.sqrt(np.sum( (details['state'].r - details['state'].r[0])**2,1)) )
#print( np.sqrt(np.sum(np.diff(details['state'].r)**2,0)) )

