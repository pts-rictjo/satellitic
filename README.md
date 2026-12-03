# Satellitic

A collection of tools for satellite assessments

[!\[License](https://img.shields.io/github/license/Qiskit/qiskit.svg?)](https://opensource.org/licenses/Apache-2.0)
[!\[PyPI Downloads](https://static.pepy.tech/personalized-badge/satellitic?period=total\&units=INTERNATIONAL\_SYSTEM\&left\_color=BLACK\&right\_color=GREEN\&left\_text=downloads)](https://pepy.tech/projects/satellitic)

Take note that while this package aims to introduce simulation methods many of the derived statistical properties does not require full simulations. The reason is that satellite movements are well modelled by assuming that they are ergodic. Thus time averages are equal to ensemble averages.

## Install

Install the package using :

```
pip install satellitic
```

## Example

In order to create a similar image as this:
!\[text](https://raw.githubusercontent.com/pts-rictjo/satellitic/674bec3d24d930ecb37ec6bdce9e4cd7c238a03e/examples/cofreq\_heatmap.png)

place the content of this projects data folder in you run root and execute the below code

```
from satellitic.init import ALL\_CELESTRAK\_GROUPS,PREFERRED\_BANDS
import satellitic.simulation as satsim

out = satsim.run\_snapshot\_simulation(
            out\_dir="sim\_20251212\_dev",
            groups=ALL\_CELESTRAK\_GROUPS,	# CELESTRAK\_GROUPS,
            local\_tle\_file="tle\_local.txt", 	# LOCAL\_TLE\_FALLBACK,
            N\_target=10000,               	# set to 35000 for full-scale runs (ensure resources)
            grid\_nlat=120,
            grid\_nlon=240,
            model="multibeam",
            n\_beams\_per\_sat=7,
            beam\_half\_angle\_deg=0.8,
            beam\_pattern="hex",
            beam\_max\_tilt\_deg=10.0,
            beam\_gain\_model="gaussian",
            gain\_threshold=0.25,
            frequency\_band="E-band",
            preferred\_bands=PREFERRED\_BANDS,
            chunk\_sat=256,
            chunk\_ground=20000,
            use\_gpu\_if\_available=False,   # set True if you installed cupy
            compute\_power\_map = False,
            do\_random\_sampling = True,
        )
print("Simulation finished. Outputs:", out)

import pandas as pd
tdf = pd.concat( ( pd.read\_csv(out\['total\_csv']),	pd.read\_csv(out\['pref\_csv']), pd.read\_csv(out\['cofreq\_csv']),	pd.read\_csv(out\['nvis\_csv'])) )
print ( tdf .describe() )
```

# Forcing qt5 in VisPy

```
>>> from vispy import app
... print(app.use\_app('pyqt5', True))  # force PyQt5
```

# To view an orbital simulation

Note that the streaming 3D vispy visualisation cannot handle huge amounts of satellites. Test with a small tle file and then offload to the trajectory file

```
>>> from satellitic.simulation import newtonian\_simulator
ImportSuccess: HAS JAX IN ENVIRONMENT
>>> newtonian\_simulator( run\_parameters  = { 'dt':5e1,
            'Nsteps':None ,
            'steps\_per\_frame':100 ,
            'mass\_epsilon':None ,
            'mass\_rule':None } ,
    satellite\_topology  = {'Earth':'data/local\_small\_tle.txt'} )
```

To write a trajectory file you can specify

```
>>> newtonian\_simulator( run\_parameters  = { 'dt':5e1,
            'Nsteps':None ,
            'steps\_per\_frame':100 ,
            'mass\_epsilon':None ,
            'mass\_rule':None } ,
    satellite\_topology  = {'Earth':'data/local\_small\_tle.txt'} ,
    bAnimated = True , bWriteTrajectory = True,
    trajectory\_filename = "trajectory.trj", bVerbose = False )
```

# Creating a TLE file from default system definitions

If you have access to the SRS database then this method will create TLE:s from it:

```
    from satellitic.constellation import SRSDatabase, get\_active\_constellations, build\_unique\_satellite\_rows, generate\_tle\_file\_from\_srs\_df

    path\_ = "Data/Satellit/SRS/srs3048/"

    mdb\_files = \[
        path\_ + "srs3048\_part1of4.mdb",
        path\_ + "srs3048\_part2of4.mdb",
        path\_ + "srs3048\_part3of4.mdb",
        path\_ + "srs3048\_part4of4.mdb",
    ]

    db = SRSDatabase(mdb\_files)
    db .show\_table("geo")
    db .show\_table("orbit\_set")

    df = get\_active\_constellations(db)
    df = build\_unique\_satellite\_rows( df )

    generate\_tle\_file\_from\_srs\_df( df , filename="srs3048.tle" )
```

# Running a non-visual GPU chunked simulation using dictionary defined satellites

A viable dictionary can be supplied to the below defined function satellite topology (instead of a tle file name). The dictionaries of the systems as defined in the [ITU defintions](https://www.itu.int/md/R23-WP5C-C-0142/en) are already included as defaults:

```
from satellitic.constants import systems\_5Cs142dE
if \_\_name\_\_=='\_\_main\_\_':
    selection		= \['A','B','D']
    systems = { s\_:systems\_5Cs142dE\[s\_] for s\_ in selection }
    print ( systems )
```

These can be directly supplied to simulator functions:

```
from satellitic.simulator import jax\_chunked\_simulator
jax\_chunked\_simulator( \\
    run\_parameters = { 'dt':5e-1,
            'Nframes': 20000 ,
            'steps\_per\_frame':100 ,
            'write positions'  : True  ,
            'write velocities' : False ,
            'write masses'     : False } ,
    satellite\_topology  = { 'Earth':systems } ,
    bWriteTrajectory = True, trajectory\_filename = None ,
    bVerbose = True )
```



# DEVELOPMENT SECTION : RESTRUCTURING OF THE SIMULATOR AND ANALYSIS SOCKETS


## Main simulator entry point

See [`doc/main\_simulator.md`](doc/main_simulator.md) for the new orchestration API, coordinate-frame convention, defaults, and output-file layout. The implementation is in `satellitic.main\_simulator.main\_simulator` and reuses the existing JAX propagation core.

## Definition builder and main simulator

The new `satellitic.builder.build\_simulation` layer resolves standard Solar-system
presets and independent overrides for universe constants, celestial-body
properties, topology, and initial Cartesian conditions. It preserves the
existing five-field body records and dictionary/TLE satellite input conventions.
See [`doc/main\_simulator.md`](doc/main_simulator.md) for examples and validation
rules. The builder stops before JAX propagation; `main\_simulator` consumes its
resolved `Starsystem` and continues to use the existing integration routines.

