"""Load a single planetary-centre profile as a Satellitic SolarSystemDefinition."""
from pathlib import Path
from .ephemeris import load_solar_system

PROFILE_DIR = Path(__file__).resolve().parent / "planets"

def set_profile_dir(directory: str):
    PROFILE_DIR = directory

def load_planet_profile(name: str, epoch_tdb_jd: float = 2451545.0):
    slug = name.strip().lower()
    topology = PROFILE_DIR / f"{slug}_topology.json"
    constants = PROFILE_DIR / f"{slug}_constants.json"
    if not topology.is_file() or not constants.is_file():
        available = sorted(p.stem.removesuffix("_topology") for p in PROFILE_DIR.glob("*_topology.json"))
        raise ValueError(f"Unknown planet {name!r}; available: {available}")
    return load_solar_system(
        epoch_tdb_jd=epoch_tdb_jd,
        topology=topology,
        celestial_constants=constants,
    )
