"""Load a single planetary-centre profile as a Satellitic system definition.

Planet profile JSON files describe static body properties and Horizons target
identifiers.  Epoch-dependent Cartesian states are retrieved by
:func:`satellitic.ephemeris.load_solar_system`.
"""
from __future__ import annotations

from pathlib import Path
from .ephemeris import DEFAULT_EPOCH_TDB_JD, SolarSystemDefinition, load_solar_system

DEFAULT_PROFILE_DIR = Path(__file__).resolve().parent / "planets"


def load_planet_profile(
    name: str,
    epoch_tdb_jd: float = DEFAULT_EPOCH_TDB_JD,
    *,
    profile_dir: str | Path | None = None,
    session=None,
    timeout: float = 30.0,
) -> SolarSystemDefinition:
    """Load a named planet profile and retrieve its state from Horizons.

    ``profile_dir`` can point to a user-maintained directory containing
    ``<name>_topology.json`` and ``<name>_constants.json``.  No process-global
    directory setting is used, so independent profiles can be loaded safely.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Planet name must be a non-empty string")
    directory = Path(profile_dir).expanduser().resolve() if profile_dir is not None else DEFAULT_PROFILE_DIR
    slug = name.strip().lower().replace(" ", "_")
    topology = directory / f"{slug}_topology.json"
    constants = directory / f"{slug}_constants.json"
    if not topology.is_file() or not constants.is_file():
        available = sorted(
            p.stem.removesuffix("_topology")
            for p in directory.glob("*_topology.json")
            if (directory / f"{p.stem.removesuffix('_topology')}_constants.json").is_file()
        )
        raise ValueError(
            f"Unknown planet profile {name!r} in {directory}; available: {available}"
        )
    return load_solar_system(
        epoch_tdb_jd=epoch_tdb_jd,
        topology=topology,
        celestial_constants=constants,
        session=session,
        timeout=timeout,
    )
