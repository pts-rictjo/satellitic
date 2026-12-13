lic_ = """
   Copyright 2026 Richard Tjörnhammar

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

"""
Satellite visibility and communication statistics.

Coordinates
-----------
Ground points:
    (N_ground, 2): longitude [deg], latitude [deg]

Static satellites:
    (N_sat, 3): longitude [deg], latitude [deg], height [m]

Trajectory:
    (N_time, N_sat, 3): ECEF x,y,z [m]

Communication modes
-------------------
"all_to_all": all visible satellites communicate with all visible
              ground points.
"uniform":    each satellite selects one eligible ground point uniformly.
"gaussian":   each satellite selects one eligible ground point with
              probability weighted towards high elevation.

Frequency groups
----------------
frequency_ids[s] identifies the frequency group of satellite s.
Satellites with identical IDs are considered co-frequency.

Requires:
    jax
    jaxlib
    numpy
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .init import *

# WGS84 ellipsoid
WGS84_A = WGS84_A_M
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

# ------------------------------------------------------------
# Coordinate conversion
# ------------------------------------------------------------

def geodetic_to_ecef(lon_lat, height_m=0.0):
    """
    Convert longitude/latitude/height to ECEF.

    Parameters
    ----------
    lon_lat : array (N, 2)
        Longitude, latitude in degrees.
    height_m : scalar or array
        Height above WGS84 ellipsoid in metres.

    Returns
    -------
    xyz : array (N, 3)
        ECEF coordinates in metres.
    """
    lon = jnp.deg2rad(lon_lat[:, 0])
    lat = jnp.deg2rad(lon_lat[:, 1])
    h = jnp.broadcast_to(jnp.asarray(height_m), lat.shape)

    sin_lat = jnp.sin(lat)
    cos_lat = jnp.cos(lat)

    N = WGS84_A / jnp.sqrt(1.0 - WGS84_E2 * sin_lat**2)

    x = (N + h) * cos_lat * jnp.cos(lon)
    y = (N + h) * cos_lat * jnp.sin(lon)
    z = (N * (1.0 - WGS84_E2) + h) * sin_lat

    return jnp.stack((x, y, z), axis=-1)


def ground_normals(lon_lat):
    """
    Local geodetic up vectors in ECEF.
    """
    lon = jnp.deg2rad(lon_lat[:, 0])
    lat = jnp.deg2rad(lon_lat[:, 1])

    return jnp.stack((
        jnp.cos(lat) * jnp.cos(lon),
        jnp.cos(lat) * jnp.sin(lon),
        jnp.sin(lat)
    ), axis=-1)


# ------------------------------------------------------------
# Elevation geometry
# ------------------------------------------------------------

@jax.jit
def elevation_matrix(sat_xyz, ground_xyz, normals):
    """
    Calculate satellite elevation for every satellite-ground pair.

    Parameters
    ----------
    sat_xyz : (Ns, 3)
    ground_xyz : (Ng, 3)
    normals : (Ng, 3)

    Returns
    -------
    elevation_deg : (Ns, Ng)
    """
    los = sat_xyz[:, None, :] - ground_xyz[None, :, :]

    distance = jnp.linalg.norm(los, axis=-1)

    up = jnp.sum(
        los * normals[None, :, :],
        axis=-1
    )

    sin_elevation = up / jnp.maximum(distance, 1.0)

    return jnp.rad2deg(
        jnp.arcsin(jnp.clip(sin_elevation, -1.0, 1.0))
    )


# ------------------------------------------------------------
# Communication selection
# ------------------------------------------------------------

def select_communications(
    key,
    elevation_deg,
    elevation_min=15.0,
    mode="uniform",
    gaussian_sigma=20.0
):
    """
    Select communication targets.

    Returns
    -------
    selected : bool array (Ns, Ng)

    Each satellite selects at most one ground point in uniform
    and gaussian modes.
    """

    visible = elevation_deg > elevation_min

    if mode == "all_to_all":
        return visible

    if mode not in ("uniform", "gaussian"):
        raise ValueError(
            "mode must be all_to_all, uniform or gaussian"
        )

    if mode == "uniform":
        logits = jnp.zeros_like(elevation_deg)

    else:
        # Higher elevation gives higher probability.
        # Maximum probability occurs at 90 degrees.
        sigma = jnp.maximum(gaussian_sigma, 1e-6)

        logits = -0.5 * (
            (90.0 - elevation_deg) / sigma
        ) ** 2

    # Exclude ground points below the elevation threshold.
    logits = jnp.where(visible, logits, -1e30)

    # One categorical draw per satellite.
    chosen = jax.random.categorical(
        key,
        logits,
        axis=-1
    )

    n_sat, n_ground = elevation_deg.shape

    selected = jax.nn.one_hot(
        chosen,
        n_ground,
        dtype=jnp.int32
    ).astype(bool)

    # Satellites without any visible ground point select nothing.
    has_target = jnp.any(visible, axis=-1)

    selected = selected & has_target[:, None]

    return selected


# ------------------------------------------------------------
# Frequency collision statistics
# ------------------------------------------------------------

@jax.jit
def frequency_statistics(selected, frequency_ids):
    """
    Calculate co-frequency satellite statistics.

    Parameters
    ----------
    selected : (Ns, Ng) bool
        Active satellite-ground links.
    frequency_ids : (Ns,) integer
        Frequency group ID for each satellite.

    Returns
    -------
    cofrequency_satellites : (Ng,)
        Number of active satellites sharing their frequency
        group with at least one other active satellite.
    cofrequency_pairs : (Ng,)
        Number of unique co-frequency satellite pairs.
    """

    same_frequency = (
        frequency_ids[:, None] == frequency_ids[None, :]
    )

    # Number of same-frequency active satellites per satellite
    # and ground point.
    peers = jnp.einsum(
        "ij,ig,jg->ig",
        same_frequency.astype(jnp.int32),
        selected.astype(jnp.int32),
        selected.astype(jnp.int32)
    )

    # Each satellite with at least one same-frequency peer.
    cofrequency_satellites = jnp.sum(
        selected & (peers > 1),
        axis=0
    )

    # Each pair is counted twice in peers - subtract self,
    # then divide by two.
    cofrequency_pairs = jnp.sum(
        selected.astype(jnp.int32) * (peers - 1),
        axis=0
    ) // 2

    return cofrequency_satellites, cofrequency_pairs


# ------------------------------------------------------------
# Single trajectory frame
# ------------------------------------------------------------

def frame_statistics(
    key,
    sat_xyz,
    ground_xyz,
    normals,
    frequency_ids,
    elevation_min,
    mode,
    gaussian_sigma
):
    """
    Process one trajectory frame.
    """

    elevation = elevation_matrix(
        sat_xyz,
        ground_xyz,
        normals
    )

    visible = elevation > elevation_min

    selected = select_communications(
        key,
        elevation,
        elevation_min,
        mode,
        gaussian_sigma
    )

    visible_count = jnp.sum(
        visible,
        axis=0
    )

    communicating_count = jnp.sum(
        selected,
        axis=0
    )

    cofreq_count, cofreq_pairs = frequency_statistics(
        selected,
        frequency_ids
    )

    return (
        visible_count,
        communicating_count,
        cofreq_count,
        cofreq_pairs
    )


# ------------------------------------------------------------
# JAX trajectory kernel
# ------------------------------------------------------------

@partial(jax.jit, static_argnames=("mode",))
def _trajectory_kernel(
    key,
    trajectory,
    ground_xyz,
    normals,
    frequency_ids,
    elevation_min,
    gaussian_sigma,
    mode
):
    """
    Process an entire trajectory using lax.scan.

    trajectory: (Nt, Ns, 3)
    """

    def step(carry, sat_xyz):

        key = carry
        key, subkey = jax.random.split(key)

        stats = frame_statistics(
            subkey,
            sat_xyz,
            ground_xyz,
            normals,
            frequency_ids,
            elevation_min,
            mode,
            gaussian_sigma
        )

        return key, stats

    _, output = lax.scan(
        step,
        key,
        trajectory
    )

    return output


# ------------------------------------------------------------
# Percentile summaries
# ------------------------------------------------------------

def summarize_counts(counts, percentiles):
    """
    counts: (Nt, Ng)
    """

    return {
        "mean": jnp.mean(counts, axis=0),
        "percentiles": jnp.percentile(
            counts,
            jnp.asarray(percentiles),
            axis=0
        )
    }


# ------------------------------------------------------------
# Main public API
# ------------------------------------------------------------

def visibility_percentiles(
    ground_points,
    trajectory=None,
    satellite_points=None,
    frequency_ids=None,
    elevation_min=15.0,
    mode="uniform",
    gaussian_sigma=20.0,
    percentiles=(1, 5, 50, 95, 99),
    seed=42,
    chunk_size=128,
    satellite_indices=None,
    precision="auto",
):
    """
    Calculate visibility and communication statistics.

    Parameters
    ----------
    ground_points : (Ng, 2)
        Longitude, latitude in degrees.

    trajectory : optional
        Either:
          - JAX/NumPy array (Nt, Ns, 3), ECEF metres
          - TrajectoryManager instance

    satellite_points : optional (Ns, 3)
        Longitude, latitude, height in metres.
        Used when trajectory is None.

    frequency_ids : optional (Ns,)
        Integer frequency group IDs.
        Identical IDs mean same frequency.
        Default: all satellites use the same frequency.

    elevation_min : float
        Minimum elevation angle in degrees. Default 15.

    mode : str
        "all_to_all", "uniform", "gaussian"

    gaussian_sigma : float
        Gaussian elevation weighting parameter in degrees.

    percentiles : tuple
        Percentiles over time.

    seed : int
        Random seed.

    chunk_size : int
        Number of frames read at a time from TrajectoryManager.

    satellite_indices : optional
        Particle indices in TrajectoryManager.data.
        Use this to select satellite particles from a mixed
        particle trajectory.

    Returns
    -------
    Dictionary containing visibility, communication and
    co-frequency statistics.
    """

    if precision not in ("auto", "float32", "float64"):
        raise ValueError("precision must be 'auto', 'float32' or 'float64'")
    if precision == "auto":
        if hasattr(trajectory, "float_dtype"):
            compute_dtype = trajectory.float_dtype
        elif trajectory is not None and hasattr(trajectory, "dtype"):
            compute_dtype = np.dtype(trajectory.dtype)
        elif satellite_points is not None and hasattr(satellite_points, "dtype"):
            compute_dtype = np.dtype(satellite_points.dtype)
        else:
            compute_dtype = np.dtype(np.float64)
        if compute_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            compute_dtype = np.dtype(np.float64)
    else:
        compute_dtype = np.dtype(precision)
    jax_dtype = jnp.float64 if compute_dtype == np.dtype(np.float64) else jnp.float32

    ground_points = jnp.asarray(ground_points, dtype=jax_dtype)

    if ground_points.ndim != 2 or ground_points.shape[1] != 2:
        raise ValueError("ground_points must have shape (Ng, 2)")

    ground_xyz = geodetic_to_ecef(ground_points)
    normals = ground_normals(ground_points)

    key = jax.random.PRNGKey(seed)

    # --------------------------------------------------------
    # Static constellation
    # --------------------------------------------------------

    if trajectory is None:

        if satellite_points is None:
            raise ValueError(
                "Provide trajectory or satellite_points"
            )

        satellite_points = jnp.asarray(
            satellite_points,
            dtype=jax_dtype
        )

        if satellite_points.ndim != 2 or satellite_points.shape[1] != 3:
            raise ValueError(
                "satellite_points must have shape (Ns, 3)"
            )

        sat_xyz = geodetic_to_ecef(
            satellite_points[:, :2],
            satellite_points[:, 2]
        )

        elevation = elevation_matrix(
            sat_xyz,
            ground_xyz,
            normals
        )

        visible = elevation > elevation_min

        visible_count = jnp.sum(
            visible,
            axis=0
        )

        if frequency_ids is None:
            frequency_ids = jnp.zeros(
                sat_xyz.shape[0],
                dtype=jnp.int32
            )
        else:
            frequency_ids = jnp.asarray(
                frequency_ids,
                dtype=jnp.int32
            )

        cofreq_count, cofreq_pairs = frequency_statistics(
            visible,
            frequency_ids
        )

        return {
            "mode": "static",
            "elevation_min": elevation_min,
            "visible_count": visible_count,
            "cofrequency_satellites": cofreq_count,
            "cofrequency_pairs": cofreq_pairs,
            "elevation_deg": elevation
        }

    # --------------------------------------------------------
    # Trajectory input
    # --------------------------------------------------------

    is_manager = hasattr(trajectory, "get_frame_jax")

    if is_manager:

        manager = trajectory

        if satellite_indices is None:
            raise ValueError(
                "satellite_indices must be supplied when "
                "using TrajectoryManager"
            )

        satellite_indices = np.asarray(
            satellite_indices,
            dtype=np.int32
        )

        nt = manager.Nt
        ns = len(satellite_indices)

        if ns == 0:
            raise ValueError("No satellites selected")

    else:

        trajectory = jnp.asarray(
            trajectory,
            dtype=jax_dtype
        )

        if trajectory.ndim != 3 or trajectory.shape[-1] != 3:
            raise ValueError(
                "trajectory must have shape (Nt, Ns, 3)"
            )

        nt, ns, _ = trajectory.shape

    # --------------------------------------------------------
    # Frequency group setup
    # --------------------------------------------------------

    if frequency_ids is None:
        frequency_ids = jnp.zeros(
            ns,
            dtype=jnp.int32
        )
    else:
        frequency_ids = jnp.asarray(
            frequency_ids,
            dtype=jnp.int32
        )

    if frequency_ids.shape != (ns,):
        raise ValueError(
            "frequency_ids must have shape (Ns,)"
        )

    # --------------------------------------------------------
    # Process frames in chunks
    # --------------------------------------------------------

    all_outputs = []

    for start in range(0, nt, chunk_size):

        stop = min(start + chunk_size, nt)

        if is_manager:

            indices = np.arange(
                start,
                stop,
                dtype=np.int32
            )

            # Read only satellite positions.
            frames = np.stack([
                manager.get_frame(int(t))[satellite_indices, :3]
                for t in indices
            ])

            frames = jnp.asarray(
                frames,
                dtype=jax_dtype
            )

        else:

            frames = trajectory[start:stop]

        key, subkey = jax.random.split(key)

        output = _trajectory_kernel(
            subkey,
            frames,
            ground_xyz,
            normals,
            frequency_ids,
            jnp.asarray(elevation_min, dtype=jax_dtype),
            jnp.asarray(gaussian_sigma, dtype=jax_dtype),
            mode
        )

        all_outputs.append(output)

    # Concatenate time dimension.
    outputs = tuple(
        jnp.concatenate(
            [chunk[i] for chunk in all_outputs],
            axis=0
        )
        for i in range(4)
    )

    visible, communicating, cofreq, pairs = outputs

    return {
        "mode": mode,
        "elevation_min": elevation_min,
        "percentiles": percentiles,

        "visible": summarize_counts(
            visible,
            percentiles
        ),

        "communicating": summarize_counts(
            communicating,
            percentiles
        ),

        "cofrequency_satellites": summarize_counts(
            cofreq,
            percentiles
        ),

        "cofrequency_pairs": summarize_counts(
            pairs,
            percentiles
        ),

        # Raw time series, useful for further analysis.
        "timeseries": {
            "visible": visible,
            "communicating": communicating,
            "cofrequency_satellites": cofreq,
            "cofrequency_pairs": pairs
        }
    }


if __name__ == '__main__':
    howto_use_desc = """
from satellitic.iotools import TrajectoryManager
from satellitic.visibility import visibility_percentiles

tm = TrajectoryManager("simulation.trj")
tm.open_for_read()

# Exempel: index för satelliterna i trajektorien
sat_indices = np.where(
    tm.particle_types == TYPE_SATELLITE
)[0]

# Samma frekvensgrupp för alla satelliter i detta exempel
frequency_ids = np.zeros(
    len(sat_indices),
    dtype=np.int32
)

ground_points = np.array([
    [18.0, 59.0],
    [20.0, 60.0],
    [15.0, 57.0],
    [10.0, 55.0],
])

result = visibility_percentiles(
    ground_points=ground_points,
    trajectory=tm,
    satellite_indices=sat_indices,
    frequency_ids=frequency_ids,
    elevation_min=15.0,
    mode="gaussian",
    gaussian_sigma=20.0,
    percentiles=(1, 5, 50, 95, 99),
    seed=42,
    chunk_size=128
)    
    """
    example_without_traj = """
satellite_points = np.array([
    [18.0, 55.0, 550000.0],
    [20.0, 57.0, 550000.0],
    [22.0, 59.0, 550000.0],
    [25.0, 61.0, 550000.0],
])

result = visibility_percentiles(
    ground_points=ground_points,
    satellite_points=satellite_points,
    elevation_min=15.0
)

print(result["visible_count"])
    """
    view_results_desc = """
visible_p95 = result["visible"]["percentiles"][3]

communicating_p95 = (
    result["communicating"]["percentiles"][3]
)

cofrequency_p95 = (
    result["cofrequency_satellites"]["percentiles"][3]
)

cofrequency_pairs_p95 = (
    result["cofrequency_pairs"]["percentiles"][3]
)
    """
