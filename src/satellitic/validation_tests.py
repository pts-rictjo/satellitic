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

import numpy as np

def satellite_geometry(
    ground_lon,
    ground_lat,
    ground_height,
    sat_lon,
    sat_lat,
    sat_height
):
    """
    Calculate satellite elevation, azimuth and slant range.

    Coordinates:
        Longitude, latitude: degrees
        Heights: metres above WGS84 ellipsoid

    Returns:
        elevation_deg
        azimuth_deg (0=N, 90=E)
        slant_range_km
    """

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)

    def ecef(lon, lat, h):
        lon = np.deg2rad(lon)
        lat = np.deg2rad(lat)

        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)

        return np.array([
            (N + h) * np.cos(lat) * np.cos(lon),
            (N + h) * np.cos(lat) * np.sin(lon),
            (N * (1 - e2) + h) * np.sin(lat)
        ])

    # ECEF positions
    ground = ecef(
        ground_lon, ground_lat, ground_height
    )

    satellite = ecef(
        sat_lon, sat_lat, sat_height
    )

    # Line of sight in ECEF
    los = satellite - ground

    # Transform ECEF into local ENU coordinates
    lon = np.deg2rad(ground_lon)
    lat = np.deg2rad(ground_lat)

    east = -np.sin(lon)*los[0] + np.cos(lon)*los[1]

    north = (
        -np.sin(lat)*np.cos(lon)*los[0]
        - np.sin(lat)*np.sin(lon)*los[1]
        + np.cos(lat)*los[2]
    )

    up = (
        np.cos(lat)*np.cos(lon)*los[0]
        + np.cos(lat)*np.sin(lon)*los[1]
        + np.sin(lat)*los[2]
    )

    horizontal = np.sqrt(east**2 + north**2)

    elevation = np.rad2deg(
        np.arctan2(up, horizontal)
    )

    azimuth = np.rad2deg(
        np.arctan2(east, north)
    ) % 360.0

    distance = np.linalg.norm(los) / 1000.0

    return elevation, azimuth, distance


if __name__ == "__main__" :
    # Onsala
    ground = (11.925514, 57.395297, 45.5)

    # Stockholm, 500 km
    satellite = (17.8358, 59.4239, 500000.0)

    elev, az, distance = satellite_geometry(
        *ground, *satellite
    )

    print(f"Elevation: {elev:.2f} deg")
    print(f"Azimuth:   {az:.2f} deg")
    print(f"Distance:  {distance:.2f} km")

    print("Visible:", elev > 15.0)

