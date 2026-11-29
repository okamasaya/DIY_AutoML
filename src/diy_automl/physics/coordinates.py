"""Geodetic, Earth-centered Earth-fixed and local Cartesian coordinates."""

from dataclasses import dataclass

import numpy as np

from ..state_space import finite_array


@dataclass(frozen=True)
class Ellipsoid:
    semimajor_axis_m: float
    inverse_flattening: float

    @property
    def eccentricity_squared(self):
        flattening = 1 / self.inverse_flattening
        return flattening * (2 - flattening)


WGS84 = Ellipsoid(6_378_137.0, 298.257223563)
GRS80 = Ellipsoid(6_378_137.0, 298.257222101)


def _point_array(values, name):
    points = np.asarray(values, dtype=float)
    if not points.ndim or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError(f"{name} must be finite with shape (..., 3)")
    return points


def _geodetic_angles(lat_deg, lon_deg):
    if np.any(np.abs(lat_deg) > 90):
        raise ValueError("Latitude must be between -90 and 90 degrees")
    return np.deg2rad(lat_deg), np.deg2rad(lon_deg)


def geodetic_to_ecef(geodetic, *, ellipsoid=WGS84):
    """Convert (..., latitude deg, longitude deg, ellipsoidal height m) to ECEF meters."""
    lat_deg, lon_deg, height = np.moveaxis(_point_array(geodetic, "geodetic"), -1, 0)
    lat, lon = _geodetic_angles(lat_deg, lon_deg)
    sin_lat = np.sin(lat)
    e2 = ellipsoid.eccentricity_squared
    prime_vertical = ellipsoid.semimajor_axis_m / np.sqrt(1 - e2 * sin_lat**2)
    horizontal = (prime_vertical + height) * np.cos(lat)
    return np.stack((
        horizontal * np.cos(lon),
        horizontal * np.sin(lon),
        (prime_vertical * (1 - e2) + height) * sin_lat,
    ), axis=-1)


def ecef_to_geodetic(ecef_m, *, ellipsoid=WGS84):
    """Convert ECEF meters to latitude/longitude degrees and ellipsoidal height in meters."""
    x, y, z = np.moveaxis(_point_array(ecef_m, "ecef_m"), -1, 0)
    horizontal = np.hypot(x, y)
    if np.any((horizontal == 0) & (z == 0)):
        raise ValueError("Geodetic coordinates are undefined at the geocenter")
    a, e2 = ellipsoid.semimajor_axis_m, ellipsoid.eccentricity_squared
    latitude = np.arctan2(z, horizontal * (1 - e2))
    for _ in range(20):
        sin_lat = np.sin(latitude)
        prime_vertical = a / np.sqrt(1 - e2 * sin_lat**2)
        updated = np.arctan2(z + e2 * prime_vertical * sin_lat, horizontal)
        if np.all(np.abs(updated - latitude) <= 1e-14):
            latitude = updated
            break
        latitude = updated
    else:
        raise ValueError("Geodetic latitude did not converge for the given position")

    sin_lat = np.sin(latitude)
    height = horizontal * np.cos(latitude) + z * sin_lat - a * np.sqrt(1 - e2 * sin_lat**2)
    longitude = np.where(horizontal == 0, 0.0, np.arctan2(y, x))
    return np.stack((np.rad2deg(latitude), np.rad2deg(longitude), height), axis=-1)


def ecef_to_enu_rotation(origin_geodetic):
    """Return the ECEF-to-(East, North, Up) rotation for column vectors."""
    lat_deg, lon_deg, _ = finite_array(origin_geodetic, (3,), "origin_geodetic")
    lat, lon = _geodetic_angles(lat_deg, lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    return np.array([
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ])


def ecef_to_enu(ecef_m, origin_geodetic, *, ellipsoid=WGS84):
    """Convert ECEF points to ENU offsets in meters about one geodetic origin."""
    rotation = ecef_to_enu_rotation(origin_geodetic)
    origin_m = geodetic_to_ecef(origin_geodetic, ellipsoid=ellipsoid)
    return (_point_array(ecef_m, "ecef_m") - origin_m) @ rotation.T


def enu_to_ecef(enu_m, origin_geodetic, *, ellipsoid=WGS84):
    """Convert ENU offsets in meters to ECEF points about one geodetic origin."""
    rotation = ecef_to_enu_rotation(origin_geodetic)
    origin_m = geodetic_to_ecef(origin_geodetic, ellipsoid=ellipsoid)
    return _point_array(enu_m, "enu_m") @ rotation + origin_m
