"""Geodetic, Earth-centered Earth-fixed and Cartesian coordinate transforms."""

from dataclasses import dataclass

import numpy as np

from ..state_space import check_covariance, finite_array, symmetric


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


@dataclass(frozen=True, eq=False)
class RigidTransform3D:
    """Map Cartesian coordinates from a source frame to a destination frame.

    For a column position x, the destination is rotation @ x + translation.
    Positions and translation must use the same length unit. The rotation is
    a right-handed 3x3 matrix. All three transform methods use this direction.
    """

    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        rotation = finite_array(self.rotation, (3, 3), "rotation").copy()
        translation = finite_array(self.translation, (3,), "translation").copy()
        if (np.max(np.abs(rotation)) > 1.0 + 1e-10
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)
                or np.linalg.det(rotation) <= 0):
            raise ValueError("rotation must be a right-handed orthogonal matrix")
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @classmethod
    def from_quaternion(cls, quaternion, translation=(0, 0, 0), *, scalar_first=False):
        """Create a transform from an (x, y, z, w) or scalar-first (w, x, y, z) quaternion."""
        from scipy.spatial.transform import Rotation

        quaternion = finite_array(quaternion, (4,), "quaternion")
        scale = np.max(np.abs(quaternion))
        if scale == 0:
            raise ValueError("quaternion must have nonzero norm")
        # Rescale first so the norm stays representable for very small or large inputs.
        rotation = Rotation.from_quat(quaternion / scale, scalar_first=scalar_first)
        return cls(rotation.as_matrix(), translation)

    def as_quaternion(self, *, scalar_first=False):
        """Return the rotation as a unit quaternion with a canonical sign."""
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_matrix(self.rotation.copy())
        return rotation.as_quat(canonical=True, scalar_first=scalar_first)

    def transform_points(self, points):
        """Rotate and translate one point or an array of points shaped (..., 3)."""
        return _point_array(points, "points") @ self.rotation.T + self.translation

    def transform_vectors(self, vectors):
        """Rotate vectors shaped (..., 3), such as velocities or displacements."""
        return _point_array(vectors, "vectors") @ self.rotation.T

    def transform_covariance(self, covariance):
        """Rotate a 3x3 covariance conditional on a fixed rotation and translation."""
        covariance = check_covariance(covariance, 3, "covariance")
        return symmetric(self.rotation @ covariance @ self.rotation.T)

    def inverse(self):
        """Return the transform from the destination frame back to the source."""
        rotation = self.rotation.T
        return RigidTransform3D(rotation, -(rotation @ self.translation))

    def to_root(self):
        """Return a ROOT.Math.Transform3D in an environment with PyROOT installed."""
        import ROOT

        # ROOT takes the three rows of [rotation | translation] in order.
        components = np.column_stack((self.rotation, self.translation)).ravel().tolist()
        return ROOT.Math.Transform3D(*components)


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
