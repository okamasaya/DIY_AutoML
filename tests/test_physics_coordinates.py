import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from uc_automail.physics import RigidTransform3D


def test_rigid_transform_matches_scipy_and_propagates_covariance():
    rotation = Rotation.from_euler("zyx", [35, -20, 60], degrees=True)
    translation = [2.5, -8, 12]
    transform = RigidTransform3D(rotation.as_matrix(), translation)
    source = [[1, 2, -4], [0, 1, 3], [1, 1, 2], [-2, 1, 1]]
    vectors = rotation.apply(source)
    points = vectors + translation

    np.testing.assert_allclose(transform.transform_points(source), points, atol=1e-12, rtol=0)
    np.testing.assert_allclose(transform.transform_vectors(source), vectors, atol=1e-12, rtol=0)
    np.testing.assert_allclose(transform.inverse().transform_points(points), source, atol=1e-12, rtol=0)
    covariance = np.cov(source, rowvar=False)
    np.testing.assert_allclose(
        transform.transform_covariance(covariance), np.cov(points, rowvar=False), atol=1e-12, rtol=0,
    )


@pytest.mark.parametrize("diagonal", [(2, 1, 1), (1, 1, -1)])
def test_rigid_transform_rejects_scaling_and_reflection(diagonal):
    with pytest.raises(ValueError, match="right-handed orthogonal"):
        RigidTransform3D(np.diag(diagonal), [0, 0, 0])


@pytest.mark.parametrize("order, quaternion", [
    (False, [0, 0, 1, 1]),
    (True, [1, 0, 0, 1]),
])
@pytest.mark.parametrize("scale", [1e-300, -1, 1e300])
def test_quaternion_conventions_and_normalization(order, quaternion, scale):
    transform = RigidTransform3D.from_quaternion(
        scale * np.array(quaternion), [2, 3, 0], scalar_first=order,
    )
    expected = np.array(quaternion) / np.sqrt(2)

    np.testing.assert_allclose(transform.transform_points([1, 0, 0]), [2, 4, 0], atol=1e-14)
    np.testing.assert_allclose(transform.transform_vectors([1, 0, 0]), [0, 1, 0], atol=1e-14)
    np.testing.assert_allclose(transform.as_quaternion(scalar_first=order), expected, atol=1e-14)


@pytest.mark.parametrize("quaternion", [[0, 0, 0, 0], [0, 1, 0], [0, 0, np.nan, 1]])
def test_quaternion_rejects_invalid_input(quaternion):
    with pytest.raises(ValueError, match="quaternion"):
        RigidTransform3D.from_quaternion(quaternion)


def test_rigid_transform_to_pyroot_keeps_point_and_vector_conventions():
    root = pytest.importorskip("ROOT")
    rotation = Rotation.from_euler("zyx", [35, -20, 60], degrees=True)
    transform = RigidTransform3D(rotation.as_matrix(), [2, -5, 9])
    root_transform = transform.to_root()
    coordinate = [3.0, 5.0, 7.0]
    point = root_transform(root.Math.XYZPoint(*coordinate))
    vector = root_transform(root.Math.XYZVector(*coordinate))

    np.testing.assert_allclose(
        [point.X(), point.Y(), point.Z()], transform.transform_points(coordinate), atol=1e-12, rtol=0,
    )
    np.testing.assert_allclose(
        [vector.X(), vector.Y(), vector.Z()], transform.transform_vectors(coordinate), atol=1e-12, rtol=0,
    )
