import numpy as np
import pytest

from uc_automail import physics


def test_geodetic_poles_and_height_round_trip():
    points = np.array([
        [0, 0, 50], [90, 0, 0], [-90, 0, 20], [36.1, 140.08, -32.0], [-62, -179.2, 35_786_000],
    ])
    ecef = physics.geodetic_to_ecef(points)
    np.testing.assert_allclose(ecef[:3], [
        [6_378_187.0, 0, 0], [0, 0, 6_356_752.314245179], [0, 0, -6_356_772.314245179],
    ], atol=1e-8, rtol=0)
    np.testing.assert_allclose(physics.ecef_to_geodetic(ecef), points, atol=1e-7, rtol=0)
    np.testing.assert_allclose(physics.ecef_to_geodetic([0, 0, 6_356_752.314245179]), [90, 0, 0], atol=1e-8)
    with pytest.raises(ValueError, match="geocenter"):
        physics.ecef_to_geodetic([0, 0, 0])


def test_enu_axes_and_translation():
    origin = [0, 0, 0]
    vectors = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    positions = np.array([6_378_137.0, 0, 0]) + vectors
    np.testing.assert_allclose(physics.ecef_to_enu(positions, origin), np.eye(3))
    np.testing.assert_allclose(physics.enu_to_ecef(np.eye(3), origin), positions)
    # At the North Pole a global Z increment points along local Up.
    np.testing.assert_allclose(physics.ecef_to_enu_rotation([90, 0, 0]) @ [0, 0, 1], [0, 0, 1], atol=1e-15)


def test_pseudoranges_correct_bias_and_propagate_correlated_uncertainty():
    origin = [36.1, 140.08, 45]
    local = 1e7 * np.array([[1, 0, 2], [0, 1, 1], [-1, 0, 1], [0, -1, 1.5], [0.2, 0.1, 2]])
    satellites = physics.enu_to_ecef(local, origin)
    initial = physics.enu_to_ecef([90, -65, 30], origin)
    truth = physics.geodetic_to_ecef(origin)
    orbit_ranges = np.linalg.norm(local, axis=1)
    bias = np.array([1.0, 2.5, 3.0, 5.0, -0.5])
    covariance = np.eye(5) + 0.04 * np.outer(bias, bias)
    result = physics.solve_pseudoranges(
        satellites, orbit_ranges + 30 + bias, initial_ecef_m=initial,
        range_covariance_m2=covariance, additive_range_bias_m=bias,
    )
    np.testing.assert_allclose(result["receiver_ecef_m"], truth, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result["residual_m"], 0, atol=1e-7)
    assert result["clock_bias_m"] == pytest.approx(30, abs=1e-6)
    design_enu = np.column_stack((-local / orbit_ranges[:, None], np.ones(5)))
    expected = np.linalg.inv(design_enu.T @ np.linalg.solve(covariance, design_enu))
    np.testing.assert_allclose(result["enu_covariance_m2"], expected[:3, :3], rtol=1e-10)
    with pytest.raises(ValueError, match="Satellite geometry"):
        physics.solve_pseudoranges(
            np.repeat(satellites[:1], 5, axis=0), orbit_ranges, initial_ecef_m=initial, range_covariance_m2=covariance,
        )
