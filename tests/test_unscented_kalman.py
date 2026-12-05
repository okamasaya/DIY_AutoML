import numpy as np
import pandas as pd
import pytest

from diy_automl import extended_kalman_filter, unscented_kalman_filter
from diy_automl.ekf_benchmark import run_ekf_benchmark, run_ukf_benchmark
from diy_automl.reporting import file_sha256, write_json
from diy_automl.validation import validate
from uc_automail import UnscentedKalmanFilter


def test_quadratic_observation_includes_process_noise_with_exact_gaussian_moments():
    result = unscented_kalman_filter(
        [[4]], initial_mean=[0], initial_covariance=[[1]], transition=lambda x, k: x,
        measurement=lambda x, k: x**2, process_covariance=[[2]], observation_covariance=[[1]],
    )
    np.testing.assert_allclose(result["forecast_covariance"], [[[3]]])
    # For X ~ N(0, 3), E[X²]=3, Var(X²)=18, and Cov(X, X²)=0.
    np.testing.assert_allclose(result["predicted_observation"], [[3]])
    np.testing.assert_allclose(result["predicted_observation_covariance"], [[[19]]])
    np.testing.assert_allclose(result["filtered"], [[0]], atol=1e-14)
    np.testing.assert_allclose(result["filtered_covariance"], [[[3]]])


def test_rank_deficient_state_covariance_does_not_inject_noise():
    result = unscented_kalman_filter(
        [[3]], initial_mean=[1, 2], initial_covariance=[[0, 0], [0, 1]], transition=lambda x, k: x,
        measurement=lambda x, k: x[1:], process_covariance=np.zeros((2, 2)), observation_covariance=[[1]],
    )
    np.testing.assert_allclose(result["filtered"], [[1, 2.5]])
    np.testing.assert_allclose(result["filtered_covariance"], [[[0, 0], [0, 0.5]]], atol=1e-14)


@pytest.mark.parametrize("vector_control", [False, True])
def test_streaming_ukf_matches_batch_with_controls_and_missing_observations(vector_control):
    observations = [[0.1, -0.1], [np.nan, 0.24], [np.nan, np.nan], [0.9, np.nan]]
    controls = [0.1, 0.2, -0.24, 0.8]
    if vector_control:
        controls = np.column_stack((controls, [0.2, 0.3, -0.1, 0.4]))

    def transition(x, step, control):
        position, velocity = x
        return np.array([position + 0.1 * velocity, velocity + 0.03 * np.sin(position) + step / 10]) + control

    settings = dict(initial_mean=[0, 0], initial_covariance=[[1, .2], [.2, .5]], transition=transition,
                    measurement=lambda x, step: [x[0], np.sin(x[1])],
                    process_covariance=np.diag([.02, .05]), observation_covariance=[[.4, .03], [.03, .3]],
                    alpha=.45, beta=2, kappa=.2)
    batch = unscented_kalman_filter(observations, **settings, controls=controls)
    tracker = UnscentedKalmanFilter(**settings)
    streamed = [tracker.step(z, control=u) for z, u in zip(observations, controls, strict=True)]
    assert streamed[0].keys() == batch.keys()
    for key in batch:
        np.testing.assert_array_equal([result[key] for result in streamed], batch[key])
    np.testing.assert_array_equal(batch["filtered"][2], batch["forecast"][2])
    np.testing.assert_array_equal(batch["filtered_covariance"][2], batch["forecast_covariance"][2])


def test_configurable_scaled_transform_matches_one_dimensional_quadratic_moments():
    settings = dict(initial_mean=[0], initial_covariance=[[1]], transition=lambda x, k: x,
                    measurement=lambda x, k: x**2, process_covariance=[[2]], observation_covariance=[[1]],
                    alpha=.5, beta=1.25, kappa=.25)
    estimate = UnscentedKalmanFilter(**settings).step([4])
    # For the scalar transform with variance P, the UKF variance of x² is
    # (beta + alpha² * kappa) * P². The measurement adds one unit of noise.
    np.testing.assert_allclose(estimate["predicted_observation"], [3])
    np.testing.assert_allclose(estimate["predicted_observation_covariance"], [[12.8125]])
    np.testing.assert_allclose(estimate["filtered"], [0], atol=1e-14)


def test_streaming_ukf_can_retry_a_failed_step_and_owns_its_state():
    steps = []

    def transition(x, step, control):
        steps.append(step)
        if control < 0:
            raise ValueError("invalid model input")
        return x + step * control

    initial_mean = np.array([0.])
    initial_covariance = np.array([[1.]])
    settings = dict(initial_mean=initial_mean, initial_covariance=initial_covariance,
                    transition=transition, measurement=lambda x, k: x,
                    process_covariance=[[.02]], observation_covariance=[[.2]])
    expected = unscented_kalman_filter([[.2], [.8]], **settings, controls=[.2, .3])
    tracker = UnscentedKalmanFilter(**settings)
    initial_mean[:] = initial_covariance[:] = 99
    first = tracker.step([.2], control=.2)
    first["filtered"][:] = first["filtered_covariance"][:] = 99
    with pytest.raises(ValueError, match="invalid model input"):
        tracker.step([.8], control=-1)
    for invalid in ([], [np.inf], [[.2]]):
        with pytest.raises(ValueError, match="Control"):
            tracker.step([.8], control=invalid)
    second = tracker.step([.8], control=.3)
    assert steps[-1] == 2
    for key in expected:
        np.testing.assert_array_equal(second[key], expected[key][1])


@pytest.mark.parametrize("override", [
    {"alpha": 0}, {"alpha": np.nan}, {"alpha": 1e-300}, {"beta": -1}, {"kappa": -1}, {"kappa": np.inf},
])
def test_ukf_rejects_invalid_sigma_point_parameters(override):
    settings = dict(initial_mean=[0], initial_covariance=[[1]], transition=lambda x, k: x,
                    measurement=lambda x, k: x, process_covariance=[[0]], observation_covariance=[[1]])
    with pytest.raises(ValueError, match="[Aa]lpha"):
        UnscentedKalmanFilter(**settings, **override)
    with pytest.raises(ValueError, match="[Aa]lpha"):
        unscented_kalman_filter([[0]], **settings, **override)


def test_ukf_with_varying_noise_matches_linear_filter_with_controls():
    transition_matrix = np.array([[1, .15], [0, .94]])
    settings = dict(initial_mean=[.1, -.2], initial_covariance=[[.3, .08], [.08, .2]],
                    transition=lambda x, k, u: transition_matrix @ x + [0, u],
                    measurement=lambda x, k: x,
                    process_covariance=[np.eye(2) * factor for factor in (.03, .06, .04)],
                    observation_covariance=[np.eye(2) * factor for factor in (.21, .17, .3)],
                    controls=[.04, -.02, .07])
    observations = [[.13, -.12], [np.nan, -.04], [.42, np.nan]]
    ukf = unscented_kalman_filter(observations, **settings, alpha=.55, beta=2, kappa=.4)
    linear = extended_kalman_filter(observations, **settings,
                                    transition_jacobian=lambda x, k, u: transition_matrix,
                                    measurement_jacobian=lambda x, k: np.eye(2))
    for key in linear:
        np.testing.assert_allclose(ukf[key], linear[key], rtol=0, atol=1e-12)


def test_negative_sigma_weight_rejects_nonpositive_observation_covariance():
    settings = dict(initial_mean=[0], initial_covariance=[[1]], transition=lambda x, k: x,
                    measurement=lambda x, k: x**2, process_covariance=[[0]], observation_covariance=[[.1]],
                    alpha=1, beta=0, kappa=-.5)
    with pytest.raises(ValueError, match="Predicted observation covariance must be positive definite"):
        UnscentedKalmanFilter(**settings).step([np.nan])


def test_ukf_supports_continuous_angles_and_log_positive_parameters_in_the_model():
    def transition(x, step, control):
        angle, log_frequency = x
        return [angle + control * np.exp(log_frequency), log_frequency]

    settings = dict(initial_mean=[np.pi - .05, 0], initial_covariance=np.diag([.002, .008]),
                    transition=transition, measurement=lambda x, k: [np.sin(x[0]), np.cos(x[0])],
                    process_covariance=np.diag([.001, 0]), observation_covariance=np.eye(2) * .01)
    angles = np.pi + np.array([.03, .11, .19])
    observations = np.column_stack((np.sin(angles), np.cos(angles)))
    result = unscented_kalman_filter(observations, **settings, controls=[.08, .08, .08])
    np.testing.assert_allclose(result["filtered"][:, 0], angles, atol=.002)
    assert (np.exp(result["filtered"][:, 1]) > 0).all()


def test_paired_benchmark_reuses_the_ekf_inputs_and_validates_ukf_outputs(tmp_path):
    options = dict(seed=42, steps=9, trajectories=2)
    earlier = run_ekf_benchmark(tmp_path / "ekf", **options)
    paired = run_ukf_benchmark(tmp_path / "paired", **options)
    manifest = validate(paired, 20)
    assert manifest["settings"] == options
    book = pd.read_excel(paired / "report.xlsx", sheet_name=None)
    assert book["Metrics"]["Rows"].tolist() == [18] * 12
    assert book["Timing"]["Method"].tolist() == ["EKF", "UKF", "EKF", "UKF"]
    artifact = paired / "arrays.npz"
    with np.load(earlier / "arrays.npz", allow_pickle=False) as old, np.load(artifact, allow_pickle=False) as data:
        for key in old.files:
            case, field = key.split("__", 1)
            paired_key = key if field in {"truth", "initial_truth", "observation"} else f"{case}__ekf__{field}"
            np.testing.assert_array_equal(old[key], data[paired_key])
        arrays = dict(data)

    arrays["gordon__ukf__filtered"][1, 0, 0] += 1
    np.savez_compressed(artifact, **arrays)
    manifest["artifacts"][artifact.name] = file_sha256(artifact)
    write_json(paired / "manifest.json", manifest)
    with pytest.raises(ValueError, match="array differs: gordon__ukf__filtered"):
        validate(paired, 20)
