import numpy as np
import pandas as pd
import pytest

from diy_automl import extended_kalman_filter, unscented_kalman_filter
from diy_automl.ekf_benchmark import CASES, run_ekf_benchmark
from diy_automl.kalman import filter_series
from diy_automl.reporting import file_sha256, write_json
from diy_automl.validation import validate
from uc_automail import ExtendedKalmanFilter, filter_diagnostics


@pytest.mark.parametrize("algorithm", [extended_kalman_filter, unscented_kalman_filter])
def test_nonlinear_filter_matches_existing_linear_filter_with_irregular_steps_and_missing_observation(algorithm):
    time = np.array([0, 0.5, 2.0, 4.0, 4.25])
    readings = np.array([0, 0.7, np.nan, 5.5, 6.0])
    commands = np.array([1.0, 0.2, 0.4, -0.2, 0.0])
    dt = np.diff(time)
    transitions = np.array([[[1, step], [0, 1]] for step in dt])
    process = np.array([0.3 * np.array([[step**3 / 3, step**2 / 2], [step**2 / 2, step]]) for step in dt])
    controls = commands[:-1, None] * np.column_stack([dt**2 / 2, dt])
    linear = filter_series(time, readings, commands, observation_sd=0.5, process_noise=0.3,
                           initial_rate=1, initial_rate_sd=2)
    derivatives = dict(transition_jacobian=lambda x, k: transitions[k - 1], measurement_jacobian=lambda x, k: [[1, 0]])
    estimated = algorithm(
        readings[1:, None], initial_mean=[0, 1], initial_covariance=[[0.25, 0], [0, 4]],
        transition=lambda x, k: transitions[k - 1] @ x + controls[k - 1],
        measurement=lambda x, k: [x[0]],
        process_covariance=process, observation_covariance=[[0.25]],
        **(derivatives if algorithm is extended_kalman_filter else {}),
    )
    for key in ("forecast", "filtered", "forecast_covariance", "filtered_covariance"):
        np.testing.assert_allclose(estimated[key], linear[key][1:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(estimated["predicted_observation_covariance"][:, 0, 0],
                               estimated["forecast_covariance"][:, 0, 0] + 0.25)


@pytest.mark.parametrize("algorithm", [extended_kalman_filter, unscented_kalman_filter])
def test_multivariate_update_uses_only_available_observation_components(algorithm):
    matrix = np.array([[2, 1], [1, -1]])
    prior = np.array([[2, 0.5], [0.5, 1]])
    noise = np.array([[2, 0.3], [0.3, 3]])
    derivatives = dict(transition_jacobian=lambda x, k: np.eye(2), measurement_jacobian=lambda x, k: matrix)
    result = algorithm(
        [[np.nan, 8], [np.nan, np.nan]], initial_mean=[0, 0], initial_covariance=prior,
        transition=lambda x, k: x, measurement=lambda x, k: matrix @ x,
        process_covariance=np.zeros((2, 2)), observation_covariance=noise,
        **(derivatives if algorithm is extended_kalman_filter else {}),
    )
    np.testing.assert_array_equal(result["forecast"][0], [0, 0])
    np.testing.assert_allclose(result["predicted_observation_covariance"][0], matrix @ prior @ matrix.T + noise)
    np.testing.assert_allclose(result["filtered"][0], [2.4, -0.8])
    np.testing.assert_allclose(result["filtered_covariance"][0], [[1.55, 0.65], [0.65, 0.95]])
    np.testing.assert_allclose(result["filtered"][1], result["forecast"][1])
    np.testing.assert_allclose(result["filtered_covariance"][1], result["forecast_covariance"][1])


def test_streaming_ekf_matches_batch_with_controls_and_missing_observations():
    def transition(state, step, control):
        return (1 + 0.1 * control[0]) * state + step * control

    settings = dict(
        initial_mean=[1, 0], initial_covariance=np.eye(2),
        transition=transition, transition_jacobian=lambda x, k, u: (1 + 0.1 * u[0]) * np.eye(2),
        measurement=lambda x, k: x, measurement_jacobian=lambda x, k: np.eye(2),
        process_covariance=0.1 * np.eye(2), observation_covariance=[[1, 0.2], [0.2, 1]],
    )
    observations = [[1.5, 0.25], [np.nan, 2], [np.nan, np.nan], [3, -2]]
    controls = [[0.5, -0.5], [1, 0], [0, -1], [-1, 0]]
    batch = extended_kalman_filter(observations, controls=controls, **settings)
    streaming = ExtendedKalmanFilter(**settings)
    steps = [streaming.step(row, control=u) for row, u in zip(observations, controls, strict=True)]
    for key, expected in batch.items():
        np.testing.assert_allclose(np.stack([step[key] for step in steps]), expected)
    np.testing.assert_allclose(batch["filtered"][2], batch["forecast"][2])
    np.testing.assert_allclose(batch["filtered_covariance"][2], batch["forecast_covariance"][2])

    with pytest.raises(ValueError, match="one finite scalar"):
        extended_kalman_filter(observations, controls=controls[:-1], **settings)


def test_streaming_ekf_can_retry_a_failed_step_and_owns_its_state():
    def transition(state, step, control):
        if control < 0:
            state[:] = -100
            raise RuntimeError("Transient callback failure")
        return state + step * control

    settings = dict(
        initial_mean=[0], initial_covariance=[[1]],
        transition=transition, transition_jacobian=lambda x, k, u: [[1]],
        measurement=lambda x, k: x, measurement_jacobian=lambda x, k: [[1]],
        process_covariance=[[0]], observation_covariance=[[1]],
    )
    streaming = ExtendedKalmanFilter(**settings)
    first = streaming.step([np.nan], control=1)
    first["filtered"][:] = 100
    first["filtered_covariance"][:] = 100
    with pytest.raises(RuntimeError, match="Transient"):
        streaming.step([np.nan], control=-1)
    with pytest.raises(ValueError, match="Control must be a finite"):
        streaming.step([np.nan], control=np.inf)
    recovered = streaming.step([np.nan], control=1)
    np.testing.assert_allclose(recovered["filtered"], [3])
    np.testing.assert_allclose(recovered["filtered_covariance"], [[1]])


def test_streaming_ekf_step_covariances_and_diagnostics_match_batch():
    process = np.diag([.03, .05])
    noise = np.array([[.5, .2], [.2, .6]])
    transition_matrix = np.array([[1, .25], [0, .9]])
    settings = dict(
        initial_mean=[.1, .4], initial_covariance=np.eye(2),
        transition=lambda x, k, u: transition_matrix @ x + u,
        transition_jacobian=lambda x, k, u: transition_matrix,
        measurement=lambda x, k: x, measurement_jacobian=lambda x, k: np.eye(2),
        process_covariance=process, observation_covariance=noise,
    )
    observations = [[.1, .5], [np.nan, .3], [np.nan, np.nan], [.9, np.nan]]
    controls = [[.02, .01], [.1, 0], [0, -.04], [.06, .1]]
    overrides = [{"process_covariance": 2 * process}, {"observation_covariance": .5 * noise},
                 {"process_covariance": 3 * process, "observation_covariance": 2 * noise}, {}]
    tracker = ExtendedKalmanFilter(**settings)
    steps = [tracker.step(z, control=u, diagnostics=True, **override)
             for z, u, override in zip(observations, controls, overrides, strict=True)]
    batch = extended_kalman_filter(observations, controls=controls, **{
        **settings, "process_covariance": [item.get("process_covariance", process) for item in overrides],
        "observation_covariance": [item.get("observation_covariance", noise) for item in overrides],
    })
    for key, expected in batch.items():
        np.testing.assert_array_equal([row[key] for row in steps], expected)
    diagnostics = filter_diagnostics(batch, observations, max_lag=0)
    for key in ("innovation", "nis", "observed_dimensions"):
        np.testing.assert_array_equal([row[key] for row in steps], diagnostics[key])
    np.testing.assert_array_equal([row["observed_dimensions"] for row in steps], [2, 1, 0, 1])
    assert np.isnan(steps[2]["nis"])


def test_streaming_ekf_owns_public_state_and_resets_to_default_or_supplied_state():
    initial_mean = np.array([1.])
    initial_covariance = np.array([[2.]])
    tracker = ExtendedKalmanFilter(
        initial_mean=initial_mean, initial_covariance=initial_covariance,
        transition=lambda x, step: x + step, transition_jacobian=lambda x, k: [[1]],
        measurement=lambda x, k: x, measurement_jacobian=lambda x, k: [[1]],
        process_covariance=[[0]], observation_covariance=[[1]],
    )
    initial_mean[:] = initial_covariance[:] = 99
    assert tracker.step_count == 0
    first = tracker.step([np.nan])
    np.testing.assert_array_equal(tracker.mean, [2])
    np.testing.assert_array_equal(tracker.covariance, [[2]])
    assert tracker.step_count == 1
    exported_mean, exported_covariance = tracker.mean, tracker.covariance
    exported_mean[:] = exported_covariance[:] = 99
    with pytest.raises(ValueError, match="both a mean and a covariance"):
        tracker.reset(mean=[5])
    with pytest.raises(ValueError, match="Reset covariance must be positive semidefinite"):
        tracker.reset([5], [[-1]])
    with pytest.raises(ValueError, match="Process covariance must be positive semidefinite"):
        tracker.step([np.nan], process_covariance=[[-1]])
    with pytest.raises(ValueError, match="Observation covariance must be positive definite"):
        tracker.step([np.nan], observation_covariance=[[0]])
    np.testing.assert_array_equal(tracker.mean, [2])
    np.testing.assert_array_equal(tracker.covariance, [[2]])
    assert tracker.step_count == 1

    mean, covariance = np.array([5.]), np.array([[3.]])
    tracker.reset(mean, covariance)
    mean[:] = covariance[:] = 99
    assert tracker.step_count == 0
    np.testing.assert_array_equal(tracker.step([np.nan])["filtered"], [6])
    np.testing.assert_array_equal(tracker.covariance, [[3]])
    tracker.reset()
    assert tracker.step_count == 0
    restarted = tracker.step([np.nan])
    assert restarted.keys() == first.keys()
    for key in first:
        np.testing.assert_array_equal(restarted[key], first[key])


@pytest.mark.parametrize("callback", ["transition", "transition_jacobian"])
def test_ekf_explains_incompatible_control_callback_signature(callback):
    settings = dict(
        initial_mean=[0], initial_covariance=[[1]],
        transition=lambda x, step, control: x + control, transition_jacobian=lambda x, k, u: [[1]],
        measurement=lambda x, k: x, measurement_jacobian=lambda x, k: [[1]],
        process_covariance=[[0]], observation_covariance=[[1]],
    )
    settings[callback] = lambda x, step: x
    tracker = ExtendedKalmanFilter(**settings)
    message = rf"{callback} must accept \(state, step, control\)"
    with pytest.raises(TypeError, match=message):
        tracker.step([0], control=1)
    assert tracker.step_count == 0
    with pytest.raises(TypeError, match=message):
        extended_kalman_filter([[0]], controls=[1], **settings)


def test_ekf_model_callback_can_read_state_and_keeps_its_internal_error():
    def transition(x, step, control):
        np.testing.assert_array_equal(tracker.mean, x)
        np.testing.assert_array_equal(tracker.covariance, [[1]])
        assert tracker.step_count == step - 1
        if control == 0:
            raise TypeError("internal callback error")
        if control < 0:
            tracker.reset()
        return x + control

    tracker = ExtendedKalmanFilter(
        initial_mean=[0], initial_covariance=[[1]],
        transition=transition, transition_jacobian=lambda x, k, u: [[1]],
        measurement=lambda x, k: x, measurement_jacobian=lambda x, k: [[1]],
        process_covariance=[[0]], observation_covariance=[[1]],
    )
    with pytest.raises(TypeError, match="^internal callback error$"):
        tracker.step([np.nan], control=0)
    with pytest.raises(RuntimeError, match="Cannot reset"):
        tracker.step([np.nan], control=-1)
    assert tracker.step_count == 0
    np.testing.assert_array_equal(tracker.step([np.nan], control=1)["filtered"], [1])
    assert tracker.step_count == 1


def test_squared_measurement_at_zero_has_zero_first_order_gain():
    result = extended_kalman_filter(
        [[4]], initial_mean=[0], initial_covariance=[[1]],
        transition=lambda x, k: x, transition_jacobian=lambda x, k: [[1]],
        measurement=lambda x, k: x**2, measurement_jacobian=lambda x, k: [[2 * x[0]]],
        process_covariance=[[0]], observation_covariance=[[1]],
    )
    np.testing.assert_array_equal(result["filtered"], result["forecast"])
    np.testing.assert_array_equal(result["filtered_covariance"], result["forecast_covariance"])


@pytest.mark.parametrize(("override", "message"), [
    ({"measurement_jacobian": lambda x, k: [1]}, "Measurement Jacobian must be finite"),
    ({"process_covariance": [[-1]]}, "Process covariance must be positive semidefinite"),
    ({"observation_covariance": [[0]]}, "Observation covariance must be positive definite"),
])
def test_invalid_nonlinear_model_inputs(override, message):
    settings = dict(initial_mean=[0], initial_covariance=[[1]], transition=lambda x, k: x,
                    transition_jacobian=lambda x, k: [[1]], measurement=lambda x, k: x,
                    measurement_jacobian=lambda x, k: [[1]], process_covariance=[[1]], observation_covariance=[[1]])
    with pytest.raises(ValueError, match=message):
        extended_kalman_filter([[1]], **{**settings, **override})


@pytest.mark.parametrize("model", CASES.values(), ids=CASES.keys())
def test_benchmark_jacobians_match_finite_differences(model):
    x = np.array([-7, -1.2, -0.01, 0, 1.3, 4.0])
    step, eps = 4, 1e-6
    for transform, derivative in ((model.transition, model.transition_derivative),
                                  (model.measurement, model.measurement_derivative)):
        finite_difference = (transform(x + eps, step) - transform(x - eps, step)) / (2 * eps)
        np.testing.assert_allclose(derivative(x, step), finite_difference, atol=2e-8, rtol=0)


def test_ekf_benchmark_report_and_replay(tmp_path):
    result = run_ekf_benchmark(tmp_path / "run", steps=12, trajectories=3)
    manifest = validate(result, 19)
    assert manifest["settings"] == {"seed": 42, "steps": 12, "trajectories": 3}
    report = pd.read_excel(result / "report.xlsx", sheet_name=None)
    assert report["Metrics"]["Rows"].tolist() == [36] * 6
    assert report["By_Trajectory"]["Rows"].tolist() == [12] * 18
    metric = report["Metrics"].set_index(["Case", "Stage", "Target"]).loc[("gordon", "Filtered", "State")]
    artifact = result / "arrays.npz"
    with np.load(artifact, allow_pickle=False) as stored:
        arrays = dict(stored)
    error = arrays["gordon__truth"] - arrays["gordon__filtered"][..., 0]
    margin = 1.959963984540054 * np.sqrt(arrays["gordon__filtered_covariance"][..., 0, 0])
    assert metric["RMSE"] == pytest.approx(np.sqrt(np.mean(error**2)))
    assert metric["Coverage"] == pytest.approx(np.mean(np.abs(error) <= margin))

    arrays["gordon__observation"][1, 2] += 1
    np.savez_compressed(artifact, **arrays)
    manifest["artifacts"][artifact.name] = file_sha256(artifact)
    write_json(result / "manifest.json", manifest)
    with pytest.raises(ValueError, match="EKF benchmark array differs: gordon__observation"):
        validate(result, 19)
