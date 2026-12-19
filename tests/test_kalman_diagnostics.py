import numpy as np
import pytest

import uc_automail as uc_al


def test_nis_uses_the_available_covariance_and_preserves_missing_lags():
    observations = np.array([[2.0, 1.0], [np.nan, 2.0], [4.0, np.nan], [np.nan, np.nan]])
    result = {
        "predicted_observation": np.zeros_like(observations),
        "predicted_observation_covariance": np.array([[4.0, 1.0], [1.0, 1.0]]),
    }
    diagnostics = uc_al.filter_diagnostics(result, observations, max_lag=2)
    np.testing.assert_allclose(diagnostics["nis"], [4 / 3, 4, 4, np.nan])
    np.testing.assert_array_equal(diagnostics["observed_dimensions"], [2, 1, 1, 0])
    np.testing.assert_allclose(diagnostics["normalized_innovation"][0], [1.0, 1.0])
    np.testing.assert_allclose(diagnostics["nis_reference_interval"][:2, 1], [7.3777589, 5.0238862])
    np.testing.assert_array_equal(diagnostics["autocorrelation_pairs"], [[0, 1], [1, 0]])
    assert np.isnan(diagnostics["autocorrelation"][0, 0])
    assert diagnostics["autocorrelation"][1, 0] == pytest.approx(-0.5)
    assert np.isnan(diagnostics["ljung_box_pvalue"]).all()
    assert diagnostics["ljung_box_status"] == ("missing_observations", "missing_observations")
    assert np.isnan(diagnostics["autocorrelation_reference_limit"]).all()
    assert all(not lags.size for lags in diagnostics["autocorrelation_lags_outside_reference"])


def test_ljung_box_distinguishes_serial_correlation_from_innovation_magnitude():
    rng = np.random.default_rng(42)
    white = rng.normal(size=2048)
    correlated = white.copy()
    for index in range(1, len(correlated)):
        correlated[index] = 0.5 * correlated[index - 1] + np.sqrt(0.75) * white[index]
    result = {
        "predicted_observation": np.zeros((len(white), 1)),
        "predicted_observation_covariance": np.eye(1),
    }
    white_stats = uc_al.filter_diagnostics(result, white[:, None], max_lag=5)
    correlated_stats = uc_al.filter_diagnostics(result, correlated[:, None], max_lag=5)
    assert white_stats["mean_nis_per_dimension"] == pytest.approx(1, abs=0.1)
    assert correlated_stats["mean_nis_per_dimension"] == pytest.approx(1, abs=0.1)
    assert abs(white_stats["autocorrelation"][0, 0]) < 0.1
    assert correlated_stats["autocorrelation"][0, 0] > 0.4
    assert white_stats["ljung_box_pvalue"][0] > 0.05
    assert correlated_stats["ljung_box_pvalue"][0] < 0.001
    assert correlated_stats["ljung_box_status"] == ("ok",)
    assert correlated_stats["autocorrelation_reference_limit"][0] == pytest.approx(1.95996398454 / np.sqrt(len(white)))
    assert 1 in correlated_stats["autocorrelation_lags_outside_reference"][0]


def test_pull_and_nees_handle_partial_truth_and_singular_covariance():
    truth = np.array([[0.0, 0.0], [np.nan, 1.0], [0.0, 1.0]])
    result = {
        "filtered": np.array([[2.0, -1.0], [3.0, 2.0], [2.0, 1.0]]),
        "filtered_covariance": np.array([np.diag([4.0, 1.0]), np.diag([4.0, 1.0]), np.diag([0.0, 1.0])]),
    }
    diagnostics = uc_al.evaluate_filter_consistency(truth, result)
    np.testing.assert_allclose(diagnostics["pull"], [[1, -1], [np.nan, 1], [np.nan, 0]])
    np.testing.assert_allclose(diagnostics["pull_mean"], [1, 0])
    np.testing.assert_allclose(diagnostics["pull_std"], [np.nan, 1])
    np.testing.assert_allclose(diagnostics["pull_rms"], [1, np.sqrt(2 / 3)])
    np.testing.assert_allclose(diagnostics["nees"], [2, 1, np.nan])
    np.testing.assert_array_equal(diagnostics["nees_dimensions"], [2, 1, 0])


def test_single_missing_observation_has_no_scores_or_lags():
    result = {"predicted_observation": [[0.0]], "predicted_observation_covariance": [[1.0]]}
    diagnostics = uc_al.filter_diagnostics(result, [[np.nan]])
    assert np.isnan(diagnostics["nis"][0])
    assert np.isnan(diagnostics["mean_nis_per_dimension"])
    assert diagnostics["lags"].size == 0
    assert np.isnan(diagnostics["ljung_box_pvalue"][0])
    assert diagnostics["ljung_box_status"] == ("no_lags",)
    with pytest.raises(ValueError, match="confidence"):
        uc_al.filter_diagnostics(result, [[0.0]], confidence=1)


def test_nonzero_constant_innovations_have_no_autocorrelation_or_pvalue():
    observations = np.full((25, 1), 0.1)
    result = {
        "predicted_observation": np.zeros_like(observations),
        "predicted_observation_covariance": np.eye(1),
    }
    diagnostics = uc_al.filter_diagnostics(result, observations, max_lag=2)
    np.testing.assert_allclose(diagnostics["nis"], 0.01)
    np.testing.assert_array_equal(diagnostics["autocorrelation_pairs"][:, 0], [24, 23])
    assert np.isnan(diagnostics["autocorrelation"]).all()
    assert np.isnan(diagnostics["ljung_box_pvalue"]).all()
    assert diagnostics["ljung_box_status"] == ("constant_series",)


def test_practical_effect_threshold_is_independent_of_ljung_box_and_reference_band():
    observations = np.tile([[-1.], [1.]], (32, 1))
    result = {"predicted_observation": np.zeros_like(observations), "predicted_observation_covariance": [[1.]]}
    stats = uc_al.filter_diagnostics(result, observations, max_lag=2, effect_threshold=1.)
    assert stats["ljung_box_pvalue"][0] < .001
    assert stats["autocorrelation_lags_outside_reference"][0].tolist() == [1, 2]
    assert stats["autocorrelation_lags_above_effect_threshold"][0].size == 0
    large = uc_al.filter_diagnostics(result, observations, max_lag=2, effect_threshold=.9)
    assert large["autocorrelation_lags_above_effect_threshold"][0].tolist() == [1, 2]


def test_physical_lag_bins_count_only_observed_endpoints_and_report_their_distances():
    times = np.array([0., .2, .5, .7, 1.5, 2.25, 4., np.nextafter(4.5, -np.inf), 4.5])
    observations = np.array([
        [1., 2.], [1.5, 1.], [2., np.nan], [2.5, 3.5], [np.nan, 3.],
        [4., 5.], [6., np.nan], [6.5, 7.], [7., 8.],
    ])
    result = {"predicted_observation": np.zeros_like(observations), "predicted_observation_covariance": np.eye(2)}
    stats = uc_al.filter_diagnostics(result, observations, times=times, lag_width=1, max_lag=4)
    np.testing.assert_array_equal(stats["autocorrelation_lag_times"], [1, 2, 3, 4])
    np.testing.assert_array_equal(stats["autocorrelation_lag_intervals"], [[.5, 1.5], [1.5, 2.5], [2.5, 3.5], [3.5, 4.5]])
    for k, (lower, upper) in enumerate(stats["autocorrelation_lag_intervals"]):
        for channel, series in enumerate(observations.T):
            cases = [(i, j) for i in range(len(times)) for j in range(i + 1, len(times))
                     if lower <= times[j] - times[i] < upper and np.isfinite([series[i], series[j]]).all()]
            assert stats["autocorrelation_pairs"][k, channel] == len(cases)
            durations = [times[j] - times[i] for i, j in cases]
            expected_bounds = (min(durations), max(durations)) if durations else (np.nan, np.nan)
            np.testing.assert_array_equal(stats["autocorrelation_time_bounds"][k, channel], expected_bounds)
            expected = np.nan
            if len(cases) >= 2:
                centered = series - np.nanmean(series)
                a, b = zip(*[(centered[i], centered[j]) for i, j in cases])
                expected = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            np.testing.assert_allclose(stats["autocorrelation"][k, channel], expected)
    assert stats["ljung_box_status"] == ("time_lags", "time_lags")
    assert np.isnan(stats["ljung_box_pvalue"]).all()


@pytest.mark.parametrize("physical", [False, True])
def test_seeded_permutation_test_keeps_missing_pairs_and_detects_strong_correlation(physical):
    rng = np.random.default_rng(42)
    observations = rng.normal(size=(180, 1))
    for i in range(1, len(observations)):
        observations[i] += .85 * observations[i - 1]
    observations[::7] = np.nan
    result = {"predicted_observation": np.zeros_like(observations), "predicted_observation_covariance": [[1.]]}
    kwargs = dict(max_lag=4, permutations=99, random_seed=180)
    if physical:
        kwargs.update(times=np.cumsum(np.tile([.6, 1.4], 90)), lag_width=1.)
    stats = uc_al.filter_diagnostics(result, observations, **kwargs)
    repeated = uc_al.filter_diagnostics(result, observations, **kwargs)
    assert stats["autocorrelation_permutation_status"] == ("ok",)
    assert .01 <= stats["autocorrelation_permutation_pvalue"][0] <= .02
    np.testing.assert_array_equal(stats["autocorrelation_permutation_pvalue"],
                                  repeated["autocorrelation_permutation_pvalue"])
    assert np.isnan(stats["ljung_box_pvalue"][0])
    if not physical:
        np.testing.assert_array_equal(stats["autocorrelation_pairs"][:, 0],
                                      [np.count_nonzero(np.isfinite(observations[:-lag]) &
                                                        np.isfinite(observations[lag:]))
                                       for lag in stats["lags"]])


def test_permutation_check_reports_channels_without_enough_information():
    observations = np.array([[np.nan, 5., 1.], [np.nan, 5., np.nan], [np.nan, 5., 2.]])
    result = {"predicted_observation": np.zeros_like(observations), "predicted_observation_covariance": np.eye(3)}
    stats = uc_al.filter_diagnostics(result, observations, permutations=19, random_seed=5)
    assert stats["autocorrelation_permutation_status"] == ("missing_observations", "constant_series", "insufficient_pairs")
    assert np.isnan(stats["autocorrelation_permutation_pvalue"]).all()


@pytest.mark.parametrize(("options", "message"), [
    ({"times": [1.]}, "one finite time"),
    ({"times": [1., 1.]}, "strictly increasing"),
    ({"times": [1., np.inf]}, "one finite time"),
    ({"lag_width": 1.}, "lag_width requires times"),
    ({"times": [1., 2.], "lag_width": 0.}, "lag_width must be finite and positive"),
    ({"permutations": 2.5}, "permutations"),
    ({"effect_threshold": np.nan}, "effect_threshold"),
])
def test_new_autocorrelation_options_validate_time_and_threshold_inputs(options, message):
    result = {"predicted_observation": [[0.], [0.]], "predicted_observation_covariance": [[1.]]}
    with pytest.raises(ValueError, match=message):
        uc_al.filter_diagnostics(result, [[1.], [0.]], **options)
