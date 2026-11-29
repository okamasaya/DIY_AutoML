import numpy as np

from experiments.stock_forecast.run import notebook_forecast, rolling_forecasts


def test_forecasts_use_only_prices_available_at_the_origin():
    rng = np.random.default_rng(42)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, .025, size=80)))
    split = 60
    first = notebook_forecast(prices, split)[0]
    rolling, decision, _ = rolling_forecasts(prices, split)

    changed = prices.copy()
    changed[split:] *= 1.15
    np.testing.assert_array_equal(first, notebook_forecast(changed, split)[0])
    updated, new_decision, _ = rolling_forecasts(changed, split)
    assert new_decision == decision
    for method in rolling:
        np.testing.assert_array_equal(np.asarray(rolling[method])[:, 0], np.asarray(updated[method])[:, 0])
    np.testing.assert_allclose(updated["Last close"][0][1:], changed[split:-1])
