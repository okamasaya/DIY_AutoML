"""Compare a fixed-origin EMA–Kalman forecast with causal next-session evaluation."""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from diy_automl.extended_kalman import extended_kalman_filter
from diy_automl.reporting import fail, file_sha256, save, source_hashes, summary, write_json
from diy_automl.series_forecast import forecast_series, paired_mae_intervals


def read_prices(source, split_multiplier):
    if source.suffix.lower() == ".json":
        chart = json.loads(source.read_text(encoding="utf-8"))["chart"]["result"][0]
        dates = (pd.to_datetime(chart["timestamp"], unit="s", utc=True)
                 .tz_convert(chart["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
        prices = np.asarray(chart["indicators"]["quote"][0]["close"], dtype=float)
        frame = pd.DataFrame({"Date": dates, "Close": prices})
    else:
        frame = pd.read_csv(source, usecols=["Date", "Close"])
        frame["Date"] = pd.to_datetime(frame["Date"], format="%Y-%m-%d", errors="raise")
    frame["Close"] = (frame["Close"].astype(float) * split_multiplier).round(2)
    if (frame.Date.isna().any() or frame.Date.duplicated().any()
            or not frame.Date.is_monotonic_increasing or not np.isfinite(frame.Close).all()
            or not frame.Close.gt(0).all()):
        raise ValueError("Expected distinct ascending trading dates and finite positive closing prices")
    return frame


def notebook_forecast(prices, split):
    history = prices[:split]
    anchor = history[-1]
    breaks = np.flatnonzero(np.abs(history - anchor) / anchor > .5)
    start = int(breaks[-1]) if len(breaks) else 0
    train = pd.Series(history[start:])
    if len(train) < 3:
        raise ValueError("The notebook's trailing 50% filter left fewer than three training prices")
    volatility = float(train.pct_change().tail(20).std())
    regime, span, reported_window = (
        ("LOW", 12, 180) if volatility < .015 else ("NORMAL", 6, 120) if volatility < .030 else ("HIGH", 3, 60)
    )
    ema = train.ewm(span=span, adjust=False).mean().to_numpy()
    rate = np.diff(ema[-5:]).mean() if len(ema) >= 6 else ema[1] - ema[0]
    transition = np.array([[1., 1.], [0., 1.]])
    measurement = np.array([[1., 0.]])
    result = extended_kalman_filter(
        ema[:, None], initial_mean=[ema[0], rate], initial_covariance=np.eye(2) * 1000,
        transition=lambda state, _step: transition @ state, transition_jacobian=lambda *_: transition,
        measurement=lambda state, _step: measurement @ state, measurement_jacobian=lambda *_: measurement,
        process_covariance=np.eye(2), observation_covariance=[[25.]],
    )
    level, slope = result["filtered"][-1]
    predictions = level + slope * np.arange(1, len(prices) - split + 1)
    return predictions, {"training_start_index": start, "training_rows": len(train), "volatility": volatility,
                         "market_regime": regime, "ema_span": span, "reported_window_not_used": reported_window,
                         "initial_forecast_level": float(level), "final_rate": float(slope), "last_close": float(anchor)}


def rolling_forecasts(prices, split):
    result = forecast_series(prices, holdout_rows=len(prices)-split, models=("trend",), transform="log")
    forecasts = {
        label: tuple(result["forecasts"][method][field][split:-1] for field in ("forecast", "lower", "upper"))
        for label, method in (("Last close", "last"), ("Linear Kalman (log price)", "trend"))
    }
    baseline, kalman = (row["Selection RMSE"] for row in result["scores"])
    fit_end, select_end = result["fit_end"], result["selection_end"]
    use_kalman = result["selected"] == "trend"
    decision = {"Paired observations": select_end-fit_end, "Kalman RMSE": kalman,
                "Last observation RMSE": baseline, "Relative RMSE gain": (baseline-kalman)/baseline if baseline else None,
                "Minimum gain": .05, "Selected method": "Kalman" if use_kalman else "Last observation",
                "Reason": "Minimum gain met" if use_kalman else "Minimum gain not met",
                "ratio": result["settings"]["trend"]["process_ratio"], "scale_fit_rows": fit_end,
                "selection_rows": select_end-fit_end, "calibration_rows": split-select_end}
    tuning = pd.DataFrame(result["tuning"]).drop(columns="Model").rename(columns={"Process ratio": "Process / observation"})
    return forecasts, decision, tuning


def scores(protocol, method, actual, forecast, lower=None, upper=None):
    residual = forecast - actual
    row = {"Protocol": protocol, "Method": method, "Rows": len(actual), "MAE": np.abs(residual).mean(),
           "RMSE": np.sqrt(np.mean(residual**2)), "Negative forecasts": np.count_nonzero(forecast < 0)}
    if lower is not None:
        covered = (lower <= actual) & (actual <= upper)
        row.update(Covered=int(covered.sum()), Coverage=covered.mean(), **{"Mean interval width": (upper-lower).mean()})
    return row


def block_differences(actual, baseline, candidate):
    """Paired moving-block sensitivity of the rolling MAE difference."""
    return pd.DataFrame(paired_mae_intervals(actual, baseline, candidate))


def save_figure(path, dates, actual, fixed, anchor, naive, kalman, selected):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    figure = Figure(figsize=(10, 6.7), layout="constrained")
    FigureCanvasAgg(figure)
    fixed_ax, rolling_ax = figure.subplots(2, 1, sharex=True)
    fixed_ax.plot(dates, actual, color="#163a57", label="Observed")
    fixed_ax.plot(dates, fixed, color="#c35a43", label="Notebook EMA + Kalman")
    fixed_ax.axhline(anchor, linestyle="--", color="#6d7c82", label="Last close at origin")
    fixed_ax.set_title("One origin, all test sessions")
    rolling_ax.fill_between(dates, selected[1], selected[2], color="#87aebe", alpha=.30,
                            label="Selected method: empirical 95% band")
    rolling_ax.plot(dates, actual, color="#163a57", label="Observed")
    rolling_ax.plot(dates, naive, linestyle="--", color="#6d7c82", label="Last close")
    rolling_ax.plot(dates, kalman, color="#2b806a", label="Linear Kalman (log price)")
    rolling_ax.set_title("Next session, updated after each close")
    for ax in (fixed_ax, rolling_ax):
        ax.set_ylabel("Close (JPY)")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="best", fontsize=8)
    figure.savefig(path, dpi=150)


def run(source, output, start_test, end, split_multiplier):
    if not np.isfinite(split_multiplier) or split_multiplier <= 0:
        raise ValueError("A positive price multiplier is required")
    source = source.resolve()
    digest = file_sha256(source)
    frame = read_prices(source, split_multiplier)
    frame = frame[frame.Date.lt(pd.Timestamp(end))]
    split = int(frame.Date.lt(pd.Timestamp(start_test)).sum())
    prices = frame.Close.to_numpy()
    if split < 24 or len(prices) - split < 6:
        raise ValueError("Provide at least 24 pre-test and six held-out trading sessions")
    if file_sha256(source) != digest:
        raise ValueError("Input changed while reading")
    actual, dates = prices[split:], frame.Date.iloc[split:].reset_index(drop=True)
    fixed, notebook = notebook_forecast(prices, split)
    notebook["training_start"] = frame.Date.iloc[notebook["training_start_index"]].date().isoformat()
    rolling, decision, selection_scores = rolling_forecasts(prices, split)
    naive, kalman = rolling["Last close"], rolling["Linear Kalman (log price)"]
    selected_method = "Linear Kalman (log price)" if decision["Selected method"] == "Kalman" else "Last close"
    fixed_base = np.full_like(actual, prices[split-1])
    score_rows = [scores("Fixed origin", "Notebook EMA + Kalman", actual, fixed),
                  scores("Fixed origin", "Last close", actual, fixed_base)]
    score_rows += [scores("Next session", name, actual, *predictions) for name, predictions in rolling.items()]
    tables = {
        "Summary": summary([("Selected next-session method", selected_method),
                            ("Forecast origins", "Fixed at last pre-test close, or updated after each realized close"),
                            ("Intervals", "Next-session signed log residual quantiles on a separate pre-test segment"),
                            ("MAE difference", "Kalman minus last close, paired by date; descriptive with a short held-out period")]),
        "Scores": pd.DataFrame(score_rows),
        "Selection": selection_scores,
        "Block_Sensitivity": block_differences(actual, naive[0], kalman[0]),
        "Forecasts": pd.DataFrame({
            "Date": dates.dt.strftime("%Y-%m-%d"), "Actual": actual, "Fixed notebook": fixed,
            "Fixed last close": fixed_base, "Rolling last close": naive[0], "Baseline lower": naive[1],
            "Baseline upper": naive[2], "Rolling Kalman": kalman[0], "Kalman lower": kalman[1], "Kalman upper": kalman[2],
        }),
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "experiment": "stock_forecast", "csv_or_chart": str(source), "input_sha256": digest,
        "analysis_sha256": file_sha256(Path(__file__)), "source_hashes": source_hashes(),
        "price_multiplier": split_multiplier,
        "start_test": start_test, "end_exclusive": end, "prefix_rows": split, "test_rows": len(actual),
        "notebook": notebook, "rolling_decision": decision, "selected_method": selected_method,
    }
    write_json(output / "manifest.json", manifest)
    try:
        save_figure(output / "forecast.png", dates, actual, fixed, prices[split-1], naive[0],
                    kalman[0], rolling[selected_method])
        save(output, manifest, tables, {"actual": actual, "fixed": fixed, "last_close": naive[0],
                                       "kalman": kalman[0]}, extra_artifacts=("forecast.png",))
    except Exception as error:
        fail(output, manifest, error)
        raise
    print(tables["Scores"].to_string(index=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Date,Close CSV or Yahoo chart JSON")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start-test", required=True, help="First held-out date (inclusive)")
    parser.add_argument("--end", required=True, help="End date (exclusive)")
    parser.add_argument("--price-multiplier", type=float, default=1.)
    args = parser.parse_args()
    print(run(args.input, args.output, args.start_test, args.end, args.price_multiplier))


if __name__ == "__main__":
    main()
