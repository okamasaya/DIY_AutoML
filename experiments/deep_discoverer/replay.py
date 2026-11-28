"""Replay missing and delayed observations on the NOAA EX2502 DIVE05 track."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

import uc_automail as uc_al
from diy_automl.kalman import filter_series


ARCHIVE_URL = "https://oer.hpc.msstate.edu/okeanos/ex2502/ex2502-DIVE05-ancillary-data.zip"
TRACK_MEMBER = "EX2502_DIVE05_20250323/EX2502_DIVE05_RovTrack1Hz.csv"
TRACK_COLUMNS = ["UNIXTIME", "LAT_DD", "LON_DD", "DEPTH"]
AXES = ["east", "north", "depth"]
PILOT_STARTS = ["2025-03-23T20:00:00Z", "2025-03-23T22:00:00Z"]
EVALUATION_STARTS = {"depth_hold": "2025-03-24T00:07:00Z", "ascent": "2025-03-24T00:17:00Z"}
PILOT_SECONDS, WARMUP_SECONDS, SCORE_SECONDS = 900, 60, 480
CYCLE_SECONDS, DELAY_SECONDS, BASELINE_SAMPLES = 120, 5, 15
EVENTS = {"full_gap": (15, 30), "horizontal_gap": (45, 60), "delay": (75, 100)}
Q_GRID = 10.0 ** np.arange(-6, 2)
R_MULTIPLIERS = [0.25, 0.5, 1.0, 2.0, 4.0]
INITIAL_RATE_SD = 1.0
Z95 = norm.ppf(0.975)


def load_track(archive):
    with ZipFile(archive) as bundle:
        contents = bundle.read(TRACK_MEMBER)
    track = pd.read_csv(BytesIO(contents), usecols=TRACK_COLUMNS)
    seconds = track.pop("UNIXTIME").to_numpy(dtype=float)
    if not (len(seconds) > 1 and np.isfinite(seconds).all() and np.all(seconds == np.floor(seconds))
            and np.all(np.diff(seconds) == 1)):
        raise ValueError("Expected one track row per consecutive UTC second")
    track.index = pd.to_datetime(seconds, unit="s", utc=True)
    lat, lon = np.deg2rad(track[["LAT_DD", "LON_DD"]].to_numpy()).T
    horizontal_rows = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon))
    if not horizontal_rows.size:
        raise ValueError("Track has no finite latitude and longitude pair")
    lat0, lon0 = lat[horizontal_rows[0]], lon[horizontal_rows[0]]
    # Use WGS 84 ellipsoid curvature at the origin for the short horizontal track.
    a, eccentricity_squared = 6_378_137.0, 6.6943799901413165e-3
    curvature = 1.0 - eccentricity_squared * np.sin(lat0)**2
    east = a / np.sqrt(curvature) * np.cos(lat0) * (lon - lon0)
    north = a * (1 - eccentricity_squared) / curvature**1.5 * (lat - lat0)
    positions = pd.DataFrame(np.column_stack((east, north, -track["DEPTH"])), index=track.index, columns=AXES)
    manifest = {
        "url": ARCHIVE_URL, "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        "member": TRACK_MEMBER, "member_sha256": sha256(contents).hexdigest(),
        "rows": len(track), "first_utc": str(track.index[0]), "last_utc": str(track.index[-1]),
        "missing_rows_by_axis": positions.isna().sum().to_dict(),
        "horizontal_origin_lat_lon_deg": np.rad2deg([lat0, lon0]).tolist(),
        "maximum_depth_m": float(positions["depth"].max()),
    }
    return positions, manifest


def get_window(track, start, length, *, warmup=0):
    first = pd.Timestamp(start) - pd.Timedelta(seconds=warmup)
    times = pd.date_range(first, periods=length + warmup, freq="s")
    rows = track.reindex(times)
    if not np.isfinite(rows.to_numpy()).all():
        raise ValueError(f"Window starting {start} has incomplete reference positions")
    return rows


def scalar_trace(observations, q, r):
    time = np.arange(len(observations))
    return filter_series(time, observations, np.zeros(len(time)), process_noise=q,
                         observation_sd=np.sqrt(r), initial_rate_sd=INITIAL_RATE_SD)


def fit_covariances(pilots):
    differences = np.concatenate([np.diff(rows, n=2, axis=0) for rows in pilots])
    centered = differences - np.median(differences, axis=0)
    robust_sd = np.median(np.abs(centered), axis=0) / (0.67448975 * np.sqrt(6))
    fitted = {}
    for axis, name in enumerate(AXES):
        candidates = []
        for q in Q_GRID:
            for multiplier in R_MULTIPLIERS:
                r = robust_sd[axis]**2 * multiplier
                losses = []
                for rows in pilots:
                    observation = rows[:, axis]
                    estimate = scalar_trace(observation, q, r)
                    residual = observation[WARMUP_SECONDS:] - estimate["forecast"][WARMUP_SECONDS:, 0]
                    variance = estimate["forecast_covariance"][WARMUP_SECONDS:, 0, 0] + r
                    losses.append(np.mean(np.log(variance) + residual**2 / variance))
                candidates.append((float(np.mean(losses)), float(q), float(r), multiplier))
        loss, q, r, multiplier = min(candidates)
        fitted[name] = {"q_m2_per_s3": q, "r_m2": r, "r_multiplier": multiplier,
                        "q_at_grid_boundary": q in (Q_GRID[0], Q_GRID[-1]),
                        "r_at_grid_boundary": multiplier in (R_MULTIPLIERS[0], R_MULTIPLIERS[-1]),
                        "twice_mean_nll_without_constant": loss}
    return fitted


def replay_packets(reference, events, *, use_stale):
    readings = reference.copy()
    readings[events["full_gap"]] = np.nan
    readings[events["horizontal_gap"], :2] = np.nan
    packet_source = np.full(len(readings), -1)
    for tick in np.flatnonzero(np.isfinite(readings).any(axis=1)):
        arrival = tick + DELAY_SECONDS * events["delay"][tick]
        if arrival < len(readings) and (use_stale or arrival == tick):
            packet_source[arrival] = tick  # Later-sampled packets take priority on collision.
    available = packet_source >= 0
    received = np.full_like(readings, np.nan)
    received[available] = readings[packet_source[available]]
    age_seconds = np.where(available, np.arange(len(readings)) - packet_source, np.nan)
    return received, age_seconds


def estimate_track(observations, tuning, *, check_batch=False):
    q = np.array([tuning[name]["q_m2_per_s3"] for name in AXES])
    r = np.array([tuning[name]["r_m2"] for name in AXES])
    identity, zero = np.eye(3), np.zeros((3, 3))
    transition = np.block([[identity, identity], [zero, identity]])
    measurement = np.hstack((identity, zero))
    settings = dict(initial_mean=np.r_[observations[0], np.zeros(3)],
                    initial_covariance=np.diag(np.r_[r, np.full(3, INITIAL_RATE_SD**2)]),
                    transition=lambda x, k: transition @ x,
                    transition_jacobian=lambda x, k: transition,
                    measurement=lambda x, k: measurement @ x,
                    measurement_jacobian=lambda x, k: measurement,
                    process_covariance=np.kron([[1/3, 1/2], [1/2, 1]], np.diag(q)),
                    observation_covariance=np.diag(r))
    tracker = uc_al.ExtendedKalmanFilter(**settings)
    rows = [tracker.step(row) for row in observations[1:]]
    result = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    if check_batch:
        batch = uc_al.extended_kalman_filter(observations[1:], **settings)
        for name in result:
            np.testing.assert_allclose(result[name], batch[name], rtol=1e-12, atol=1e-12)
    missing = np.isnan(observations[1:]).all(axis=1)
    for suffix in ("", "_covariance"):
        np.testing.assert_array_equal(result["filtered" + suffix][missing], result["forecast" + suffix][missing])
    position = np.vstack((observations[0], result["filtered"][:, :3]))
    covariance = np.concatenate((np.diag(r)[None], result["filtered_covariance"][:, :3, :3]))
    depth = scalar_trace(observations[:, 2], q[2], r[2])
    np.testing.assert_allclose(depth["filtered"][:, 0], position[:, 2], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(depth["filtered_covariance"][:, 0, 0], covariance[:, 2, 2], rtol=1e-12, atol=1e-12)
    return position, covariance


def baselines(observations):
    last = np.empty_like(observations)
    linear = np.empty_like(observations)
    for axis, values in enumerate(observations.T):
        observed = np.flatnonzero(np.isfinite(values))
        for tick in range(len(values)):
            end = np.searchsorted(observed, tick, side="right")
            recent = observed[max(0, end - BASELINE_SAMPLES):end]
            samples = values[recent]
            last[tick, axis] = samples[-1]
            if samples.size < 2:
                linear[tick, axis] = samples[-1]
                continue
            centered = recent - recent.mean()
            slope = centered @ samples / (centered @ centered)
            linear[tick, axis] = samples.mean() + slope * (tick - recent.mean())
    return last, linear


def scores(error, covariance=None):
    squared = error**2
    result = {"rows": len(error), "axis_rmse_m": np.sqrt(squared.mean(axis=0)).tolist(),
              "horizontal_rmse_m": float(np.sqrt(squared[:, :2].sum(axis=1).mean())),
              "position_rmse_m": float(np.sqrt(squared.sum(axis=1).mean()))}
    if covariance is not None:
        marginal_sd = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
        result["axis_95_coverage"] = (np.abs(error) <= Z95 * marginal_sd).mean(axis=0).tolist()
        result["axis_mean_95_width_m"] = (2 * Z95 * marginal_sd).mean(axis=0).tolist()
        for name, dimensions in (("horizontal", 2), ("position", 3)):
            factor = np.linalg.cholesky(covariance[:, :dimensions, :dimensions])
            scaled = np.linalg.solve(factor, error[:, :dimensions, None])[..., 0]
            cutoff = chi2.ppf(0.95, dimensions)
            result[name + "_95_coverage"] = float(((scaled**2).sum(axis=1) <= cutoff).mean())
            scale = np.diagonal(factor, axis1=1, axis2=2).prod(axis=1).mean()
            unit_ball = np.pi if dimensions == 2 else 4 / 3 * np.pi
            size = "area_m2" if dimensions == 2 else "volume_m3"
            result[f"{name}_mean_95_{size}"] = float(unit_ball * cutoff**(dimensions / 2) * scale)
    return result


def evaluate_segment(reference, tuning):
    positions = reference.to_numpy()
    step = np.arange(len(positions)) - WARMUP_SECONDS
    scored = step >= 0
    phase = step % CYCLE_SECONDS
    events = {name: scored & (phase >= start) & (phase < stop) for name, (start, stop) in EVENTS.items()}
    windows = {"all_scored": scored, **events}
    trace = reference.add_prefix("reference_").copy()
    trace["scored_second"] = step
    for name, mask in events.items():
        trace[name] = mask
    results = {}
    on_time, _ = replay_packets(positions, events, use_stale=False)
    for name, estimate in zip(("persistence", "constant_velocity"), baselines(on_time), strict=True):
        results[name] = {key: scores((estimate - positions)[mask]) for key, mask in windows.items()}
        for axis, values in zip(AXES, estimate.T, strict=True):
            trace[f"{name}_{axis}"] = values

    for name in ("complete", "keep_timestamps", "use_stale"):
        observations, age = (positions, np.zeros(len(positions))) if name == "complete" else replay_packets(
            positions, events, use_stale=name == "use_stale",
        )
        estimate, covariance = estimate_track(observations, tuning, check_batch=name == "keep_timestamps")
        result = {}
        has_observation = np.isfinite(observations).sum(axis=1)
        for key, mask in windows.items():
            result[key] = scores((estimate - positions)[mask], covariance[mask])
            result[key]["prediction_only_rows"] = int((mask & (has_observation == 0)).sum())
            result[key]["partial_observation_rows"] = int((mask & (has_observation > 0) & (has_observation < 3)).sum())
            result[key]["stale_packets_used"] = int((mask & (age > 0)).sum())
        results[name] = result
        trace[f"{name}_packet_age_s"] = age
        for index, axis in enumerate(AXES):
            trace[f"{name}_{axis}"] = estimate[:, index]
            trace[f"{name}_{axis}_sd"] = np.sqrt(covariance[:, index, index])
    return results, trace


def plot_replay(traces, output):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 7), layout="constrained")
    panels = figure.subplots(2, 2)
    figure.suptitle("Deep Discoverer | NOAA EX2502 DIVE05 navigation replay")
    for row, (name, trace) in zip(panels, traces.items(), strict=True):
        title = name.replace("_", " ").capitalize()
        scored = trace[trace["scored_second"] >= 0]
        east, north = scored["reference_east"], scored["reference_north"]
        row[0].plot(east, north, color="#1e546e", linewidth=1)
        row[0].scatter(east.iloc[0], north.iloc[0], s=18, color="#1e546e", label="Start")
        row[0].set(aspect="equal", title=f"{title} | reference horizontal track", xlabel="East (m)", ylabel="North (m)")
        row[0].legend(loc="best")
        start, stop = EVENTS["delay"]
        zoom = scored[scored["scored_second"].between(start - 5, stop + DELAY_SECONDS)]
        time = zoom["scored_second"]
        row[1].axvspan(start, stop, color="0.9", label="Delayed samples")
        row[1].axhline(0, color="0.4", linewidth=0.8)
        for condition, color, label in (("keep_timestamps", "#007a7a", "Use on-time only"),
                                        ("use_stale", "#b34926", "Use stale as current")):
            error = zoom[f"{condition}_depth"] - zoom["reference_depth"]
            radius = Z95 * zoom[f"{condition}_depth_sd"]
            row[1].plot(time, error, color=color, label=label)
            row[1].fill_between(time, error - radius, error + radius, color=color, alpha=0.16)
        row[1].set(title=f"{title} | first delay and 95% intervals", xlabel="Seconds into evaluation",
                   ylabel="Depth estimate minus reference (m)")
    panels[0, 1].legend(fontsize=8, loc="best")
    figure.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    track, source = load_track(args.archive)
    pilots = [get_window(track, start, PILOT_SECONDS).to_numpy() for start in PILOT_STARTS]
    tuning = fit_covariances(pilots)
    result = {
        "version": uc_al.__version__, "source": source, "axes": AXES,
        "pilot_starts_utc": PILOT_STARTS, "pilot_seconds_each": PILOT_SECONDS, "tuning": tuning,
        "pilot_q_grid_m2_per_s3": Q_GRID.tolist(), "pilot_r_multipliers": R_MULTIPLIERS,
        "step_seconds": 1, "warmup_seconds": WARMUP_SECONDS, "scored_seconds_each": SCORE_SECONDS,
        "cycle_seconds": CYCLE_SECONDS, "events_within_cycle_stop_exclusive": EVENTS,
        "packet_delay_seconds": DELAY_SECONDS, "baseline_velocity_samples": BASELINE_SAMPLES,
        "segments": {},
    }
    traces = {}
    for name, start in EVALUATION_STARTS.items():
        reference = get_window(track, start, SCORE_SECONDS, warmup=WARMUP_SECONDS)
        metrics, trace = evaluate_segment(reference, tuning)
        selected = reference.iloc[WARMUP_SECONDS:]
        result["segments"][name] = {"start_utc": start, "last_utc": str(selected.index[-1]),
                                      "depth_range_m": [float(selected.depth.min()), float(selected.depth.max())],
                                      "depth_change_m": float(selected.depth.iloc[-1] - selected.depth.iloc[0]),
                                      "metrics": metrics}
        trace.insert(0, "segment", name)
        traces[name] = trace
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.concat(traces.values()).to_csv(args.output / "trace.csv", index_label="timestamp_utc", lineterminator="\n")
    plot_replay(traces, args.output / "replay.png")


if __name__ == "__main__":
    main()
