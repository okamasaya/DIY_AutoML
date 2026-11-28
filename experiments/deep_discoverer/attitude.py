"""Evaluate whether PHINS attitude improves five-second depth forecasts on DIVE05."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from struct import Struct
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import uc_automail as uc_al
from replay import Z95, load_track, scalar_trace


ATTITUDE_URL = "https://oer.hpc.msstate.edu/okeanos/ex2502/ex2502-Sub-Data.zip"
BYTE_RANGE = (737067520, 789070460)
LOCAL_ZIP_HEADER = Struct("<4s5H3L2H")
PHINS_DATES = ("20250323", "20250324")
DIVE = ("2025-03-23T19:07:36Z", "2025-03-24T02:30:49Z")
TRAIN = ("2025-03-23T23:22:00Z", "2025-03-23T23:54:00Z")
TEST = ("2025-03-24T00:17:00Z", "2025-03-24T01:34:00Z")
HORIZON, WARMUP, SPEED_SECONDS = 5, 60, 30
SPEED_BINS = [-0.55, -0.525, -0.50, -0.475, -0.45]
LOW_TILT, HIGH_TILT = 1.25, 1.60
MATCH_BLOCK = "10min"
BOOTSTRAP_BLOCK, BOOTSTRAP_COUNT, SEED = "2min", 2000, 20261128
MAX_AGE_SECONDS = 0.25


def phins_csv_members(archive_slice):
    if len(archive_slice) != BYTE_RANGE[1] - BYTE_RANGE[0] + 1:
        raise ValueError("Expected exactly the documented NOAA ZIP byte range")
    offset = 0
    for day in PHINS_DATES:
        signature, _, flags, method, _, _, crc, length, size, name_size, extra_size = LOCAL_ZIP_HEADER.unpack_from(
            archive_slice, offset,
        )
        name_start = offset + LOCAL_ZIP_HEADER.size
        name = archive_slice[name_start:name_start + name_size].decode("ascii")
        expected = f"Submersible_Sensor_Raw_Data/VEHICLES/PHINS_{day}-000000.RAW"
        if signature != b"PK\x03\x04" or flags != 0 or method != 8 or name != expected:
            raise ValueError(f"Expected an unencrypted deflated ZIP member named {expected}")
        data_start = name_start + name_size + extra_size
        offset = data_start + length
        contents = zlib.decompress(memoryview(archive_slice)[data_start:offset], -15)
        if len(contents) != size or zlib.crc32(contents) != crc:
            raise ValueError(f"NOAA ZIP member {name} failed size or CRC validation")
        yield name, contents
    if offset != len(archive_slice):
        raise ValueError("Unexpected additional bytes in the NOAA ZIP range")


def load_attitude(path, limits):
    archive_slice = path.read_bytes()
    selected, sources = [], []
    lower, upper = limits[0] - MAX_AGE_SECONDS, limits[-1]
    for member, contents in phins_csv_members(archive_slice):
        sources.append({"member": member, "sha256": sha256(contents).hexdigest()})
        stream = BytesIO(contents)
        header = next(line for line in stream if line.startswith(b"#RECORDED_DATE-"))
        if header.split(b",")[2:5] != [b"DATA_UNIX_TIME-sec", b"ROLL", b"PITCH"]:
            raise ValueError(f"Unrecognized PHINS columns in {member}")
        stream.seek(0)
        chunks = pd.read_csv(stream, comment="#", header=None, usecols=[0, 1, 2, 3, 4],
                             names=["date", "clock", "sample_time", "roll_deg", "pitch_deg"], chunksize=100_000)
        for chunk in chunks:
            chunk = chunk.loc[chunk.sample_time.between(lower, upper)].copy()
            if chunk.empty:
                continue
            recorded = pd.to_datetime(chunk.pop("date") + " " + chunk.pop("clock"), utc=True,
                                      format="%m/%d/%Y %H:%M:%S.%f")
            chunk["arrival_time"] = np.maximum(recorded.astype("int64").to_numpy() / 1e9, chunk.sample_time)
            selected.append(chunk)
    samples = pd.concat(selected, ignore_index=True).sort_values(["arrival_time", "sample_time"])
    manifest = {"url": ATTITUDE_URL, "byte_range": BYTE_RANGE, "range_sha256": sha256(archive_slice).hexdigest(),
                "members": sources, "max_sample_age_seconds": MAX_AGE_SECONDS}
    return samples, manifest


def align_samples(track, attitude):
    timeline = track[["depth"]].rename_axis("time").reset_index()
    timeline["tick"] = timeline.time.astype("int64") / 1e9
    joined = pd.merge_asof(timeline, attitude, left_on="tick", right_on="arrival_time",
                           direction="backward", tolerance=MAX_AGE_SECONDS).set_index("time")
    joined["sample_age_seconds"] = joined.tick - joined.sample_time
    angles = np.deg2rad(joined[["roll_deg", "pitch_deg"]].to_numpy())
    joined["tilt_deg"] = np.rad2deg(np.arccos(np.clip(np.cos(angles).prod(axis=1), -1, 1)))
    joined["recent_depth_rate_m_s"] = joined.depth.diff(SPEED_SECONDS) / SPEED_SECONDS
    # A recent arrival alone is insufficient when it contains an old measurement.
    joined.loc[joined.sample_age_seconds.gt(MAX_AGE_SECONDS), ["roll_deg", "pitch_deg", "tilt_deg"]] = np.nan
    return joined


def forecast_rows(aligned, window, q, r):
    rows = aligned.loc[(aligned.index >= window[0]) & (aligned.index < window[1])].copy()
    state = scalar_trace(rows.depth.to_numpy(), q, r)
    projection = np.array([1, HORIZON])
    rows["reference_depth_m"] = rows.depth.shift(-HORIZON)
    rows["base_depth_forecast_m"] = state["filtered"] @ projection
    rows["base_observation_variance_m2"] = projection @ state["filtered_covariance"] @ projection + r
    rows = rows.iloc[WARMUP:-HORIZON:HORIZON]
    cols = ["reference_depth_m", "base_depth_forecast_m", "base_observation_variance_m2", "roll_deg", "pitch_deg"]
    selected = rows.recent_depth_rate_m_s.between(SPEED_BINS[0], SPEED_BINS[-1])
    selected &= np.isfinite(rows[cols]).all(axis=1)
    return rows.loc[selected].copy()


def design_matrix(rows, use_attitude):
    intercept = np.ones(len(rows))
    if not use_attitude:
        return intercept[:, None]
    return np.column_stack((intercept, rows[["roll_deg", "pitch_deg", "tilt_deg"]]))


def fit_q(variance, error):
    def loss(q):
        total_variance = variance + q * HORIZON**3 / 3
        return np.mean(np.log(total_variance) + error**2 / total_variance)

    fit = minimize_scalar(loss, method="bounded", bounds=(0, 1), options={"xatol": 1e-10})
    if not fit.success:
        raise RuntimeError("Could not fit forecast process noise")
    return float(min((0, fit.x, 1), key=loss))


def score(error, sd, *, weights=None):
    center_error = np.average(error, weights=weights)
    radius = Z95 * sd
    interval_score = 2 * radius + 40 * np.maximum(np.abs(error) - radius, 0)
    return {
        "rows": len(error), "bias_m": float(center_error),
        "rmse_m": float(np.sqrt(np.average(error**2, weights=weights))),
        "error_sd_m": float(np.sqrt(np.average((error - center_error)**2, weights=weights))),
        "coverage_95": float(np.average(np.abs(error) <= radius, weights=weights)),
        "mean_95_width_m": float(np.average(2 * radius, weights=weights)),
        "interval_score_95_m": float(np.average(interval_score, weights=weights)),
    }


def compare_models(train, test):
    observations = train.reference_depth_m - train.base_depth_forecast_m
    reference = test.reference_depth_m.to_numpy()
    train_variance = train.base_observation_variance_m2.to_numpy()
    test_variance = test.base_observation_variance_m2.to_numpy()
    threshold = float(train.tilt_deg.median())
    train_tilt, test_tilt = train.tilt_deg.ge(threshold).to_numpy(), test.tilt_deg.ge(threshold).to_numpy()
    results = {}
    for label, use_mean, use_q in (("fixed", False, False), ("attitude_mean", True, False),
                                   ("attitude_q", False, True), ("attitude_mean_and_q", True, True)):
        model = design_matrix(train, use_mean)
        coefficients = np.linalg.lstsq(model, observations, rcond=None)[0]
        error = model @ coefficients - observations.to_numpy()
        if use_q:
            fit = {"low": fit_q(train_variance[~train_tilt], error[~train_tilt]),
                   "high": fit_q(train_variance[train_tilt], error[train_tilt])}
        else:
            fit = {"low": fit_q(train_variance, error)}
        forecast_q = np.where(test_tilt, fit.get("high", fit["low"]), fit["low"])
        depth = test.base_depth_forecast_m.to_numpy() + design_matrix(test, use_mean) @ coefficients
        sd = np.sqrt(test_variance + forecast_q * HORIZON**3 / 3)
        test[f"{label}_depth_m"], test[f"{label}_sd_m"] = depth, sd
        results[label] = {"mean_correction_coefficients": coefficients.tolist(), "q_m2_per_s3": fit,
                          "test": score(depth - reference, sd)}
    return results, threshold


def matched_groups(test):
    rows = test.copy()
    rows["group"] = np.select([rows.tilt_deg.le(LOW_TILT), rows.tilt_deg.ge(HIGH_TILT)],
                              ["nearly_level", "more_tilted"], default="other")
    rows = rows.loc[rows.group.ne("other")].copy()
    rows["time_bin"] = rows.index.floor(MATCH_BLOCK)
    rows["speed_bin"] = pd.cut(rows.recent_depth_rate_m_s, SPEED_BINS, include_lowest=True)
    weights = pd.Series(0.0, index=rows.index)
    strata = 0
    for _, group in rows.groupby(["time_bin", "speed_bin"], observed=True):
        counts = group.group.value_counts()
        if len(counts) == 2:
            strata += 1
            weights.loc[group.index] = group.group.map(counts.min() / counts)
    if not strata:
        raise ValueError("No test stratum contains both attitude groups")
    results = {"matched_strata": strata}
    for name, group in rows.groupby("group"):
        paired = group.loc[weights.loc[group.index].gt(0)]
        w = weights.loc[paired.index]
        depth_error = paired.fixed_depth_m.to_numpy() - paired.reference_depth_m.to_numpy()
        results[name] = {"candidate_rows": len(group), "matched_weight": float(w.sum()),
                         "mean_tilt_deg": float(np.average(paired.tilt_deg, weights=w)),
                         "mean_recent_depth_rate_m_s": float(np.average(paired.recent_depth_rate_m_s, weights=w)),
                         "fixed": score(depth_error, paired.fixed_sd_m.to_numpy(), weights=w)}
    return results


def bootstrap_comparison(test, models):
    errors = test[[f"{name}_depth_m" for name in models]].to_numpy() - test.reference_depth_m.to_numpy()[:, None]
    summary = pd.DataFrame(errors**2, index=test.index, columns=models).groupby(test.index.floor(BOOTSTRAP_BLOCK))
    totals = summary.sum().to_numpy()
    counts = summary.size().to_numpy()
    draws = np.random.default_rng(SEED).integers(len(counts), size=(BOOTSTRAP_COUNT, len(counts)))
    rmses = np.sqrt(totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None])
    difference = rmses - rmses[:, :1]
    return {"nonempty_blocks": len(counts), "block_duration": BOOTSTRAP_BLOCK, "draws": BOOTSTRAP_COUNT,
            "rmse_difference_vs_fixed_95_m": dict(zip(models, np.quantile(difference, [0.025, 0.975], axis=0).T.tolist(),
                                                       strict=True))}


def describe_track(rows):
    selected = rows.recent_depth_rate_m_s.between(SPEED_BINS[0], SPEED_BINS[-1])
    return {"rows": len(rows), "nonmissing_depth": int(rows.depth.notna().sum()),
            "matched_attitude": int(rows.tilt_deg.notna().sum()), "maximum_tilt_deg": float(rows.tilt_deg.max()),
            "samples_at_least_3deg": int(rows.tilt_deg.ge(3).sum()),
            "ascent_speed_band_samples": int(selected.sum()),
            "ascent_speed_band_samples_at_least_3deg": int((selected & rows.tilt_deg.ge(3)).sum())}


def plot_dive(rows, output):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 5.6), layout="constrained")
    depth, attitude = figure.subplots(2, 1, sharex=True)
    origin = rows.index[0]
    hours = (rows.index - origin).total_seconds() / 3600
    for start_stop, label, color in ((TRAIN, "Fit window", "#8bc0c0"), (TEST, "Evaluation window", "#efc799")):
        start, stop = [(pd.Timestamp(time) - origin).total_seconds() / 3600 for time in start_stop]
        for axis in (depth, attitude):
            axis.axvspan(start, stop, color=color, alpha=0.32, label=label)
    depth.plot(hours, rows.depth, color="#235681", linewidth=0.9)
    depth.invert_yaxis()
    depth.set_ylabel("Depth (m)")
    depth.legend(loc="lower left", fontsize=9)
    attitude.plot(hours, rows.tilt_deg, color="#235681", linewidth=0.6)
    attitude.axhline(3, color="#a54a26", linestyle="--", linewidth=0.9, label="3° tilt")
    attitude.set(xlabel="Hours since entering the water", ylabel="Tilt from level (degrees)")
    attitude.legend(loc="upper right", fontsize=9)
    figure.suptitle("Deep Discoverer | Depth and PHINS attitude during NOAA EX2502 DIVE05")
    figure.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="NOAA dive ancillary ZIP")
    parser.add_argument("--phins-range", type=Path, required=True, help="Documented byte range of the NOAA sensor ZIP")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    track, navigation = load_track(args.archive)
    track = track.loc[(track.index >= DIVE[0]) & (track.index < DIVE[1])]
    attitude, attitude_source = load_attitude(args.phins_range, track.index.asi8 / 1e9)
    aligned = align_samples(track, attitude)
    previous = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
    tuning = previous["tuning"]["depth"]
    train = forecast_rows(aligned, TRAIN, tuning["q_m2_per_s3"], tuning["r_m2"])
    test = forecast_rows(aligned, TEST, tuning["q_m2_per_s3"], tuning["r_m2"])
    models, threshold = compare_models(train, test)
    result = {
        "version": uc_al.__version__, "navigation_source": navigation, "attitude_source": attitude_source,
        "dive_utc_start_inclusive_stop_exclusive": DIVE, "dive": describe_track(aligned),
        "horizon_seconds": HORIZON, "warmup_seconds": WARMUP, "forecast_origin_stride_seconds": HORIZON,
        "causal_speed_seconds": SPEED_SECONDS, "speed_bins_m_s": SPEED_BINS,
        "train_utc_start_inclusive_stop_exclusive": TRAIN, "train": describe_track(train),
        "test_utc_start_inclusive_stop_exclusive": TEST, "test": describe_track(test),
        "fixed_filter_tuning": tuning, "attitude_q_threshold_deg": threshold,
        "mean_attitude_feature_order": ["intercept", "roll_deg", "pitch_deg", "tilt_deg"],
        "models": models, "rmse_block_bootstrap": bootstrap_comparison(test, list(models)),
        "matching": {"nearly_level_max_deg": LOW_TILT, "more_tilted_min_deg": HIGH_TILT,
                     "time_stratum": MATCH_BLOCK, **matched_groups(test)},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    test.to_csv(args.output / "forecasts.csv", index_label="origin_utc", lineterminator="\n")
    plot_dive(aligned, args.output / "attitude.png")


if __name__ == "__main__":
    main()
