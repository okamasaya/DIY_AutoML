"""Tune a static-site EKF directly on GPS L1 pseudoranges and score a later window."""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from uc_automail import ExtendedKalmanFilter, physics

from gps_broadcast import (
    RTKLIB_IONOSPHERE_FALLBACK,
    ionosphere_delay_m,
    look_angles,
    range_variance_m2,
    satellite_at_reception,
    troposphere_delay_m,
)
from gps_broadcast_crosscheck import satellite_measurements
from gps_rinex import read_navigation, read_observations
from rtklib_reference import END, START, digest, metrics, reference_position


HOLDOUT_START = datetime(2019, 8, 27, 16, 12)
WARMUP_SECONDS = 60
INITIAL_STD_M = 100.0
PROCESS_STD_CANDIDATES = (0.0, 0.005, 0.02, 0.08, 0.25)


@dataclass(frozen=True)
class RangeEpoch:
    time: datetime
    prns: tuple[str, ...]
    satellite_offsets: np.ndarray
    origin_distances: np.ndarray
    transform: np.ndarray
    observation: np.ndarray


def range_epochs(observations, navigation, coefficients, initial_position):
    epochs = []
    count = (END - START) // timedelta(seconds=1) + 1
    for index in range(count):
        epoch = START + timedelta(seconds=index)
        measurement = satellite_measurements(
            epoch, observations.get(epoch, {}), navigation, initial_position,
        )
        if measurement is None:
            raise ValueError(f"Expected at least four usable GPS satellites at {epoch}")
        transmit = measurement["transmit_ecef_m"]
        geodetic, azimuth, elevation = look_angles(transmit, initial_position)
        iono = ionosphere_delay_m(measurement["sow"], geodetic, azimuth, elevation, coefficients)
        tropo = troposphere_delay_m(geodetic, elevation)
        bias = -measurement["satellite_clock_m"] + measurement["group_delay_m"] + iono + tropo
        variance = range_variance_m2(elevation, measurement["accuracy_m"], iono, True)
        weight = 1 / np.sqrt(variance)
        # The first QR direction is the whitened receiver clock column. The
        # remaining directions remove that epoch's clock and keep unit noise variance.
        basis, _ = np.linalg.qr(weight[:, None], mode="complete")
        transform = basis[:, 1:].T * weight
        offsets = satellite_at_reception(transmit, initial_position) - initial_position
        distances = np.linalg.norm(offsets, axis=1)
        observation = transform @ (measurement["range_m"] - bias - distances)
        epochs.append(RangeEpoch(epoch, measurement["prns"], offsets, distances, transform, observation))
    return epochs


def replay(epochs, process_std):
    width = max(len(epoch.observation) for epoch in epochs)
    identity = np.eye(3)

    def measure(state, step):
        epoch = epochs[step - 1]
        delta = np.linalg.norm(epoch.satellite_offsets - state, axis=1) - epoch.origin_distances
        predicted = np.zeros(width)
        predicted[:len(epoch.observation)] = epoch.transform @ delta
        return predicted

    def jacobian(state, step):
        epoch = epochs[step - 1]
        offsets = state - epoch.satellite_offsets
        range_jacobian = offsets / np.linalg.norm(offsets, axis=1)[:, None]
        projected = np.zeros((width, 3))
        projected[:len(epoch.observation)] = epoch.transform @ range_jacobian
        return projected

    estimator = ExtendedKalmanFilter(
        initial_mean=np.zeros(3), initial_covariance=INITIAL_STD_M**2 * identity,
        transition=lambda state, step: state, transition_jacobian=lambda state, step: identity,
        measurement=measure, measurement_jacobian=jacobian,
        process_covariance=process_std**2 * identity, observation_covariance=np.eye(width),
    )
    means, covariances, nis_per_dof = [], [], []
    for epoch in epochs:
        used = len(epoch.observation)
        padded = np.full(width, np.nan)
        padded[:used] = epoch.observation
        update = estimator.step(padded)
        innovation = epoch.observation - update["predicted_observation"][:used]
        covariance = update["predicted_observation_covariance"][:used, :used]
        nis_per_dof.append(innovation @ np.linalg.solve(covariance, innovation) / used)
        means.append(update["filtered"])
        covariances.append(update["filtered_covariance"])
    return np.asarray(means), np.asarray(covariances), np.asarray(nis_per_dof)


def single_point_solutions(path, epochs):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {
            (datetime.fromisoformat(row["epoch_gpst"]), tuple(row["gps_prns"].split())): row
            for row in csv.DictReader(handle) if row["mode"] == "both_corrections"
        }
    return np.asarray([
        [float(rows[epoch.time, epoch.prns][f"receiver_{axis}_m"]) for axis in "xyz"]
        for epoch in epochs
    ])


def interval_metrics(errors, up_std, nis_per_dof, window):
    up = errors[window, 2]
    half_width = 1.96 * up_std[window]
    covered = np.abs(up) <= half_width
    return {
        **metrics(errors[window]),
        "coverage_95": float(np.mean(covered)),
        "covered_epochs": int(np.count_nonzero(covered)),
        "reference_below_95_interval_epochs": int(np.count_nonzero(up > half_width)),
        "reference_above_95_interval_epochs": int(np.count_nonzero(up < -half_width)),
        "median_95_half_width_m": float(np.median(half_width)),
        "mean_nis_per_dof": float(np.mean(nis_per_dof[window])),
    }


def plot_up(path, epochs, spp_up, mean_up, ekf_up, up_std, changes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    plotted = slice(WARMUP_SECONDS, None)
    times = [epoch.time for epoch in epochs[plotted]]
    half_width = 1.96 * up_std[plotted]
    ekf_up = ekf_up[plotted]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.plot(times, spp_up[plotted], color="#8b919a", alpha=0.48, linewidth=0.7, label="Single-point GPS")
    ax.plot(times, mean_up[plotted], color="#a6471e", linewidth=1.4, label="Cumulative mean")
    ax.fill_between(
        times, ekf_up - half_width, ekf_up + half_width, color="#146b83", alpha=0.20, label="EKF nominal 95%",
    )
    ax.plot(times, ekf_up, color="#146b83", linewidth=1.6, label="Pseudorange EKF")
    ax.axhline(0, color="#4a4a4a", linewidth=0.8, linestyle=":")
    ax.axvline(HOLDOUT_START, color="#242424", linewidth=1, linestyle="--", label="Holdout start")
    for change in changes:
        ax.axvline(epochs[change].time, color="#6256a9", linewidth=1, linestyle=":", label="GPS set changed")
    ax.set(ylabel="Up error vs. GEONET (m)", xlabel="GPS time, 27 Aug 2019")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(loc="upper right", ncols=2, fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "navigation", "reference", "spp", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--allow-rtklib-ionosphere-fallback", action="store_true")
    args = parser.parse_args()

    initial, observations = read_observations(args.observations)
    navigation, coefficients = read_navigation(args.navigation)
    coefficient_source = "RINEX navigation header"
    if coefficients is None:
        if not args.allow_rtklib_ionosphere_fallback:
            parser.error("RINEX omits GPSA/GPSB; explicitly allow the RTKLIB fallback for this replay")
        coefficients = RTKLIB_IONOSPHERE_FALLBACK
        coefficient_source = "RTKLIB b34 fallback"
    epochs = range_epochs(observations, navigation, coefficients, initial)
    reference = reference_position(args.reference)
    rotation = physics.ecef_to_enu_rotation(physics.ecef_to_geodetic(reference, ellipsoid=physics.GRS80))
    split = (HOLDOUT_START - START) // timedelta(seconds=1)
    tune = slice(WARMUP_SECONDS, split)
    holdout = slice(split, None)

    def to_enu(offsets):
        return (offsets + (initial - reference)) @ rotation.T

    candidates = []
    for process_std in PROCESS_STD_CANDIDATES:
        offsets, covariances, nis = replay(epochs[:split], process_std)
        up_std = np.sqrt(rotation[2] @ covariances @ rotation[2])
        candidates.append({
            "process_std_m_per_sqrt_s": process_std,
            **interval_metrics(to_enu(offsets), up_std, nis, tune),
        })
    selected = min(candidates, key=lambda candidate: candidate["up_rmse_m"])
    offsets, covariances, nis = replay(epochs, selected["process_std_m_per_sqrt_s"])
    up_std = np.sqrt(rotation[2] @ covariances @ rotation[2])
    ekf = to_enu(offsets)
    spp = (single_point_solutions(args.spp, epochs) - reference) @ rotation.T
    running_mean = np.cumsum(spp, axis=0) / np.arange(1, len(spp) + 1)[:, None]
    changes = [index for index in range(split, len(epochs)) if epochs[index - 1].prns != epochs[index].prns]

    # G16 joined during this sample's holdout. Repeat with that observation
    # removed to diagnose the shift, using the previously selected Q.
    without_g16 = {
        time: {prn: code for prn, code in ranges.items() if prn != "G16"}
        for time, ranges in observations.items()
    }
    diagnostic_epochs = range_epochs(without_g16, navigation, coefficients, initial)
    diagnostic_offsets, diagnostic_covariances, diagnostic_nis = replay(
        diagnostic_epochs, selected["process_std_m_per_sqrt_s"],
    )
    diagnostic_enu = to_enu(diagnostic_offsets)
    diagnostic_up_std = np.sqrt(rotation[2] @ diagnostic_covariances @ rotation[2])

    def score(window):
        return {
            "single_point": metrics(spp[window]),
            "running_mean": metrics(running_mean[window]),
            "ekf": interval_metrics(ekf, up_std, nis, window),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "gps-kalman-epochs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([
            "epoch_gpst", "window", "gps_prns", "spp_up_error_m", "running_mean_up_error_m",
            "ekf_east_error_m", "ekf_north_error_m", "ekf_up_error_m", "ekf_up_std_m", "nis_per_dof",
            "diagnostic_exclude_g16_up_error_m", "diagnostic_exclude_g16_up_std_m",
        ])
        for index, epoch in enumerate(epochs):
            window = "holdout" if index >= split else "tune" if index >= WARMUP_SECONDS else "warmup"
            writer.writerow([
                epoch.time.isoformat(), window, " ".join(epoch.prns),
                *(f"{value:.6f}" for value in (
                    spp[index, 2], running_mean[index, 2], *ekf[index], up_std[index], nis[index],
                    diagnostic_enu[index, 2], diagnostic_up_std[index],
                )),
            ])

    report = {
        "input_sha256": {
            name: digest(getattr(args, name)) for name in ("observations", "navigation", "reference", "spp")
        },
        "ionosphere_coefficients": coefficient_source,
        "initial_position_ecef_m": initial.tolist(),
        "initial_position_std_m": INITIAL_STD_M,
        "reference_ecef_m": reference.tolist(),
        "period_gpst": [START.isoformat(), END.isoformat()],
        "holdout_start_gpst": HOLDOUT_START.isoformat(),
        "epoch_interval_s": 1,
        "warmup_seconds": WARMUP_SECONDS,
        "tuning_epochs": split - WARMUP_SECONDS,
        "holdout_epochs": len(epochs) - split,
        "holdout_satellite_set_changes": [
            {
                "epoch_gpst": epochs[index].time.isoformat(),
                "before": epochs[index - 1].prns,
                "after": epochs[index].prns,
            }
            for index in changes
        ],
        "tuning_candidates": candidates,
        "selected_process_std_m_per_sqrt_s": selected["process_std_m_per_sqrt_s"],
        "holdout": score(holdout),
        "holdout_diagnostic_exclude_g16": interval_metrics(
            diagnostic_enu, diagnostic_up_std, diagnostic_nis, holdout,
        ),
        "holdout_segments": [
            {
                "start_gpst": epochs[first].time.isoformat(),
                "end_gpst": epochs[last - 1].time.isoformat(),
                "epochs": last - first,
                "prns": epochs[first].prns,
                **score(slice(first, last)),
            }
            for first, last in zip([split, *changes], [*changes, len(epochs)], strict=True) if first < last
        ],
    }
    (args.output_dir / "gps-kalman-results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    plot_up(args.output_dir / "gps-kalman-up.png", epochs, spp[:, 2], running_mean[:, 2], ekf[:, 2], up_std, changes)
    print(json.dumps(report["holdout"], indent=2))


if __name__ == "__main__":
    main()
