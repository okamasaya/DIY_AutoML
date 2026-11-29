"""Reconstruct GPS code measurements independently and compare with RTKLIB."""

import argparse
import csv
import json
from datetime import timedelta
from pathlib import Path

import numpy as np

from uc_automail import physics
from gps_broadcast import (
    C_M_S,
    RTKLIB_IONOSPHERE_FALLBACK,
    ionosphere_delay_m,
    look_angles,
    range_variance_m2,
    satellite_at_reception,
    satellite_at_transmission,
    troposphere_delay_m,
)
from gps_rinex import GPS_EPOCH, gps_week_time, read_ionosphere, read_navigation, read_observations, select_ephemeris
from rtklib_reference import END, MODES, START, digest, load_gps_sets, load_solutions, metrics, reference_position


def satellite_measurements(epoch, ranges, navigation, receiver):
    week, sow = gps_week_time(epoch)
    prns, pseudoranges, positions, clocks, offsets, delays, accuracies = [], [], [], [], [], [], []
    for prn, pseudorange in sorted(ranges.items()):
        ephemeris = select_ephemeris(navigation.get(prn), epoch)
        if ephemeris is None:
            continue
        position, clock, offset = satellite_at_transmission(ephemeris, epoch, week, sow, pseudorange)
        prns.append(prn)
        pseudoranges.append(pseudorange)
        positions.append(position)
        clocks.append(clock)
        offsets.append(offset)
        delays.append(ephemeris.tgd_s)
        accuracies.append(ephemeris.sv_accuracy_m)
    if len(prns) < 4:
        return None
    positions = np.asarray(positions)
    _, _, elevations = look_angles(positions, receiver)
    above_mask = elevations >= np.deg2rad(15)
    if np.count_nonzero(above_mask) < 4:
        return None
    return {
        "prns": tuple(prn for prn, used in zip(prns, above_mask, strict=True) if used),
        "sow": sow,
        "transmit_ecef_m": positions[above_mask],
        "range_m": np.asarray(pseudoranges)[above_mask],
        "satellite_clock_m": C_M_S * np.asarray(clocks)[above_mask],
        "transmit_minus_receive_s": np.asarray(offsets)[above_mask],
        "group_delay_m": C_M_S * np.asarray(delays)[above_mask],
        "accuracy_m": np.asarray(accuracies)[above_mask],
    }


def fit_position(measurements, approximate_position, coefficients, use_ionosphere, use_troposphere):
    receiver = approximate_position
    transmit_ecef = measurements["transmit_ecef_m"]
    for _ in range(2):
        geodetic, azimuth, elevation = look_angles(transmit_ecef, receiver)
        iono = (
            ionosphere_delay_m(measurements["sow"], geodetic, azimuth, elevation, coefficients)
            if use_ionosphere else None
        )
        tropo = troposphere_delay_m(geodetic, elevation) if use_troposphere else np.zeros(len(elevation))
        variance = range_variance_m2(elevation, measurements["accuracy_m"], iono, use_troposphere)
        iono_m = np.zeros(len(elevation)) if iono is None else iono
        additive_bias = -measurements["satellite_clock_m"] + measurements["group_delay_m"] + iono_m + tropo
        reception_ecef = satellite_at_reception(transmit_ecef, receiver)
        fit = physics.solve_pseudoranges(
            reception_ecef, measurements["range_m"], initial_ecef_m=receiver,
            range_covariance_m2=np.diag(variance), additive_range_bias_m=additive_bias,
        )
        receiver = fit["receiver_ecef_m"]
    return fit, (elevation, reception_ecef, iono_m, tropo, variance)


def write_measurements(writer, epoch, measurements, corrections, residual_m):
    elevation, reception_ecef, ionosphere_m, troposphere_m, variance = corrections
    for i, prn in enumerate(measurements["prns"]):
        writer.writerow([
            epoch.isoformat(), prn, measurements["range_m"][i], measurements["transmit_minus_receive_s"][i],
            *reception_ecef[i], np.rad2deg(elevation[i]), measurements["satellite_clock_m"][i],
            measurements["group_delay_m"][i], ionosphere_m[i], troposphere_m[i], variance[i], residual_m[i],
        ])


def load_rtklib_code_residuals(path):
    residuals = {}
    with path.open(encoding="ascii", newline="") as stream:
        for record in csv.reader(stream):
            if not record or record[0] != "$SAT" or record[4] != "1":
                continue
            _, week, tow, prn, _, _, _, code_residual, *_ = record
            epoch = GPS_EPOCH + timedelta(weeks=int(week), seconds=float(tow))
            residuals[epoch, prn] = float(code_residual)
    return residuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "navigation", "reference", "rtklib-directory", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    ionosphere_source = parser.add_mutually_exclusive_group()
    ionosphere_source.add_argument("--allow-rtklib-ionosphere-fallback", action="store_true")
    ionosphere_source.add_argument("--ionosphere-navigation", type=Path)
    args = parser.parse_args()
    approximate_position, observations = read_observations(args.observations)
    navigation, coefficients = read_navigation(args.navigation)
    coefficient_source = "GPSA and GPSB in RINEX navigation header"
    if args.ionosphere_navigation is not None:
        coefficients = read_ionosphere(args.ionosphere_navigation)
        coefficient_source = f"GPS coefficients from {args.ionosphere_navigation.name}"
    elif coefficients is None:
        if not args.allow_rtklib_ionosphere_fallback:
            parser.error("RINEX omits GPSA/GPSB; use --allow-rtklib-ionosphere-fallback for the reference replay")
        coefficients = RTKLIB_IONOSPHERE_FALLBACK
        coefficient_source = "RTKLIB b34 fallback because the RINEX navigation header omits GPSA/GPSB"
    reference = reference_position(args.reference)
    origin_geodetic = physics.ecef_to_geodetic(reference, ellipsoid=physics.GRS80)
    local_rotation = physics.ecef_to_enu_rotation(origin_geodetic)
    official_pos_files = {mode: args.rtklib_directory / f"{mode}.pos" for mode in MODES}
    official_pos = {mode: load_solutions(path) for mode, path in official_pos_files.items()}
    official_status_files = {mode: path.with_suffix(".pos.stat") for mode, path in official_pos_files.items()}
    official_satellites = {mode: load_gps_sets(path) for mode, path in official_status_files.items()}
    official_code_residuals = load_rtklib_code_residuals(official_status_files["both_corrections"])
    inputs = {
        "observations": digest(args.observations), "navigation": digest(args.navigation),
        "geonet_reference": digest(args.reference),
        "rtklib_positions": {mode: digest(path) for mode, path in official_pos_files.items()},
        "rtklib_satellite_status": {mode: digest(path) for mode, path in official_status_files.items()},
    }
    if args.ionosphere_navigation is not None:
        inputs["ionosphere_navigation"] = digest(args.ionosphere_navigation)
    epoch_list = sorted(epoch for epoch in observations if START <= epoch <= END)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    compared = {mode: [] for mode in MODES}
    code_residual_differences = []
    unmatched = []
    no_solution = []
    with (
        (output / "gps-broadcast-positions.csv").open("w", encoding="utf-8", newline="") as positions_file,
        (output / "gps-broadcast-measurements.csv").open("w", encoding="utf-8", newline="") as ranges_file,
    ):
        position_writer = csv.writer(positions_file, lineterminator="\n")
        range_writer = csv.writer(ranges_file, lineterminator="\n")
        position_writer.writerow([
            "epoch_gpst", "mode", "gps_prns", "match_rtklib_prns", "receiver_x_m", "receiver_y_m", "receiver_z_m",
            "receiver_clock_m", "vdop", "up_error_against_geonet_m", "up_minus_rtklib_m",
        ])
        range_writer.writerow([
            "epoch_gpst", "prn", "c1c_m", "transmit_minus_receive_s", "satellite_receive_x_m",
            "satellite_receive_y_m", "satellite_receive_z_m", "elevation_deg", "satellite_clock_m",
            "group_delay_m", "ionosphere_m", "troposphere_m", "range_variance_m2", "postfit_residual_m",
        ])
        for epoch in epoch_list:
            measurements = satellite_measurements(epoch, observations[epoch], navigation, approximate_position)
            if measurements is None:
                no_solution.append(epoch.isoformat())
                continue
            prns = set(measurements["prns"])
            for mode, (ionosphere, troposphere) in MODES.items():
                fit, corrections = fit_position(
                    measurements, approximate_position, coefficients, ionosphere != "off", troposphere != "off",
                )
                position = fit["receiver_ecef_m"]
                own_error = local_rotation @ (position - reference)
                official = official_pos[mode].get(epoch)
                same_prns = official is not None and prns == official_satellites[mode].get(epoch)
                delta = None
                if same_prns:
                    rtk_error = local_rotation @ (official[0] - reference)
                    delta = local_rotation @ (position - official[0])
                    compared[mode].append((own_error, rtk_error, delta))
                else:
                    unmatched.append({"epoch_gpst": epoch.isoformat(), "mode": mode})
                position_writer.writerow([
                    epoch.isoformat(), mode, " ".join(measurements["prns"]), same_prns, *position,
                    fit["clock_bias_m"], fit["vdop"], own_error[2], None if delta is None else delta[2],
                ])
                if mode == "both_corrections":
                    write_measurements(range_writer, epoch, measurements, corrections, fit["residual_m"])
                    if same_prns:
                        code_residual_differences.extend(
                            residual - official_code_residuals[epoch, prn]
                            for prn, residual in zip(measurements["prns"], fit["residual_m"], strict=True)
                        )
    results = {}
    for mode, rows in compared.items():
        if not rows:
            raise ValueError(f"No comparable epochs for {mode}")
        own, rtk, delta = np.asarray(rows).swapaxes(0, 1)
        results[mode] = {
            "epochs_with_same_prns": len(rows),
            "uc_automail_against_geonet": metrics(own),
            "rtklib_against_geonet": metrics(rtk),
            "uc_automail_minus_rtklib": {
                **metrics(delta),
                "position_3d_rmse_m": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                "max_absolute_up_difference_m": float(np.max(np.abs(delta[:, 2]))),
            },
        }
    residual_delta = np.asarray(code_residual_differences)
    summary = {
        "input_sha256": inputs, "ionosphere_coefficient_source": coefficient_source,
        "ionosphere_coefficients": {"alpha": coefficients[0], "beta": coefficients[1]},
        "geonet_reference_ecef_m": reference.tolist(), "observation_epochs": len(epoch_list),
        "epochs_without_solution": no_solution, "unmatched": unmatched, "modes": results,
        "code_residual_comparison_both_corrections": {
            "satellite_epoch_pairs": len(residual_delta),
            "rmse_m": float(np.sqrt(np.mean(residual_delta**2))),
            "max_absolute_difference_m": float(np.max(np.abs(residual_delta))),
        },
    }
    (output / "gps-broadcast-results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
