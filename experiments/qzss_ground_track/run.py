"""Compare historical QZS-2 ground tracks with circular and elliptical orbits."""

import argparse
import gzip
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SATELLITE = "J02"
GM = 398600.435507  # km^3/s^2
EARTH_RADIUS = 6378.137  # km, WGS 84 equator
EARTH_J2 = 0.00108262982
ROTATION_RATE = 7.292115e-5  # rad/s
SIDEREAL_PERIOD = 2 * np.pi / ROTATION_RATE
FIT_SECONDS = 2 * 3600
SAMPLE_SECONDS = 900


def load_sp3(path, frame, time_system):
    raw = path.read_bytes()
    lines = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("ascii").splitlines()
    first_line = lines[0] if lines else ""
    time_line = next((line for line in lines if line.startswith("%c")), "")
    valid_position_format = first_line.startswith(("#cP", "#dP"))
    if not valid_position_format or first_line[46:51].strip() != frame or time_line[9:12] != time_system:
        raise ValueError(f"Unexpected SP3 position format, frame or time system in {path}")

    positions = {}
    epoch = None
    for line in lines:
        if line.startswith("*"):
            year, month, day, hour, minute, second = line[1:].split()
            epoch = datetime(*map(int, (year, month, day, hour, minute))) + timedelta(seconds=float(second))
        elif line.startswith("P" + SATELLITE):
            position = np.array([float(line[4:18]), float(line[18:32]), float(line[32:46])])
            if epoch is None or epoch in positions or not np.isfinite(position).all() or not position.any():
                raise ValueError(f"Duplicate or unusable {SATELLITE} position at {epoch} in {path}")
            if line[78:79] == "M" or line[79:80] == "P":
                raise ValueError(f"Maneuver or predicted {SATELLITE} position at {epoch} in {path}")
            positions[epoch] = position
    if not positions:
        raise ValueError(f"No {SATELLITE} positions in {path}")

    metadata = {
        "file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "frame": frame,
        "time_system": time_system, "satellite_rows": len(positions),
    }
    return positions, metadata


def rotate_about_z(positions, angles):
    x, y, z = positions.T
    c, s = np.cos(angles), np.sin(angles)
    return np.column_stack((c * x - s * y, s * x + c * y, z))


def propagate(initial_state, times_s, *, j2):
    def derivative(_time, state):
        position = state[:3]
        radius = np.linalg.norm(position)
        acceleration = -GM * position / radius**3
        if j2:
            latitude_term = 5 * (position[2] / radius)**2
            factor = 1.5 * j2 * GM * EARTH_RADIUS**2 / radius**5
            acceleration += factor * position * (latitude_term - np.array([1.0, 1.0, 3.0]))
        return np.concatenate((state[3:], acceleration))

    result = solve_ivp(
        derivative, (0, times_s[-1]), initial_state, t_eval=times_s, method="DOP853",
        rtol=2e-12, atol=1e-12, max_step=900,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T


def fit_state(inertial_positions, times_s, *, j2):
    velocity = np.gradient(inertial_positions, times_s, axis=0, edge_order=2)[-1]
    guess = np.concatenate((inertial_positions[-1], velocity))
    positions = inertial_positions[::-1]

    def residual(state):
        return (propagate(state, times_s[::-1], j2=j2)[:, :3] - positions).ravel()

    result = least_squares(residual, guess, x_scale="jac", max_nfev=50)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, float(np.sqrt(np.mean(np.sum(result.fun.reshape(-1, 3)**2, axis=1))))


def circular_counterpart(state):
    radius = (GM / ROTATION_RATE**2)**(1 / 3)
    radial = state[:3] / np.linalg.norm(state[:3])
    momentum = np.cross(state[:3], state[3:])
    tangent = np.cross(momentum / np.linalg.norm(momentum), radial)
    return np.concatenate((radius * radial, radius * ROTATION_RATE * tangent))


def spherical_coordinates(positions):
    x, y, z = positions.T
    horizontal = np.hypot(x, y)
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, horizontal)), np.hypot(horizontal, z)


def north_duration_seconds(times_s, latitude):
    inside = (times_s > 0) & (times_s < SIDEREAL_PERIOD)
    knots = np.r_[0, times_s[inside], SIDEREAL_PERIOD]
    values = np.interp(knots, times_s, latitude)
    total = 0.0
    for width, left, right in zip(np.diff(knots), values[:-1], values[1:], strict=True):
        if min(left, right) >= 0 and max(left, right) > 0:
            total += width
        elif left * right < 0:
            total += width * max(left, right) / abs(right - left)
    return total


def describe_track(positions, times_s):
    longitude, latitude, radius = spherical_coordinates(positions)
    north_hours = north_duration_seconds(times_s, latitude) / 3600
    return {
        "north_hours_per_sidereal_day": north_hours,
        "south_hours_per_sidereal_day": SIDEREAL_PERIOD / 3600 - north_hours,
        "geocentric_radius_km_min_max": [float(radius.min()), float(radius.max())],
        "longitude_deg_min_max": [float(longitude.min()), float(longitude.max())],
        "geocentric_latitude_deg_min_max": [float(latitude.min()), float(latitude.max())],
    }


def describe_ellipse(state):
    position, velocity = state[:3], state[3:]
    radius = np.linalg.norm(position)
    momentum = np.cross(position, velocity)
    eccentricity_vector = np.cross(velocity, momentum) / GM - position / radius
    eccentricity = np.linalg.norm(eccentricity_vector)
    semimajor = 1 / (2 / radius - np.dot(velocity, velocity) / GM)
    return {
        "semimajor_axis_km": float(semimajor),
        "eccentricity": float(eccentricity),
        "geocenter_to_ellipse_center_km": float(semimajor * eccentricity),
        "inclination_deg": float(np.degrees(np.arccos(momentum[2] / np.linalg.norm(momentum)))),
        "apogee_geocentric_latitude_deg": float(np.degrees(np.arcsin(-eccentricity_vector[2] / eccentricity))),
    }


def describe_errors(errors_km, times_s):
    after_fit = times_s > 0
    held_out = errors_km[after_fit] * 1000
    return {
        "held_out_points": len(held_out),
        "held_out_position_rmse_m": float(np.sqrt(np.mean(held_out**2))),
        "held_out_position_max_m": float(held_out.max()),
        "position_error_m_at_hours": {
            str(hours): float(1000 * errors_km[times_s == hours * 3600].item())
            for hours in (6, 12, 24, 36)
        },
    }


def plot_comparison(output, times_s, reference, tracks, errors):
    figure = plt.figure(figsize=(11, 5.4), layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=(1, 1.25))
    map_axis = figure.add_subplot(grid[:, 0])
    radius_axis = figure.add_subplot(grid[0, 1])
    error_axis = figure.add_subplot(grid[1, 1], sharex=radius_axis)

    first_cycle = times_s <= SIDEREAL_PERIOD + SAMPLE_SECONDS
    hour = times_s / 3600
    longitude, latitude, radius = spherical_coordinates(reference)
    map_axis.plot(longitude[first_cycle], latitude[first_cycle], color="#1e293b", lw=2, label="QZF final orbit")
    radius_axis.plot(hour, radius / 1000, color="#1e293b", lw=2, label="QZF final orbit")
    for name, color, linestyle in (
        ("circular", "#b45309", "--"), ("two_body", "#007b83", ":"),
    ):
        lon, lat, rad = spherical_coordinates(tracks[name])
        label = {"circular": "Inclined circle", "two_body": "Kepler ellipse"}[name]
        map_axis.plot(lon[first_cycle], lat[first_cycle], lw=1.7, ls=linestyle, color=color, label=label)
        radius_axis.plot(hour, rad / 1000, lw=1.7, ls=linestyle, color=color)
        error_axis.semilogy(hour[1:], errors[name][1:] * 1000, lw=1.5, color=color, label=label)
    error_axis.semilogy(hour[1:], errors["with_j2"][1:] * 1000, lw=1.5, color="#6541a5", label="Ellipse + Earth J2")

    map_axis.set(xlabel="Longitude (°E)", ylabel="Geocentric latitude (°)", title="First sidereal day")
    map_axis.axhline(0, color="#a3a3a3", lw=0.8)
    map_axis.legend(loc="upper left", frameon=False)
    radius_axis.set(ylabel="Radius (1,000 km)")
    radius_axis.tick_params(labelbottom=False)
    error_axis.set(xlabel="Hours since end of calibration", ylabel="3D position error (m)")
    error_axis.legend(loc="lower right", frameon=False)
    for axis in (map_axis, radius_axis, error_axis):
        axis.grid(alpha=0.23)
    figure.suptitle("Michibiki 2 (QZS-2), 2025-01-05 to 2025-01-06", fontsize=14)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    reference = {}
    sources = []
    for name in ("qzf23480.sp3", "qzf23481.sp3"):
        day, metadata = load_sp3(args.data_dir / name, "JGS", "QZS")
        if len(day) != 96 or reference.keys() & day.keys():
            raise ValueError(f"Expected a distinct day of 96 QZF samples in {name}")
        reference.update(day)
        sources.append(metadata)
    code, metadata = load_sp3(args.data_dir / "COD0MGXFIN_20250050000_01D_05M_ORB.SP3.gz", "IGS20", "GPS")
    sources.append(metadata)
    common = sorted(reference.keys() & code.keys())
    code_differences_m = 1000 * np.linalg.norm([reference[t] - code[t] for t in common], axis=1)

    epochs = sorted(reference)
    offset = FIT_SECONDS // SAMPLE_SECONDS
    start = epochs[offset]
    times_s = np.array([(epoch - start).total_seconds() for epoch in epochs])
    if epochs[0] != datetime(2025, 1, 5) or not np.all(np.diff(times_s) == SAMPLE_SECONDS) or len(common) != 97:
        raise ValueError("Expected consecutive 15-minute samples and 97 QZF/CODE matches")
    angles = ROTATION_RATE * times_s
    ecef = np.array([reference[t] for t in epochs])
    fit_positions = rotate_about_z(ecef[:offset + 1], angles[:offset + 1])
    fit_times = times_s[:offset + 1]
    forecast_times = times_s[offset:]
    reference_positions = ecef[offset:]
    ellipse, ellipse_fit_error = fit_state(fit_positions, fit_times, j2=0)
    with_j2, j2_fit_error = fit_state(fit_positions, fit_times, j2=EARTH_J2)
    tracks = {
        name: rotate_about_z(propagate(state, forecast_times, j2=j2)[:, :3], -angles[offset:])
        for name, state, j2 in (
            ("circular", circular_counterpart(ellipse), 0),
            ("two_body", ellipse, 0),
            ("with_j2", with_j2, EARTH_J2),
        )
    }
    errors = {name: np.linalg.norm(track - reference_positions, axis=1) for name, track in tracks.items()}
    summary = {
        "satellite": SATELLITE,
        "sources": sources,
        "calibration": {
            "start_qzs": epochs[0].isoformat(), "end_qzs": start.isoformat(), "points": len(fit_times),
            "two_body_position_rmse_m": ellipse_fit_error * 1000, "with_j2_position_rmse_m": j2_fit_error * 1000,
        },
        "held_out_end_qzs": epochs[-1].isoformat(),
        "ellipse_at_fit_end": describe_ellipse(ellipse),
        "tracks": {
            name: describe_track(positions, forecast_times)
            for name, positions in {"qzf_reference": reference_positions, **tracks}.items()
        },
        "holdout": {name: describe_errors(error, forecast_times) for name, error in errors.items()},
        "qzf_code_coordinate_comparison": {
            "same_nominal_epoch_points": len(common),
            "position_difference_rms_m": float(np.sqrt(np.mean(code_differences_m**2))),
            "max_position_difference_m": float(code_differences_m.max()),
        },
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    header = "hours_since_calibration,circular_error_m,two_body_error_m,j2_error_m"
    rows = np.column_stack((forecast_times / 3600, *(1000 * error for error in errors.values())))
    np.savetxt(output / "position-errors.csv", rows, delimiter=",", header=header, comments="", fmt="%.6f")
    plot_comparison(output / "ground-track.png", forecast_times, reference_positions, tracks, errors)


if __name__ == "__main__":
    main()
