"""Compare archived Hayabusa descent paths with a two-impulse ballistic reference."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import root
import spiceypy as sp

import uc_automail as uc_al


START_UTC, STOP_UTC = "2005-11-11T17:52:00", "2005-11-11T18:28:00"
WARMUP_MINUTES, ARC_MINUTES = 12, 36
ITOKAWA, HAYABUSA, SUN = 2025143, -130, 10
BASE_URL = "https://naif.jpl.nasa.gov/pub/naif/pds/data/hay-a-spice-6-v1.0/haysp_1000/data"
KERNELS = ("lsk/naif0009.tls", "pck/itokawa_gaskell_n3.tpc", "fk/itokawa_fixed.tf",
           "spk/sb_25143_140.bsp", "spk/hay_osbj_050911_051118_v1n.bsp")
CDR = "cdr_opt_20051029_20051118.tab"
CDR_URL = "https://data.darts.isas.jaxa.jp/pub/pds3/hay-a-lidar-3-haylidar-v2.0/data/cdr/" + CDR
MU = 2.39  # m^3/s^2
SUN_MU = 1.32712440018e20  # m^3/s^2
SRP = 1.3303e-7  # m/s^2
BODY_AXES = np.array([535.0, 294.0, 209.0]) / 2
SECOND_MOMENTS = BODY_AXES**2 / 5
MASS_KG, ISP_SECONDS, STANDARD_GRAVITY = 475.0, 290.0, 9.80665
POSITION_SD_M, JERK_SD, INITIAL_ACCEL_SD = 1.0, 0.0002, 0.0036
ILLUSTRATIVE_MIN_RADIUS_M, SCENARIOS, SEED = 1250, 2000, 20261128
IDENTITY = np.eye(3)
OBSERVATION = np.hstack((IDENTITY, np.zeros((3, 6))))


def field_geometry(epoch):
    rotation = sp.pxform("J2000", "ITOKAWA_FIXED", epoch)
    moments = rotation.T @ np.diag(SECOND_MOMENTS) @ rotation
    sun_to_asteroid = sp.spkgeo(ITOKAWA, epoch, "J2000", SUN)[0][:3] * 1000
    distance = np.linalg.norm(sun_to_asteroid)
    return moments, sun_to_asteroid / distance, SUN_MU / distance**3


def acceleration(position, geometry, *, mu=MU, srp=SRP, use_shape=True):
    """Return the external acceleration in metres per minute squared."""
    moments, sun_direction, tide_scale = geometry
    radius = np.linalg.norm(position, axis=-1)[..., None]
    radial = position / radius
    result = -mu * radial / radius**2
    if use_shape:
        transform = radial @ moments
        quadratic = np.sum(radial * transform, axis=-1)[..., None]
        result += mu / (2 * radius**4) * (6 * transform + (3 * np.trace(moments) - 15 * quadratic) * radial)
    solar_tide = tide_scale * (3 * (position @ sun_direction)[..., None] * sun_direction - position)
    return 3600 * (result + srp * sun_direction + solar_tide)


def read_cdr(path, times):
    start = sp.et2utc(times[0] - 60, "ISOC", 3)
    stop = sp.et2utc(times[-1] + 60, "ISOC", 3)
    epochs, positions = [], []
    with path.open(encoding="ascii") as data:
        for row in data:
            utc = row[11:34]
            if start <= utc <= stop:
                epoch = sp.str2et(utc)
                position = np.array([float(row[first:last]) for first, last in ((44, 53), (54, 63), (64, 73))])
                epochs.append(epoch)
                positions.append(sp.pxform("ITOKAWA_FIXED", "J2000", epoch) @ position * 1000)
    epochs = np.asarray(epochs)
    if len(epochs) < 2 or not (epochs[0] <= times[0] and times[-1] <= epochs[-1]):
        raise ValueError("LIDAR CDR does not bracket the selected interval")
    gaps = np.diff(epochs)
    if (gaps <= 0).any() or gaps.max() > 65:
        raise ValueError("LIDAR CDR has a gap larger than the allowed 65 seconds")
    reference = np.column_stack([np.interp(times, epochs, axis) for axis in np.asarray(positions).T])
    return reference, {"native_rows_including_padding": len(epochs), "maximum_data_gap_s": float(gaps.max())}


def reconstruct(observations, midpoints, jerk_sd, position_sd, use_shape=True):
    # Position, velocity and unexplained acceleration in metre/minute units.
    q = jerk_sd**2 * np.kron([[1/20, 1/8, 1/6], [1/8, 1/3, 1/2], [1/6, 1/2, 1]], IDENTITY)
    initial = np.r_[observations[0], observations[1] - observations[0], np.zeros(3)]
    p0 = np.diag(np.repeat([position_sd**2, 0.35**2, INITIAL_ACCEL_SD**2], 3))

    def transition(x, step):
        r, v, residual = x.reshape(3, 3)
        a = acceleration(r + 0.5 * v, midpoints[step - 1], use_shape=use_shape) + residual
        return np.r_[r + v + 0.5 * a, v + a, residual]

    def jacobian(x, step):
        middle = x[:3] + 0.5 * x[3:6]
        geom = midpoints[step - 1]
        shift = 0.1 * IDENTITY
        dr = (acceleration(middle + shift, geom, use_shape=use_shape)
              - acceleration(middle - shift, geom, use_shape=use_shape)).T / 0.2
        zero = np.zeros((3, 3))
        return np.block([[IDENTITY + 0.5 * dr, IDENTITY + 0.25 * dr, 0.5 * IDENTITY],
                         [dr, IDENTITY + 0.5 * dr, IDENTITY], [zero, zero, IDENTITY]])

    result = uc_al.extended_kalman_filter(
        observations[1:], initial_mean=initial, initial_covariance=p0, transition=transition,
        transition_jacobian=jacobian, measurement=lambda x, _: x[:3],
        measurement_jacobian=lambda x, _: OBSERVATION, process_covariance=q,
        observation_covariance=position_sd**2 * IDENTITY,
    )
    filtered = np.vstack((initial, result["filtered"]))
    covariance = np.concatenate((p0[None], result["filtered_covariance"]))
    smoothed = filtered.copy()
    # Fixed-interval Rauch–Tung–Striebel smoothing reuses the EKF's forward pass.
    for i in range(len(filtered) - 2, -1, -1):
        cross = covariance[i] @ jacobian(filtered[i], i + 1).T
        gain = np.linalg.solve(result["forecast_covariance"][i], cross.T).T
        smoothed[i] += gain @ (smoothed[i + 1] - result["forecast"][i])
    forecast_error = result["forecast"][WARMUP_MINUTES - 1:, :3] - observations[WARMUP_MINUTES:]
    return smoothed[WARMUP_MINUTES:], covariance[WARMUP_MINUTES], float(np.sqrt(np.mean(np.sum(forecast_error**2, axis=1))))


def coast(start, velocity, geometry, step_minutes, **field_settings):
    positions, velocities = [start], [velocity]
    a = acceleration(start, geometry[0], **field_settings)
    for at_next in geometry[1:]:
        half_v = velocity + 0.5 * step_minutes * a
        start = start + step_minutes * half_v
        a = acceleration(start, at_next, **field_settings)
        velocity = half_v + 0.5 * step_minutes * a
        positions.append(start)
        velocities.append(velocity)
    return np.asarray(positions), np.asarray(velocities)


def propellant_grams(delta_v_m_s, mass=MASS_KG, isp=ISP_SECONDS):
    return -1000 * mass * np.expm1(-delta_v_m_s / (isp * STANDARD_GRAVITY))


def compare_arc(states, geometry, use_shape=True):
    start, end = states[0, :3], states[-1, :3]
    duration = len(geometry) - 1

    def endpoint_error(velocity):
        return coast(start, velocity, geometry, 1, use_shape=use_shape)[0][-1] - end

    ballistic = root(endpoint_error, (end - start) / duration, tol=1e-10)
    planned, velocity = coast(start, ballistic.x, geometry, 1, use_shape=use_shape)
    endpoint_miss = np.linalg.norm(planned[-1] - end)
    if endpoint_miss > 1e-6:
        raise RuntimeError("Could not match the archived endpoint within one micrometre")
    burn_vectors = np.vstack((velocity[0] - states[0, 3:6], states[-1, 3:6] - velocity[-1])) / 60
    designed_dv = np.linalg.norm(burn_vectors, axis=1)
    uncorrected, _ = coast(start, states[0, 3:6], geometry, 1, use_shape=use_shape)
    recorded_a = np.linalg.norm(states[:, 6:9], axis=1)
    recorded_dv = float(np.trapezoid(recorded_a) / 60)
    plan = {"start_end_delta_v_m_s": designed_dv.tolist(), "delta_v_m_s": float(designed_dv.sum()),
            "propellant_equivalent_g": float(propellant_grams(designed_dv.sum())),
            "endpoint_closure_m": float(endpoint_miss), "min_radius_m": float(np.linalg.norm(planned, axis=1).min())}
    recorded = {"delta_v_m_s": recorded_dv, "propellant_equivalent_g": float(propellant_grams(recorded_dv)),
                "min_radius_m": float(np.linalg.norm(states[:, :3], axis=1).min())}
    return {"ballistic": plan, "archive_inferred": recorded,
            "uncorrected_coast_endpoint_error_m": float(np.linalg.norm(uncorrected[-1] - end))}, planned, velocity


def predict_margins(states, covariance, planned, planned_velocity, geometry):
    rng = np.random.default_rng(SEED)
    deviations = rng.multivariate_normal(np.zeros(6), covariance[:6, :6], size=SCENARIOS)
    mu = rng.normal(MU, 0.12, size=(SCENARIOS, 1))
    srp = SRP * rng.triangular(0.7, 1.0, 1.3, size=(SCENARIOS, 1))
    positions, _ = coast(states[0, :3] + deviations[:, :3], planned_velocity[0] + deviations[:, 3:], geometry, 1,
                         mu=mu, srp=srp)
    terminal_miss = np.linalg.norm(positions[-1] - planned[-1], axis=1)
    minimum_radius = np.linalg.norm(positions, axis=2).min(axis=0)
    return {"scenarios": SCENARIOS, "seed": SEED,
            "radius_floor_from_itokawa_center_m": ILLUSTRATIVE_MIN_RADIUS_M,
            "minimum_radius_p05_m": float(np.quantile(minimum_radius, 0.05)),
            "radius_headroom_at_p05_m": float(np.quantile(minimum_radius, 0.05) - ILLUSTRATIVE_MIN_RADIUS_M),
            "terminal_position_error_p50_m": float(np.median(terminal_miss)),
            "terminal_position_error_p95_m": float(np.quantile(terminal_miss, 0.95)),
            "mean_gm_m3_s2": MU, "gm_std_m3_s2": 0.12, "srp_multiplier_min_mode_max": [0.7, 1.0, 1.3]}


def manifest(path, url):
    with path.open("rb") as file:
        return {"name": path.name, "url": url, "sha256": file_digest(file, "sha256").hexdigest()}


def plot_arc(time, states, planned, second, output):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.6, 4.0), layout="constrained")
    left, right = figure.subplots(1, 2)
    fitted = states[:, :3]
    left.plot(time, np.linalg.norm(fitted, axis=1), color="#225e77", label="SPK estimate")
    left.plot(time, np.linalg.norm(second[:, :3], axis=1), color="#b76b31", label="LIDAR CDR estimate")
    left.plot(time, np.linalg.norm(planned, axis=1), "--", color="#153937", label="Ballistic reference")
    left.set(xlabel="Minutes from segment start", ylabel="Distance from Itokawa center (m)", title="Descent geometry")
    left.legend(fontsize=8)
    for path, color, label in ((fitted, "#225e77", "SPK minus ballistic"),
                               (second[:, :3], "#b76b31", "CDR minus ballistic")):
        right.plot(time, np.linalg.norm(path - planned, axis=1), color=color, label=label)
    right.set(xlabel="Minutes from segment start", ylabel="3D separation (m)", title="Sensitivity to archive reconstruction")
    right.legend(fontsize=8)
    figure.suptitle("Hayabusa | Itokawa rehearsal descent, 11 November 2005")
    figure.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [(args.input / Path(name).name, f"{BASE_URL}/{name}") for name in KERNELS]
    for path, _ in inputs:
        sp.furnsh(str(path))
    try:
        epoch = sp.str2et(START_UTC)
        if not np.isclose(sp.str2et(STOP_UTC) - epoch, 60 * ARC_MINUTES, atol=1e-4, rtol=0):
            raise ValueError("The UTC endpoints do not match the planned grid duration")
        minutes = np.arange(-WARMUP_MINUTES, ARC_MINUTES + 1)
        times = epoch + 60 * minutes
        midpoints = [field_geometry(time - 30) for time in times[1:]]
        geometry = [field_geometry(time) for time in times[WARMUP_MINUTES:]]
        spk = np.stack([sp.spkgeo(HAYABUSA, time, "J2000", ITOKAWA)[0][:3] for time in times]) * 1000
        cdr, cdr_quality = read_cdr(args.input / CDR, times)
        cases = {}
        tracks = {}
        for name, data, q, r, shape in (
            ("spk", spk, JERK_SD, POSITION_SD_M, True), ("lidar_cdr", cdr, JERK_SD, POSITION_SD_M, True),
            ("spk_point_mass", spk, JERK_SD, POSITION_SD_M, False),
            ("spk_quieter_jerk", spk, JERK_SD / 4, POSITION_SD_M, True),
            ("spk_larger_jerk", spk, JERK_SD * 4, POSITION_SD_M, True),
        ):
            states, p0, rmse = reconstruct(data, midpoints, q, r, shape)
            result, planned, velocity = compare_arc(states, geometry, shape)
            cases[name] = {**result, "position_sd_m": r, "jerk_sd_m_per_minute_2_5": q,
                           "one_step_position_rmse_to_input_m": rmse,
                           "start_end_radius_m": np.linalg.norm(states[[0, -1], :3], axis=1).tolist()}
            tracks[name] = states, planned, velocity, p0
        states, planned, velocity, p0 = tracks["spk"]
        second = tracks["lidar_cdr"][0]
        refined = [field_geometry(epoch + 30 * i) for i in range(2 * ARC_MINUTES + 1)]
        check, _ = coast(states[0, :3], velocity[0], refined, 0.5)
        summary = {
            "version": uc_al.__version__, "spiceypy_version": sp.__version__, "frame": "Itokawa-centered J2000",
            "start_utc": START_UTC, "stop_utc": STOP_UTC, "warmup_minutes": WARMUP_MINUTES,
            "arc_minutes": ARC_MINUTES, "sample_spacing_seconds": 60,
            "sources": [manifest(path, url) for path, url in [*inputs, (args.input / CDR, CDR_URL)]],
            "cdr_quality": cdr_quality, "asteroid_gm_m3_s2": MU, "srp_m_s2": SRP,
            "ellipsoid_semiaxes_m": BODY_AXES.tolist(), "spacecraft_mass_kg_assumed": MASS_KG,
            "chemical_isp_s_nominal": ISP_SECONDS,
            "archive_position_disagreement_m": {"median": float(np.median(np.linalg.norm(spk[WARMUP_MINUTES:] - cdr[WARMUP_MINUTES:], axis=1))),
                                                "max": float(np.linalg.norm(spk[WARMUP_MINUTES:] - cdr[WARMUP_MINUTES:], axis=1).max())},
            "maximum_nominal_ballistic_separation_m": float(np.linalg.norm(states[:, :3] - planned, axis=1).max()),
            "terminal_integrator_difference_60_vs_30_s_m": float(np.linalg.norm(check[-1] - planned[-1])),
            "cases": cases, "ballistic_open_loop_scenarios": predict_margins(states, p0, planned, velocity, geometry),
        }
    finally:
        sp.kclear()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    axes = ("x", "y", "z")
    trace = pd.DataFrame({"minute": minutes[WARMUP_MINUTES:]})
    for label, values, units in (
        ("spk_observation", spk[WARMUP_MINUTES:], "m"), ("cdr_observation", cdr[WARMUP_MINUTES:], "m"),
        ("spk_estimate", states[:, :3], "m"), ("cdr_estimate", second[:, :3], "m"), ("ballistic", planned, "m"),
        ("spk_residual_acceleration", states[:, 6:9] / 3600, "m_s2"),
        ("cdr_residual_acceleration", second[:, 6:9] / 3600, "m_s2"),
    ):
        trace[[f"{label}_{axis}_{units}" for axis in axes]] = values
    trace.to_csv(
        args.output / "trace.csv", index=False, lineterminator="\n",
    )
    plot_arc(minutes[WARMUP_MINUTES:], states, planned, second, args.output / "trajectory.png")


if __name__ == "__main__":
    main()
