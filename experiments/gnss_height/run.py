"""Compare vertical error across known pseudorange noise and geometry scenarios."""

import argparse
import json
from pathlib import Path

import numpy as np

from uc_automail.physics import ecef_to_enu, enu_to_ecef, geodetic_to_ecef, solve_pseudoranges


RECEIVER_GEODETIC = (36.1, 140.08, 45.0)
AZIMUTHS_DEG = (10, 83, 166, 228, 285, 335, 129, 262)
ELEVATIONS = {
    "wide": (10, 18, 28, 37, 47, 58, 71, 80),
    "clustered": (32, 36, 40, 43, 47, 51, 54, 58),
}
ZENITH_BIAS_M = 0.70
ZENITH_SIGMA_M = 0.18
CLOCK_M = 95.0
SAMPLES = 512
SEED = 8227
NORMAL_95 = 1.95996398454


def compare(elevations_deg, independent_noise, shared_noise):
    azimuth = np.deg2rad(AZIMUTHS_DEG)
    elevation = np.deg2rad(elevations_deg)
    sin_el, cos_el = np.sin(elevation), np.cos(elevation)
    directions = np.column_stack((np.sin(azimuth) * cos_el, np.cos(azimuth) * cos_el, sin_el))
    satellites = enu_to_ecef(22_000_000 * directions, RECEIVER_GEODETIC)
    receiver = geodetic_to_ecef(RECEIVER_GEODETIC)
    initial = enu_to_ecef([60, -35, 80], RECEIVER_GEODETIC)
    true_range = np.linalg.norm(satellites - receiver, axis=1)

    sigma = 0.45 + 0.35 / (sin_el + 0.15)
    mapping = 1 / sin_el
    correction = ZENITH_BIAS_M * mapping
    independent_covariance = np.diag(sigma**2)
    full_covariance = independent_covariance + ZENITH_SIGMA_M**2 * np.outer(mapping, mapping)
    delayed_ranges = (
        true_range + CLOCK_M + independent_noise * sigma
        + (ZENITH_BIAS_M + ZENITH_SIGMA_M * shared_noise[:, None]) * mapping
    )
    methods = (
        ("equal_weight_uncorrected", np.eye(len(sigma)) * np.mean(sigma**2), None),
        ("elevation_weight_uncorrected", independent_covariance, None),
        ("corrected_independent_covariance", independent_covariance, correction),
        ("corrected_full_covariance", full_covariance, correction),
    )
    results = {}
    for method, covariance, bias in methods:
        errors, half_widths, vdops = [], [], []
        for measurement in delayed_ranges:
            fitted = solve_pseudoranges(
                satellites, measurement, initial_ecef_m=initial,
                range_covariance_m2=covariance, additive_range_bias_m=bias,
            )
            errors.append(ecef_to_enu(fitted["receiver_ecef_m"], RECEIVER_GEODETIC))
            half_widths.append(NORMAL_95 * np.sqrt(fitted["enu_covariance_m2"][2, 2]))
            vdops.append(fitted["vdop"])
        errors = np.asarray(errors)
        up = errors[:, 2]
        results[method] = {
            "vdop_mean": float(np.mean(vdops)),
            "horizontal_rmse_m": float(np.sqrt(np.mean(np.sum(errors[:, :2]**2, axis=1)))),
            "up_bias_m": float(np.mean(up)),
            "up_rmse_m": float(np.sqrt(np.mean(up**2))),
            "up_absolute_p95_m": float(np.quantile(np.abs(up), 0.95)),
            "nominal_95_up_coverage": float(np.mean(np.abs(up) <= half_widths)),
            "nominal_95_up_mean_half_width_m": float(np.mean(half_widths)),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    independent_noise = rng.standard_normal((SAMPLES, len(AZIMUTHS_DEG)))
    shared_noise = rng.standard_normal(SAMPLES)
    summary = {
        "synthetic_epochs_per_geometry": SAMPLES,
        "seed": SEED,
        "azimuths_deg": AZIMUTHS_DEG,
        "elevations_deg": ELEVATIONS,
        "zenith_bias_m": ZENITH_BIAS_M,
        "zenith_sigma_m": ZENITH_SIGMA_M,
        "results": {
            name: compare(elevations, independent_noise, shared_noise) for name, elevations in ELEVATIONS.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
