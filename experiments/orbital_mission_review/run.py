"""Recompute comparisons from the published summaries of three historical missions."""

import argparse
import hashlib
import json
from math import expm1, pi, sqrt
from pathlib import Path
from statistics import median

import numpy as np
import uc_automail as uc_al


def compare_iss(event, earth_gm, standard_gravity):
    scale = event["report_gravity_m_s2"] * 1e-6
    steps = event["display_steps"]
    display_covariance = uc_al.add_quantization_covariance(
        np.zeros((2, 2)), resolution=[steps["acceleration_micro_g"], steps["duration_s"]],
    )
    planned_delta_v = event["planned_delta_v_m_s"]
    sensors = []
    for row in event["sams_figures"]:
        acceleration, duration = row["x_acceleration_micro_g"], row["duration_s"]
        delta_v = scale * acceleration * duration
        jacobian = [[scale * duration, scale * acceleration]]
        variance = uc_al.propagate_covariance(jacobian, display_covariance)[0, 0]
        sensors.append({
            **row,
            "delta_v_m_s": delta_v,
            "delta_v_minus_plan_m_s": delta_v - planned_delta_v,
            "display_rounding_only_sd_m_s": sqrt(variance),
        })

    values = [row["delta_v_m_s"] for row in sensors]
    observed_delta_v = median(values)
    scenario = event["scenario"]
    radius = scenario["circular_orbit_radius_km"]
    circular_speed = sqrt(earth_gm / radius)
    speed_after = circular_speed + observed_delta_v / 1000
    semimajor_axis_after = 1 / (2 / radius - speed_after**2 / earth_gm)

    mass = scenario["representative_iss_mass_kg"]
    return {
        "event_utc": event["event_utc"],
        "planned_delta_v_m_s": planned_delta_v,
        "sams_x_delta_v_m_s": {
            "sensors": sensors,
            "median": observed_delta_v,
            "min_max": [min(values), max(values)],
            "median_minus_plan": observed_delta_v - planned_delta_v,
        },
        "altitude_comparison": {
            "planned_altitude_increase_km": event["planned_altitude_increase_km"],
            "circular_impulse_model_semimajor_axis_increase_km": semimajor_axis_after - radius,
            "observed_altitude_increase_km": None,
        },
        "propellant_scenarios": [
            {
                "assumed_mass_kg": mass,
                "assumed_specific_impulse_s": isp,
                "planned_delta_v_equivalent_kg": -mass * expm1(-planned_delta_v / (standard_gravity * isp)),
                "sams_median_delta_v_equivalent_kg": -mass * expm1(-observed_delta_v / (standard_gravity * isp)),
            }
            for isp in scenario["specific_impulse_s"]
        ],
        "reported_propellant_used_kg": None,
    }


def orbit_differences(elements):
    return {
        name: values["achieved"] - values["nominal"]
        for name, values in elements.items()
    }


def compare_sentinel(event, earth_gm):
    elements = event["injection_elements"]
    differences = orbit_differences(elements)
    semimajor_axis = elements["semimajor_axis_km"]
    periods_s = {
        kind: 2 * pi * sqrt(semimajor_axis[kind]**3 / earth_gm)
        for kind in ("nominal", "achieved")
    }
    return {
        "injection_date": event["injection_date"],
        "injection_elements_frame": event["elements_frame"],
        "achieved_minus_nominal": differences,
        "difference_over_required_dispersion": {
            name: differences[name] / values["required_dispersion"]
            for name, values in elements.items()
        },
        "two_body_period_s": {
            **periods_s,
            "achieved_minus_nominal": periods_s["achieved"] - periods_s["nominal"],
        },
        "reported_tracking_pass_advance_growth_approx_s_per_revolution": (
            event["reported_tracking_pass_advance_growth_approx_s_per_revolution"]
        ),
        "ground_track_acquired_date": event["ground_track_acquired_date"],
        "orbit_acquisition_campaign_reported_propellant_kg": (
            event["orbit_acquisition_campaign_reported_propellant_kg"]
        ),
        "propellant_kg_due_only_to_injection_difference": None,
    }


def compare_artemis(event):
    primary = orbit_differences(event["transfer_orbit"])
    alternate = orbit_differences(event["transfer_orbit_from_alenia_paper"])
    apogee_difference = abs(primary["apogee_altitude_km"] - alternate["apogee_altitude_km"])
    initial = event["initial_chemical_propellant_kg"]
    nominal_use = event["nominal_chemical_propellant_use_approx_kg"]
    early_used = event["early_recovery_reported_chemical_propellant_used_kg"]
    chemical_used = initial - event["remaining_chemical_propellant_at_geo_kg"]
    half_width = event["remaining_chemical_propellant_reported_range_half_width_kg"]
    return {
        "launch_date": event["launch_date"],
        "transfer_orbit_achieved_minus_nominal": primary,
        "transfer_orbit_achieved_minus_nominal_alenia_paper": alternate,
        "apogee_shortfall_difference_between_sources_km": apogee_difference,
        "geo_arrival_date": event["geo_arrival_date"],
        "geo_nominal_longitude_deg_east": event["geo_nominal_longitude_deg_east"],
        "geo_achieved_longitude_deg_east_as_reported": event["geo_achieved_longitude_deg_east_as_reported"],
        "geo_achieved_inclination_deg": event["geo_achieved_inclination_deg"],
        "early_recovery_reported_chemical_propellant_used_kg": early_used,
        "early_recovery_chemical_propellant_fraction": early_used / initial,
        "nominal_chemical_propellant_use_approx_kg": nominal_use,
        "chemical_propellant_used_by_arrival_mass_balance_kg": {
            "central": chemical_used,
            "range_from_reported_remaining_mass": [chemical_used - half_width, chemical_used + half_width],
            "central_minus_nominal_use_approx_kg": chemical_used - nominal_use,
        },
        "remaining_xenon_at_geo_kg": event["remaining_xenon_at_geo_kg"],
        "total_xenon_used_kg": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    input_bytes = Path(__file__).with_name("inputs.json").read_bytes()
    inputs = json.loads(input_bytes)
    earth_gm = inputs["earth_gm_km3_s2"]
    results = {
        "inputs_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "iss_progress_91p": compare_iss(inputs["iss_progress_91p"], earth_gm, inputs["standard_gravity_m_s2"]),
        "sentinel_1a": compare_sentinel(inputs["sentinel_1a"], earth_gm),
        "esa_artemis": compare_artemis(inputs["esa_artemis"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
