"""GPS LNAV orbit, clock, and single-frequency code corrections for the reference replay."""

from math import atan2, cos, sin, sqrt

import numpy as np

from uc_automail import physics
from gps_rinex import WEEK_SECONDS


C_M_S = 299_792_458.0
GPS_GM = 3.986005e14
EARTH_ROTATION_RAD_S = 7.2921151467e-5
RELATIVITY_S_PER_SQRT_M = -4.442807633e-10
# Reproduce the b34 broadcast-ionosphere fallback when the RINEX header omits GPSA/GPSB.
RTKLIB_IONOSPHERE_FALLBACK = (
    (1.118e-8, -7.451e-9, -5.961e-8, 1.192e-7),
    (116700.0, -229400.0, -131100.0, 1049000.0),
)
# Bounds used to recover a URA index from the RINEX accuracy in meters.
URA_BOUNDS_M = (2.4, 3.4, 4.85, 6.85, 9.65, 13.65, 24, 48, 96, 192, 384, 768, 1536, 3072)


def satellite_at_transmission(ephemeris, receive_epoch, week, sow, pseudorange_m):
    a0, a1, a2 = ephemeris.clock
    toc_offset = (receive_epoch - ephemeris.toc).total_seconds()
    apparent_travel_s = pseudorange_m / C_M_S
    raw_clock_time = toc_offset - apparent_travel_s
    time = raw_clock_time
    for _ in range(2):
        time = raw_clock_time - (a0 + time * (a1 + time * a2))
    clock_polynomial_s = a0 + time * (a1 + time * a2)
    transmit_offset_s = -apparent_travel_s - clock_polynomial_s
    elapsed = (week - ephemeris.week) * WEEK_SECONDS + sow - ephemeris.toe_s + transmit_offset_s

    semimajor = ephemeris.sqrt_a**2
    mean_motion = sqrt(GPS_GM / semimajor**3) + ephemeris.mean_motion_correction_rad_s
    mean_anomaly = ephemeris.mean_anomaly_rad + mean_motion * elapsed
    eccentricity = ephemeris.eccentricity
    eccentric_anomaly = mean_anomaly
    for _ in range(12):
        difference = (eccentric_anomaly - eccentricity * sin(eccentric_anomaly) - mean_anomaly)
        step = difference / (1 - eccentricity * cos(eccentric_anomaly))
        eccentric_anomaly -= step
        if abs(step) < 1e-13:
            break
    else:
        raise ValueError("GPS broadcast Kepler equation did not converge")

    se, ce = sin(eccentric_anomaly), cos(eccentric_anomaly)
    true_anomaly = atan2(sqrt(1 - eccentricity**2) * se, ce - eccentricity)
    argument = true_anomaly + ephemeris.perigee_argument_rad
    second_harmonic = np.array([cos(2 * argument), sin(2 * argument)])
    u = argument + ephemeris.latitude_harmonics_rad @ second_harmonic
    radius = semimajor * (1 - eccentricity * ce) + ephemeris.radius_harmonics_m @ second_harmonic
    inclination = (
        ephemeris.inclination_rad + elapsed * ephemeris.inclination_rate_rad_s
        + ephemeris.inclination_harmonics_rad @ second_harmonic
    )
    node = (
        ephemeris.ascending_node_rad + (ephemeris.ascending_node_rate_rad_s - EARTH_ROTATION_RAD_S) * elapsed
        - EARTH_ROTATION_RAD_S * ephemeris.toe_s
    )
    x_plane, y_plane = radius * cos(u), radius * sin(u)
    ecef = np.array([
        x_plane * cos(node) - y_plane * cos(inclination) * sin(node),
        x_plane * sin(node) + y_plane * cos(inclination) * cos(node),
        y_plane * sin(inclination),
    ])
    t_clock = toc_offset + transmit_offset_s
    relativity_s = RELATIVITY_S_PER_SQRT_M * eccentricity * ephemeris.sqrt_a * se
    satellite_clock_s = a0 + t_clock * (a1 + t_clock * a2) + relativity_s
    return ecef, satellite_clock_s, transmit_offset_s


def satellite_at_reception(transmit_ecef_m, receiver_ecef_m):
    # Rotate the transmission-time coordinates into the receiver's ECEF axes.
    # Geometric travel time avoids introducing the receiver clock into this rotation.
    travel_s = np.linalg.norm(transmit_ecef_m - receiver_ecef_m, axis=1) / C_M_S
    c, s = np.cos(EARTH_ROTATION_RAD_S * travel_s), np.sin(EARTH_ROTATION_RAD_S * travel_s)
    x, y, z = transmit_ecef_m.T
    return np.column_stack((c * x + s * y, -s * x + c * y, z))


def look_angles(transmit_ecef_m, receiver_ecef_m):
    # Use the unrotated LOS for az/el to match RTKLIB's atmospheric and weight model.
    geodetic = physics.ecef_to_geodetic(receiver_ecef_m)
    rotation = physics.ecef_to_enu_rotation(geodetic)
    east, north, up = ((transmit_ecef_m - receiver_ecef_m) @ rotation.T).T
    azimuth = np.arctan2(east, north)
    elevation = np.arctan2(up, np.hypot(east, north))
    return geodetic, azimuth, elevation


def ionosphere_delay_m(sow, geodetic, azimuth, elevation, ionosphere):
    lat, lon = geodetic[:2] / 180
    elevation_unit = elevation / np.pi
    psi = 0.0137 / (elevation_unit + 0.11) - 0.022
    pierce_lat = np.clip(lat + psi * np.cos(azimuth), -0.416, 0.416)
    pierce_lon = lon + psi * np.sin(azimuth) / np.cos(np.pi * pierce_lat)
    magnetic_lat = pierce_lat + 0.064 * np.cos(np.pi * (pierce_lon - 1.617))
    local_s = (43200 * pierce_lon + sow) % 86400
    amplitude = np.maximum(np.polynomial.polynomial.polyval(magnetic_lat, ionosphere[0]), 0.0)
    period = np.maximum(np.polynomial.polynomial.polyval(magnetic_lat, ionosphere[1]), 72000)
    phase = 2 * np.pi * (local_s - 50400) / period
    vertical_s = 5e-9 + np.where(np.abs(phase) < 1.57, amplitude * (1 - phase**2 / 2 + phase**4 / 24), 0.0)
    return C_M_S * (1 + 16 * (0.53 - elevation_unit)**3) * vertical_s


def troposphere_delay_m(geodetic, elevation):
    latitude = np.deg2rad(geodetic[0])
    height_m = max(0.0, geodetic[2])
    pressure_hpa = 1013.25 * (1 - 2.2557e-5 * height_m)**5.2568
    temperature_k = 288.16 - 0.0065 * height_m
    vapor_hpa = 6.108 * 0.70 * np.exp((17.15 * temperature_k - 4684) / (temperature_k - 38.45))
    hydrostatic = 0.0022768 * pressure_hpa / (1 - 0.00266 * np.cos(2 * latitude) - 0.00028 * height_m / 1000)
    wet = 0.002277 * (1255 / temperature_k + 0.05) * vapor_hpa
    return (hydrostatic + wet) / np.sin(elevation)


def range_variance_m2(elevation, broadcast_accuracy_m, ionosphere_m, use_troposphere):
    sin_elevation = np.sin(elevation)
    ura_index = np.searchsorted(URA_BOUNDS_M, broadcast_accuracy_m, side="left")
    ura_bound_m = np.asarray((*URA_BOUNDS_M, 6144))[ura_index]
    receiver_code_variance = 0.3**2 * (1 + 1 / sin_elevation)
    ionosphere_variance = 25.0 if ionosphere_m is None else (0.5 * ionosphere_m)**2
    troposphere_variance = (0.3 / (sin_elevation + 0.1))**2 if use_troposphere else 9.0
    return ura_bound_m**2 + receiver_code_variance + 0.3**2 + ionosphere_variance + troposphere_variance
