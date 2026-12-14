"""Regenerate the seven robot simulation sample CSVs with the standard library."""

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timedelta
from math import exp, pi, sin, tau
from pathlib import Path
from random import Random

from joint_environment import ACTIONS_NM, NOMINAL_JOINT, STATES, STEP_SECONDS, integrate, transition


ROWS = 1000
SEED = 20261214
START = datetime(2026, 1, 1, 9)


def write_csv(output, filename, records):
    records = iter(records)
    first = next(records)
    path = output / filename
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first, lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def controller(angle, velocity, target):
    request = 2.8 * (target - angle) - 0.9 * velocity + NOMINAL_JOINT.gravity_torque * sin(angle)
    return max(-0.9, min(0.9, request))


def imitation(random):
    for episode in range(25):
        angle = random.uniform(-0.45, 0.45)
        velocity = random.uniform(-0.35, 0.35)
        joint = replace(NOMINAL_JOINT, inertia=random.uniform(0.25, 0.33))
        for step in range(40):
            if step % 10 == 0:
                target = random.uniform(-0.78, 0.78)
            encoded = angle + random.gauss(0, 0.005)
            speed = velocity + random.gauss(0, 0.014)
            torque = controller(encoded, speed, target)
            if torque < -0.16:
                action = "reverse"
            elif torque > 0.16:
                action = "forward"
            else:
                action = "hold"
            yield dict(
                episode_id=f"demo_{episode:02d}", step=step, angle_rad=encoded, velocity_rad_s=speed,
                target_angle_rad=target, angle_error_rad=target - encoded,
                action_torque_nm=torque, action_class=action,
            )
            angle, velocity = integrate(angle, velocity, torque, STEP_SECONDS, joint)


def sensor_observations(random):
    modes = ["normal"] * 15 + ["high_friction"] * 4 + ["encoder_bias"] * 4 + ["vibration_fault"] * 2
    random.shuffle(modes)
    for episode, mode in enumerate(modes):
        joint = replace(NOMINAL_JOINT, coulomb_friction=0.26) if mode == "high_friction" else NOMINAL_JOINT
        bias = 0.14 if mode == "encoder_bias" else 0.0
        disturbance = 0.055 if mode == "vibration_fault" else 0.0
        angle, velocity = random.uniform(-0.35, 0.35), random.uniform(-0.3, 0.3)
        temperature = random.uniform(22, 27)
        phase = random.uniform(0, tau)
        for step in range(40):
            if step % 10 == 0:
                target = random.uniform(-0.65, 0.65)
            encoder = angle + bias + random.gauss(0, 0.007)
            external = angle + random.gauss(0, 0.012)
            speed = velocity + random.gauss(0, 0.018)
            torque = controller(encoder, speed, target)
            current = abs(torque) / 0.31
            load_vibration = 0.12 * abs(velocity) + 0.11 * current
            fault_vibration = 10.0 * disturbance * (0.75 + 0.25 * sin(step + phase))
            yield dict(
                episode_id=f"sensor_{episode:02d}", step=step, encoder_angle_rad=encoder,
                external_angle_rad=external, sensor_angle_difference_rad=external - encoder,
                velocity_rad_s=speed, motor_current_a=max(0.0, current + random.gauss(0, 0.04)),
                temperature_c=temperature + random.gauss(0, 0.08),
                vibration_rms_m_s2=max(0.0, 0.18 + load_vibration + fault_vibration + random.gauss(0, 0.06)),
                reference_mode=mode,
            )
            thermal_target = 23.0 + current**2 + (3.0 if mode == "high_friction" else 0.0)
            temperature += (thermal_target - temperature) * 0.025
            applied = torque + disturbance * sin(1.7 * step + phase)
            angle, velocity = integrate(angle, velocity, applied, STEP_SECONDS, joint)


def rl_transitions():
    for state, (angle, velocity) in STATES.items():
        for action, torque in ACTIONS_NM.items():
            result = transition(state, action)
            yield dict(
                state=state, action=action, next_state=result.next_state, reward=result.reward,
                angle_rad=angle, velocity_rad_s=velocity, torque_nm=torque,
                integrated_angle_rad=result.angle_rad, integrated_velocity_rad_s=result.velocity_rad_s,
                terminated=int(result.terminated),
            )


def clock(elapsed_seconds):
    return dict(timestamp=(START + timedelta(seconds=elapsed_seconds)).isoformat(timespec="milliseconds"),
                elapsed_s=elapsed_seconds)


def thermal_drift(random):
    ambient, temperature = 22.0, 22.0
    for step in range(ROWS):
        running = int(step < 330 or 650 <= step < 880)
        equilibrium = ambient + 24 * running
        time_constant = 2700 if running else 1350
        theoretical = 120.0
        thermal_expansion = 600.0 * 12e-6 * (temperature - ambient)
        measured = theoretical + thermal_expansion + random.gauss(0, 0.004)
        yield dict(
            **clock(step * 20), theoretical_mm=theoretical, measured_mm=measured,
            residual_mm=measured - theoretical, machine_running=running,
            temperature_c=temperature + random.gauss(0, 0.08), ambient_c=ambient,
        )
        temperature += (equilibrium - temperature) * (1 - exp(-20 / time_constant))


def backlash_drift(random):
    net_missed_pulses = 0
    previous_direction = 1
    for step in range(ROWS):
        cycle, phase = divmod(step, 40)
        direction = 1 if phase < 20 else -1
        amplitude_fraction = phase / 20 if direction == 1 else (40 - phase) / 20
        theoretical = 60.0 + 30.0 * amplitude_fraction
        homing = step in (400, 800)
        missed = 0
        if homing:
            net_missed_pulses = 0
        elif phase == 1:
            # Forward motion under load drops more pulses than the return stroke.
            missed = 3 + int(cycle % 3 == 0)
        elif phase == 21 and cycle % 4 == 0:
            missed = 1
        net_missed_pulses += direction * missed
        measured = theoretical - 0.025 * net_missed_pulses - 0.085 * direction + random.gauss(0, 0.008)
        yield dict(
            **clock(step * 2), theoretical_mm=theoretical, measured_mm=measured,
            residual_mm=measured - theoretical, cycle_id=cycle + 1, direction=direction,
            reversal_event=int(direction != previous_direction), missed_pulses=missed,
            net_missed_pulses_since_home=net_missed_pulses, homing_event=int(homing),
        )
        previous_direction = direction


def flex_drift(random):
    young_modulus_pa = 69e9
    area_moment_m4 = 1.8e-9
    for step in range(ROWS):
        elapsed = step * 4
        reach = 0.40 + 0.075 * sin(tau * step / 160)
        load = 1.0 + 0.013 * step + 0.65 * sin(tau * step / 88)
        theoretical = 300.0 + 7.5 * sin(tau * step / 160)
        sag_mm = 1000 * load * reach**3 / (3 * young_modulus_pa * area_moment_m4)
        encoder = theoretical + random.gauss(0, 0.009)
        external = theoretical - sag_mm + 0.12 + random.gauss(0, 0.025)
        yield dict(
            **clock(elapsed), theoretical_mm=theoretical, measured_mm=external, residual_mm=external - theoretical,
            encoder_mm=encoder, encoder_residual_mm=encoder - theoretical,
            external_minus_encoder_mm=external - encoder, force_n=load, reach_m=reach,
        )


def sim2real_drift(random):
    nominal_angle, nominal_velocity = 0.0, 0.0
    plant_angle, plant_velocity = 0.0, 0.0
    for step in range(ROWS):
        elapsed = step * 0.25
        payload = min(1.0, max(0.0, (step - 180) / 680))
        plant = replace(NOMINAL_JOINT, inertia=0.30 + 0.20 * payload,
                        viscous_friction=0.30 + 0.12 * payload, coulomb_friction=0.12 + 0.09 * payload)
        torque = 0.30 * sin(tau * elapsed / 9.0) + 0.18 * sin(tau * elapsed / 4.4 + pi / 5)
        measured = plant_angle + random.gauss(0, 0.004)
        yield dict(
            **clock(elapsed), theoretical_rad=nominal_angle, measured_rad=measured,
            residual_rad=measured - nominal_angle, motor_torque_nm=torque,
            nominal_velocity_rad_s=nominal_velocity, measured_velocity_rad_s=plant_velocity + random.gauss(0, 0.012),
            payload_fraction=payload, nominal_inertia_kg_m2=NOMINAL_JOINT.inertia,
            plant_inertia_kg_m2=plant.inertia, plant_viscous_friction_nm_s_rad=plant.viscous_friction,
            plant_coulomb_friction_nm=plant.coulomb_friction,
        )
        nominal_angle, nominal_velocity = integrate(nominal_angle, nominal_velocity, torque, 0.25)
        plant_angle, plant_velocity = integrate(plant_angle, plant_velocity, torque, 0.25, plant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for the seven CSV files")
    args = parser.parse_args()
    generators = (
        ("robot_imitation.csv", imitation),
        ("robot_sensor_observations.csv", sensor_observations),
        ("drift_01_thermal.csv", thermal_drift),
        ("drift_02_backlash.csv", backlash_drift),
        ("drift_03_external_sensor.csv", flex_drift),
        ("drift_04_sim2real.csv", sim2real_drift),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    filenames = [name for name, _ in generators] + ["robot_rl_environment.csv"]
    if any((args.output / name).exists() for name in filenames):
        parser.error("Choose a directory without existing sample CSVs.")
    for index, (filename, generate) in enumerate(generators):
        write_csv(args.output, filename, generate(Random(SEED + index)))
    write_csv(args.output, "robot_rl_environment.csv", rl_transitions())


if __name__ == "__main__":
    main()
