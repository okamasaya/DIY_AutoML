"""Reproducible longitudinal feedback simulation for offline evaluation."""

from collections import deque
from dataclasses import dataclass
import math
from time import perf_counter_ns

import numpy as np

from .extended_kalman import ExtendedKalmanFilter


_STEP = 0.1
_SENSOR_STEPS = 3
_ACTUATOR_STEPS = 2
_CRUISE = 40 / 3.6
_COMFORT = (-1.6, 1.0)
_EMERGENCY = (-5.5, 8.0)
_RANGE_SD = 1.0
_LEAD_SPEED_SD = 0.35
_Z = 1.959963984540054
_MAX_SPEED = 70.0
_MIN_BRAKE_SCALE = 0.1
_BRAKE_EVIDENCE_STEPS = 4
_BRAKE_EVIDENCE_MPS2 = 1.2


@dataclass(frozen=True)
class LongitudinalScenario:
    """Ground-truth inputs for a virtual ego vehicle and optional lead vehicle.

    Distances are in meters, speeds in m/s, accelerations in m/s² and times
    in seconds. A missing lead gap describes an empty lane. A positive range
    bias overstates the gap. Brake scale sets the virtual plant's brake cap.
    """

    ego_speed_mps: float
    lead_gap_m: float | None = None
    lead_speed_mps: float = 0.0
    lead_brake_at_s: float = 0.0
    lead_deceleration_mps2: float = 0.0
    visible_from_s: float = 0.0
    clears_at_s: float | None = None
    range_bias_m: float = 0.0
    brake_scale: float = 1.0

    def __post_init__(self):
        nonnegative = (self.ego_speed_mps, self.lead_speed_mps, self.lead_brake_at_s,
                       self.lead_deceleration_mps2, self.visible_from_s)
        if any(not math.isfinite(value) or value < 0 for value in nonnegative):
            raise ValueError("speeds, deceleration, and occurrence times must be finite and nonnegative")
        if max(self.ego_speed_mps, self.lead_speed_mps) > _MAX_SPEED:
            raise ValueError("virtual speeds must be at most 70 m/s")
        if self.lead_gap_m is not None and (not math.isfinite(self.lead_gap_m) or self.lead_gap_m <= 0):
            raise ValueError("lead_gap_m must be positive and finite, or None")
        if self.clears_at_s is not None and (not math.isfinite(self.clears_at_s) or self.clears_at_s <= self.visible_from_s):
            raise ValueError("clears_at_s must be finite and later than visible_from_s")
        if not math.isfinite(self.range_bias_m) or not _MIN_BRAKE_SCALE <= self.brake_scale <= 1:
            raise ValueError("range bias must be finite and brake scale must be between 0.1 and 1")


def _advance(speed, acceleration, command, *, step=_STEP, brake_cap=5.5):
    target, jerk = command
    target = max(-brake_cap, target)
    limit = jerk * step
    acceleration += max(-limit, min(limit, target - acceleration))
    next_speed = max(0.0, speed + acceleration * step)
    travel = (speed + next_speed) * step / 2
    if next_speed == 0 and speed > 0:
        travel = speed**2 / (-2 * acceleration)
    return next_speed, acceleration, travel


def _lead_motion(speed, deceleration, duration):
    moving = min(duration, speed / deceleration) if deceleration else duration
    return speed * moving - 0.5 * deceleration * moving**2, max(0.0, speed - deceleration * moving)


def _lead_state(scene, time):
    before = min(time, scene.lead_brake_at_s)
    travel, speed = _lead_motion(scene.lead_speed_mps, scene.lead_deceleration_mps2, time - before)
    return scene.lead_gap_m + scene.lead_speed_mps * before + travel, speed


def _queued_motion(speed, acceleration, pending, cap):
    total = 0.0
    for command in pending:
        speed, acceleration, travel = _advance(speed, acceleration, command, brake_cap=cap)
        total += travel
    return speed, acceleration, total


def _maximum_closure(speed, acceleration, pending, command, lead_speed, lead_deceleration, cap):
    closure = largest = 0.0
    for queued in pending:
        speed, acceleration, traveled = _advance(speed, acceleration, queued, brake_cap=cap)
        lead_travel, lead_speed = _lead_motion(lead_speed, lead_deceleration, _STEP)
        closure += traveled - lead_travel
        largest = max(largest, closure)
    while speed > 0:
        speed, acceleration, travelled = _advance(speed, acceleration, command, brake_cap=cap)
        lead_travel, lead_speed = _lead_motion(lead_speed, lead_deceleration, _STEP)
        closure += travelled - lead_travel
        largest = max(largest, closure)
    return largest


def _transition(seconds):
    return np.array([[1.0, seconds], [0.0, 1.0]])


def _motion_covariance(seconds):
    influence = np.array([0.5 * seconds**2, seconds])
    return 2.0**2 * np.outer(influence, influence)


class _Observer:
    def __init__(self):
        self.tracker = None
        self.initial_covariance = np.diag([_RANGE_SD**2, _LEAD_SPEED_SD**2])
        self.transition = _transition(_STEP)
        self.alignment = _transition(_SENSOR_STEPS * _STEP)
        self.alignment_noise = _motion_covariance(_SENSOR_STEPS * _STEP)
        self.speed_history = deque(maxlen=_BRAKE_EVIDENCE_STEPS + 1)

    def update(self, observation, ego_position, range_allowance):
        if self.tracker is None:
            identity = np.eye(2)
            self.tracker = ExtendedKalmanFilter(
                initial_mean=observation, initial_covariance=self.initial_covariance,
                transition=lambda state, _: self.transition @ state,
                transition_jacobian=lambda state, _: self.transition,
                measurement=lambda state, _: state, measurement_jacobian=lambda state, _: identity,
                process_covariance=_motion_covariance(_STEP), observation_covariance=self.initial_covariance,
            )
            mean, covariance = observation, self.initial_covariance
        else:
            update = self.tracker.step(observation)
            mean, covariance = update["filtered"], update["filtered_covariance"]
        position, speed = self.alignment @ mean
        self.speed_history.append(mean[1])
        slowdown = len(self.speed_history) == self.speed_history.maxlen and (
            self.speed_history[0] - self.speed_history[-1]
        ) >= _BRAKE_EVIDENCE_MPS2 * _BRAKE_EVIDENCE_STEPS * _STEP
        estimate_cov = self.alignment @ covariance @ self.alignment.T + self.alignment_noise
        gap = position - ego_position
        gap_lower = gap - _Z * math.sqrt(estimate_cov[0, 0]) - range_allowance
        speed_lower = max(0.0, speed - _Z * math.sqrt(estimate_cov[1, 1]))
        return gap_lower, speed_lower, bool(slowdown)


def simulate_longitudinal_feedback(
    scenario: LongitudinalScenario, *, policy="progressive", duration_s=12.0, seed=0,
    assumed_brake_scale=1.0, range_bias_allowance_m=0.0, assumed_lead_deceleration_mps2=0.0,
    confirm_lead_braking=False, profile=False,
):
    """Evaluate a virtual drive with normal, gradual, and emergency feedback.

    The policy is ``progressive`` or ``emergency_only``. Scenario parameters
    describe the simulated plant. Assumption parameters describe what the
    controller can use. Returns trace samples and the contact or stop outcome.
    With ``confirm_lead_braking``
    enabled, the forward projection uses the assumed lead deceleration after
    the estimated lead speed shows a decline. ``profile=True`` measures each update.
    """
    if not isinstance(scenario, LongitudinalScenario):
        raise TypeError("scenario must be a LongitudinalScenario")
    if policy not in ("progressive", "emergency_only"):
        raise ValueError("unknown longitudinal feedback policy")
    if not math.isfinite(duration_s) or not _STEP <= duration_s <= 120:
        raise ValueError("duration_s must be between 0.1 and 120 seconds")
    if not _MIN_BRAKE_SCALE <= assumed_brake_scale <= 1:
        raise ValueError("assumed_brake_scale must be between 0.1 and 1")
    assumptions = (range_bias_allowance_m, assumed_lead_deceleration_mps2)
    if any(not math.isfinite(value) or value < 0 for value in assumptions):
        raise ValueError("bias allowance and assumed lead deceleration must be finite and nonnegative")

    sample_count = int(math.floor(duration_s / _STEP + 1e-12))
    noise = np.random.default_rng(seed).standard_normal((sample_count, 2))
    observer = _Observer()
    pending = deque([(0.0, _COMFORT[1])] * _ACTUATOR_STEPS)
    position = acceleration = 0.0
    speed = scenario.ego_speed_mps
    history = [position]
    rows = []
    timings = []
    emergency_time = contact_speed = None
    approaching = False
    finished = "horizon"
    clear_time = math.inf if scenario.clears_at_s is None else scenario.clears_at_s
    actual_cap, assumed_cap = 5.5 * scenario.brake_scale, 5.5 * assumed_brake_scale

    for index, (range_draw, speed_draw) in enumerate(noise):
        started = perf_counter_ns() if profile else None
        time = index * _STEP
        capture = index - _SENSOR_STEPS
        lead_present = scenario.lead_gap_m is not None and time < clear_time
        gap_lower = None
        before_gap = None
        lead_deceleration = 0.0
        if lead_present:
            before_gap = _lead_state(scenario, time)[0] - position
            if capture >= 0 and capture * _STEP >= scenario.visible_from_s:
                sensed_position, sensed_speed = _lead_state(scenario, capture * _STEP)
                origin = history[capture]
                measured_gap = sensed_position - origin + scenario.range_bias_m + range_draw * _RANGE_SD
                gap_lower, lead_speed_lower, slowdown = observer.update(
                    np.array([origin + measured_gap, sensed_speed + speed_draw * _LEAD_SPEED_SD]),
                    position, range_bias_allowance_m,
                )
                if slowdown or not confirm_lead_braking:
                    lead_deceleration = assumed_lead_deceleration_mps2

        mode = "cruise"
        command = (max(-1.6, min(1.2, _CRUISE - speed)), _COMFORT[1])
        if gap_lower is not None and emergency_time is None:
            risk = _maximum_closure(speed, acceleration, pending, _EMERGENCY, lead_speed_lower,
                                    lead_deceleration, assumed_cap)
            if gap_lower <= risk + 1.0:
                emergency_time = time
            elif policy == "progressive":
                approach_distance = _maximum_closure(speed, acceleration, pending, _COMFORT, lead_speed_lower,
                                                     lead_deceleration, assumed_cap)
                approaching = gap_lower <= approach_distance + (5.0 if approaching else 4.0)

        if emergency_time is not None:
            mode, command = "emergency", _EMERGENCY
        elif approaching and gap_lower is not None:
            after_delay, _, queued_travel = _queued_motion(speed, acceleration, pending, assumed_cap)
            desired_lead_speed = max(0.0, lead_speed_lower - lead_deceleration)
            available_gap = max(0.1, gap_lower - queued_travel - 3.0)
            deceleration = (after_delay**2 - desired_lead_speed**2) / (2 * available_gap)
            mode, command = "approach", (-max(0.0, min(1.6, deceleration)), _COMFORT[1])

        pending.append(command)
        old_speed, old_accel = speed, acceleration
        speed, acceleration, travel = _advance(speed, acceleration, pending.popleft(), brake_cap=actual_cap)
        position += travel
        history.append(position)

        end_time = (index + 1) * _STEP
        true_gap = None
        if lead_present:
            lead_position, lead_speed = _lead_state(scenario, min(end_time, clear_time))
            if clear_time < end_time:
                elapsed = clear_time - time
                travel_time = min(elapsed, old_speed / -acceleration) if acceleration < 0 else elapsed
                actual_position = history[index] + old_speed * travel_time + 0.5 * acceleration * travel_time**2
            else:
                actual_position = position
            true_gap = lead_position - actual_position
            if true_gap < 0 or (true_gap == 0 and end_time < clear_time):
                fraction = before_gap / (before_gap - true_gap)
                collision_time = time + fraction * (min(end_time, clear_time) - time)
                position, lead_speed = _lead_state(scenario, collision_time)
                speed = max(0.0, old_speed + acceleration * (collision_time - time))
                contact_speed = max(0.0, speed - lead_speed)
                end_time, true_gap = collision_time, 0.0
                finished = "contact"
            elif end_time < clear_time and speed == 0 and lead_speed == 0:
                finished = "stopped"
        rows.append({"time_s": end_time, "decision_time_s": time, "mode": mode, "position_m": position,
                     "speed_mps": speed, "acceleration_mps2": acceleration, "jerk_mps3": (acceleration-old_accel)/_STEP,
                     "true_gap_m": true_gap, "decision_true_gap_m": before_gap, "decision_gap_lower_m": gap_lower,
                     "forecast_lead_deceleration_mps2": lead_deceleration})
        if started is not None:
            timings.append((perf_counter_ns() - started) / 1e6)
        if finished != "horizon":
            break

    result = {"outcome": finished, "emergency_time_s": emergency_time, "contact_relative_speed_mps": contact_speed,
              "trace": rows}
    if profile:
        result["update_elapsed_ms"] = timings
    return result
