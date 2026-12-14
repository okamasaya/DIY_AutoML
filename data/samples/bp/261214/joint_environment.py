"""Deterministic tabletop rotary joint for the robot control sample data."""

from dataclasses import dataclass
from math import ceil, sin, tanh
from random import Random


@dataclass(frozen=True)
class Joint:
    inertia: float = 0.28
    viscous_friction: float = 0.24
    coulomb_friction: float = 0.08
    gravity_torque: float = 0.55


NOMINAL_JOINT = Joint()


def integrate(angle, velocity, torque, duration, joint=NOMINAL_JOINT):
    """Apply a constant motor torque over one interval using semi-implicit Euler."""
    substeps = ceil(duration / 0.01)
    step = duration / substeps
    for _ in range(substeps):
        drag = joint.viscous_friction * velocity + joint.coulomb_friction * tanh(velocity / 0.04)
        acceleration = (torque - joint.gravity_torque * sin(angle) - drag) / joint.inertia
        velocity += step * acceleration
        angle += step * velocity
    return angle, velocity


ANGLES_RAD = tuple(step * 0.075 for step in range(-12, 13))
VELOCITIES_RAD_S = tuple(step * 0.2 for step in range(-7, 8, 2))
STATES = {
    f"q{q:02d}_v{v:02d}": (angle, velocity)
    for q, angle in enumerate(ANGLES_RAD)
    for v, velocity in enumerate(VELOCITIES_RAD_S)
}
ACTIONS_NM = {
    "reverse_hard": -0.75,
    "reverse_soft": -0.30,
    "coast": 0.0,
    "forward_soft": 0.30,
    "forward_hard": 0.75,
}
STEP_SECONDS = 0.2
EPISODE_LIMIT = 30


@dataclass(frozen=True)
class Transition:
    next_state: str
    angle_rad: float
    velocity_rad_s: float
    reward: float
    terminated: bool


def transition(state, action):
    """Project the integrated state to the nearest grid center for the CSV environment."""
    angle, velocity = STATES[state]
    torque = ACTIONS_NM[action]
    angle, velocity = integrate(angle, velocity, torque, STEP_SECONDS)
    if abs(angle) > 1.05:
        return Transition("joint_limit", angle, velocity, -4.0, True)
    if abs(angle) <= 0.075 and abs(velocity) <= 0.22:
        return Transition("goal", angle, velocity, 2.5 - 0.03 * torque**2, True)
    q = min(range(len(ANGLES_RAD)), key=lambda index: abs(ANGLES_RAD[index] - angle))
    v = min(range(len(VELOCITIES_RAD_S)), key=lambda index: abs(VELOCITIES_RAD_S[index] - velocity))
    reward = -0.04 - angle**2 - 0.18 * velocity**2 - 0.03 * torque**2
    return Transition(f"q{q:02d}_v{v:02d}", angle, velocity, reward, False)


class RobotJointEnv:
    """Small discrete environment matching robot_rl_environment.csv."""

    actions = tuple(ACTIONS_NM)

    def __init__(self, seed=20261214):
        self._random = Random(seed)
        self.state = None
        self.steps = 0
        self.done = True

    def reset(self, *, seed=None, state=None):
        """Return the starting state ID and its physical coordinates."""
        if seed is not None:
            self._random.seed(seed)
        initial_state = state if state is not None else self._random.choice(tuple(STATES))
        angle, velocity = STATES[initial_state]
        self.state = initial_state
        self.steps = 0
        self.done = False
        return initial_state, {"angle_rad": angle, "velocity_rad_s": velocity}

    def step(self, action):
        """Return next state, reward, termination flag, time limit flag, and coordinates."""
        if self.done:
            raise RuntimeError("Reset the environment before taking another action.")
        result = transition(self.state, action)
        self.state = result.next_state
        self.steps += 1
        truncated = self.steps >= EPISODE_LIMIT and not result.terminated
        self.done = result.terminated or truncated
        return self.state, result.reward, result.terminated, truncated, {
            "integrated_angle_rad": result.angle_rad,
            "integrated_velocity_rad_s": result.velocity_rad_s,
        }
