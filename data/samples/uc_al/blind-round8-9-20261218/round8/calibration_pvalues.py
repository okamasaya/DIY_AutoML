"""Post-opening diagnostic using only the round 8 public calibration observations."""
import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

SENSORS = ("i_a_A", "i_b_A", "v_a_V", "v_b_V")
PUBLIC = Path(__file__).resolve().parents[1] / "public"

def read(name):
    with (PUBLIC / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

correlation = np.array([[float(row[sensor]) for sensor in SENSORS]
                        for row in read("sensor_correlation.csv")])
counts = defaultdict(lambda: [0, 0])
for row in read("calibration_observations.csv"):
    indices = [index for index, sensor in enumerate(SENSORS) if row[sensor].strip()]
    design = np.array([[1.0, 0.0] if index < 2 else [0.0, 1.0] for index in indices])
    observations = np.array([float(row[SENSORS[index]]) for index in indices])
    sd = np.array([float(row["sd_" + SENSORS[index]]) for index in indices])
    covariance = sd[:, None] * correlation[np.ix_(indices, indices)] * sd[None, :]
    weighted = np.linalg.solve(covariance, design)
    state_covariance = np.linalg.solve(design.T @ weighted, np.eye(2))
    state = state_covariance @ weighted.T @ observations
    resistance, temperature = float(row["r_nominal_ohm"]), float(row["temperature_C"])
    direction = np.array([-resistance, 1.0])
    p_value = math.erfc(abs(float(direction @ state)) /
                        math.sqrt(2 * float(direction @ state_covariance @ direction)))
    cell = ("L" if resistance <= 10 else "H") + ("1" if temperature < 45 else "2" if temperature < 70 else "3")
    for key in (cell, "all"):
        counts[key][0] += 1
        counts[key][1] += int(p_value < .05)
for key, (count, below) in sorted(counts.items()):
    print(key, count, below, f"{below / count:.2%}")
