"""Check archived SLATS TLEs and an ESA Swarm-A precise orbit file."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta
from math import atan2, cos, hypot, sin, sqrt
from pathlib import Path
from zipfile import ZipFile

from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime
from sgp4.io import verify_checksum


EARTH_RADIUS_KM = 6378.137
EARTH_FLATTENING = 1 / 298.257223563
SWARM_FILE = "SW_OPER_SP3ACOM_2__20220101T235942_20220102T235942_0201.ZIP"
SLATS_FILE = "slats-2018-2019.json"


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def load_slats_archive(path):
    archive = json.loads(path.read_bytes())
    rows = archive["data"]
    if archive["count"] != len(rows):
        raise ValueError("Incomplete SatChecker response")
    models = {}
    for row in rows:
        first, second = row["tle_line1"], row["tle_line2"]
        verify_checksum(first, second)
        # The element set counter and checksums can differ between copies.
        elements = first[:64], second[:68]
        epoch_id = first[18:32]
        if epoch_id in models:
            if models[epoch_id][0] != elements:
                raise ValueError(f"Multiple orbital fits at SLATS epoch {epoch_id}")
            continue
        model = Satrec.twoline2rv(first, second)
        if model.satnum != 43066:
            raise ValueError("Expected the SLATS satellite")
        models[epoch_id] = elements, model

    ordered = [model for _, model in sorted(models.values(), key=lambda item: (item[1].jdsatepoch, item[1].jdsatepochF))]
    return len(rows), ordered


def mean_orbit_altitude_km(model):
    return model.a * model.radiusearthkm - EARTH_RADIUS_KM


def read_slats(path, output):
    archive_records, ordered = load_slats_archive(path)
    history = [
        (sat_epoch_datetime(model).isoformat(), mean_orbit_altitude_km(model))
        for model in ordered
    ]
    write_csv(output / "slats-mean-altitude.csv", ("epoch_utc", "sgp4_mean_orbit_altitude_km"), history)
    index = next(i for i, (epoch, _) in enumerate(history) if epoch.startswith("2019-08-20"))
    seed = ordered[index]
    epoch = sat_epoch_datetime(seed)
    sample = []
    for minute in range(91):
        status, position, velocity = seed.sgp4(seed.jdsatepoch, seed.jdsatepochF + minute / 1440)
        if status:
            raise ValueError(f"SGP4 error {status} at minute {minute}")
        sample.append(((epoch + timedelta(minutes=minute)).isoformat(), *position, *velocity))
    write_csv(
        output / "slats-sgp4-sample.csv",
        ("epoch_utc", "teme_x_km", "teme_y_km", "teme_z_km", "teme_vx_km_s", "teme_vy_km_s", "teme_vz_km_s"),
        sample,
    )
    examples = {}
    for day in ("2018-04-01", "2019-04-25", "2019-08-20", "2019-09-29"):
        _, examples[day] = next(row for row in history if row[0].startswith(day))
    return {
        "norad_id": 43066,
        "archive_records": archive_records,
        "unique_tle_epochs": len(history),
        "interval_utc": [history[0][0], history[-1][0]],
        "mean_altitude_examples_km": examples,
        "sgp4_sample": {"start_utc": sample[0][0], "frame": "TEME", "step_s": 60, "points": len(sample)},
    }


def geodetic_height_km(x, y, z):
    semimajor = EARTH_RADIUS_KM
    semiminor = semimajor * (1 - EARTH_FLATTENING)
    e_squared = EARTH_FLATTENING * (2 - EARTH_FLATTENING)
    second_e_squared = e_squared / (1 - e_squared)
    horizontal = hypot(x, y)
    theta = atan2(semimajor * z, semiminor * horizontal)
    latitude = atan2(
        z + second_e_squared * semiminor * sin(theta)**3,
        horizontal - e_squared * semimajor * cos(theta)**3,
    )
    return horizontal * cos(latitude) + z * sin(latitude) - semimajor * sqrt(1 - e_squared * sin(latitude)**2)


def read_swarm(path, output):
    with ZipFile(path) as archive:
        member, = (name for name in archive.namelist() if name.endswith(".sp3"))
        lines = archive.read(member).decode("ascii").splitlines()
    frame = lines[0][46:51].strip()
    time_system = next(line for line in lines if line.startswith("%c"))[9:12]
    if not lines[0].startswith("#dV") or frame != "IGb14" or time_system != "GPS":
        raise ValueError("Unexpected Swarm SP3 frame, time scale or velocity format")

    records = []
    epoch = None
    position = None
    for line in lines:
        if line.startswith("*"):
            if epoch is not None or position is not None:
                raise ValueError("Incomplete Swarm SP3 epoch")
            year, month, day, hour, minute, second = line[1:].split()
            epoch = datetime(*map(int, (year, month, day, hour, minute))) + timedelta(seconds=float(second))
        elif line.startswith("PL47"):
            position = tuple(float(line[start:start + 14]) for start in (4, 18, 32))
        elif line.startswith("VL47"):
            if epoch is None or position is None:
                raise ValueError("Swarm SP3 velocity missing time or position")
            velocity = tuple(float(line[start:start + 14]) / 10000 for start in (4, 18, 32))
            records.append((epoch, *position, *velocity, geodetic_height_km(*position)))
            epoch = position = None
    if len(records) != 8640 or any(b[0] - a[0] != timedelta(seconds=10) for a, b in zip(records, records[1:])):
        raise ValueError("Expected a full day of consecutive 10-second Swarm-A positions")
    write_csv(
        output / "swarm-a-sp3.csv",
        (
            "epoch_gpst", "igb14_x_km", "igb14_y_km", "igb14_z_km", "igb14_vx_km_s",
            "igb14_vy_km_s", "igb14_vz_km_s", "wgs84_geodetic_height_km",
        ),
        ((epoch.isoformat(), *state) for epoch, *state in records),
    )
    heights = [row[-1] for row in records]
    return {
        "sp3_satellite_id": "L47", "member": member, "frame": frame, "time_system": time_system,
        "interval_gpst": [records[0][0].isoformat(), records[-1][0].isoformat()],
        "step_s": 10, "positions_with_velocity": len(records), "geodetic_height_km_min_max": [min(heights), max(heights)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    results = {
        "inputs_sha256": {
            name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest() for name in (SLATS_FILE, SWARM_FILE)
        },
        "slats": read_slats(args.data_dir / SLATS_FILE, output),
        "swarm_a": read_swarm(args.data_dir / SWARM_FILE, output),
    }
    (output / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
