"""Read GPS L1 code and LNAV parameters from the RINEX 3 experiment files."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np


GPS_EPOCH = datetime(1980, 1, 6)
WEEK_SECONDS = 604800


def gps_week_time(epoch):
    weeks, seconds = divmod((epoch - GPS_EPOCH).total_seconds(), WEEK_SECONDS)
    return int(weeks), seconds


@dataclass(frozen=True)
class GpsEphemeris:
    toc: datetime
    toe_s: float
    week: int
    clock: tuple[float, float, float]
    sqrt_a: float
    eccentricity: float
    mean_anomaly_rad: float
    mean_motion_correction_rad_s: float
    inclination_rad: float
    inclination_rate_rad_s: float
    ascending_node_rad: float
    ascending_node_rate_rad_s: float
    perigee_argument_rad: float
    latitude_harmonics_rad: tuple[float, float]
    radius_harmonics_m: tuple[float, float]
    inclination_harmonics_rad: tuple[float, float]
    tgd_s: float
    sv_accuracy_m: float
    healthy: bool

    @property
    def toe(self):
        return GPS_EPOCH + timedelta(weeks=self.week, seconds=self.toe_s)


def _header(stream, expected_type, versions=("3.",)):
    first = next(stream, "")
    if not first[:9].strip().startswith(versions) or first[20:21] != expected_type:
        raise ValueError(f"Unexpected RINEX version or file type (expected {expected_type})")
    for line in stream:
        if line[60:].strip() == "END OF HEADER":
            return
        yield line
    raise ValueError("Incomplete RINEX header")


def _number(text):
    return float(text.replace("D", "E").replace("d", "e"))


def _epoch(fields):
    return datetime(*map(int, fields[:5])) + timedelta(seconds=float(fields[5]))


def read_observations(path):
    epochs = {}
    position = None
    gps_codes = []
    observation_system = ""
    with path.open(encoding="ascii") as stream:
        for line in _header(stream, "O"):
            kind = line[60:].strip()
            if kind == "APPROX POSITION XYZ":
                position = np.asarray(line[:60].split(), dtype=float)
            elif kind == "SYS / # / OBS TYPES":
                observation_system = line[0].strip() or observation_system
                if observation_system == "G":
                    gps_codes.extend(line[7:60].split())
            elif kind == "TIME OF FIRST OBS" and line[48:51] != "GPS":
                raise ValueError("The GPS replay expects timestamps in GPST")
        if position is None or position.shape != (3,) or not np.isfinite(position).all() or "C1C" not in gps_codes:
            raise ValueError("Expected a finite approximate position and GPS C1C observations")
        code_column = 3 + 16 * gps_codes.index("C1C")
        for line in stream:
            if not line.strip():
                continue
            if not line.startswith(">"):
                raise ValueError(f"Expected an observation epoch in {path}")
            fields = line[1:].split()
            stamp = _epoch(fields)
            flag, record_count = map(int, fields[6:8])
            ranges = {}
            for _ in range(record_count):
                record = next(stream, "")
                if not record:
                    raise ValueError(f"Incomplete observation epoch at {stamp}")
                field = record[code_column:code_column + 14].strip()
                if flag in (0, 1) and record.startswith("G") and field:
                    value = _number(field)
                    if np.isfinite(value) and value > 0:
                        ranges[record[:3]] = value
            if flag in (0, 1):
                if stamp in epochs:
                    raise ValueError(f"Duplicate observation epoch at {stamp}")
                epochs[stamp] = ranges
    return position, epochs


def _nav_fields(line, first_column, count):
    fields = [line[first_column + i * 19:first_column + (i + 1) * 19].strip() for i in range(count)]
    return tuple(_number(field) for field in fields)


def _read_ionosphere_header(stream, versions):
    coefficients = {}
    for line in _header(stream, "N", versions):
        label = line[60:].strip()
        if label == "IONOSPHERIC CORR" and line[:4] in ("GPSA", "GPSB"):
            coefficients[line[:4]] = tuple(_number(line[5 + i * 12:17 + i * 12]) for i in range(4))
        elif label in ("ION ALPHA", "ION BETA"):
            values = tuple(_number(line[2 + i * 12:14 + i * 12]) for i in range(4))
            coefficients["GPSA" if label == "ION ALPHA" else "GPSB"] = values
    if {"GPSA", "GPSB"} <= coefficients.keys():
        return coefficients["GPSA"], coefficients["GPSB"]
    return None


def read_ionosphere(path):
    """Read only the GPS ionosphere coefficients from a RINEX 2 or 3 NAV header."""
    with path.open(encoding="ascii") as stream:
        coefficients = _read_ionosphere_header(stream, ("2.", "3."))
    if coefficients is None:
        raise ValueError(f"No GPS ionosphere coefficient pair in {path}")
    return coefficients


def read_navigation(path):
    ephemerides = defaultdict(dict)
    with path.open(encoding="ascii") as stream:
        ionosphere = _read_ionosphere_header(stream, ("3.",))
        for line in stream:
            if not line.strip():
                continue
            system = line[0]
            if system not in "GRECJSI":
                raise ValueError(f"Unexpected navigation record type {system!r}")
            continuation_count = 3 if system in "RS" else 7
            record = [next(stream, "") for _ in range(continuation_count)]
            if not all(record):
                raise ValueError(f"Incomplete navigation record in {path}")
            if system != "G":
                continue
            _, crs, dn, m0 = _nav_fields(record[0], 4, 4)
            cuc, eccentricity, cus, sqrt_a = _nav_fields(record[1], 4, 4)
            toe_s, cic, node, cis = _nav_fields(record[2], 4, 4)
            inclination, crc, perigee, node_rate = _nav_fields(record[3], 4, 4)
            inclination_rate, _, week = _nav_fields(record[4], 4, 3)
            accuracy, health, tgd = _nav_fields(record[5], 4, 3)
            toc = _epoch(line[3:23].split())
            if sqrt_a <= 0 or not 0 <= eccentricity < 1 or not 0 <= toe_s < WEEK_SECONDS:
                raise ValueError(f"Invalid GPS orbit parameters at {toc}")
            ephemeris = GpsEphemeris(
                toc=toc, toe_s=toe_s, week=int(week), clock=_nav_fields(line, 23, 3),
                sqrt_a=sqrt_a, eccentricity=eccentricity, mean_anomaly_rad=m0, mean_motion_correction_rad_s=dn,
                inclination_rad=inclination, inclination_rate_rad_s=inclination_rate,
                ascending_node_rad=node, ascending_node_rate_rad_s=node_rate, perigee_argument_rad=perigee,
                latitude_harmonics_rad=(cuc, cus), radius_harmonics_m=(crc, crs),
                inclination_harmonics_rad=(cic, cis), tgd_s=tgd, sv_accuracy_m=accuracy, healthy=health == 0,
            )
            ephemerides[line[:3]][ephemeris.toe] = ephemeris
    tables = {prn: (sorted(entries), entries) for prn, entries in ephemerides.items()}
    return tables, ionosphere


def select_ephemeris(table, epoch):
    if table is None:
        return None
    times, entries = table
    index = bisect_left(times, epoch)
    nearby = times[max(0, index - 1):min(len(times), index + 1)]
    toe = min(reversed(nearby), key=lambda t: abs(t - epoch))
    selected = entries[toe]
    if abs((toe - epoch).total_seconds()) > 7201 or not selected.healthy:
        return None
    return selected
