"""Run the upstream RTKLIB GPS baseline against the GEONET daily position."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from uc_automail import physics


START = datetime(2019, 8, 27, 16, 0, 20)
END = datetime(2019, 8, 27, 16, 59, 59)
GPS_EPOCH = datetime(1980, 1, 6)
MODES = {
    "no_atmosphere": ("off", "off"),
    "ionosphere_only": ("brdc", "off"),
    "troposphere_only": ("off", "saas"),
    "both_corrections": ("brdc", "saas"),
}
CLAS_AUXILIARY = (
    "clas_grid.def", "clas_grid.blq", "igu00p01.erp", "igs14_L5copy.atx", "isb.tbl", "l2csft.tbl",
)
BASELINE_CONFIG = """pos1-posmode=single
pos1-frequency=l1
pos1-navsys=1
pos1-elmask=15
pos1-sateph=brdc
pos1-posopt5=off
out-solformat=xyz
out-timesys=gpst
out-outhead=on
out-outopt=on
"""


def reference_position(path):
    text = path.read_text(encoding="utf-8")
    metadata = [
        "ID           960627", "RINEX        0627", "SOLUTION_ID  F5.1(GPS)",
        "COORDINATE   ITRF2020", "ELLIPSOID    GRS80",
    ]
    if not all(label in text for label in metadata):
        raise ValueError("Expected the GEONET F5.1 position for Tsukuba 3")
    line, = (line.strip() for line in text.splitlines() if line.strip().startswith("2019 08 27 "))
    coordinates = np.asarray(line.split()[4:7], dtype=float)
    if coordinates.shape != (3,) or not np.isfinite(coordinates).all():
        raise ValueError("Invalid GEONET reference coordinates")
    return coordinates


def load_solutions(path):
    solutions = {}
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        if not line.strip() or line.startswith("%"):
            continue
        values = line.split()
        stamp = datetime.strptime(" ".join(values[:2]), "%Y/%m/%d %H:%M:%S.%f")
        position = np.asarray(values[2:5], dtype=float)
        status, count = map(int, values[5:7])
        if stamp in solutions or not np.isfinite(position).all():
            raise ValueError(f"Unexpected position or solution state at {stamp} in {path}")
        solutions[stamp] = (position, status, count)
    if not solutions:
        raise ValueError(f"No solutions in {path}")
    return solutions


def load_gps_sets(path):
    satellites = defaultdict(set)
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("$SAT,"):
                continue
            _, week, tow, prn, *_ = line.strip().split(",")
            if not prn.startswith("G"):
                raise ValueError(f"Non-GPS {prn} in GPS-only run")
            epoch = GPS_EPOCH + timedelta(weeks=int(week), seconds=float(tow))
            satellites[epoch].add(prn)
    return satellites


def run_mode(tool, observations, navigation, output, name, iono, tropo):
    config = output / f"{name}.conf"
    config.write_text(BASELINE_CONFIG + f"pos1-ionoopt={iono}\npos1-tropopt={tropo}\n", encoding="ascii")
    pos = output / f"{name}.pos"
    with (output / f"{name}.log").open("wb") as log:
        subprocess.run(
            [str(tool), "-k", str(config), "-e", "-t", "-y", "2", "-ti", "1",
             "-ts", "2019/08/27", "16:00:00", "-te", "2019/08/27", "16:59:59", "-o", str(pos),
             str(observations), str(navigation)],
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=40,
        )
    headers = pos.read_text(encoding="ascii", errors="replace").splitlines()
    expected = {
        "% navi sys  : GPS",
        "% pos mode  : Single",
        f"% ionos opt : {'Broadcast' if iono == 'brdc' else 'OFF'}",
        f"% tropo opt : {'Saastamoinen' if tropo == 'saas' else 'OFF'}",
    }
    if not expected.issubset(headers):
        raise ValueError(f"RTKLIB did not apply the requested options in {pos}")
    solutions = load_solutions(pos)
    satellites = load_gps_sets(pos.with_suffix(".pos.stat"))
    if any(quality != 5 or len(satellites[epoch]) != count for epoch, (_, quality, count) in solutions.items()):
        raise ValueError(f"GPS PRN list or solution type does not match single-point mode in {pos}")
    return solutions, satellites


def run_claslib(tool, config, l6, observations, navigation, output):
    aux = [observations.parent / name for name in CLAS_AUXILIARY]
    if not all(path.is_file() for path in aux):
        raise ValueError(f"Expected CLASLIB auxiliary files next to {observations}")
    settings = config.read_text(encoding="ascii")
    settings = settings.replace("..\\..\\data\\", str(observations.parent) + "\\")
    for key, value in (
        ("out-solformat", "xyz"), ("out-timeform", "hms"), ("out-timesys", "gpst"), ("out-outstat", "off"),
    ):
        settings, replaced = re.subn(rf"^{key}\s*=.*$", f"{key}={value}", settings, flags=re.MULTILINE)
        if replaced != 1:
            raise ValueError(f"Expected one {key} setting in {config}")
    local = output / "claslib-static.conf"
    local.write_text(settings, encoding="ascii")
    position = output / "claslib.pos"
    with (output / "claslib.log").open("wb") as log:
        subprocess.run(
            [str(tool), "-k", str(local), "-ti", "1", "-ts", "2019/08/27", "16:00:00",
             "-te", "2019/08/27", "16:59:59", "-o", str(position), str(observations),
             str(navigation), str(l6)],
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=75,
        )
    headers = position.read_text(encoding="ascii", errors="replace").splitlines()
    if "% pos mode  : ppp-rtk" not in headers or not any("x-ecef(m)" in line for line in headers[:30]):
        raise ValueError("Expected CLASLIB PPP-RTK results in ECEF")
    return load_solutions(position), (tool, config, l6, *aux)


def metrics(enu):
    up = enu[:, 2]
    return {
        "up_bias_m": float(up.mean()),
        "up_rmse_m": float(np.sqrt(np.mean(up**2))),
        "up_absolute_p95_m": float(np.quantile(np.abs(up), 0.95)),
        "up_standard_deviation_m": float(up.std()),
        "horizontal_rmse_m": float(np.sqrt(np.mean(np.sum(enu[:, :2]**2, axis=1)))),
    }


def satellite_changes(times, satellites, errors):
    changes = []
    for index, (before, after) in enumerate(zip(times, times[1:]), start=1):
        previous, current = satellites[before], satellites[after]
        if previous == current or after - before != timedelta(seconds=1):
            continue
        change = {
            "epoch_gpst": after.isoformat(),
            "added": sorted(current - previous),
            "removed": sorted(previous - current),
        }
        if (
            index >= 30 and index + 30 <= len(times)
            and times[index + 29] - times[index - 30] == timedelta(seconds=59)
        ):
            change["median_up_30s_before_after_m"] = {
                name: [
                    float(np.median(enu[index - 30:index, 2])), float(np.median(enu[index:index + 30, 2])),
                ]
                for name, enu in errors.items()
            }
        changes.append(change)
    return changes


def plot_up(output, times, errors, clas_rows, changes):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    plot = Figure(figsize=(9.5, 6.8 if clas_rows else 5.0), layout="constrained")
    FigureCanvasAgg(plot)
    if clas_rows:
        axis, carrier_axis = plot.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    else:
        axis = plot.subplots()
    x = [(t - START).total_seconds() / 60 for t in times]
    labels = {
        "no_atmosphere": "Neither correction",
        "ionosphere_only": "Ionosphere only",
        "troposphere_only": "Troposphere only",
        "both_corrections": "Both corrections",
    }
    for name, color in zip(MODES, ("#64748b", "#a16207", "#7c3aed", "#007b83"), strict=True):
        axis.plot(x, errors[name][:, 2], color=color, lw=1, label=labels[name])
    axis.axhline(0, lw=0.8, color="#333333")
    for change in changes:
        minute = (datetime.fromisoformat(change["epoch_gpst"]) - START).total_seconds() / 60
        axis.axvline(minute, lw=0.8, ls=":", color="#263744")
    axis.set(ylabel="Up error (m)", title="RTKLIB · GPS code")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, loc="upper left")
    time_axis = axis
    if clas_rows:
        minutes = np.array([(stamp - START).total_seconds() / 60 for stamp, _, _ in clas_rows])
        status = np.array([quality for _, quality, _ in clas_rows])
        heights_cm = np.array([enu[2] * 100 for _, _, enu in clas_rows])
        fixed = status == 1
        carrier_axis.plot(minutes[fixed], heights_cm[fixed], color="#007b83", lw=1, label="FIX")
        carrier_axis.scatter(minutes[~fixed], heights_cm[~fixed], color="#a16207", s=12, label="Other solutions")
        carrier_axis.axhline(0, lw=0.8, color="#333333")
        carrier_axis.set(ylabel="Up error (cm)", title="CLASLIB · PPP-RTK")
        carrier_axis.grid(alpha=0.2)
        carrier_axis.legend(frameon=False, loc="best")
        time_axis = carrier_axis
    time_axis.set_xlabel("Minutes since 16:00:20 GPST")
    plot.suptitle("Tsukuba 3 · errors relative to GEONET · 27 Aug 2019")
    plot.savefig(output, dpi=150)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rtklib", "observations", "navigation", "reference", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    for name in ("claslib", "clas-config", "l6"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    clas_options = (args.claslib, args.clas_config, args.l6)
    if any(clas_options) and not all(clas_options):
        parser.error("--claslib, --clas-config and --l6 are required together")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    reference = reference_position(args.reference)
    origin = physics.ecef_to_geodetic(reference, ellipsoid=physics.GRS80)
    rotation = physics.ecef_to_enu_rotation(origin)
    runs = {
        name: run_mode(args.rtklib, args.observations, args.navigation, output, name, *options)
        for name, options in MODES.items()
    }
    common = set.intersection(*(set(solutions) for solutions, _ in runs.values()))
    sat_sets = [gps_sets for _, gps_sets in runs.values()]
    matched = sorted(epoch for epoch in common if all(s[epoch] == sat_sets[0][epoch] for s in sat_sets[1:]))
    if not matched:
        raise ValueError("No epochs with the same GPS satellite set across all configurations")
    errors = {
        name: (np.asarray([solutions[t][0] for t in matched]) - reference) @ rotation.T
        for name, (solutions, _) in runs.items()
    }
    changes = satellite_changes(matched, sat_sets[0], errors)
    summary = {
        "input_sha256": {
            path.name: digest(path) for path in (args.rtklib, args.observations, args.navigation, args.reference)
        },
        "geonet_reference": {"station": "960627", "frame": "ITRF2020", "ecef_m": reference.tolist()},
        "expected_gpst_epochs": int((END - START).total_seconds()) + 1,
        "common_epochs": len(common),
        "same_satellites_common_epochs": len(matched),
        "gps_satellite_set_changes": changes,
        "modes": {
            name: {"solution_count": len(runs[name][0]), **metrics(enu)} for name, enu in errors.items()
        },
    }
    clas_rows = []
    if args.claslib:
        solutions, sources = run_claslib(*clas_options, args.observations, args.navigation, output)
        stamps = sorted(set(matched) & solutions.keys())
        clas_rows = [(t, solutions[t][1], (solutions[t][0] - reference) @ rotation.T) for t in stamps]
        fixed = [t for t, quality, _ in clas_rows if quality == 1]
        if not fixed:
            raise ValueError("Expected FIX solutions in the CLASLIB sample")
        code_at_fix = np.asarray([(runs["both_corrections"][0][t][0] - reference) @ rotation.T for t in fixed])
        summary["claslib"] = {
            "input_sha256": {path.name: digest(path) for path in sources},
            "solution_count": len(solutions),
            "epochs_with_both_code_and_clas": len(stamps),
            "fix_epochs": len(fixed),
            "first_fix_elapsed_s": (fixed[0] - START).total_seconds(),
            "all_common_epochs": metrics(np.array([enu for _, _, enu in clas_rows])),
            "fix_epochs_only": metrics(np.array([enu for _, quality, enu in clas_rows if quality == 1])),
            "corrected_code_on_same_fix_epochs": metrics(code_at_fix),
        }
    (output / "rtklib-results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    with (output / "rtklib-enu-errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["epoch_gpst", "mode", "quality", "gps_prns", "east_error_m", "north_error_m", "up_error_m"])
        for name, enu in errors.items():
            for epoch, residual in zip(matched, enu, strict=True):
                writer.writerow([epoch.isoformat(), name, 5, " ".join(sorted(runs[name][1][epoch])), *residual])
        for epoch, quality, residual in clas_rows:
            writer.writerow([epoch.isoformat(), "claslib_ppp_rtk", quality, "", *residual])
    plot_up(output / "rtklib-up.png", matched, errors, clas_rows, changes)


if __name__ == "__main__":
    main()
