"""Cross-check SLATS's published orbit-keeping results against historical TLEs."""

import argparse
import hashlib
import json
from bisect import bisect_left
from datetime import datetime, timedelta, timezone
from math import atan2, degrees
from pathlib import Path
from statistics import median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.optimize import brentq
from sgp4.api import jday
from sgp4.conveniences import sat_epoch_datetime
from sgp4.propagation import gstime

from run import load_slats_archive, mean_orbit_altitude_km, write_csv


# Use calendar windows tied to JAXA's records, with no selection by TLE altitude.
# The last start is inferred from the reported duration and the exact end time.
HEIGHT_WINDOWS = (
    (271.5, "2019-04-03T00:00:00+00:00", "2019-05-10T00:00:00+00:00"),
    (216.8, "2019-07-22T00:00:00+00:00", "2019-08-29T00:00:00+00:00"),
    (181.1, "2019-09-15T00:00:00+09:00", "2019-09-16T00:00:00+09:00"),
    (167.4, "2019-09-23T09:42:00+09:00", "2019-09-30T09:42:00+09:00"),
)

# Midpoints of JAXA's preannounced Tokyo observation windows, in JST.
TOKYO_WINDOWS = (
    "2019-07-22T05:27", "2019-07-27T05:33", "2019-08-01T05:38", "2019-08-06T05:44",
    "2019-08-11T05:49", "2019-08-16T05:55", "2019-08-21T06:00", "2019-08-26T06:06",
)
JAXA_LATE_LONGITUDE_BAND_DEG = 0.0025


def compare_altitudes(epochs, heights):
    summaries = []
    rows = []
    for target, start, stop in HEIGHT_WINDOWS:
        start, stop = datetime.fromisoformat(start), datetime.fromisoformat(stop)
        left = bisect_left(epochs, start)
        right = bisect_left(epochs, stop)
        selected = heights[left:right]
        if not selected:
            raise ValueError(f"No TLEs in window starting {start}")
        center = median(selected)
        summaries.append({
            "published_altitude_km": target,
            "window_utc": [bound.astimezone(timezone.utc).isoformat() for bound in (start, stop)],
            "tle_epochs": len(selected),
            "tle_median_km": center,
            "tle_min_max_km": [min(selected), max(selected)],
            "tle_median_minus_published_m": 1000 * (center - target),
        })
        rows.extend(
            (epoch.isoformat(), target, height, 1000 * (height - target))
            for epoch, height in zip(epochs[left:right], selected, strict=True)
        )
    return summaries, rows


def descending_node(model, anchor_utc):
    jd, fraction = jday(
        anchor_utc.year, anchor_utc.month, anchor_utc.day, anchor_utc.hour, anchor_utc.minute, anchor_utc.second,
    )

    def position(seconds):
        error, xyz, _ = model.sgp4(jd, fraction + seconds / 86400)
        if error:
            raise ValueError(f"SGP4 error {error} on {anchor_utc}")
        return xyz

    left, z_left = 0, position(0)[2]
    for right in range(300, 6001, 300):
        z_right = position(right)[2]
        if z_left >= 0 > z_right:
            time_s = brentq(lambda seconds: position(seconds)[2], left, right)
            x, y, _ = position(time_s)
            # GMST with UTC approximating UT1 gives a pseudo-Earth-fixed longitude.
            longitude = degrees(atan2(y, x) - gstime(jd + fraction + time_s / 86400))
            return anchor_utc + timedelta(seconds=time_s), (longitude + 180) % 360 - 180
        left, z_left = right, z_right
    raise ValueError(f"No descending node within 100 minutes of {anchor_utc}")


def compare_nodes(models, epochs):
    comparisons = []
    for stamp in TOKYO_WINDOWS:
        anchor_jst = datetime.fromisoformat(stamp + "+09:00")
        anchor_utc = anchor_jst.astimezone(timezone.utc)
        split = bisect_left(epochs, anchor_utc)
        if not 0 < split < len(epochs):
            raise ValueError(f"No bracketing TLEs around {anchor_jst}")
        row = {"tokyo_window_midpoint_jst": anchor_jst.isoformat()}
        crossings = []
        for label, index in (("earlier", split - 1), ("later", split)):
            crossing, longitude = descending_node(models[index], anchor_utc)
            crossings.append(crossing)
            row[label] = {
                "tle_epoch_utc": epochs[index].isoformat(),
                "crossing_utc": crossing.isoformat(),
                "longitude_deg": longitude,
            }
        if abs((crossings[1] - crossings[0]).total_seconds()) > 60:
            raise ValueError(f"Bracketing TLEs disagree on the node after {anchor_jst}")
        lon_diff = row["later"]["longitude_deg"] - row["earlier"]["longitude_deg"]
        row["absolute_between_tles_deg"] = abs((lon_diff + 180) % 360 - 180)
        comparisons.append(row)
    return comparisons


def plot_altitudes(output, epochs, heights, summaries):
    figure = Figure(figsize=(10.2, 5.1), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.scatter(epochs, heights, s=9, color="#25496b", label="SGP4 mean altitude from TLEs")
    for index, summary in enumerate(summaries):
        start, stop = map(datetime.fromisoformat, summary["window_utc"])
        altitude = summary["published_altitude_km"]
        label = "JAXA reported altitude in comparison window" if index == 0 else None
        axis.hlines(altitude, start, stop, color="#b44915", lw=2.1, label=label)
        label_offset = (13, 8) if stop - start == timedelta(days=1) else (0, 8)
        axis.annotate(
            f"{altitude:.1f}", (start + (stop - start) / 2, altitude), xytext=label_offset,
            textcoords="offset points", color="#8f3411", ha="center",
        )
    for index, target in enumerate((250, 240, 230)):
        label = "Other reported altitudes" if index == 0 else None
        axis.axhline(target, color="#687c8c", alpha=0.6, ls=":", lw=1, label=label)
    axis.set(
        title="SLATS altitude-keeping comparison, 2019", xlabel="Date (UTC)", ylabel="Mean orbital altitude (km)",
        xlim=(datetime(2019, 3, 27, tzinfo=timezone.utc), datetime(2019, 10, 4, tzinfo=timezone.utc)), ylim=(125, 285),
    )
    axis.grid(axis="x", alpha=0.22)
    axis.legend(frameon=False)
    figure.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    _, models = load_slats_archive(args.input)
    epochs = [sat_epoch_datetime(model) for model in models]
    heights = [mean_orbit_altitude_km(model) for model in models]
    summaries, filtered_rows = compare_altitudes(epochs, heights)
    nodes = compare_nodes(models, epochs)
    earlier_longitudes = [row["earlier"]["longitude_deg"] for row in nodes]
    late_pass = nodes[-1]
    results = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "altitude_windows": summaries,
        "five_day_repeat": {
            "nodes": nodes,
            "earlier_tle_longitude_span_deg": max(earlier_longitudes) - min(earlier_longitudes),
            "jaxa_late_longitude_band_deg": JAXA_LATE_LONGITUDE_BAND_DEG,
            "late_pass_between_tles_deg": late_pass["absolute_between_tles_deg"],
        },
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "literature-results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    write_csv(
        output / "literature-altitudes.csv",
        ("epoch_utc", "published_altitude_km", "tle_mean_altitude_km", "tle_minus_published_m"),
        filtered_rows,
    )
    plot_altitudes(output / "literature-altitudes.png", epochs, heights, summaries)


if __name__ == "__main__":
    main()
