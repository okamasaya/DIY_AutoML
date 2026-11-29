"""Compare raw scan-to-scan KITTI odometry to the published pose reference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from compare import read_kitti_poses


VOXEL_M = 0.25
DISTANCE_GATE_M = 1.2
MAX_ITERATIONS = 24


def cloud(path):
    points = np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3].astype(float)
    planar_range = np.linalg.norm(points[:, :2], axis=1)
    keep = (planar_range >= 4) & (planar_range <= 36) & (points[:, 2] >= -1.35) & (points[:, 2] <= 2.5)
    points = points[keep]
    _, selected = np.unique(np.floor(points / VOXEL_M).astype(np.int32), axis=0, return_index=True)
    return points[selected]


def align(source, target):
    """Fit current LiDAR points into the previous scan, without a reference pose."""
    if min(len(source), len(target)) < 100:
        raise ValueError("too few LiDAR points for registration")
    nearest = cKDTree(target)
    best = None
    for advance in (0.0, 0.65, 1.30):
        rotation = np.eye(3)
        displacement = np.array([advance, 0.0, 0.0])
        for _ in range(MAX_ITERATIONS):
            moved = source @ rotation.T + displacement
            distance, matches = nearest.query(moved)
            threshold = min(DISTANCE_GATE_M, np.quantile(distance, 0.70))
            inside = distance <= threshold
            if inside.sum() < 100:
                break
            first, second = moved[inside], target[matches[inside]]
            first_center, second_center = first.mean(axis=0), second.mean(axis=0)
            cross = (first - first_center).T @ (second - second_center)
            u, _, vt = np.linalg.svd(cross)
            sign = np.sign(np.linalg.det(vt.T @ u.T))
            update = vt.T @ np.diag([1, 1, sign]) @ u.T
            shift = second_center - update @ first_center
            rotation = update @ rotation
            displacement = update @ displacement + shift
            if np.linalg.norm(shift) < 0.001 and Rotation.from_matrix(update).magnitude() < 0.0005:
                break
        distance, _ = nearest.query(source @ rotation.T + displacement)
        inlier = distance <= DISTANCE_GATE_M
        if inlier.sum() < 100:
            continue
        score = float(np.mean(np.minimum(distance, DISTANCE_GATE_M)**2))
        if best is None or score < best[0]:
            best = score, rotation, displacement, float(np.mean(inlier))
    if best is None:
        raise ValueError("registration did not retain enough correspondences")
    score, rotation, displacement, within_gate = best
    return rotation, displacement, float(np.sqrt(score)), within_gate


def read_times(path):
    return np.array(path.read_text(encoding="utf-8").splitlines(), dtype="datetime64[ns]").astype(np.int64)


def relative_pose(rotation, origin, first, last):
    inverse = rotation[first].T
    return inverse @ rotation[last], inverse @ (origin[last] - origin[first])


def heading(rotation):
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def errors(rotation, movement, ref_rotation, ref_movement):
    delta = movement - ref_movement
    yaw_error = (heading(rotation) - heading(ref_rotation) + np.pi) % (2 * np.pi) - np.pi
    return {"forward_cm": float(100 * delta[0]), "lateral_cm": float(100 * delta[1]),
            "position_2d_cm": float(100 * np.linalg.norm(delta[:2])), "yaw_deg": float(np.rad2deg(yaw_error))}


def summarize(rows, mode):
    columns = ("forward_cm", "lateral_cm", "position_2d_cm", "yaw_deg")
    result = {}
    for name in columns:
        sample = np.array([row[mode][name] for row in rows])
        result[name] = {"mean": float(sample.mean()), "rmse": float(np.sqrt(np.mean(sample**2))),
                        "p95_absolute_empirical": float(np.quantile(np.abs(sample), 0.95))}
    return result


def read_manifest(raw):
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((raw / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"KITTI input checksum mismatch for {name}")

    return manifest


def scan_reference(raw, indices, pose, odometry_seconds, camera_from_lidar):
    camera_ns = read_times(raw / "camera-times.txt")
    start_ns, end_ns = read_times(raw / "lidar-start.txt"), read_times(raw / "lidar-end.txt")
    if len(camera_ns) < len(pose) or len(start_ns) != len(camera_ns) or len(end_ns) != len(camera_ns):
        raise ValueError("KITTI raw timestamps do not cover the odometry sequence")
    # The KITTI devkit maps the sequences used here (02, 04–07, 09, 10) to raw ranges starting at frame 0.
    camera_ns, start_ns, end_ns = (values[:len(pose)] for values in (camera_ns, start_ns, end_ns))
    camera_seconds = (camera_ns - camera_ns[0]) * 1e-9
    if np.max(np.abs(camera_seconds - odometry_seconds)) > 0.001:
        raise ValueError("raw and odometry camera clocks disagree by more than one millisecond")
    lidar_seconds = ((start_ns - camera_ns[0]) + (end_ns - camera_ns[0])) * 0.5e-9
    if np.any(lidar_seconds[indices] < camera_seconds[0]) or np.any(lidar_seconds[indices] > camera_seconds[-1]):
        raise ValueError("LiDAR timing would require extrapolating the reference poses")

    camera_rot = Rotation.from_matrix(pose[:, :, :3])
    lidar_rot = camera_rot * Rotation.from_matrix(camera_from_lidar[:, :3])
    lidar_position = pose[:, :, 3] + camera_rot.apply(camera_from_lidar[:, 3])
    matched_rotation = Slerp(camera_seconds, lidar_rot)(lidar_seconds[indices]).as_matrix()
    matched_origin = np.column_stack([np.interp(lidar_seconds[indices], camera_seconds, coordinate)
                                      for coordinate in lidar_position.T])
    return (matched_rotation, matched_origin), (lidar_rot.as_matrix(), lidar_position), lidar_seconds[indices], (
        lidar_seconds - camera_seconds
    )[indices]


def compare(raw, pose, odometry_seconds, camera_from_lidar):
    manifest = read_manifest(raw)
    frames = np.array(manifest["left_frames"])
    indices = np.column_stack((frames, frames + 1)).ravel()
    timed_pose, camera_pose, _, timing_delta = scan_reference(raw, indices, pose, odometry_seconds, camera_from_lidar)
    estimates = [align(cloud(raw / f"{first + 1:010d}.bin"), cloud(raw / f"{first:010d}.bin")) for first in frames]
    rows = []
    for index, (first, estimate) in enumerate(zip(frames, estimates)):
        rotation, translation, nearest_rms, within_gate = estimate
        timed = relative_pose(*timed_pose, 2 * index, 2 * index + 1)
        same_frame = relative_pose(*camera_pose, first, first + 1)
        rows.append({"frames": [int(first), int(first + 1)], "registration_clipped_rms_m": nearest_rms,
                     "registration_inlier_fraction": within_gate,
                     "scan_center_errors": errors(rotation, translation, *timed),
                     "same_frame_camera_clock_errors": errors(rotation, translation, *same_frame)})
    return {"sequence": "07", "raw_input": manifest, "scan_pairs": len(rows),
            "scan_center_minus_camera_clock_ms": np.quantile(1000 * timing_delta, [0, 0.5, 1]).tolist(),
            "scan_center": summarize(rows, "scan_center_errors"),
            "camera_clock": summarize(rows, "same_frame_camera_clock_errors"), "pairs": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--kitti-poses", type=Path, required=True)
    parser.add_argument("--kitti-calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.raw, *read_kitti_poses(args.kitti_poses, args.kitti_calibration))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
