import bisect
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import WrenchCompensator, continuous_quaternions, rotation
from .recording import load_jsonl, write_json
from .timing import PoseInterpolator, percentile_summary, pose_at


def _unique(rows):
    return [row for _, row in sorted({int(row["t_ns"]): row for row in rows}.items())]


def _vector_at(rows, times, timestamp, key, max_gap):
    i = bisect.bisect_left(times, timestamp)
    if i < len(times) and times[i] == timestamp:
        return np.asarray(rows[i][key]), 0, 0
    if not 0 < i < len(times):
        return None
    gap = times[i] - times[i - 1]
    if gap > max_gap:
        return None
    fraction = (timestamp - times[i - 1]) / gap
    return ((1 - fraction) * np.asarray(rows[i - 1][key]) + fraction * np.asarray(rows[i][key]),
            gap, min(timestamp - times[i - 1], times[i] - timestamp))


def align_episode(episode, output=None):
    episode = Path(episode)
    metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    robot = _unique([row for row in load_jsonl(episode / "robot.jsonl")
                     if not row.get("parse_error") and not row.get("errors")
                     and not any(row.get("joint_errors", []))])
    raw_force_records = load_jsonl(episode / "hex.jsonl")
    force = _unique([row for row in raw_force_records
                    if row.get("accepted", True) and row["status"] in config["hex"]["allowed_status"]])
    controls = _unique(load_jsonl(episode / "control.jsonl"))
    if min(len(robot), len(force), len(controls)) < 2:
        raise ValueError("Episode needs >=2 valid records in each of robot, HEX and control streams")
    rate = config["dataset"]["rate_hz"]
    period = round(1e9 / rate)
    start = max(robot[0]["t_ns"], force[0]["t_ns"], controls[0]["t_ns"])
    end = min(robot[-1]["t_ns"], force[-1]["t_ns"], controls[-1]["t_ns"])
    grid = np.arange(start, end + 1, period, dtype=np.int64)
    if not len(grid):
        raise ValueError("Streams have no common time interval")
    maximum_gap = round(config["timing"]["max_interpolation_gap_ms"] * 1e6)
    force_times, control_times = [row["t_ns"] for row in force], [row["t_ns"] for row in controls]
    compensator = WrenchCompensator(config["frames"], metadata["calibration"])
    interpolated_poses, valid_poses, pose_gaps_ns, pose_nearest_ns = PoseInterpolator(robot).many(grid, maximum_gap)
    size = len(grid)
    actual, reference = np.full((size, 7), np.nan), np.full((size, 7), np.nan)
    effective_reference = np.full((size, 7), np.nan)
    wrench, raw_wrench, command = [np.full((size, 6), np.nan) for _ in range(3)]
    valid = np.zeros(size, dtype=bool)
    active = np.zeros(size, dtype=bool)
    segment = np.zeros(size, dtype=np.int64)
    phase = np.full(size, "unknown", dtype="U24")
    pose_nearest, force_nearest, pose_gap, force_gap = [np.full(size, np.nan) for _ in range(4)]
    limited = np.ones(size, dtype=bool)
    for i, timestamp in enumerate(grid):
        f = _vector_at(force, force_times, timestamp, "raw_wrench", maximum_gap)
        control_index = bisect.bisect_right(control_times, timestamp) - 1
        if not valid_poses[i] or f is None or control_index < 0:
            continue
        c = controls[control_index]
        if config["controller"].get("reference_policy") == "separate_nominal_effective_v1" and "effective_reference" not in c:
            raise ValueError("New reference policy requires effective_reference in every control record")
        if timestamp - c["t_ns"] > 2.5 * period:
            continue
        actual[i], raw_wrench[i] = interpolated_poses[i], f[0]
        reference[i] = c["reference"]
        effective_reference[i] = c.get("effective_reference", c["reference"])
        command[i] = c["velocity"]
        wrench[i] = compensator.compensate(f[0], interpolated_poses[i])
        pose_nearest[i], force_nearest[i] = pose_nearest_ns[i] / 1e6, f[2] / 1e6
        pose_gap[i], force_gap[i] = pose_gaps_ns[i] / 1e6, f[1] / 1e6
        active[i], segment[i] = bool(c["active"]), int(c["segment"])
        phase[i] = c.get("phase", "teleop")
        limited[i] = bool(c.get("flags"))
        valid[i] = (active[i] and c.get("command_ret", 0) == 0 and not c.get("fault")
                    and np.isfinite(np.r_[actual[i], reference[i], effective_reference[i], wrench[i]]).all())
        if config["dataset"]["exclude_limited"] and limited[i]:
            valid[i] = False
    # Keep quaternion signs continuous within contiguous valid pose sections.
    finite = np.isfinite(actual).all(axis=1) & np.isfinite(reference).all(axis=1) & np.isfinite(effective_reference).all(axis=1)
    indices = np.flatnonzero(finite)
    for block in np.split(indices, np.where(np.diff(indices) != 1)[0] + 1):
        if len(block):
            actual[block] = continuous_quaternions(actual[block])
            reference[block] = continuous_quaternions(reference[block])
            effective_reference[block] = continuous_quaternions(effective_reference[block])
            flip = np.sum(actual[block, 3:] * reference[block, 3:], axis=1) < 0
            reference[block[flip], 3:] *= -1
            effective_flip = np.sum(actual[block, 3:] * effective_reference[block, 3:], axis=1) < 0
            effective_reference[block[effective_flip], 3:] *= -1
    dataset_ready = (metadata["mode"] == "simulation" or
                     (config["frames"]["verified"] and config["calibration"]["verified"]
                      and config["gripper"]["fixed_state_confirmed"]))
    if not dataset_ready:
        valid[:] = False
    arrays = {"timestamp_ns": grid, "actual_pose": actual.astype(np.float32),
              "reference_pose": reference.astype(np.float32),
              "effective_reference_pose": effective_reference.astype(np.float32), "wrench": wrench.astype(np.float32),
              "raw_wrench": raw_wrench.astype(np.float32), "command_twist": command.astype(np.float32),
              "valid": valid, "active": active, "segment": segment, "phase": phase, "limited": limited,
              "robot_nearest_ms": pose_nearest, "hex_nearest_ms": force_nearest}
    target = Path(output) if output else episode / "aligned.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    cycles = np.diff([row["t_ns"] for row in controls]) / 1e6
    timing = config["timing"]
    uncertainty = [timing["robot_delay_uncertainty_ms"], timing["hex_delay_uncertainty_ms"]]
    report = {
        "episode": episode.name, "mode": metadata["mode"], "outcome": metadata.get("outcome"),
        "source_counts": {"robot": len(robot), "hex": len(force), "control": len(controls)},
        "aligned_rows": size, "valid_training_rows": int(valid.sum()), "configuration_ready": dataset_ready,
        "time_basis": "host_receive_times_minus_configured_delays",
        "reference_policy": config["controller"].get("reference_policy", "legacy_effective_reference"),
        "history_matched_control_rows": sum(c.get("time_alignment_mode") == "history_matched" for c in controls),
        "physical_capture_alignment_certified": False, "physical_time_error_bound_ms": None,
        "configured_relative_delay_uncertainty_ms": sum(uncertainty) if all(x is not None for x in uncertainty) else None,
        "online_pose_force_skew_ms": percentile_summary([c.get("pose_force_skew_ms", np.nan) for c in controls]),
        "online_latest_pose_force_skew_ms": percentile_summary([c.get("latest_pose_force_skew_ms", np.nan) for c in controls]),
        "online_robot_age_ms": percentile_summary([c.get("robot_age_ms", np.nan) for c in controls]),
        "online_hex_age_ms": percentile_summary([c.get("hex_age_ms", np.nan) for c in controls]),
        "command_call_ms": percentile_summary([(c["send_end_ns"] - c["send_start_ns"]) / 1e6
                                                  for c in controls if c.get("send_start_ns") is not None]),
        "control_period_ms": percentile_summary(cycles),
        "control_period_abs_error_ms": percentile_summary(np.abs(cycles - period / 1e6)),
        "robot_packet_interval_ms": percentile_summary(np.diff([r["rx_ns"] for r in robot]) / 1e6),
        "hex_packet_interval_ms": percentile_summary(np.diff([r["rx_ns"] for r in force]) / 1e6),
        "offline_robot_nearest_ms": percentile_summary(pose_nearest),
        "offline_hex_nearest_ms": percentile_summary(force_nearest),
        "offline_robot_bracket_ms": percentile_summary(pose_gap),
        "offline_hex_bracket_ms": percentile_summary(force_gap),
        "host_support_budget_ms": percentile_summary(pose_nearest + force_nearest),
        "conditional_position_budget_m": percentile_summary((pose_nearest + force_nearest) / 1000 * config["controller"]["speed_m_s"]),
        "hex_duplicate_total": max(row.get("duplicate_total", 0) for row in raw_force_records),
        "hex_lost_total": max(row.get("lost_total", 0) for row in raw_force_records),
        "hex_out_of_order_total": max(row.get("out_of_order_total", 0) for row in raw_force_records),
        "hex_loss_fraction_from_sequence": max(row.get("lost_total", 0) for row in raw_force_records)
            / max(1, len(force) + max(row.get("lost_total", 0) for row in raw_force_records)),
        "window_samples": config["dataset"]["window"], "rate_hz": rate,
        "window_endpoint_span_s": (config["dataset"]["window"] - 1) / rate,
        "window_coverage_s": config["dataset"]["window"] / rate,
        "notes": ["Support distances quantify resampling geometry, not sensor acquisition-time accuracy.",
                  "Position budget assumes the configured speed bound and excludes unknown physical delays.",
                  "No extrapolation across long gaps; no teacher alignment using ground-truth reference."],
    }
    write_json(target.with_suffix(".quality.json"), report)
    return target, report


def window_starts(valid, segment, length, stride):
    return [start for start in range(0, len(valid) - length + 1, stride)
            if valid[start:start + length].all() and segment[start] > 0
            and np.all(segment[start:start + length] == segment[start])]


def export_dataset(source, output, allow_simulated=False, train_only=False, seed=42):
    source, output = Path(source), Path(output)
    episodes = [source] if (source / "metadata.json").exists() else sorted(source.glob("episode_*"))
    prepared = []
    for episode in episodes:
        metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
        if not metadata.get("complete") or metadata.get("outcome") == "fault":
            continue
        if metadata["mode"] == "simulation" and not allow_simulated:
            continue
        path, report = align_episode(episode)
        with np.load(path, allow_pickle=False) as data:
            cfg = metadata["config"]["dataset"]
            starts = window_starts(data["valid"], data["segment"], cfg["window"], cfg["stride"])
        if starts:
            prepared.append((episode, path, starts, metadata))
    if not prepared:
        raise ValueError("No complete, eligible episodes with valid continuous windows")
    if len(prepared) < 3 and not train_only:
        raise ValueError("Need >=3 episodes for disjoint train/validation/test; use --train-only only for debugging")
    signatures = {json.dumps({**{k: item[3]["config"][k] for k in ("frames", "calibration", "dataset")},
                              "controller": {**item[3]["config"]["controller"],
                                             "reference_limits_enabled": item[3]["config"]["controller"].get("reference_limits_enabled", True)},
                              "velocity_high_follow": item[3]["config"].get("robot", {}).get("velocity_high_follow", True),
                              "workspace_limits_enabled": item[3]["config"].get("safety", {}).get("workspace_limits_enabled", True)}, sort_keys=True)
                  for item in prepared}
    if len(signatures) != 1:
        raise ValueError("Mixed controller/reference-limit/frame/calibration/dataset, velocity-follow or workspace-limit configurations; export separate datasets")
    calibration_ids = {json.dumps(item[3]["calibration"], sort_keys=True) for item in prepared}
    if len(calibration_ids) != 1:
        raise ValueError("Payload calibration differs across episodes")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Dataset output must be empty to preserve reproducible split and statistics")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(prepared))
    n_test = max(1, round(0.1 * len(prepared))) if not train_only else 0
    n_val = max(1, round(0.1 * len(prepared))) if not train_only else 0
    if n_test + n_val >= len(prepared):
        n_test = n_val = 1
    assignments = {}
    for rank, idx in enumerate(order):
        assignments[int(idx)] = "test" if rank < n_test else "validation" if rank < n_test + n_val else "train"
    positions, wrenches, entries = [], [], []
    for index, (episode, aligned, starts, metadata) in enumerate(prepared):
        split = assignments[index]
        destination = output / "aligned" / (episode.name + ".npz")
        destination.parent.mkdir(exist_ok=True)
        with np.load(aligned, allow_pickle=False) as loaded:
            arrays = {name: loaded[name] for name in loaded.files}
        np.savez_compressed(destination, **arrays)
        if split == "train":
            # Statistics over valid unique frames only, before window duplication.
            mask = arrays["valid"]
            positions.extend([arrays["actual_pose"][mask, :3], arrays["reference_pose"][mask, :3]])
            wrenches.append(arrays["wrench"][mask])
        entries.append({"episode": episode.name, "source": str(episode.resolve()), "split": split,
                        "aligned_file": str(destination.relative_to(output)), "window_starts": starts,
                        "mode": metadata["mode"], "outcome": metadata["outcome"]})
    p, w = np.concatenate(positions), np.concatenate(wrenches)
    stats = {"position_min": p.min(axis=0).tolist(), "position_max": p.max(axis=0).tolist(),
             "wrench_min": w.min(axis=0).tolist(), "wrench_max": w.max(axis=0).tolist(),
             "computed_from": "training episodes, unique valid frames only",
             "position_normalization": "one shared affine transform for actual and reference translation",
             "quaternion_normalization": "unit wxyz; no component-wise statistical normalization"}
    write_json(output / "stats.json", stats)
    cfg = prepared[0][3]["config"]["dataset"]
    manifest = {"schema_version": 1, "seed": seed, "window": cfg["window"], "rate_hz": cfg["rate_hz"],
                "pose_order": "x,y,z,qw,qx,qy,qz", "wrench_order": "Fx,Fy,Fz,Tx,Ty,Tz",
                "frame": "base axes, TCP point", "units": "m, quaternion, N, Nm, monotonic ns",
                "target": "reference pose for diffusion denoising; not stiffness labels",
                "workspace_limits_enabled": prepared[0][3]["config"].get("safety", {}).get("workspace_limits_enabled", True),
                "reference_limits_enabled": prepared[0][3]["config"]["controller"].get("reference_limits_enabled", True),
                "velocity_high_follow": prepared[0][3]["config"].get("robot", {}).get("velocity_high_follow", True),
                "stats_file": "stats.json", "episodes": entries,
                "split_counts": {name: sum(len(e["window_starts"]) for e in entries if e["split"] == name)
                                 for name in ("train", "validation", "test")}}
    write_json(output / "manifest.json", manifest)
    return manifest


def estimate_gravity_lag(episode, free_space=False, maximum_ms=100, step_ms=2):
    if not free_space:
        raise ValueError("This diagnostic requires an explicitly confirmed free-space, low-speed recording")
    episode = Path(episode)
    metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    poses = _unique(load_jsonl(episode / "robot.jsonl"))
    force = _unique([x for x in load_jsonl(episode / "hex.jsonl") if x.get("accepted", True) and x["status"] == 0])
    if len(poses) < 50 or len(force) < 50:
        raise ValueError("Insufficient recording length")
    compensator = WrenchCompensator(metadata["config"]["frames"], metadata["calibration"])
    force = [x for x in force if poses[0]["t_ns"] + maximum_ms * 1e6 <= x["t_ns"] <= poses[-1]["t_ns"] - maximum_ms * 1e6]
    measured = np.array([x["raw_wrench"][:3] for x in force])
    if len(measured) < 50 or np.max(np.std(measured, axis=0)) < 0.5:
        raise ValueError("Gravity direction excitation <0.5 N; relative delay is not observable")
    measured -= measured.mean(axis=0)
    interpolator = PoseInterpolator(poses)
    force_times = np.array([sample["t_ns"] for sample in force], dtype=np.int64)
    sensor_relative = rotation(compensator.tcp[3:]).inv() * rotation(compensator.sensor[3:])
    curve = []
    for delay in np.arange(-maximum_ms, maximum_ms + step_ms / 2, step_ms):
        interpolated, valid, _, _ = interpolator.many(force_times - round(delay * 1e6), 50_000_000)
        if not valid.all():
            continue
        sensor_in_base = Rotation.from_quat(interpolated[:, [4, 5, 6, 3]]) * sensor_relative
        predicted = sensor_in_base.inv().apply(compensator.gravity_base) + compensator.force_bias
        predicted -= predicted.mean(axis=0)
        error = float(np.sqrt(np.mean((predicted - measured) ** 2)))
        curve.append({"additional_hex_delay_ms": float(delay), "centered_force_rmse_N": error})
    if not curve:
        raise ValueError("Pose gaps prevent delay estimation")
    best = min(curve, key=lambda row: row["centered_force_rmse_N"])
    near = [row["additional_hex_delay_ms"] for row in curve
            if row["centered_force_rmse_N"] <= best["centered_force_rmse_N"] * 1.1 + 0.02]
    result = {"best": best, "near_minimum_band_ms": [min(near), max(near)], "samples": len(force),
              "on_search_boundary": abs(best["additional_hex_delay_ms"]) >= maximum_ms,
              "physical_sync_certified": False, "configuration_modified": False,
              "method": "centered raw gravity force vs pose-predicted gravity; common time interval",
              "band_interpretation": "heuristic score tolerance, not a statistical confidence interval",
              "curve": curve}
    write_json(episode / "relative_delay_diagnostic.json", result)
    return result
