"""Offline fitting only. These functions never connect to or move hardware."""
import csv
import bisect
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import WrenchCompensator, pose_error, quaternion, rotation
from .recording import load_jsonl, write_json
from .timing import PoseInterpolator


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fit_legacy_calibration(csv_path, deduplicate=False, excluded=()):
    """Reproduce the old static-pose regression, with explicit frame assumptions."""
    path = Path(csv_path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups, seen = {}, set()
    duplicates = 0
    for row in rows:
        segment = int(row["segment"])
        sequence = row.get("seq_sensor", row.get("seq"))
        if sequence is None:
            raise ValueError("Calibration CSV needs seq_sensor (or seq) for duplicate accounting")
        key = (segment, int(sequence))
        if key in seen:
            duplicates += 1
            if deduplicate:
                continue
        seen.add(key)
        if segment not in excluded:
            groups.setdefault(segment, []).append(row)
    poses, forces, torques = [], [], []
    for group in groups.values():
        if len(group) < 30:
            continue
        angles = np.array([[float(row[k]) for k in ("rx", "ry", "rz")] for row in group])
        rotations = Rotation.from_euler("xyz", angles)
        # Geometric mean avoids Euler wrap artifacts; these legacy data do not cross a wrap.
        poses.append(rotations.mean().as_matrix())
        forces.append(np.mean([[float(row[k]) for k in ("Fx", "Fy", "Fz")] for row in group], axis=0))
        torques.append(np.mean([[float(row[k]) for k in ("Tx", "Ty", "Tz")] for row in group], axis=0))
    if len(poses) < 6:
        raise ValueError("Need at least six stable, diverse static segments")
    a = np.vstack([np.c_[r.T, np.eye(3)] for r in poses])
    if np.linalg.matrix_rank(a) < 6:
        raise ValueError("Force calibration is rank deficient")
    force_data = np.concatenate(forces)
    params = np.linalg.lstsq(a, force_data, rcond=None)[0]
    gravity, bias = params[:3], params[3:]
    torque_a = np.vstack([np.c_[-skew(r.T @ gravity), np.eye(3)] for r in poses])
    if np.linalg.matrix_rank(torque_a) < 6:
        raise ValueError("Torque calibration is rank deficient")
    torque_data = np.concatenate(torques)
    torque_params = np.linalg.lstsq(torque_a, torque_data, rcond=None)[0]
    residual_f = a @ params - force_data
    residual_t = torque_a @ torque_params - torque_data
    return {
        "G_w": gravity.tolist(), "B": bias.tolist(), "r": torque_params[:3].tolist(),
        "T_bias": torque_params[3:].tolist(), "n_segments": len(poses),
        "rms_F": float(np.sqrt(np.mean(residual_f ** 2))),
        "rms_T": float(np.sqrt(np.mean(residual_t ** 2))),
        "cond_A": float(np.linalg.cond(a)), "cond_torque": float(np.linalg.cond(torque_a)),
        "max_abs_residual_F": float(np.max(np.abs(residual_f))),
        "max_abs_residual_T": float(np.max(np.abs(residual_t))),
        "equivalent_payload_mass_kg": float(np.linalg.norm(gravity) / 9.80665),
        "source_file": str(path.resolve()), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_rows": len(rows), "duplicate_segment_seq_rows": duplicates,
        "deduplicated": deduplicate, "excluded_segments": list(excluded),
        "pose_averaging": "SO3 geometric mean",
        "frame_assumption": "Stored extrinsic XYZ RPY must rotate sensor axes into base axes.",
        "payload_state": "unverified static payload; retain source acquisition and actual gripping configuration",
        "verified_for_current_payload": False,
        "residual_interpretation": "In-sample static fit RMS, not an online contact-force error bound.",
    }


def export_static_calibration(episode, output, free_space=False, rotation_verified=False):
    """Produce regression CSV from operator-marked quiet poses; no automatic motion."""
    if not free_space or not rotation_verified:
        raise ValueError("Confirm contact-free acquisition and verified sensor/tool rotation before exporting calibration")
    episode = Path(episode)
    metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    robot = [row for row in load_jsonl(episode / "robot.jsonl") if not row.get("errors") and not row.get("parse_error")]
    forces = [row for row in load_jsonl(episode / "hex.jsonl") if row.get("accepted", True) and row["status"] == 0]
    controls = load_jsonl(episode / "control.jsonl")
    if len(robot) < 2 or len(forces) < 30 or not controls:
        raise ValueError("Insufficient observation records")
    comp = WrenchCompensator(metadata["config"]["frames"], metadata["calibration"])
    force_times = np.array([row["t_ns"] for row in forces], dtype=np.int64)
    poses, valid, _, _ = PoseInterpolator(robot).many(force_times, 40_000_000)
    control_times = [row["t_ns"] for row in controls]
    control_indices = np.searchsorted(control_times, force_times, side="right") - 1
    segments, rows = {}, []
    previous = None
    for i, force in enumerate(forces):
        if not valid[i] or control_indices[i] < 0:
            previous = None
            continue
        control = controls[int(control_indices[i])]
        phase = control.get("phase", "")
        if not phase.startswith("calib_"):
            previous = None
            continue
        if phase not in segments:
            segments[phase] = {"index": len(segments), "begin_ns": int(force_times[i]), "rows": 0}
        info = segments[phase]
        if previous is None:
            previous = (force_times[i], poses[i])
            continue
        delta_time = (force_times[i] - previous[0]) / 1e9
        velocity = pose_error(poses[i], previous[1]) / delta_time if delta_time > 0 else np.full(6, np.inf)
        previous = (force_times[i], poses[i])
        if force_times[i] - info["begin_ns"] < 250_000_000 or np.linalg.norm(velocity[:3]) > 0.002 or np.linalg.norm(velocity[3:]) > 0.02:
            continue
        sensor_rpy = comp.sensor_rotation(poses[i]).as_euler("xyz")
        rows.append([info["index"], phase, (force_times[i] - force_times[0]) / 1e9,
                     force["seq"], *force["raw_wrench"], *poses[i][:3], *sensor_rpy])
        info["rows"] += 1
    good_segments = {info["index"] for info in segments.values() if info["rows"] >= 30}
    rows = [row for row in rows if row[0] in good_segments]
    if len(good_segments) < 6:
        raise ValueError("Need >=6 distinct C-marked quiet poses, each with >=30 valid samples after settling")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["segment", "label", "t", "seq_sensor", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "px", "py", "pz", "rx", "ry", "rz"])
        writer.writerows(rows)
    result = {"episode": str(episode.resolve()), "output": str(output), "rows": len(rows),
              "static_segments": len(good_segments), "orientation_frame": "sensor to base, extrinsic XYZ",
              "position_frame": "actual TCP in base; not flange positions for pivot calibration",
              "force": "raw sensor-origin wrench; no gravity or contact-zero subtraction",
              "free_space_confirmed": True, "rotation_verified_by_operator": True,
              "config": metadata["config"]}
    write_json(output.with_suffix(".metadata.json"), result)
    return result


def pivot_tcp(csv_path):
    """Tip stationary in base; input poses MUST refer to the robot flange."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = ("flange_x", "flange_y", "flange_z", "flange_qw", "flange_qx", "flange_qy", "flange_qz")
    if len(rows) < 6 or any(key not in rows[0] for key in required):
        raise ValueError("Need >=6 diverse, stationary-tip FLANGE poses with the documented columns")
    values = np.array([[float(row[key]) for key in required] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite TCP measurements")
    matrices = [rotation(row[3:]).as_matrix() for row in values]
    a = np.vstack([np.c_[r, -np.eye(3)] for r in matrices])
    if np.linalg.matrix_rank(a) < 6 or np.linalg.cond(a) > 1e4:
        raise ValueError("Insufficient rotational excitation for TCP identification")
    b = -values[:, :3].reshape(-1)
    parameters = np.linalg.lstsq(a, b, rcond=None)[0]
    residuals = (a @ parameters - b).reshape(-1, 3)
    return {"tcp_translation_in_flange_m": parameters[:3].tolist(),
            "stationary_tip_in_base_m": parameters[3:].tolist(),
            "rms_point_error_m": float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
            "max_point_error_m": float(np.max(np.linalg.norm(residuals, axis=1))),
            "condition_number": float(np.linalg.cond(a)), "poses": len(rows),
            "tcp_orientation_solved": False,
            "warning": "Translation only. Tool orientation and sensor origin still require independent verification."}


def process_empty_gripper(csv_path, config_path, output_dir, refit=False,
                          report_filename="empty_gripper_preprocessing_check.json"):
    """Refit/check historical empty-gripper data and export compensated six-axis data.

    The mounting-plane origin is an explicit user-authorized approximation, not a
    manufacturer origin certification. No hardware driver is imported or called.
    """
    from .config import load_config

    config_path, source, output = Path(config_path), Path(csv_path), Path(output_dir)
    config = load_config(config_path)
    frames = config["frames"]
    if config["gripper"].get("payload_state") != "empty_gripper_no_pin":
        raise ValueError("Select the empty_gripper_no_pin collection profile")
    if config["gripper"].get("pin_extension_m") != 0:
        raise ValueError("Empty-gripper preprocessing requires d=0")
    if not np.allclose(frames["tcp_in_flange_pose_wxyz"], [0, 0, 0.1505, 1, 0, 0, 0]):
        raise ValueError("This empty-gripper profile uses the fixed center at z=150.5 mm")
    if frames["sensor_in_flange_pose_wxyz"] is None or not np.allclose(
            frames["sensor_in_flange_pose_wxyz"], [0, 0, 0.008, 1, 0, 0, 0]):
        raise ValueError("Select the explicitly authorized mounting-plane origin at z=8 mm")
    if not frames.get("sensor_origin_assumption_authorized", False):
        raise ValueError("Record the user's mounting-plane-origin authorization in the profile")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    profile_path = Path(config["_config_dir"]) / config["calibration"]["file"]
    if refit:
        if profile_path.resolve() == source.resolve():
            raise ValueError("Calibration output cannot overwrite its input CSV")
        profile = fit_legacy_calibration(source, deduplicate=True)
        profile.update({
            "profile_id": "empty_gripper_no_pin_unique_seq",
            "payload_state": "empty_gripper_no_pin",
            "verified_for_current_payload": False,
            "offline_fit_complete": True,
            "sensor_origin_basis": frames["sensor_origin_basis"],
            "sensor_origin_assumption_authorized": True,
            "sensor_origin_manufacturer_verified": False,
            "parameter_convention": "G_w in base N; B in sensor N; r from native output reference to COM in sensor m; T_bias in sensor Nm",
        })
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(profile_path, profile)
    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    if profile.get("source_sha256") != source_hash or not profile.get("deduplicated"):
        raise ValueError("Select the deduplicated fit of this CSV, or run with --refit")
    comp = WrenchCompensator(frames, profile)

    def legacy_sensor_pose(row):
        # Legacy CSV stores a robot/tool RPY assumed aligned with sensor axes.
        # Its position refers to the old tool and is deliberately not exported
        # as a newly calibrated actual TCP position.
        sensor_rotation = Rotation.from_euler("xyz", [float(row[k]) for k in ("rx", "ry", "rz")])
        return np.r_[np.zeros(3), quaternion(sensor_rotation)]

    def tcp_pose_from_sensor_pose(sensor_pose):
        base_tool = rotation(sensor_pose[3:]) * rotation(frames["sensor_in_flange_pose_wxyz"][3:]).inv() * rotation(frames["tcp_in_flange_pose_wxyz"][3:])
        return np.r_[np.zeros(3), quaternion(base_tool)]

    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups, seen, records, at_sensor, at_tcp, raw_values, sensor_quaternions = {}, set(), [], [], [], [], []
    for row in rows:
        key = (int(row["segment"]), int(row.get("seq_sensor", row.get("seq", -1))))
        if key in seen:
            continue
        seen.add(key)
        groups.setdefault(key[0], []).append(row)
        sensor_pose = legacy_sensor_pose(row)
        tcp_pose = tcp_pose_from_sensor_pose(sensor_pose)
        raw = np.array([float(row[k]) for k in ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")])
        sensor_wrench = comp.compensate_sensor(raw, tcp_pose)
        tcp_wrench = comp.compensate(raw, tcp_pose)
        records.append([key[0], row.get("label", ""), key[1], float(row["t"]), *raw, *sensor_wrench, *tcp_wrench])
        raw_values.append(raw)
        at_sensor.append(sensor_wrench)
        at_tcp.append(tcp_wrench)
        sensor_quaternions.append(sensor_pose[3:])

    def metrics(values):
        values = np.asarray(values)
        return {
            "force_rms_per_component_N": float(np.sqrt(np.mean(values[:, :3] ** 2))),
            "force_rms_norm_N": float(np.sqrt(np.mean(np.sum(values[:, :3] ** 2, axis=1)))),
            "force_max_norm_N": float(np.max(np.linalg.norm(values[:, :3], axis=1))),
            "torque_rms_per_component_Nm": float(np.sqrt(np.mean(values[:, 3:] ** 2))),
            "torque_rms_norm_Nm": float(np.sqrt(np.mean(np.sum(values[:, 3:] ** 2, axis=1)))),
            "torque_max_norm_Nm": float(np.max(np.linalg.norm(values[:, 3:], axis=1))),
        }

    fitted_sensor, fitted_tcp, heldout_sensor, heldout_tcp = [], [], [], []
    for segment, group in sorted(groups.items()):
        mean_rotation = Rotation.from_euler("xyz", [[float(row[k]) for k in ("rx", "ry", "rz")] for row in group]).mean()
        pose = tcp_pose_from_sensor_pose(np.r_[np.zeros(3), quaternion(mean_rotation)])
        raw = np.mean([[float(row[k]) for k in ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")] for row in group], axis=0)
        fitted_sensor.append(comp.compensate_sensor(raw, pose))
        fitted_tcp.append(comp.compensate(raw, pose))
        held = WrenchCompensator(frames, fit_legacy_calibration(source, deduplicate=True, excluded=(segment,)))
        heldout_sensor.append(held.compensate_sensor(raw, pose))
        heldout_tcp.append(held.compensate(raw, pose))

    # Known rigid-body statics checks, independent of the historical residuals.
    # A +X 1 N force at TCP creates +Y 0.1425 Nm at S; a pure couple is invariant.
    pose = np.array([0, 0, 0, 1, 0, 0, 0], dtype=float)
    gravity = comp.predicted_raw_gravity(pose)
    probes = [
        ([1, 0, 0, 0, 0.1425, 0], [1, 0, 0, 0, 0, 0]),
        ([0, 1, 0, -0.1425, 0, 0], [0, 1, 0, 0, 0, 0]),
        ([0, 0, 0, 0.02, -0.03, 0.04], [0, 0, 0, 0.02, -0.03, 0.04]),
    ]
    for source_wrench, expected in probes:
        np.testing.assert_allclose(comp.compensate(gravity + source_wrench, pose), expected, atol=1e-12)

    output.mkdir(parents=True, exist_ok=True)
    csv_output, npz_output = output / "empty_gripper_compensated.csv", output / "empty_gripper_compensated.npz"
    if source.resolve() == csv_output.resolve():
        raise ValueError("Compensated CSV cannot overwrite its source")
    names = ["Fx_N", "Fy_N", "Fz_N", "Tx_Nm", "Ty_Nm", "Tz_Nm"]
    with csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["segment", "label", "seq_sensor", "source_time_s"] +
                        ["raw_sensor_" + name for name in names] +
                        ["external_sensor_" + name for name in names] +
                        ["external_tcp_base_" + name for name in names])
        writer.writerows(records)
    np.savez_compressed(npz_output, raw_wrench=np.asarray(raw_values), wrench_sensor=np.asarray(at_sensor),
                        wrench_tcp_base=np.asarray(at_tcp), sensor_quaternion_wxyz=np.asarray(sensor_quaternions),
                        segment=np.array([r[0] for r in records]), seq_sensor=np.array([r[2] for r in records]),
                        source_time_s=np.array([r[3] for r in records]))
    report = {
        "status": "complete_offline_empty_gripper_under_authorized_origin_assumption",
        "payload_state": "empty_gripper_no_pin", "pin_extension_m": 0.0,
        "gravity_force_compensation_complete": True,
        "gravity_torque_compensation_complete": True, "tcp_transfer_complete": True,
        "config_file": str(config_path), "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "calibration_file": config["calibration"]["file"],
        "calibration_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "source_file": str(source.resolve()), "source_sha256": source_hash,
        "source_rows": len(rows), "unique_segment_seq_rows": len(records), "segments": len(groups),
        "duplicate_rows_removed": len(rows) - len(records),
        "frames": frames, "sensor_to_tcp_vector_sensor_m": comp.r_sensor_tcp.tolist(),
        "sensor_origin_manufacturer_verified": False, "hardware_verified": False,
        "fit_parameters": {k: profile[k] for k in ("G_w", "B", "r", "T_bias", "equivalent_payload_mass_kg", "cond_A", "cond_torque")},
        "samplewise_at_sensor_after_gravity_and_bias": metrics(at_sensor),
        "samplewise_at_tcp_after_gravity_bias_and_point_shift": metrics(at_tcp),
        "segment_mean_in_sample_at_sensor": metrics(fitted_sensor),
        "segment_mean_in_sample_at_tcp": metrics(fitted_tcp),
        "leave_one_segment_out_at_sensor": metrics(heldout_sensor),
        "leave_one_segment_out_at_tcp": metrics(heldout_tcp),
        "statics_sign_probes_passed": len(probes),
        "exports": {"csv": str(csv_output), "npz": str(npz_output),
                    "raw_wrench_shape": [len(records), 6], "wrench_sensor_shape": [len(records), 6],
                    "wrench_tcp_base_shape": [len(records), 6]},
        "output_convention": "environment-on-robot external wrench; sensor output about S in S axes; TCP output about T in base axes; N and Nm",
        "historical_frame_assumption": profile["frame_assumption"],
        "limitations": [
            "Mounting-plane origin is the user's explicit fallback assumption, not a verified UDP torque origin.",
            "Identity mounting/tool rotations are assumed for this profile; historical RPY must represent sensor-to-base rotation.",
            "Held-out segments are from the historical static acquisition, not independent current-hardware acceptance.",
            "Old timestamps and positions are not reinterpreted as synchronized current-TCP demonstrations.",
            "This completed offline preprocessing does not claim new physical calibration or robot motion testing.",
        ],
    }
    write_json(output / report_filename, report)
    return report
