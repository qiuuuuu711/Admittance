import copy
import json
import math
from pathlib import Path

import numpy as np


def default_config():
    return {
        "schema_version": 1,
        "robot": {
            "ip": "10.60.2.200", "port": 8080, "connection_level": 3,
            "udp_destination_ip": "", "udp_port": 8089, "udp_period_ms": 10,
            "expected_tool_name": "", "expected_work_name": "",
            "velocity_high_follow": True,
        },
        "hex": {"ip": "192.168.1.1", "port": 49152, "rate_hz": 100,
                "filter_index": 4, "allowed_status": [0]},
        "mouse": {
            "vendor_id": 9583, "deadman_bit": 0, "stop_bit": 1,
            "activation_mode": "toggle", "toggle_debounce_s": 0.15,
            "speed_scale_initial": 1.0, "speed_scale_min": 0.25,
            "speed_scale_max": 1.5, "speed_scale_step": 0.25,
            "axis_deadzone": 12, "full_scale": 350,
            "max_linear_speed_m_s": 0.010, "max_angular_speed_rad_s": 0.060,
            "axis_timeout_s": 0.15,
            "axis_rotation": [[0, -1, 0], [-1, 0, 0], [0, 0, -1]],
        },
        "frames": {
            "verified": False,
            "tcp_in_flange_pose_wxyz": [0, 0, 0, 1, 0, 0, 0],
            "sensor_in_flange_pose_wxyz": [0, 0, 0, 1, 0, 0, 0],
            "notes": "Identity placeholders. Measure mounting/TCP; do not assume 224 mm.",
        },
        "calibration": {"file": "payload_gripper.example.json", "verified": False},
        "gripper": {
            "mode": "fixed", "label": "Robotiq_2F85_preclamped_peg",
            "fixed_state_confirmed": False, "position_annotation": None,
            "serial_port": "", "baudrate": 115200, "slave_id": 9,
            "status_hz": 10, "max_age_s": 0.30,
        },
        "controller": {
            "rate_hz": 50,
            "mass": [5.0, 5.0, 5.0, 0.08, 0.08, 0.08],
            "damping": [61.967734, 61.967734, 71.554175, 0.783837, 0.783837, 0.783837],
            "damping_design_ratio": 0.8,
            "reference_policy": "separate_nominal_effective_v1",
            "reference_limits_enabled": True,
            "stiffness": [300.0, 300.0, 400.0, 3.0, 3.0, 3.0],
            "deadband": [0.6, 0.6, 0.6, 0.025, 0.025, 0.025],
            "reference_lead_m": 0.008, "reference_lead_rad": 0.060,
            "speed_m_s": 0.015, "speed_rad_s": 0.080,
            "accel_m_s2": 0.050, "accel_rad_s2": 0.30,
        },
        "safety": {
            "soft_force_N": 5.0, "hard_force_N": 10.0,
            "soft_torque_Nm": 0.25, "hard_torque_Nm": 0.60,
            "raw_force_N": 35.0, "raw_torque_Nm": 3.0,
            "startup_force_N": 1.5, "startup_torque_Nm": 0.12,
            "startup_quiet_s": 1.0,
            "arming_max_translation_m": 0.001, "arming_max_rotation_rad": 0.01,
            "workspace_limits_enabled": True,
            "workspace_half_extent_m": [0.05, 0.05, 0.05],
            "workspace_rotation_rad": 0.25,
            "workspace_soft_margin_m": 0.005, "workspace_rotation_soft_margin_rad": 0.02,
            "pose_jump_m": 0.015, "pose_jump_rad": 0.15,
            "measured_speed_m_s": 0.040, "measured_speed_rad_s": 0.20,
            "max_robot_age_s": 0.060, "max_hex_age_s": 0.050,
            "max_pose_force_skew_s": 0.030, "max_control_dt_s": 0.060,
            "watchdog_timeout_s": 0.120, "stop_socket_timeout_s": 0.20,
        },
        "timing": {
            "python_switch_interval_s": 0.001,
            "online_pairing": "history_match_with_age_limits_v1",
            "robot_delay_ms": 0.0, "hex_delay_ms": 0.0,
            "robot_delay_uncertainty_ms": None, "hex_delay_uncertainty_ms": None,
            "delay_calibration_id": None,
            "max_interpolation_gap_ms": 40.0,
        },
        "dataset": {"rate_hz": 50, "window": 16, "stride": 1,
                    "exclude_limited": True, "seed": 42},
    }


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    defaults = default_config()
    config["robot"].setdefault("velocity_high_follow", defaults["robot"]["velocity_high_follow"])
    config["controller"].setdefault("reference_policy", defaults["controller"]["reference_policy"])
    config["controller"].setdefault("reference_limits_enabled", defaults["controller"]["reference_limits_enabled"])
    config["timing"].setdefault("online_pairing", defaults["timing"]["online_pairing"])
    config["timing"].setdefault("python_switch_interval_s", defaults["timing"]["python_switch_interval_s"])
    for key in ("activation_mode", "toggle_debounce_s", "speed_scale_initial", "speed_scale_min",
                "speed_scale_max", "speed_scale_step"):
        config["mouse"].setdefault(key, defaults["mouse"][key])
    for key in ("workspace_limits_enabled", "workspace_soft_margin_m", "workspace_rotation_soft_margin_rad",
                "arming_max_translation_m", "arming_max_rotation_rad"):
        config["safety"].setdefault(key, defaults["safety"][key])
    config["_config_dir"] = str(path.parent)
    validate(config)
    return config


def public_config(config):
    return {k: copy.deepcopy(v) for k, v in config.items() if not k.startswith("_")}


def velocity_stream_settings(config):
    high_follow = config["robot"].get("velocity_high_follow", True)
    if type(high_follow) is not bool:
        raise ValueError("robot.velocity_high_follow must be a JSON boolean")
    period_ms = 1000 / config["controller"]["rate_hz"]
    # Honor the operator's requested legacy 50 Hz/high-follow experiment.
    # The documented <=10 ms high-follow condition is described in the docs;
    # it does not silently change this session's rate or follow mode.
    return {"avoid_singularity_flag": 1, "frame_type": 1, "period_ms": round(period_ms),
            "high_follow": high_follow, "trajectory_mode": 0, "radio": 0}


def validate(config):
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema")
    if config["controller"].get("reference_policy", "separate_nominal_effective_v1") != "separate_nominal_effective_v1":
        raise ValueError("Unsupported controller.reference_policy")
    if type(config["controller"].get("reference_limits_enabled", True)) is not bool:
        raise ValueError("controller.reference_limits_enabled must be a JSON boolean")
    if config["timing"].get("online_pairing", "history_match_with_age_limits_v1") != "history_match_with_age_limits_v1":
        raise ValueError("Unsupported timing.online_pairing")
    switch_interval = config["timing"].get("python_switch_interval_s", 0.001)
    if not math.isfinite(switch_interval) or not 0.0005 <= switch_interval <= 0.02:
        raise ValueError("timing.python_switch_interval_s must be between 0.0005 and 0.02 seconds")
    for key in ("mass", "damping", "stiffness", "deadband"):
        values = np.asarray(config["controller"][key], dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError(f"controller.{key}: expected six finite numbers")
        invalid = (values <= 0).any() if key in ("mass", "damping") else (values < 0).any()
        if invalid:
            raise ValueError(f"Invalid controller.{key}")
    hz = config["controller"]["rate_hz"]
    if not 10 <= hz <= 200 or abs(round(1000 / hz) - 1000 / hz) > 1e-8:
        raise ValueError("Use an integer-millisecond control period between 10 and 200 Hz")
    velocity_stream_settings(config)
    for key in ("reference_lead_m", "reference_lead_rad", "speed_m_s", "speed_rad_s",
                "accel_m_s2", "accel_rad_s2"):
        if not math.isfinite(config["controller"][key]) or config["controller"][key] <= 0:
            raise ValueError(f"Invalid controller.{key}")
    safety = config["safety"]
    if type(safety.get("workspace_limits_enabled", True)) is not bool:
        raise ValueError("safety.workspace_limits_enabled must be a JSON boolean")
    for key, value in safety.items():
        if key == "workspace_limits_enabled":
            continue
        if not np.isfinite(value).all() or (np.asarray(value) <= 0).any():
            raise ValueError(f"Invalid safety.{key}")
    if not 0 < safety["soft_force_N"] < safety["hard_force_N"] < safety["raw_force_N"]:
        raise ValueError("Force thresholds must satisfy soft < hard < raw")
    if not 0 < safety["soft_torque_Nm"] < safety["hard_torque_Nm"] < safety["raw_torque_Nm"]:
        raise ValueError("Torque thresholds must satisfy soft < hard < raw")
    if safety["max_control_dt_s"] <= 1 / hz:
        raise ValueError("max_control_dt_s must exceed the nominal period")
    if safety["watchdog_timeout_s"] <= safety["max_control_dt_s"]:
        raise ValueError("Watchdog deadline must exceed the control deadline")
    if config["controller"]["speed_m_s"] > 0.05 or config["controller"]["speed_rad_s"] > 0.3:
        raise ValueError("Collection profile exceeds the project's conservative speed ceiling")
    for key in ("tcp_in_flange_pose_wxyz", "sensor_in_flange_pose_wxyz"):
        value = config["frames"][key]
        if key == "sensor_in_flange_pose_wxyz" and value is None and not config["frames"]["verified"]:
            # Keep an unresolved measurement origin explicit in a draft config.
            # Simulation supplies its own frames; actual compensation rejects it.
            continue
        pose = np.asarray(value, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-5:
            raise ValueError(f"Invalid frames.{key}")
    rotation = np.asarray(config["mouse"]["axis_rotation"], dtype=float)
    if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3)) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("mouse.axis_rotation must be a proper rotation")
    mouse = config["mouse"]
    if mouse.get("activation_mode", "toggle") not in ("hold", "toggle"):
        raise ValueError("mouse.activation_mode must be hold or toggle")
    for key in ("max_linear_speed_m_s", "max_angular_speed_rad_s", "axis_timeout_s",
                "toggle_debounce_s", "speed_scale_initial", "speed_scale_min", "speed_scale_max", "speed_scale_step"):
        value = mouse.get(key, default_config()["mouse"][key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid mouse.{key}")
    if not 0 < mouse.get("speed_scale_min", 0.25) <= mouse.get("speed_scale_initial", 1) <= mouse.get("speed_scale_max", 1.5):
        raise ValueError("Mouse speed scale must satisfy 0 < min <= initial <= max")
    for key in ("deadman_bit", "stop_bit"):
        if type(mouse[key]) is not int or not 0 <= mouse[key] < 8:
            raise ValueError("This SpaceMouse profile supports button bits 0 through 7")
    if mouse["deadman_bit"] == mouse["stop_bit"]:
        raise ValueError("Activation and stop buttons must differ")
    extent = np.asarray(safety["workspace_half_extent_m"], dtype=float)
    if extent.shape != (3,):
        raise ValueError("workspace_half_extent_m requires three values")
    if not 0 < safety.get("workspace_soft_margin_m", 0.005) < float(extent.min()):
        raise ValueError("Position soft margin must fit inside the hard workspace")
    if not 0 < safety.get("workspace_rotation_soft_margin_rad", 0.02) < safety["workspace_rotation_rad"]:
        raise ValueError("Rotation soft margin must fit inside the hard workspace")
    if config["gripper"]["mode"] not in ("fixed", "serial_status"):
        raise ValueError("Only fixed gripping and read-only serial status are supported")
    if config["hex"]["rate_hz"] not in (50, 100, 125, 200, 250, 500):
        raise ValueError("HEX rate must divide its 1 kHz internal tick")
    if config["robot"]["udp_period_ms"] % 5 or config["robot"]["udp_period_ms"] < 5:
        raise ValueError("RM UDP period is a positive multiple of 5 ms")
    for name in ("robot_delay_ms", "hex_delay_ms"):
        if not math.isfinite(config["timing"][name]) or not 0 <= config["timing"][name] <= 500:
            raise ValueError(f"Invalid timing.{name}")
    for name in ("robot_delay_uncertainty_ms", "hex_delay_uncertainty_ms"):
        value = config["timing"][name]
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid timing.{name}")
    if not math.isfinite(config["timing"]["max_interpolation_gap_ms"]) or config["timing"]["max_interpolation_gap_ms"] <= 0:
        raise ValueError("Invalid interpolation gap")
    for group, key in (("frames", "verified"), ("calibration", "verified"), ("gripper", "fixed_state_confirmed")):
        if type(config[group][key]) is not bool:
            raise ValueError(f"{group}.{key} must be a JSON boolean")
    if config["dataset"]["stride"] < 1:
        raise ValueError("Dataset stride must be positive")
    if config["dataset"]["window"] < 2 or config["dataset"]["rate_hz"] <= 0:
        raise ValueError("Invalid dataset configuration")


def require_motion_configuration(config):
    failures = []
    if not config["frames"]["verified"]:
        failures.append("frames.verified: confirm sensor mounting and the actual tool TCP")
    if not config["calibration"]["verified"]:
        failures.append("calibration.verified: validate the current payload's six-axis residuals")
    if not config["gripper"]["fixed_state_confirmed"]:
        failures.append("gripper.fixed_state_confirmed: confirm preclamped, unchanged payload")
    if not config["robot"]["udp_destination_ip"]:
        failures.append("robot.udp_destination_ip: set this PC's robot-facing IPv4 address")
    if not config["robot"]["expected_tool_name"]:
        failures.append("robot.expected_tool_name: specify the active pendant tool")
    if not config["robot"]["expected_work_name"]:
        failures.append("robot.expected_work_name: specify the active identity/base work frame")
    if failures:
        raise ValueError("Motion preflight blocked:\n- " + "\n- ".join(failures))
