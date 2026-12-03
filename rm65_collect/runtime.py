import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .config import public_config, require_motion_configuration
from .control import AdmittanceController, SafetyFault, check_wrench
from .geometry import WrenchCompensator, integrate_pose, pose_error
from .recording import EpisodeWriter, write_json
from .timing import SampleBuffer


class FaultLatch:
    def __init__(self):
        self.event, self.lock = threading.Event(), threading.Lock()
        self.reason = None
        self.watchdog = None

    def set(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = str(reason)
            self.event.set()
            if self.watchdog:
                self.watchdog.fault.set()

    def check(self):
        if self.watchdog and self.watchdog.fault.is_set():
            self.set("independent_watchdog_stop")
        if self.event.is_set():
            raise SafetyFault(self.reason)


def load_calibration(config):
    path = Path(config["_config_dir"]) / config["calibration"]["file"]
    return json.loads(path.read_text(encoding="utf-8-sig"))


def observation(now, config, poses, hex_buffer, compensator):
    safety = config["safety"]
    pose, force, pairing = poses.aligned_pair(hex_buffer, round(safety["max_pose_force_skew_s"] * 1e9))
    if pose is None or force is None:
        raise SafetyFault("missing_robot_or_hex")
    # A callback can publish a sample after the caller captured loop_start_ns.
    # Take the live age reference AFTER copying both samples; never change their
    # source timestamps or clamp future timestamps to zero. Offline simulation
    # continues to use its explicitly supplied virtual clock.
    if config.get("_hardware_collection", False):
        now = time.perf_counter_ns()
    robot_age = (now - pose["t_ns"]) / 1e9
    hex_age = (now - force["t_ns"]) / 1e9
    latest_robot_age = (now - pairing["latest_robot_sample_ns"]) / 1e9
    latest_hex_age = (now - pairing["latest_hex_sample_ns"]) / 1e9
    # Identify a stale latest stream before diagnosing its historical partner.
    # Otherwise a dead HEX stream could misleadingly be reported as old robot
    # history even though fresh robot packets continue to arrive.
    for stream, age, maximum, role in (
            ("robot", latest_robot_age, safety["max_robot_age_s"], "latest"),
            ("hex", latest_hex_age, safety["max_hex_age_s"], "latest"),
            ("robot", robot_age, safety["max_robot_age_s"], "selected"),
            ("hex", hex_age, safety["max_hex_age_s"], "selected")):
        if not 0 <= age <= maximum:
            raise SafetyFault(f"{stream}_stale_or_future_timestamp: age_ms={age * 1000:.3f} "
                              f"limit_ms={maximum * 1000:.1f} sample_role={role}")
    skew = abs(pose["t_ns"] - force["t_ns"]) / 1e9
    if skew > safety["max_pose_force_skew_s"]:
        raise SafetyFault(f"pose_force_time_skew: skew_ms={skew * 1000:.3f} "
                          f"limit_ms={safety['max_pose_force_skew_s'] * 1000:.1f} "
                          f"robot_age_ms={robot_age * 1000:.3f} hex_age_ms={hex_age * 1000:.3f} "
                          f"robot_sample_ns={pose['t_ns']} hex_sample_ns={force['t_ns']} "
                          f"robot_seq={pose.get('seq')} hex_seq={force.get('seq')}")
    aligned = poses.pose_at(force["t_ns"], round(safety["max_robot_age_s"] * 1e9), True)
    if aligned is None:
        raise SafetyFault("no_pose_for_wrench_compensation")
    wrench = compensator.compensate(force["raw_wrench"], aligned[0])
    return pose, force, wrench, {**pairing, "observation_clock_ns": now,
                                "latest_robot_age_ms": latest_robot_age * 1000,
                                "latest_hex_age_ms": latest_hex_age * 1000,
                                "robot_age_ms": robot_age * 1000, "hex_age_ms": hex_age * 1000,
                                "pose_force_skew_ms": skew * 1000,
                                "compensation_pose_support_ms": aligned[1]["nearest_ns"] / 1e6,
                                "compensation_pose_extrapolated": aligned[1]["extrapolated"]}


def terminal_key():
    try:
        import msvcrt
        if msvcrt.kbhit():
            return msvcrt.getwch().lower()
    except ImportError:
        pass
    return None


def enforce_control_budget(elapsed_s, maximum_s, phase):
    invalid = not np.isfinite(elapsed_s) or elapsed_s < 0 or (phase == "loop_interval" and elapsed_s == 0)
    if invalid or elapsed_s > maximum_s:
        raise SafetyFault(f"control_deadline: phase={phase} elapsed_ms={elapsed_s * 1000:.3f} "
                          f"limit_ms={maximum_s * 1000:.1f}")


def enforce_command_freshness(now_ns, pose_ns, hex_ns, safety):
    robot_age, hex_age = (now_ns - pose_ns) / 1e9, (now_ns - hex_ns) / 1e9
    if not (0 <= robot_age <= safety["max_robot_age_s"] and 0 <= hex_age <= safety["max_hex_age_s"]):
        raise SafetyFault(f"command_inputs_expired: robot_age_ms={robot_age * 1000:.3f} "
                          f"hex_age_ms={hex_age * 1000:.3f}")


ARM_STATUS_NAMES = {
    0: "IDLE", 1: "MOVE_L", 2: "MOVE_J", 3: "MOVE_C", 4: "MOVE_S",
    5: "JOINT_STREAMING", 6: "POSE_STREAMING", 7: "FORCE_POSE", 8: "CURRENT",
    9: "STOP", 10: "SLOW_STOP", 11: "PAUSE", 12: "DRAG_CURRENT",
    13: "DRAG_SENSOR", 14: "TEACH", 15: "REPLAY", 16: "INITIAL_POSE",
    17: "VELOCITY_STREAMING",
}


def require_real_run_mode(readback):
    """Inspect only: never switch modes or clear a controller stop."""
    if not readback or readback.get("return") != 0:
        raise SafetyFault(f"controller_run_mode_unavailable:{readback}")
    if readback.get("mode") != 1:
        raise SafetyFault(f"controller_not_in_real_mode:{readback.get('mode')} "
                          "(0=simulation, 1=real); verify payload before selecting real mode on pendant")


def startup_readiness(pose, wrench, measured_velocity, safety, enable_motion, gripper_ready=True,
                      stage="preflight"):
    """A stopped arm may attempt zero-only arming, never normal teleoperation."""
    if stage not in ("preflight", "velocity_arming"):
        raise ValueError(f"Unknown startup stage: {stage}")
    status = int(pose.get("arm_status", -1))
    force = float(np.linalg.norm(wrench[:3]))
    torque = float(np.linalg.norm(wrench[3:]))
    speed = float(np.linalg.norm(measured_velocity[:3]))
    checks = {}
    if enable_motion:
        checks.update(unloaded_force=force < safety["startup_force_N"],
                      unloaded_torque=torque < safety["startup_torque_Nm"],
                      joints_enabled=all(pose["joint_enabled"]),
                      stationary=speed < 0.001)
        checks["arm_startable" if stage == "preflight" else "arm_stream_ready"] = (
            status in ((0, 9) if stage == "preflight" else (0, 17)))
    checks["gripper_ready"] = bool(gripper_ready)
    blocked = [name for name, passed in checks.items() if not passed]
    return {"stage": stage, "ready": not blocked, "blocked_by": blocked, "checks": checks,
            "arm_status": status, "arm_status_name": ARM_STATUS_NAMES.get(status, "UNKNOWN"),
            "force_N": force, "torque_Nm": torque, "speed_m_s": speed,
            "joint_enabled": list(pose["joint_enabled"]),
            "limits": {"force_N": safety["startup_force_N"],
                       "torque_Nm": safety["startup_torque_Nm"], "speed_m_s": 0.001}}


def startup_status_text(snapshot):
    blocked = ",".join(snapshot["blocked_by"]) or "none"
    parts = [f"blocked={blocked}"]
    if "arm_status" in snapshot:
        parts.append(f"arm_status={snapshot['arm_status']}({snapshot['arm_status_name']})")
        parts.append(f"F={snapshot['force_N']:.3f} N T={snapshot['torque_Nm']:.3f} Nm "
                     f"speed={snapshot['speed_m_s']:.6f} m/s")
    parts.append(f"quiet={snapshot.get('quiet_elapsed_s', 0):.2f}/"
                 f"{snapshot.get('quiet_required_s', 0):.2f} s")
    return "; ".join(parts)


def wait_velocity_ready(config, robot, sensor, compensator, writer, fault, watchdog, gripper=None, anchor_pose=None):
    """Send zeros only until fresh, quiet IDLE/velocity feedback confirms readiness.

    A successful SDK send is not a controller acknowledgement. In particular,
    STOP must disappear in fresh UDP feedback before nonzero commands are allowed.
    """
    period = 1 / config["controller"]["rate_hz"]
    quiet_since = first_zero_end = None
    quiet_required = config["safety"]["startup_quiet_s"]
    deadline = time.monotonic() + quiet_required + 2.0
    next_print = 0
    anchor = None if anchor_pose is None else np.asarray(anchor_pose, dtype=float).copy()
    while True:
        loop_start = time.perf_counter_ns()
        fault.check()
        watchdog.beat()
        if terminal_key() == "\x1b":
            raise SafetyFault("operator_escape")
        pose, force, wrench, timing = observation(loop_start, config, robot.poses, sensor.buffer, compensator)
        if anchor is None:
            anchor = np.asarray(pose["pose"], dtype=float).copy()
        drift = pose_error(pose["pose"], anchor)
        translation_drift = float(np.linalg.norm(drift[:3]))
        rotation_drift = float(np.linalg.norm(drift[3:]))
        snapshot = startup_readiness(pose, wrench, robot.poses.velocity(), config["safety"], True,
                                     gripper is None or gripper.read() is not None, stage="velocity_arming")
        snapshot.update(timing)
        # Receipt after the first zero is necessary, but is not called a command ACK.
        fresh = first_zero_end is not None and pose["rx_ns"] > first_zero_end
        snapshot["checks"]["feedback_after_zero"] = fresh
        if not fresh:
            snapshot["blocked_by"].append("feedback_after_zero")
        snapshot["ready"] = not snapshot["blocked_by"]
        clock_now = time.monotonic()
        quiet_since = (clock_now if quiet_since is None else quiet_since) if snapshot["ready"] else None
        snapshot.update(t_ns=loop_start, quiet_required_s=quiet_required,
                        quiet_elapsed_s=0 if quiet_since is None else clock_now - quiet_since,
                        first_zero_send_end_ns=first_zero_end,
                        anchor_pose=anchor.tolist(), translation_drift_mm=translation_drift * 1000,
                        rotation_drift_rad=rotation_drift)
        writer.metadata["startup_diagnostics"] = snapshot
        writer.put("startup", snapshot)
        if (translation_drift > config["safety"].get("arming_max_translation_m", .001)
                or rotation_drift > config["safety"].get("arming_max_rotation_rad", .01)):
            raise SafetyFault(f"zero_velocity_arming_motion: translation_mm={translation_drift * 1000:.3f} "
                              f"rotation_rad={rotation_drift:.5f}; no nonzero commands were sent")
        if snapshot["ready"] and snapshot["quiet_elapsed_s"] >= quiet_required:
            robot.confirm_motion_ready()
            fault.check()
            writer.put("events", {"t_ns": time.perf_counter_ns(), "event": "velocity_ready",
                                  "arm_status": pose["arm_status"], "robot_rx_ns": pose["rx_ns"]})
            print("VELOCITY READY: " + startup_status_text(snapshot))
            return pose
        if clock_now >= next_print:
            print("ARMING zero velocity: " + startup_status_text(snapshot))
            next_print = clock_now + 1
        if clock_now > deadline:
            raise SafetyFault("velocity_arming_timeout: " + startup_status_text(snapshot))
        if pose.get("arm_status") not in (0, 9, 17):
            raise SafetyFault(f"velocity_arming_unexpected_status:{pose.get('arm_status')}")
        if not all(pose["joint_enabled"]):
            raise SafetyFault("joint_not_enabled_during_arming")
        fault.check()
        send_start = time.perf_counter_ns()
        ret = robot.send(np.zeros(6))
        send_end = time.perf_counter_ns()
        writer.put("arming", {"t_ns": send_start, "velocity": [0.0] * 6, "command_ret": ret,
                              "send_start_ns": send_start, "send_end_ns": send_end,
                              "arm_status": pose["arm_status"], "robot_rx_ns": pose["rx_ns"]})
        if ret != 0:
            raise SafetyFault(f"zero_velocity_arming_return:{ret}")
        if first_zero_end is None:
            first_zero_end = send_end
        remaining = period - (time.perf_counter_ns() - loop_start) / 1e9
        if remaining > 0:
            time.sleep(remaining)


def collect(config, output, seconds, enable_motion=False, with_mouse=False, quiet_status=False):
    # No hardware module is imported before offline configuration checks.
    if enable_motion:
        require_motion_configuration(config)
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    calibration = load_calibration(config)
    compensator = WrenchCompensator(config["frames"], calibration)
    fault = FaultLatch()
    config["_motion_enabled"] = enable_motion
    config["_hardware_collection"] = True
    writer = EpisodeWriter(output, {"mode": "hardware", "motion_enabled": enable_motion,
                                    "requested_duration_s": seconds,
                                    "quiet_status": quiet_status,
                                    "config": public_config(config), "calibration": calibration,
                                    "gripper_feedback_available": config["gripper"]["mode"] == "serial_status"}, fault.set)
    robot = sensor = mouse = gripper = watchdog = None
    outcome, reason = "truncated", "duration_limit"
    phase = "teleop"
    calibration_segment = 0
    control_begin = None
    iteration_profile = None
    original_switch_interval = sys.getswitchinterval()
    thread_clock_ns = getattr(time, "thread_time_ns", lambda: 0)
    try:
        sys.setswitchinterval(config["timing"].get("python_switch_interval_s", 0.001))
        writer.metadata["python_switch_interval_s"] = sys.getswitchinterval()
        writer.metadata["previous_python_switch_interval_s"] = original_switch_interval
        from .devices import HexReceiver, RealMan, SpaceMouse
        robot = RealMan(config, writer.put, fault.set)
        robot.start()
        writer.metadata["robot_configuration_readback"] = robot.metadata
        write_json(writer.path / "metadata.json", writer.metadata)
        if enable_motion:
            require_real_run_mode(robot.metadata.get("run_mode"))
        sensor = HexReceiver(config, robot.poses, compensator, writer.put, fault.set)
        sensor.start()
        if enable_motion or with_mouse:
            mouse = SpaceMouse(config, writer.put, fault.set)
            mouse.start()
        if config["gripper"]["mode"] == "serial_status":
            from .gripper import GripperStatus
            gripper = GripperStatus(config, writer.put, fault.set)
            gripper.start()
        startup_deadline = time.monotonic() + 8
        quiet_since = None
        quiet_required = config["safety"]["startup_quiet_s"] if enable_motion else 0.1
        next_startup_print = 0
        while True:
            fault.check()
            now = time.perf_counter_ns()
            try:
                pose, force, wrench, timing = observation(now, config, robot.poses, sensor.buffer, compensator)
                snapshot = startup_readiness(pose, wrench, robot.poses.velocity(), config["safety"],
                                             enable_motion, gripper is None or gripper.read() is not None)
                snapshot.update(timing)
            except SafetyFault as exc:
                snapshot = {"ready": False, "blocked_by": [str(exc)], "observation_error": str(exc)}
            clock_now = time.monotonic()
            ready = snapshot["ready"]
            if ready:
                if quiet_since is None:
                    quiet_since = clock_now
            else:
                quiet_since = None
            snapshot.update(t_ns=now, quiet_elapsed_s=clock_now - quiet_since if quiet_since is not None else 0,
                            quiet_required_s=quiet_required)
            writer.metadata["startup_diagnostics"] = snapshot
            writer.put("startup", snapshot)
            if ready and snapshot["quiet_elapsed_s"] >= quiet_required:
                break
            if clock_now >= next_startup_print:
                print("STARTUP waiting: " + startup_status_text(snapshot))
                next_startup_print = clock_now + 1
            if clock_now > startup_deadline:
                raise SafetyFault("startup_streams_or_unloaded_residual_not_ready: " + startup_status_text(snapshot))
            time.sleep(0.01)
        if enable_motion:
            from .watchdog import ProcessWatchdog
            robot.verify_motion_frames()
            watchdog = ProcessWatchdog(config, writer.path)
            watchdog.start()
            fault.watchdog = watchdog
            # Protect initialization and the zero-only handshake as well as teleop.
            watchdog.arm()
            print(f"VELOCITY STREAM: {'HIGH' if config['robot'].get('velocity_high_follow', True) else 'LOW'} "
                  f"follow; period={1000 / config['controller']['rate_hz']:g} ms")
            initialization_start = time.perf_counter_ns()
            writer.put("events", {"t_ns": initialization_start, "event": "velocity_initialization_start"})
            robot.initialize_motion()
            initialization_end = time.perf_counter_ns()
            writer.put("events", {"t_ns": initialization_end, "event": "velocity_initialization_complete",
                                  "duration_ms": (initialization_end - initialization_start) / 1e6})
            pose = wait_velocity_ready(config, robot, sensor, compensator, writer, fault, watchdog, gripper,
                                       anchor_pose=robot.metadata.get("motion_session_anchor_pose", pose["pose"]))
        controller = AdmittanceController(config, pose["pose"])
        writer.metadata["reference_initialization"] = {
            "source": "fresh_measured_tcp_this_session", "pose": np.asarray(pose["pose"]).tolist(),
            "restored_previous_episode": False}
        writer.put("events", {"t_ns": time.perf_counter_ns(), "event": "reference_initialized",
                              **writer.metadata["reference_initialization"]})
        if mouse:
            mouse.reset_activation()
        print(f"episode: {writer.path}")
        if enable_motion:
            mode = config["mouse"].get("activation_mode", "toggle")
            print("MOTION: button 1 toggles ON/OFF; starts OFF" if mode == "toggle"
                  else "MOTION: hold button 1 after releasing it once")
            print("Keyboard +/- changes speed; button 2 / Esc / Ctrl+C stops and ends episode")
            print("WORKSPACE LIMITS: " + ("ON" if config["safety"].get("workspace_limits_enabled", True)
                                         else "OFF (startup-relative translation and rotation cage disabled)"))
            print("REFERENCE LIMITS: " + ("ON" if config["controller"].get("reference_limits_enabled", True)
                                         else "OFF (reference advance freeze and spring-error clipping disabled)"))
        else:
            print("OBSERVE ONLY: no velocity initialization or motion commands")
        period_ns = round(1e9 / config["controller"]["rate_hz"])
        previous, begin = time.perf_counter_ns(), time.perf_counter_ns()
        control_begin = begin
        writer.metadata["control_start_ns"] = begin
        deadline = previous + period_ns
        last_print = begin
        while (time.perf_counter_ns() - begin) < seconds * 1e9:
            remaining = deadline - time.perf_counter_ns()
            wake_target = deadline
            if remaining > 0:
                time.sleep(remaining / 1e9)
            now = time.perf_counter_ns()
            dt = (now - previous) / 1e9
            loop_cpu_start = thread_clock_ns()
            iteration_profile = {"dt_ms": dt * 1000, "sleep_requested_ms": max(0, remaining) / 1e6,
                                 "wake_lateness_ms": max(0, now - wake_target) / 1e6}
            previous = now
            # Skip expired slots rather than issuing catch-up bursts.
            deadline = now + period_ns
            fault.check()
            if watchdog:
                watchdog.beat()
            if enable_motion:
                enforce_control_budget(dt, config["safety"]["max_control_dt_s"], "loop_interval")
            pending_speed_message = None
            key = terminal_key()
            if key == "\x1b":
                raise SafetyFault("operator_escape")
            if key in ("s", "f"):
                outcome, reason = ("success", "operator_marked") if key == "s" else ("failure", "operator_marked")
                break
            if key in ("1", "2", "3", "4", "5"):
                phase = dict(zip("12345", ("approach", "contact", "alignment", "insertion", "retraction")))[key]
            if key == "c":
                if enable_motion:
                    raise SafetyFault("calibration_mark_requires_observation_mode")
                calibration_segment += 1
                phase = f"calib_{calibration_segment}"
                print(f"Static calibration segment {calibration_segment}; hold still, V ends marking")
            if key == "v":
                phase = "teleop"
            if mouse and key in ("+", "=", "-", "_"):
                speed = mouse.adjust_speed(1 if key in ("+", "=") else -1)
                pending_speed_message = (f"SPEED x{speed['speed_scale']:.2f}: linear <= {speed['linear_limit_m_s'] * 1000:.1f} mm/s, "
                                         f"angular <= {np.degrees(speed['angular_limit_rad_s']):.2f} deg/s")
            observation_start = time.perf_counter_ns()
            iteration_profile["input_ms"] = (observation_start - now) / 1e6
            pose, force, wrench, timing = observation(now, config, robot.poses, sensor.buffer, compensator)
            observation_end = time.perf_counter_ns()
            iteration_profile["observation_ms"] = (observation_end - observation_start) / 1e6
            measured_velocity = robot.poses.velocity()
            if enable_motion and (np.linalg.norm(measured_velocity[:3]) > config["safety"]["measured_speed_m_s"]
                                  or np.linalg.norm(measured_velocity[3:]) > config["safety"]["measured_speed_rad_s"]):
                raise SafetyFault("measured_speed_limit")
            if enable_motion and not all(pose["joint_enabled"]):
                raise SafetyFault("joint_not_enabled")
            nominal, active, buttons = mouse.read(now) if mouse else (np.zeros(6), False, 0)
            mouse_state = mouse.control_state() if mouse else None
            gripper_state = gripper.read() if gripper else None
            if gripper and (gripper_state is None or now - gripper_state["rx_ns"] > config["gripper"]["max_age_s"] * 1e9):
                raise SafetyFault("gripper_status_stale")
            reference_time = time.perf_counter_ns()
            iteration_profile["feedback_ms"] = (reference_time - observation_end) / 1e6
            if enable_motion:
                result = controller.step(pose["pose"], wrench, nominal, dt, active)
            else:
                result = {"reference": pose["pose"], "requested_reference": pose["pose"], "nominal_twist": nominal,
                          "effective_reference": pose["pose"],
                          "controlled_wrench": np.zeros(6),
                          "workspace_limits_enabled": config["safety"].get("workspace_limits_enabled", True),
                          "reference_limits_enabled": config["controller"].get("reference_limits_enabled", True),
                          "velocity": np.zeros(6), "flags": ["observe_only"], "active": False, "segment": 0,
                          "elastic_wrench": np.zeros(6)}
            control_end = time.perf_counter_ns()
            iteration_profile["control_ms"] = (control_end - reference_time) / 1e6
            if timing.get("time_alignment_mode") == "history_matched":
                result["flags"] = sorted(set(result["flags"] + ["time_alignment_delayed"]))
            row = {"t_ns": reference_time, "loop_start_ns": now, "dt_s": dt, **result, **timing,
                   "arm_status": pose.get("arm_status"),
                   "actual_pose": pose["pose"], "measured_twist": measured_velocity,
                   "robot_sample_ns": pose["t_ns"], "hex_sample_ns": force["t_ns"],
                   "robot_rx_ns": pose["rx_ns"], "hex_rx_ns": force["rx_ns"],
                   "hex_seq": force["seq"], "wrench": wrench, "raw_wrench": force["raw_wrench"],
                   "mouse_buttons": buttons, "phase": phase, "gripper_status": gripper_state,
                   "mouse_control": mouse_state, "elapsed_s": (now - begin) / 1e9,
                   "loop_timing": iteration_profile,
                   "send_start_ns": None, "send_end_ns": None, "command_ret": None}
            # A callback may have detected a force spike during control computation.
            fault.check()
            if enable_motion:
                row["send_start_ns"] = time.perf_counter_ns()
                iteration_profile["pre_send_ms"] = (row["send_start_ns"] - now) / 1e6
                iteration_profile["compute_thread_cpu_ms"] = (thread_clock_ns() - loop_cpu_start) / 1e6
                enforce_control_budget(iteration_profile["pre_send_ms"] / 1000,
                                       config["safety"]["max_control_dt_s"], "pre_send")
                enforce_command_freshness(row["send_start_ns"], pose["t_ns"], force["t_ns"], config["safety"])
                row["command_ret"] = robot.send(result["velocity"])
                row["send_end_ns"] = time.perf_counter_ns()
                iteration_profile["sdk_ms"] = (row["send_end_ns"] - row["send_start_ns"]) / 1e6
                if row["command_ret"] != 0:
                    row["fault"] = "command_rejected_or_unknown"
                    writer.put("control", row)
                    raise SafetyFault(f"velocity_command_return:{row['command_ret']}")
                try:
                    enforce_control_budget((row["send_end_ns"] - now) / 1e9,
                                           config["safety"]["max_control_dt_s"], "post_send")
                except SafetyFault:
                    row["fault"] = "command_cycle_overrun"
                    writer.put("control", row)
                    raise
            writer.put("control", row)
            if pending_speed_message and not quiet_status:
                print(pending_speed_message)
            if now - last_print > 1e9 and not quiet_status:
                speed_text = f" speed=x{mouse_state['speed_scale']:.2f}" if mouse_state else ""
                angle_degrees = np.degrees(np.linalg.norm(pose_error(pose['pose'], controller.origin)[3:]))
                workspace_text = (f"rotation={angle_degrees:.2f}/"
                                  f"{np.degrees(config['safety']['workspace_rotation_rad']):.2f} deg"
                                  if config["safety"].get("workspace_limits_enabled", True)
                                  else f"workspace=OFF rotation={angle_degrees:.2f} deg")
                print(f"elapsed={(now - begin) / 1e9:.1f}/{seconds:g}s active={row['active']}{speed_text} "
                      f"F={np.linalg.norm(wrench[:3]):.2f} N "
                      f"T={np.linalg.norm(wrench[3:]):.3f} Nm skew={timing['pose_force_skew_ms']:.1f} ms "
                      f"arm_status={row['arm_status']}({ARM_STATUS_NAMES.get(row['arm_status'], 'UNKNOWN')}) "
                      f"{workspace_text}")
                last_print = now
    except KeyboardInterrupt:
        outcome, reason = "stopped", "keyboard_interrupt"
        fault.set(reason)
    except Exception as exc:
        outcome, reason = "fault", str(exc)
        fault.set(reason)
        writer.metadata["last_loop_timing"] = iteration_profile
        writer.put("events", {"t_ns": time.perf_counter_ns(), "event": "fault", "reason": reason,
                              "loop_timing": iteration_profile})
    finally:
        writer.metadata["control_elapsed_s"] = (time.perf_counter_ns() - control_begin) / 1e9 if control_begin is not None else 0
        if robot and robot.motion_initialized:
            try:
                ret = robot.stop()
                writer.put("events", {"t_ns": time.perf_counter_ns(), "event": "sdk_stop", "return": ret})
                if ret != 0:
                    outcome, reason = "fault", f"sdk_stop_failed:{ret}"
                    fault.set(reason)
            except Exception as exc:
                fault.set(f"stop_error:{exc}")
                outcome, reason = "fault", f"stop_error:{exc}"
        if watchdog:
            try:
                watchdog.close()  # It also sends an independent stop when normally closing armed.
            except Exception as exc:
                outcome, reason = "fault", f"watchdog_close:{exc}"
                print(reason)
        for device in (mouse, gripper, sensor, robot):
            if device:
                try:
                    device.close()
                except Exception as exc:
                    writer.put("events", {"t_ns": time.perf_counter_ns(), "event": "close_error", "reason": str(exc)})
        sys.setswitchinterval(original_switch_interval)
        writer.close(outcome, reason)
    return writer.path, outcome, reason


def simulate(config, output, seconds=8, injected_fault=None):
    if seconds < 1:
        raise ValueError("Simulate at least one second")
    config = json.loads(json.dumps(public_config(config)))
    config["frames"]["tcp_in_flange_pose_wxyz"] = [0, 0, 0, 1, 0, 0, 0]
    config["frames"]["sensor_in_flange_pose_wxyz"] = [0, 0, 0, 1, 0, 0, 0]
    calibration = {"G_w": [0, 0, -8.9], "B": [0, 0, 9.0], "r": [0, 0, 0.06], "T_bias": [0, 0, 0]}
    compensator = WrenchCompensator(config["frames"], calibration)
    fault = FaultLatch()
    writer = EpisodeWriter(output, {"mode": "simulation", "motion_enabled": False,
                                    "config": config, "calibration": calibration,
                                    "simulation_note": "Synthetic compliant contact; not robot performance validation",
                                    "gripper_feedback_available": False}, fault.set)
    origin = np.array([0.4, 0, 0.3, 1, 0, 0, 0.0])
    actual, actual_velocity, command = origin.copy(), np.zeros(6), np.zeros(6)
    controller = AdmittanceController(config, origin)
    poses, forces = SampleBuffer(), SampleBuffer()
    base = time.perf_counter_ns()
    step_ns = 5_000_000
    robot_period = round(config["robot"]["udp_period_ms"] * 1e6)
    hex_period = round(1e9 / config["hex"]["rate_hz"])
    control_period = round(1e9 / config["controller"]["rate_hz"])
    last_robot = last_hex = last_control = -10 ** 18
    history = []
    outcome, reason = "completed", "simulation_duration"
    try:
        for step in range(round(seconds * 1e9 / step_ns)):
            elapsed_ns, now = step * step_ns, base + step * step_ns
            elapsed = elapsed_ns / 1e9
            penetration = max(0, actual[0] - (origin[0] + 0.005))
            reaction = np.zeros(6)
            reaction[0] = -max(0, 1800 * penetration + (25 * actual_velocity[0] if penetration else 0))
            if injected_fault == "hard_force" and elapsed > seconds * 0.6:
                reaction[0] = -11
            sensor_rotation = compensator.sensor_rotation(actual)
            raw = compensator.predicted_raw_gravity(actual) + np.r_[
                sensor_rotation.inv().apply(reaction[:3]), sensor_rotation.inv().apply(reaction[3:])]
            history.append((now, actual.copy(), raw.copy()))
            if elapsed_ns - last_robot >= robot_period:
                # Robot receive delay 5 ms; capture time is available only in this simulator.
                captured = history[max(0, len(history) - 2)]
                sample = {"t_ns": now, "rx_ns": now, "sim_capture_ns": captured[0], "pose": captured[1],
                          "seq": step, "joint_deg": [0] * 6, "joint_enabled": [True] * 6,
                          "parse_error": 0, "errors": [], "joint_errors": [0] * 6}
                poses.append(sample)
                writer.put("robot", sample)
                last_robot = elapsed_ns
            if elapsed_ns - last_hex >= hex_period and not (injected_fault == "hex_stale" and elapsed > seconds * 0.6):
                # HEX effective delay 10 ms, including a synthetic filter delay.
                captured = history[max(0, len(history) - 3)]
                sample = {"t_ns": now, "rx_ns": now, "sim_capture_ns": captured[0], "seq": step,
                          "counter": step, "status": 0, "raw_wrench": captured[2], "accepted": True,
                          "duplicate_total": 0, "lost_total": 0}
                forces.append(sample)
                writer.put("hex", sample)
                check_wrench(compensator.compensate(sample["raw_wrench"], captured[1]), config["safety"])
                last_hex = elapsed_ns
            if elapsed_ns - last_control >= control_period and len(history) > 4:
                dt = control_period / 1e9
                if injected_fault == "deadline" and elapsed > seconds * 0.6:
                    dt = 0.2
                p, f, wrench, timing = observation(now, config, poses, forces, compensator)
                nominal = np.array([0.006, 0, 0, 0, 0.02, 0.0]) if elapsed < seconds * 0.7 else np.array([-0.004, 0, 0, 0, -0.02, 0])
                active = 0.3 < elapsed < seconds - 0.2
                result = controller.step(p["pose"], wrench, nominal, dt, active)
                command = result["velocity"]
                writer.put("mouse", {"t_ns": now, "rx_ns": now, "axes": nominal, "buttons": int(active)})
                writer.put("control", {"t_ns": now, "dt_s": dt, **result, **timing,
                                       "actual_pose": p["pose"], "wrench": wrench, "raw_wrench": f["raw_wrench"],
                                       "phase": "contact" if penetration else "approach", "command_ret": 0,
                                       "send_start_ns": now + 100_000, "send_end_ns": now + 200_000})
                last_control = elapsed_ns
            dt_sim = step_ns / 1e9
            # Finite-bandwidth synthetic velocity plant plus a compliant wall.
            actual_velocity += ((command - actual_velocity) / 0.04 + reaction / np.array([4, 4, 4, 0.1, 0.1, 0.1])) * dt_sim
            actual = integrate_pose(actual, actual_velocity, dt_sim)
            fault.check()
    except SafetyFault as exc:
        outcome, reason = "fault", str(exc)
        writer.put("events", {"t_ns": now, "event": "simulated_fault", "reason": reason})
    finally:
        writer.close(outcome, reason)
    return writer.path, outcome, reason
