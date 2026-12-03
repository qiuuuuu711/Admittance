import re
import socket
import struct
import threading
import time

import numpy as np

from .config import velocity_stream_settings
from .control import SafetyFault, check_wrench
from .geometry import cap_norm, pose_error, pose_from_rpy, quaternion, rotation
from .timing import SampleBuffer


def active_robot_errors(codes, count=None):
    """Return active errors, preserving nonzero/unknown codes for fail-closed checks.

    The controller may report err_len=1 with code 0 (normal). SDK 1.1.6
    converts dictionary codes to decimal strings; UDP ctypes fields are ints.
    err_len counts returned entries, not active faults. Only explicit integer
    zero or zero-only decimal/hex strings are removed.
    """
    if codes is None or isinstance(codes, (str, bytes)):
        raise ValueError("Robot error codes must be an array")
    values = list(codes)
    if count is None:
        count = len(values)
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
        raise ValueError("Robot error count must be an integer")
    if not 0 <= count <= len(values):
        raise ValueError("Robot error count exceeds the supplied array")
    active = []
    for code in values[:count]:
        integer_zero = (isinstance(code, (int, np.integer))
                        and not isinstance(code, (bool, np.bool_)) and code == 0)
        string_zero = isinstance(code, str) and re.fullmatch(r"(?:0[xX])?0+", code.strip()) is not None
        if not (integer_zero or string_zero):
            active.append(code)
    return active


def parse_hex_packet(data):
    if len(data) < 36:
        raise ValueError("Truncated HEX packet")
    seq, counter, status = struct.unpack(">III", data[:12])
    values = np.asarray(struct.unpack(">6i", data[12:36]), dtype=float)
    return seq, counter, status, np.r_[values[:3] / 10000.0, values[3:] / 100000.0]


class SequenceCounter:
    def __init__(self):
        self.last = None
        self.duplicates = self.out_of_order = self.lost = 0

    def accept(self, seq):
        if self.last is None:
            self.last = seq
            return True
        difference = (seq - self.last) & 0xFFFFFFFF
        if difference == 0:
            self.duplicates += 1
            return False
        if difference >= 0x80000000:
            self.out_of_order += 1
            return False
        self.lost += difference - 1
        self.last = seq
        return True


class HexReceiver:
    def __init__(self, config, poses, compensator, emit, fault):
        self.config, self.poses, self.compensator = config, poses, compensator
        self.emit, self.fault = emit, fault
        self.buffer = SampleBuffer()
        self.counter = SequenceCounter()
        self.done = threading.Event()
        self.sock = None
        self.thread = None

    def _command(self, command, value=0):
        self.sock.sendto(struct.pack(">HHI", 0x1234, command, value),
                         (self.config["hex"]["ip"], self.config["hex"]["port"]))

    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.1)
        for command, value in ((0x82, 1000 // self.config["hex"]["rate_hz"]),
                               (0x81, self.config["hex"]["filter_index"]), (2, 0xFFFFFFFF)):
            self._command(command, value)
            time.sleep(0.005)
        self.thread = threading.Thread(target=self._run, name="hex-new-packets", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.done.is_set():
                try:
                    packet, sender = self.sock.recvfrom(256)
                except socket.timeout:
                    continue
                rx = time.perf_counter_ns()  # New network packet only, never on cache reads.
                if sender[0] != self.config["hex"]["ip"]:
                    continue
                seq, counter, status, raw = parse_hex_packet(packet)
                accepted = self.counter.accept(seq)
                sample = {"t_ns": rx - round(self.config["timing"]["hex_delay_ms"] * 1e6),
                          "rx_ns": rx, "seq": seq, "counter": counter, "status": status,
                          "raw_wrench": raw, "accepted": accepted,
                          "duplicate_total": self.counter.duplicates,
                          "out_of_order_total": self.counter.out_of_order, "lost_total": self.counter.lost}
                self.emit("hex", sample)
                if not accepted:
                    if self.counter.out_of_order:
                        self.fault("hex_sequence_reset_or_out_of_order")
                    continue
                if status not in self.config["hex"]["allowed_status"]:
                    self.fault(f"hex_status:{status}")
                    continue
                check_wrench(raw, self.config["safety"], raw=True)
                self.buffer.append(sample)
                # Check EVERY new force packet, not only whichever packet a 50 Hz loop sees.
                pose = self.poses.pose_at(sample["t_ns"], round(self.config["safety"]["max_robot_age_s"] * 1e9), True)
                if pose is not None and self.config.get("_motion_enabled", False):
                    net = self.compensator.compensate(raw, pose[0])
                    check_wrench(net, self.config["safety"])
        except Exception as exc:
            if not self.done.is_set():
                self.fault(f"hex_receiver:{exc}")

    def close(self):
        self.done.set()
        if self.sock:
            try:
                self._command(0)
            except OSError:
                pass
        if self.thread:
            self.thread.join(timeout=1)
        if self.sock:
            self.sock.close()


def decode_mouse_report(data):
    if not data:
        return []
    values = []
    if data[0] in (1, 2) and len(data) >= 7:
        values.append(("translation" if data[0] == 1 else "rotation", struct.unpack("<3h", bytes(data[1:7]))))
        if data[0] == 1 and len(data) >= 13:
            values.append(("rotation", struct.unpack("<3h", bytes(data[7:13]))))
    elif data[0] == 3 and len(data) >= 2:
        # This project's controls use the first eight button bits, not report padding.
        values.append(("buttons", int(data[1])))
    return values


class SpaceMouse:
    def __init__(self, config, emit, fault):
        self.config, self.emit, self.fault = config, emit, fault
        self.lock, self.done = threading.Lock(), threading.Event()
        self.axes = np.zeros(6)
        self.axis_times = np.zeros(2, dtype=np.int64)
        self.buttons = 0
        self.health_ns = time.perf_counter_ns()
        self.saw_released = False
        self.toggle_enabled = False
        self.last_toggle_ns = -10**18
        self.speed_scale = float(config["mouse"].get("speed_scale_initial", 1.0))
        self.device = self.thread = None

    def reset_activation(self):
        """Discard startup presses; a held button cannot enable after the handshake."""
        with self.lock:
            self.toggle_enabled = False
            self.saw_released = not bool(self.buttons & (1 << self.config["mouse"]["deadman_bit"]))
            self.last_toggle_ns = -10**18

    def _control_state_locked(self):
        c = self.config["mouse"]
        mode = c.get("activation_mode", "toggle")
        enabled = self.toggle_enabled if mode == "toggle" else (
            self.saw_released and bool(self.buttons & (1 << c["deadman_bit"])))
        return {"activation_mode": mode, "enabled": bool(enabled), "speed_scale": self.speed_scale,
                "linear_limit_m_s": min(c["max_linear_speed_m_s"] * self.speed_scale,
                                          self.config["controller"]["speed_m_s"]),
                "angular_limit_rad_s": min(c["max_angular_speed_rad_s"] * self.speed_scale,
                                             self.config["controller"]["speed_rad_s"])}

    def control_state(self):
        with self.lock:
            return self._control_state_locked()

    def adjust_speed(self, direction):
        c = self.config["mouse"]
        with self.lock:
            self.speed_scale = float(np.clip(self.speed_scale + direction * c.get("speed_scale_step", 0.25),
                                             c.get("speed_scale_min", 0.25), c.get("speed_scale_max", 1.5)))
            state = self._control_state_locked()
        self.emit("events", {"t_ns": time.perf_counter_ns(), "event": "mouse_speed_changed", **state})
        return state

    def accept_report(self, report, now):
        """Process button edges in the HID thread so brief clicks are not lost at 50 Hz."""
        stopped = False
        changed = None
        with self.lock:
            self.health_ns = now
            for kind, values in decode_mouse_report(report):
                if kind == "buttons":
                    previous, self.buttons = self.buttons, values
                    activation_mask = 1 << self.config["mouse"]["deadman_bit"]
                    stopped = bool(values & (1 << self.config["mouse"]["stop_bit"]))
                    if stopped:
                        self.toggle_enabled = False
                    if not values & activation_mask:
                        self.saw_released = True
                    rising = bool(values & activation_mask) and not bool(previous & activation_mask)
                    debounce_ns = round(self.config["mouse"].get("toggle_debounce_s", 0.15) * 1e9)
                    if (rising and self.saw_released and not stopped
                            and now - self.last_toggle_ns >= debounce_ns
                            and self.config["mouse"].get("activation_mode", "toggle") == "toggle"):
                        self.toggle_enabled = not self.toggle_enabled
                        self.last_toggle_ns = now
                        changed = self.toggle_enabled
                else:
                    group = 0 if kind == "translation" else 1
                    self.axes[group * 3:group * 3 + 3] = values
                    self.axis_times[group] = now
            row = {"t_ns": now, "rx_ns": now, "axes": self.axes.copy(), "buttons": self.buttons,
                   "report_len": len(report), "report_prefix_hex": bytes(report[:13]).hex(),
                   **self._control_state_locked()}
        if report:
            self.emit("mouse", row)
        if changed is not None:
            self.emit("events", {"t_ns": now, "event": "mouse_activation_changed", "enabled": changed})
        if stopped:
            self.fault("spacemouse_stop_button")

    def start(self):
        import hid
        candidates = [entry for entry in hid.enumerate() if entry.get("vendor_id") == self.config["mouse"]["vendor_id"]
                      and entry.get("usage_page") == 1 and entry.get("usage") == 8]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected exactly one SpaceMouse, found {len(candidates)}; close 3DxWare")
        self.device = hid.device()
        self.device.open_path(candidates[0]["path"])
        self.device.set_nonblocking(True)
        self.thread = threading.Thread(target=self._run, name="spacemouse-input", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            last_probe = 0
            while not self.done.is_set():
                report = self.device.read(96)
                now = time.perf_counter_ns()
                if now - last_probe > 500_000_000:
                    self.device.get_product_string()  # Detect unplug even when the axes are quiet.
                    last_probe = now
                self.accept_report(report, now)
                time.sleep(0.001)
        except Exception as exc:
            with self.lock:
                self.toggle_enabled = False
            if not self.done.is_set():
                self.fault(f"spacemouse_disconnect:{exc}")

    def read(self, now_ns):
        with self.lock:
            if now_ns - self.health_ns > 250_000_000:
                self.toggle_enabled = False
                raise SafetyFault("spacemouse_reader_stale")
            axes, times, buttons = self.axes.copy(), self.axis_times.copy(), self.buttons
            state = self._control_state_locked()
        for group in range(2):
            if now_ns - times[group] > self.config["mouse"]["axis_timeout_s"] * 1e9:
                axes[group * 3:group * 3 + 3] = 0
        c = self.config["mouse"]
        scaled = np.sign(axes) * np.maximum(np.abs(axes) - c["axis_deadzone"], 0) / max(1, c["full_scale"] - c["axis_deadzone"])
        scaled = np.clip(scaled, -1, 1)
        align = np.asarray(c["axis_rotation"])
        twist = np.r_[cap_norm(align @ scaled[:3] * state["linear_limit_m_s"], state["linear_limit_m_s"]),
                      cap_norm(align @ scaled[3:] * state["angular_limit_rad_s"], state["angular_limit_rad_s"])]
        return twist, state["enabled"], buttons

    def close(self):
        self.done.set()
        with self.lock:
            self.toggle_enabled = False
        if self.thread:
            self.thread.join(timeout=1)
        if self.device:
            self.device.close()


def sdk_frame_pose(frame):
    values = frame["pose"]
    return pose_from_rpy(values) if len(values) == 6 else np.asarray(values)


class RealMan:
    def __init__(self, config, emit, fault):
        self.config, self.emit, self.fault = config, emit, fault
        self.poses = SampleBuffer()
        self.sdk = self.arm = self.callback = self.old_udp = None
        self.motion_initialized = False
        self.motion_starting = False
        self.stopping = False
        self.sequence = 0
        self.closing = False
        self.metadata = {}
        self.velocity_high_follow = config["robot"].get("velocity_high_follow", True)

    def start(self):
        from Robotic_Arm import rm_robot_interface as sdk
        self.sdk = sdk
        self.arm = sdk.RoboticArm(sdk.rm_thread_mode_e.RM_TRIPLE_MODE_E)
        handle = self.arm.rm_create_robot_arm(self.config["robot"]["ip"], self.config["robot"]["port"],
                                              self.config["robot"]["connection_level"])
        if handle.id <= 0:
            raise RuntimeError("RM connection failed")
        self.metadata["arm_dof"] = int(self.arm.arm_dof)
        self.metadata["controller_generation"] = int(self.arm.robot_controller_version)
        if self.arm.arm_dof != 6:
            raise RuntimeError("This collection profile requires a six-DOF RM65")
        mode_ret, mode = self.arm.rm_get_arm_run_mode()
        self.metadata["run_mode"] = {"return": mode_ret, "mode": mode,
                                     "name": {0: "simulation", 1: "real"}.get(mode, "unknown")}
        for method, name in (("rm_get_current_tool_frame", "tool"), ("rm_get_current_work_frame", "work")):
            ret, frame = getattr(self.arm, method)()
            if ret != 0:
                raise RuntimeError(f"{method} returned {ret}")
            self.metadata[name] = frame
        ret, state = self.arm.rm_get_current_arm_state()
        if ret != 0:
            raise RuntimeError(f"Initial RM state invalid: {ret}, {state}")
        error_state = state.get("err", {})
        if active_robot_errors(error_state.get("err", []), error_state.get("err_len")):
            raise RuntimeError(f"Initial RM state invalid: {ret}, {state}")
        self.metadata["initial_state"] = state
        ret, old = self.arm.rm_get_realtime_push()
        if ret != 0:
            raise RuntimeError("Cannot snapshot existing UDP configuration")
        self.old_udp = old
        self.callback = sdk.rm_realtime_arm_state_callback_ptr(self._on_state)
        self.arm.rm_realtime_arm_state_call_back(self.callback)
        ip = self.config["robot"]["udp_destination_ip"]
        if not ip:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect((self.config["robot"]["ip"], self.config["robot"]["port"]))
                ip = probe.getsockname()[0]
        custom = sdk.rm_udp_custom_config_t(joint_speed=1, arm_current_status=1,
                                            lift_state=0, expand_state=0, hand_state=0,
                                            aloha_state=0, plus_base=0, plus_state=0)
        cfg = sdk.rm_realtime_push_config_t(self.config["robot"]["udp_period_ms"] // 5,
                                            True, self.config["robot"]["udp_port"], -1, ip, custom)
        ret = self.arm.rm_set_realtime_push(cfg)
        if ret != 0:
            raise RuntimeError(f"UDP configuration failed: {ret}")
        self.metadata["udp_destination_ip"] = ip

    def _on_state(self, state):
        if self.closing:
            return
        try:
            rx = time.perf_counter_ns()
            self.sequence += 1
            pose = state.waypoint
            position = [pose.position.x, pose.position.y, pose.position.z]
            q = np.array([pose.quaternion.w, pose.quaternion.x, pose.quaternion.y, pose.quaternion.z])
            if np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) < 0.05:
                actual = np.r_[position, quaternion(rotation(q))]
            else:
                actual = pose_from_rpy(position + [pose.euler.rx, pose.euler.ry, pose.euler.rz])
            reported_error_count = int(state.err.err_len)
            reported_errors = list(state.err.err)[:reported_error_count]
            errors = active_robot_errors(state.err.err, reported_error_count)
            joint_errors = list(state.joint_status.joint_err_code)[:6]
            sample = {"t_ns": rx - round(self.config["timing"]["robot_delay_ms"] * 1e6),
                      "rx_ns": rx, "seq": self.sequence, "pose": actual,
                      "joint_deg": list(state.joint_status.joint_position)[:6],
                      "joint_speed_deg_s": list(state.joint_status.joint_speed)[:6],
                      "joint_enabled": list(state.joint_status.joint_en_flag)[:6],
                      "joint_errors": joint_errors, "errors": errors,
                      "reported_errors": reported_errors, "reported_error_count": reported_error_count,
                      "parse_error": state.errCode, "arm_status": state.arm_current_status}
            self.emit("robot", sample)
            if state.arm_ip.decode().strip("\x00") != self.config["robot"]["ip"]:
                self.fault("unexpected_robot_source")
                return
            if state.errCode or errors or any(joint_errors) or not np.isfinite(actual).all():
                details = {"robot_rx_ns": rx, "robot_seq": self.sequence,
                           "arm_status": int(state.arm_current_status), "parse_error": int(state.errCode),
                           "errors": errors, "joint_errors": joint_errors,
                           "joint_errors_hex": [f"0x{int(code):04X}" for code in joint_errors],
                           "position_step_joints": [i + 1 for i, code in enumerate(joint_errors) if int(code) & 0x4000],
                           "finite_pose": bool(np.isfinite(actual).all()),
                           "phase": "velocity_arming" if self.motion_starting else
                                    "velocity_control" if self.motion_initialized else "observation_or_preflight"}
                self.metadata["last_robot_fault"] = details
                reason = (f"robot_error_or_invalid_state: phase={details['phase']} "
                          f"arm_status={details['arm_status']} parse_error={details['parse_error']} "
                          f"errors={errors} joint_errors={joint_errors} "
                          f"position_step_joints={details['position_step_joints']}")
                self.fault(reason)
                self.emit("events", {"t_ns": rx, "event": "robot_fault_feedback", **details})
                return
            allowed_status = (0, 9, 17) if self.motion_starting else (0, 17)
            if self.motion_initialized and not self.stopping and state.arm_current_status not in allowed_status:
                self.fault(f"robot_left_velocity_mode:{state.arm_current_status}")
                return
            previous = self.poses.latest()
            if previous:
                change = pose_error(actual, previous["pose"])
                if np.linalg.norm(change[:3]) > self.config["safety"]["pose_jump_m"] or np.linalg.norm(change[3:]) > self.config["safety"]["pose_jump_rad"]:
                    self.fault("robot_pose_jump")
                    return
            self.poses.append(sample)
        except Exception as exc:
            self.fault(f"robot_callback:{exc}")

    def verify_motion_frames(self):
        for kind in ("tool", "work"):
            expected = self.config["robot"][f"expected_{kind}_name"]
            frame = self.metadata[kind]
            name = frame.get("name", frame.get("frame_name", ""))
            if name != expected:
                raise RuntimeError(f"Active {kind} frame {name!r} != configured {expected!r}")
        work = sdk_frame_pose(self.metadata["work"])
        if np.linalg.norm(pose_error(work, [0, 0, 0, 1, 0, 0, 0])) > 1e-5:
            raise RuntimeError("This version requires the active work frame to coincide with base")
        tool = sdk_frame_pose(self.metadata["tool"])
        error = pose_error(tool, self.config["frames"]["tcp_in_flange_pose_wxyz"])
        if np.linalg.norm(error[:3]) > 0.0005 or np.linalg.norm(error[3:]) > 0.002:
            raise RuntimeError("Pendant TCP does not match configured tcp_in_flange_pose_wxyz")
        latest = self.poses.latest()
        if latest is None:
            raise RuntimeError("No valid UDP pose")
        initial = pose_from_rpy(self.metadata["initial_state"]["pose"])
        mismatch = pose_error(latest["pose"], initial)
        if np.linalg.norm(mismatch[:3]) > self.config["safety"]["pose_jump_m"] or np.linalg.norm(mismatch[3:]) > self.config["safety"]["pose_jump_rad"]:
            raise RuntimeError("UDP pose disagrees with startup TCP state; restart from a stationary setup")

    def initialize_motion(self):
        if self.motion_initialized:
            raise SafetyFault("motion_session_already_initialized")
        settings = velocity_stream_settings(self.config)
        self.velocity_high_follow = settings["high_follow"]
        self.metadata["velocity_stream_settings"] = settings
        self.motion_starting = True
        try:
            # End the previous controller motion state without issuing a velocity
            # packet that could re-enter an old internal velocity target.
            self.stopping = True
            stop_ret = self.arm.rm_set_arm_stop()
            self.metadata["new_session_stop"] = {"return": stop_ret, "t_ns": time.perf_counter_ns()}
            if stop_ret != 0:
                raise SafetyFault(f"new_session_stop_failed:{stop_ret}")
            state_ret, state = self.arm.rm_get_current_arm_state()
            if state_ret != 0:
                raise SafetyFault(f"new_session_state_unavailable:{state_ret}")
            error_state = state.get("err", {})
            if active_robot_errors(error_state.get("err", []), error_state.get("err_len")):
                raise SafetyFault(f"new_session_robot_errors:{error_state}")
            anchor = pose_from_rpy(state["pose"])
            if not np.isfinite(anchor).all():
                raise SafetyFault("new_session_nonfinite_pose")
            latest = self.poses.latest()
            if latest is None or latest.get("arm_status") not in (0, 9) or not all(latest["joint_enabled"]):
                raise SafetyFault("new_session_robot_not_stopped_or_enabled")
            age = (time.perf_counter_ns() - latest["t_ns"]) / 1e9
            if not 0 <= age <= self.config["safety"]["max_robot_age_s"]:
                raise SafetyFault(f"new_session_feedback_expired: age_ms={age * 1000:.3f}")
            mismatch = pose_error(anchor, latest["pose"])
            if (np.linalg.norm(mismatch[:3]) > self.config["safety"].get("arming_max_translation_m", .001)
                    or np.linalg.norm(mismatch[3:]) > self.config["safety"].get("arming_max_rotation_rad", .01)):
                raise SafetyFault("new_session_tcp_udp_mismatch")
            self.metadata["motion_session_state"] = state
            self.metadata["motion_session_anchor_pose"] = anchor.tolist()
            self.metadata["motion_session_source"] = "current_tcp_read_after_stop; no previous episode restored"
            ret = self.arm.rm_set_movev_canfd_init(settings["avoid_singularity_flag"], settings["frame_type"],
                                                  settings["period_ms"])
        except Exception:
            self.motion_starting = False
            raise
        self.metadata["velocity_initialization_return"] = ret
        if ret != 0:
            self.motion_starting = False
            raise RuntimeError(f"Velocity streaming initialization failed: {ret}")
        self.motion_initialized = True
        self.stopping = False

    def confirm_motion_ready(self):
        latest = self.poses.latest()
        if not self.motion_initialized or not latest or latest.get("arm_status") not in (0, 17):
            raise SafetyFault("velocity_mode_not_confirmed")
        if not all(latest["joint_enabled"]):
            raise SafetyFault("joint_not_enabled")
        self.motion_starting = False
        self.metadata["velocity_ready_robot_rx_ns"] = latest["rx_ns"]

    def send(self, twist):
        if not self.motion_initialized:
            raise RuntimeError("Motion was not initialized")
        twist = np.asarray(twist, dtype=float)
        if twist.shape != (6,) or not np.isfinite(twist).all():
            raise SafetyFault("invalid_velocity_command")
        if np.any(twist != 0):
            latest = self.poses.latest()
            if self.motion_starting:
                raise SafetyFault("nonzero_velocity_before_ready")
            if not latest or latest.get("arm_status") not in (0, 17):
                raise SafetyFault("nonzero_velocity_in_stopped_state")
        return self.arm.rm_movev_canfd(twist.tolist(), self.velocity_high_follow, 0, 0)

    def stop(self):
        if self.arm and self.motion_initialized:
            self.stopping = True
            result = self.arm.rm_set_arm_stop()
            self.metadata["last_stop"] = {"zero_velocity_return": None, "arm_stop_return": result,
                                          "policy": "direct_stop_without_velocity_reentry"}
            if result == 0:
                self.motion_initialized = False
                self.motion_starting = False
            return result
        return None

    def close(self):
        self.closing = True
        if self.arm:
            try:
                if self.old_udp:
                    c = self.old_udp
                    custom = self.sdk.rm_udp_custom_config_t(**c["custom_config"])
                    ret = self.arm.rm_set_realtime_push(self.sdk.rm_realtime_push_config_t(
                        c["cycle"], c["enable"], c["port"], c["force_coordinate"], c["ip"], custom))
                    if ret != 0:
                        raise RuntimeError(f"UDP restoration failed: {ret}")
            finally:
                self.arm.rm_delete_robot_arm()
