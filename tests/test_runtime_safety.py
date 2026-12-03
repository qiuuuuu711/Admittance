import json
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rm65_collect.config import default_config
from rm65_collect.control import SafetyFault
from rm65_collect.devices import HexReceiver, RealMan, SpaceMouse
from rm65_collect.geometry import WrenchCompensator
from rm65_collect.recording import EpisodeWriter, write_json
from rm65_collect.runtime import collect, observation
from rm65_collect.timing import SampleBuffer


class RuntimeSafetyTests(unittest.TestCase):
    def test_udp_placeholder_pose_cannot_pass_motion_frame_check(self):
        config = default_config()
        config["robot"].update(expected_tool_name="tool", expected_work_name="base")
        robot = RealMan(config, lambda *args: None, lambda reason: None)
        robot.metadata = {"tool": {"name": "tool", "pose": [0] * 6},
                          "work": {"name": "base", "pose": [0] * 6},
                          "initial_state": {"pose": [0.4, 0, 0.3, 0, 0, 0]}}
        robot.poses.append({"t_ns": 1, "pose": [0, 0, 0, 1, 0, 0, 0]})
        with self.assertRaisesRegex(RuntimeError, "UDP pose disagrees"):
            robot.verify_motion_frames()

    def test_real_motion_preflight_fails_before_device_import_or_connect(self):
        config = default_config()
        with patch("rm65_collect.devices.RealMan") as driver:
            with self.assertRaises(ValueError):
                collect(config, "not-created", 1, enable_motion=True)
            driver.assert_not_called()

    def test_mouse_requires_observed_release_before_deadman(self):
        config = default_config()
        config["mouse"]["activation_mode"] = "hold"
        mouse = SpaceMouse(config, lambda *args: None, lambda reason: None)
        mouse.buttons = 1
        self.assertFalse(mouse.read(time.perf_counter_ns())[1])
        mouse.saw_released = True
        self.assertTrue(mouse.read(time.perf_counter_ns())[1])
        mouse.buttons = 0
        self.assertFalse(mouse.read(time.perf_counter_ns())[1])

    def test_physical_sample_freshness_and_skew_are_not_relabelled(self):
        config = default_config()
        poses, forces = SampleBuffer(), SampleBuffer()
        now = time.perf_counter_ns()
        poses.append({"t_ns": now, "rx_ns": now, "pose": [0, 0, 0, 1, 0, 0, 0]})
        forces.append({"t_ns": now - 80_000_000, "rx_ns": now - 80_000_000,
                       "raw_wrench": [0] * 6})
        with self.assertRaisesRegex(SafetyFault, "hex_stale"):
            observation(now, config, poses, forces, None)

    def test_hard_force_packet_is_checked_between_control_ticks(self):
        config = default_config()
        config["_motion_enabled"] = True
        calibration = {"G_w": [0, 0, -9], "B": [0, 0, 9], "r": [0, 0, 0.06], "T_bias": [0, 0, 0]}
        comp = WrenchCompensator(config["frames"], calibration)
        pose = np.array([0, 0, 0, 1, 0, 0, 0.0])
        poses = SampleBuffer()
        now = time.perf_counter_ns()
        poses.append({"t_ns": now, "pose": pose})
        reasons, emitted = [], []
        receiver = HexReceiver(config, poses, comp, lambda *args: emitted.append(args), reasons.append)
        raw = comp.predicted_raw_gravity(pose) + np.array([-11, 0, 0, 0, 0, 0])
        raw_counts = np.r_[raw[:3] * 10000, raw[3:] * 100000].astype(int)
        packet = struct.pack(">III6i", 1, 1, 0, *raw_counts)
        receiver.sock = SimpleNamespace(recvfrom=lambda count: (packet, (config["hex"]["ip"], 49152)))
        receiver._run()
        self.assertTrue(any("hard_force_limit" in reason for reason in reasons))
        self.assertEqual(len(emitted), 1)

    def test_recording_corrupt_payload_is_a_fault_not_a_silent_drop(self):
        reasons = []
        with tempfile.TemporaryDirectory() as directory:
            writer = EpisodeWriter(directory, {"mode": "test"}, reasons.append)
            writer.put("control", {"bad": float("nan")})
            writer.close("fault")
            self.assertTrue(reasons)
            self.assertFalse(json.loads((writer.path / "metadata.json").read_text())["complete"])

    def _fake_devices(self, config):
        state = {"send": 0, "stop": 0, "initialized": 0}

        class Robot:
            def __init__(self, *args):
                self.poses = SimpleNamespace(velocity=lambda: np.zeros(6))
                self.motion_initialized = False
                self.metadata = {"run_mode": {"return": 0, "mode": 1, "name": "real"}}

            def start(self):
                pass

            def verify_motion_frames(self):
                pass

            def initialize_motion(self):
                self.motion_initialized = True
                state["initialized"] += 1

            def send(self, twist):
                state["send"] += 1
                return -2

            def stop(self):
                state["stop"] += 1
                self.motion_initialized = False
                return 0

            def close(self):
                pass

        class Sensor:
            def __init__(self, *args):
                self.buffer = None

            def start(self):
                pass

            def close(self):
                pass

        class Mouse(Sensor):
            def reset_activation(self):
                pass

            def control_state(self):
                return {"activation_mode": "toggle", "speed_scale": 1, "enabled": True}

            def read(self, now):
                return np.zeros(6), True, 1

        class Watchdog(Sensor):
            def __init__(self, *args):
                self.fault = threading.Event()

            def arm(self):
                pass

            def beat(self):
                pass

        def observe(now, *args):
            p = {"pose": [0.4, 0, 0.3, 1, 0, 0, 0], "joint_enabled": [True] * 6,
                 "arm_status": 0, "t_ns": now, "rx_ns": now}
            f = {"raw_wrench": [0] * 6, "seq": 1, "t_ns": now, "rx_ns": now}
            return p, f, np.zeros(6), {"robot_age_ms": 0, "hex_age_ms": 0, "pose_force_skew_ms": 0}
        return state, Robot, Sensor, Mouse, Watchdog, observe

    def test_observation_mode_never_initializes_sends_or_stops_robot(self):
        with tempfile.TemporaryDirectory() as directory:
            config = default_config()
            config["_config_dir"] = directory
            write_json(Path(directory) / config["calibration"]["file"],
                       {"G_w": [0, 0, -9], "B": [0, 0, 9], "r": [0, 0, 0.06], "T_bias": [0, 0, 0]})
            state, robot, sensor, mouse, watchdog, observe = self._fake_devices(config)
            with patch("rm65_collect.devices.RealMan", robot), patch("rm65_collect.devices.HexReceiver", sensor), \
                    patch("rm65_collect.runtime.observation", observe), patch("rm65_collect.runtime.terminal_key", return_value=None):
                path, outcome, reason = collect(config, Path(directory) / "episodes", 0.05)
            self.assertEqual(state, {"send": 0, "stop": 0, "initialized": 0})
            self.assertEqual(outcome, "truncated")

    def test_command_failure_latches_fault_stops_and_never_retries_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            config = default_config()
            config["_config_dir"] = directory
            config["frames"]["verified"] = config["calibration"]["verified"] = True
            config["gripper"]["fixed_state_confirmed"] = True
            config["robot"].update(udp_destination_ip="127.0.0.1", expected_tool_name="tool", expected_work_name="base")
            config["safety"]["startup_quiet_s"] = 0.001
            write_json(Path(directory) / config["calibration"]["file"],
                       {"G_w": [0, 0, -9], "B": [0, 0, 9], "r": [0, 0, 0.06], "T_bias": [0, 0, 0]})
            state, robot, sensor, mouse, watchdog, observe = self._fake_devices(config)
            with patch("rm65_collect.devices.RealMan", robot), patch("rm65_collect.devices.HexReceiver", sensor), \
                    patch("rm65_collect.devices.SpaceMouse", mouse), patch("rm65_collect.watchdog.ProcessWatchdog", watchdog), \
                    patch("rm65_collect.runtime.wait_velocity_ready", return_value={"pose": [0.4, 0, 0.3, 1, 0, 0, 0]}), \
                    patch("rm65_collect.runtime.observation", observe), patch("rm65_collect.runtime.terminal_key", return_value=None):
                path, outcome, reason = collect(config, Path(directory) / "episodes", 0.1, True)
            self.assertEqual(outcome, "fault")
            self.assertIn("velocity_command_return", reason)
            self.assertEqual(state["send"], 1)
            self.assertEqual(state["stop"], 1)
            self.assertTrue(json.loads((path / "metadata.json").read_text())["complete"])
