"""Startup failure explanations and command-free rejection using fake devices."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from rm65_collect.config import default_config
from rm65_collect.control import SafetyFault
from rm65_collect.recording import load_jsonl, write_json
from rm65_collect.runtime import collect, require_real_run_mode, startup_readiness, startup_status_text


class StartupDiagnosticsTests(unittest.TestCase):
    def snapshot(self, status=0, wrench=None, velocity=None, enabled=None, motion=True, gripper=True):
        return startup_readiness(
            {"arm_status": status, "joint_enabled": [True] * 6 if enabled is None else enabled},
            np.zeros(6) if wrench is None else wrench, np.zeros(6) if velocity is None else velocity,
            default_config()["safety"], motion, gripper)

    def test_idle_and_stop_may_attempt_arming_but_stop_cannot_finish_arming(self):
        self.assertTrue(self.snapshot()["ready"])
        stopped = self.snapshot(9)
        self.assertTrue(stopped["ready"])
        self.assertIn("arm_status=9(STOP)", startup_status_text(stopped))
        stream = startup_readiness({"arm_status": 9, "joint_enabled": [True] * 6}, np.zeros(6),
                                   np.zeros(6), default_config()["safety"], True, stage="velocity_arming")
        self.assertEqual(stream["blocked_by"], ["arm_stream_ready"])

    def test_pause_movement_and_unknown_status_still_block_motion(self):
        for status in (1, 10, 11, 14, 17, 99):
            with self.subTest(status=status):
                self.assertEqual(self.snapshot(status)["blocked_by"], ["arm_startable"])
        self.assertEqual(self.snapshot(99)["arm_status_name"], "UNKNOWN")

    def test_each_original_threshold_and_joint_or_gripper_gate_still_applies(self):
        cases = [({"wrench": [1.5, 0, 0, 0, 0, 0]}, "unloaded_force"),
                 ({"wrench": [0, 0, 0, 0.12, 0, 0]}, "unloaded_torque"),
                 ({"velocity": [0.001, 0, 0, 0, 0, 0]}, "stationary"),
                 ({"enabled": [True] * 5 + [False]}, "joints_enabled"),
                 ({"gripper": False}, "gripper_ready")]
        for kwargs, condition in cases:
            with self.subTest(condition=condition):
                self.assertEqual(self.snapshot(**kwargs)["blocked_by"], [condition])

    def test_observation_reports_stop_but_does_not_require_motion_readiness(self):
        result = self.snapshot(9, wrench=[20, 0, 0, 0, 0, 0], motion=False)
        self.assertTrue(result["ready"])
        self.assertEqual(result["arm_status"], 9)
        self.assertFalse(self.snapshot(9, motion=False, gripper=False)["ready"])

    def test_missing_stream_diagnostic_retains_specific_error(self):
        text = startup_status_text({"blocked_by": ["hex_stale_or_future_timestamp"],
                                    "quiet_elapsed_s": 0, "quiet_required_s": 1})
        self.assertIn("hex_stale_or_future_timestamp", text)
        self.assertIn("quiet=0.00/1.00 s", text)

    def test_real_mode_required_and_missing_or_failed_queries_fail_closed(self):
        require_real_run_mode({"return": 0, "mode": 1})
        for value in (None, {}, {"return": -2, "mode": 1}, {"return": 0, "mode": 0},
                      {"return": 0, "mode": 99}):
            with self.subTest(value=value), self.assertRaises(SafetyFault):
                require_real_run_mode(value)

    def run_fake_collection(self, directory, mode=1, arm_status=9, observation_fault=None):
        config = default_config()
        config["_config_dir"] = directory
        config["frames"]["verified"] = config["calibration"]["verified"] = True
        config["gripper"]["fixed_state_confirmed"] = True
        config["robot"].update(udp_destination_ip="127.0.0.1", expected_tool_name="tool", expected_work_name="base")
        write_json(Path(directory) / config["calibration"]["file"],
                   {"G_w": [0, 0, -9], "B": [0, 0, 9], "r": [0, 0, 0.06], "T_bias": [0, 0, 0]})
        robot, sensor, mouse, watchdog = MagicMock(), MagicMock(), MagicMock(), MagicMock()
        watchdog.fault = threading.Event()
        robot.metadata = {"run_mode": {"return": 0, "mode": mode}}
        robot.motion_initialized = False
        robot.poses.velocity.return_value = np.zeros(6)
        robot.initialize_motion.side_effect = lambda: setattr(robot, "motion_initialized", True)
        robot.send.return_value = 0
        def stop():
            robot.motion_initialized = False
            return 0
        robot.stop.side_effect = stop

        def observe(now, *args):
            if observation_fault:
                raise SafetyFault(observation_fault)
            pose = {"arm_status": arm_status, "joint_enabled": [True] * 6,
                    "pose": [0.4, 0, 0.3, 1, 0, 0, 0], "t_ns": now, "rx_ns": now}
            force = {"raw_wrench": [0] * 6, "t_ns": now, "rx_ns": now}
            return pose, force, np.zeros(6), {"robot_age_ms": 0, "hex_age_ms": 0, "pose_force_skew_ms": 0}

        ticks = iter(np.arange(0, 50, 0.25))
        fake_time = SimpleNamespace(monotonic=lambda: float(next(ticks)),
                                    perf_counter_ns=time.perf_counter_ns, sleep=lambda _: None)
        with patch("rm65_collect.devices.RealMan", return_value=robot), \
                patch("rm65_collect.devices.HexReceiver", return_value=sensor) as hex_factory, \
                patch("rm65_collect.devices.SpaceMouse", return_value=mouse), \
                patch("rm65_collect.watchdog.ProcessWatchdog", return_value=watchdog), \
                patch("rm65_collect.runtime.observation", observe), \
                patch("rm65_collect.runtime.time", fake_time), patch("builtins.print"):
            path, outcome, reason = collect(config, Path(directory) / "episodes", 10, enable_motion=True)
        for call in robot.send.call_args_list:
            np.testing.assert_array_equal(call.args[0], np.zeros(6))
        robot.confirm_motion_ready.assert_not_called()
        return path, outcome, reason, hex_factory, robot

    def test_persistent_stop_times_out_after_zero_only_arming_and_requests_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            path, outcome, reason, _, robot = self.run_fake_collection(directory)
            self.assertEqual(outcome, "fault")
            self.assertIn("arm_status=9(STOP)", reason)
            self.assertIn("velocity_arming_timeout", reason)
            self.assertIn("arm_stream_ready", reason)
            rows = load_jsonl(path / "startup.jsonl")
            self.assertGreater(len(rows), 1)
            self.assertTrue(any(row["stage"] == "preflight" and row["ready"] for row in rows))
            self.assertTrue(all(not row["ready"] for row in rows if row["stage"] == "velocity_arming"))
            metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["startup_diagnostics"]["arm_status"], 9)
            self.assertFalse((path / "control.jsonl").exists())
            self.assertTrue(load_jsonl(path / "arming.jsonl"))
            robot.initialize_motion.assert_called_once()
            robot.stop.assert_called_once()

    def test_simulation_mode_rejected_before_hex_or_velocity_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path, outcome, reason, hex_factory, robot = self.run_fake_collection(directory, mode=0)
            self.assertEqual(outcome, "fault")
            self.assertIn("controller_not_in_real_mode:0", reason)
            hex_factory.assert_not_called()
            self.assertFalse((path / "control.jsonl").exists())
            robot.initialize_motion.assert_not_called()
            robot.send.assert_not_called()

    def test_stream_timeout_keeps_the_original_specific_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path, outcome, reason, _, robot = self.run_fake_collection(directory, observation_fault="missing_robot_or_hex")
            self.assertEqual(outcome, "fault")
            self.assertIn("blocked=missing_robot_or_hex", reason)
            self.assertEqual(load_jsonl(path / "startup.jsonl")[-1]["observation_error"], "missing_robot_or_hex")
            robot.initialize_motion.assert_not_called()
            robot.send.assert_not_called()
