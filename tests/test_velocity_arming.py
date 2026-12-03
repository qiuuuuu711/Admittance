"""Zero-only startup handshake and driver guards; all devices are fake."""
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from rm65_collect.config import default_config
from rm65_collect.control import SafetyFault
from rm65_collect.devices import RealMan
from rm65_collect.runtime import FaultLatch, startup_readiness, wait_velocity_ready


class FakeClock:
    def __init__(self):
        self.seconds = 10.0

    def monotonic(self):
        return self.seconds

    def perf_counter_ns(self):
        return round(self.seconds * 1e9)

    def sleep(self, seconds):
        self.seconds += seconds


class VelocityArmingTests(unittest.TestCase):
    def driver(self):
        robot = RealMan(default_config(), lambda *args: None, lambda reason: None)
        robot.arm = MagicMock()
        robot.arm.rm_set_movev_canfd_init.return_value = 0
        robot.arm.rm_movev_canfd.return_value = 0
        robot.arm.rm_set_arm_stop.return_value = 0
        robot.arm.rm_get_current_arm_state.return_value = (0, {
            "pose": [.4, 0, .3, 0, 0, 0], "joint": [0] * 6, "err": {"err_len": 1, "err": ["0"]}})
        self.append_state(robot, 9)
        return robot

    def append_state(self, robot, status, timestamp=None):
        timestamp = time.perf_counter_ns() if timestamp is None else timestamp
        robot.poses.append({"t_ns": timestamp, "rx_ns": timestamp, "arm_status": status,
                            "joint_enabled": [True] * 6, "pose": [.4, 0, .3, 1, 0, 0, 0]})

    def test_driver_rejects_nonzero_until_feedback_confirmed(self):
        robot = self.driver()
        self.append_state(robot, 9)
        robot.initialize_motion()
        self.assertTrue(robot.motion_starting)
        self.assertEqual(robot.send(np.zeros(6)), 0)
        with self.assertRaisesRegex(SafetyFault, "nonzero_velocity_before_ready"):
            robot.send([0.001, 0, 0, 0, 0, 0])
        with self.assertRaisesRegex(SafetyFault, "velocity_mode_not_confirmed"):
            robot.confirm_motion_ready()
        self.append_state(robot, 17)
        robot.confirm_motion_ready()
        self.assertFalse(robot.motion_starting)
        self.assertEqual(robot.send([0.001, 0, 0, 0, 0, 0]), 0)
        self.append_state(robot, 9)
        with self.assertRaisesRegex(SafetyFault, "nonzero_velocity_in_stopped_state"):
            robot.send([0.001, 0, 0, 0, 0, 0])
        robot.arm.rm_set_arm_continue.assert_not_called()
        robot.arm.rm_set_arm_emergency_stop.assert_not_called()

    def test_failed_initialization_cannot_send_or_confirm(self):
        robot = self.driver()
        robot.arm.rm_set_movev_canfd_init.return_value = -2
        with self.assertRaisesRegex(RuntimeError, "initialization failed"):
            robot.initialize_motion()
        self.assertFalse(robot.motion_initialized)
        self.assertFalse(robot.motion_starting)
        with self.assertRaises(RuntimeError):
            robot.send(np.zeros(6))
        robot.arm.rm_movev_canfd.assert_not_called()

    def test_invalid_velocity_never_reaches_sdk(self):
        robot = self.driver()
        robot.initialize_motion()
        for value in ([0] * 5, [float("nan")] * 6, [float("inf")] * 6):
            with self.subTest(value=value), self.assertRaises(SafetyFault):
                robot.send(value)
        robot.arm.rm_movev_canfd.assert_not_called()

    def test_new_stop_after_arming_is_still_latched_by_udp_callback(self):
        reasons = []
        config = default_config()
        robot = RealMan(config, lambda *args: None, reasons.append)
        robot.motion_initialized = True
        robot.motion_starting = True
        state = SimpleNamespace(
            waypoint=SimpleNamespace(position=SimpleNamespace(x=0.4, y=0, z=0.3),
                                     quaternion=SimpleNamespace(w=1, x=0, y=0, z=0)),
            err=SimpleNamespace(err_len=1, err=[0] * 24),
            joint_status=SimpleNamespace(joint_err_code=[0] * 6, joint_position=[0] * 6,
                                         joint_speed=[0] * 6, joint_en_flag=[True] * 6),
            errCode=0, arm_current_status=9, arm_ip=config["robot"]["ip"].encode())
        robot._on_state(state)
        self.assertFalse(reasons)
        self.assertIsNotNone(robot.poses.latest())
        state.arm_current_status = 17
        robot._on_state(state)
        robot.confirm_motion_ready()
        state.arm_current_status = 9
        robot._on_state(state)
        self.assertIn("robot_left_velocity_mode:9", reasons)

    def handshake(self, status_fn, stale_feedback=False, send_ret=0, force=0):
        clock, robot, writer, watchdog = FakeClock(), MagicMock(), MagicMock(), MagicMock()
        writer.metadata = {}
        robot.poses.velocity.return_value = np.zeros(6)
        robot.send.return_value = send_ret
        watchdog.fault = threading.Event()
        fault = FaultLatch()
        config = default_config()
        config["safety"]["startup_quiet_s"] = 0.1

        def observe(now, *args):
            pose = {"arm_status": status_fn(robot.send.call_count), "joint_enabled": [True] * 6,
                    "rx_ns": 1 if stale_feedback else now,
                    "pose": [0.4, 0, 0.3, 1, 0, 0, 0]}
            return pose, {}, np.array([force, 0, 0, 0, 0, 0]), {"pose_force_skew_ms": 0}

        error = result = None
        with patch("rm65_collect.runtime.time", clock), patch("rm65_collect.runtime.observation", observe), \
                patch("rm65_collect.runtime.terminal_key", return_value=None), patch("builtins.print"):
            try:
                result = wait_velocity_ready(config, robot, SimpleNamespace(buffer=None), None,
                                             writer, fault, watchdog)
            except SafetyFault as exc:
                error = str(exc)
        for call in robot.send.call_args_list:
            np.testing.assert_array_equal(call.args[0], np.zeros(6))
        return result, error, robot, writer

    def test_stop_to_velocity_transition_completes_using_only_zeros(self):
        result, error, robot, writer = self.handshake(lambda count: 9 if count < 2 else 17)
        self.assertIsNone(error)
        self.assertEqual(result["arm_status"], 17)
        self.assertGreater(robot.send.call_count, 2)
        robot.confirm_motion_ready.assert_called_once()
        self.assertTrue(writer.metadata["startup_diagnostics"]["checks"]["feedback_after_zero"])

    def test_zero_send_success_with_persistent_stop_never_arms(self):
        result, error, robot, writer = self.handshake(lambda _: 9)
        self.assertIsNone(result)
        self.assertIn("velocity_arming_timeout", error)
        self.assertIn("arm_status=9(STOP)", error)
        robot.confirm_motion_ready.assert_not_called()

    def test_old_idle_feedback_cannot_confirm_zero_command(self):
        result, error, robot, writer = self.handshake(lambda _: 0, stale_feedback=True)
        self.assertIsNone(result)
        self.assertIn("feedback_after_zero", error)
        robot.confirm_motion_ready.assert_not_called()

    def test_rejected_zero_command_fails_without_retry(self):
        result, error, robot, writer = self.handshake(lambda _: 9, send_ret=-2)
        self.assertEqual(error, "zero_velocity_arming_return:-2")
        robot.send.assert_called_once()
        robot.confirm_motion_ready.assert_not_called()

    def test_force_gate_still_blocks_even_after_velocity_mode_feedback(self):
        result, error, robot, writer = self.handshake(lambda _: 17, force=2)
        self.assertIn("unloaded_force", error)
        self.assertIn("velocity_arming_timeout", error)
        robot.confirm_motion_ready.assert_not_called()

    def test_pause_during_arming_fails_immediately_without_resuming(self):
        result, error, robot, writer = self.handshake(lambda _: 11)
        self.assertIn("velocity_arming_unexpected_status:11", error)
        robot.send.assert_not_called()
        robot.confirm_motion_ready.assert_not_called()

    def test_missing_status_is_never_assumed_idle(self):
        result = startup_readiness({"joint_enabled": [True] * 6}, np.zeros(6), np.zeros(6),
                                   default_config()["safety"], True)
        self.assertEqual(result["arm_status"], -1)
        self.assertIn("arm_startable", result["blocked_by"])
