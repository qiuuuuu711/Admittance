"""Regression tests for SDK 1.1.6 zero entries; no robot/SDK/network access."""
import copy
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from rm65_collect.config import default_config
from rm65_collect.devices import RealMan, active_robot_errors


# Exact state format from the user's initial-state rejection.
USER_STATE = {
    "joint": [0.10300000011920929, -22.025999069213867, 79.21800231933594,
              -0.10000000149011612, 76.96399688720703, 0.09300000220537186],
    "pose": [-0.291784, -0.000023, 0.386446, 3.142, 0.8, 0.0],
    "err": {"err_len": 1, "err": ["0"]},
}


class RealManErrorCodeTests(unittest.TestCase):
    def test_explicit_zero_formats_are_not_active_errors(self):
        self.assertEqual(active_robot_errors([0, np.int32(0), "0", "0000", "0x0", " 0X0000 "]), [])
        self.assertEqual(active_robot_errors([0, "4097", "0x1002", "100F", -3]),
                         ["4097", "0x1002", "100F", -3])
        self.assertEqual(active_robot_errors([0, 4097], 1), [])

    def test_invalid_counts_or_containers_are_rejected(self):
        for count in (-1, 2, 1.0, True, "1"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                active_robot_errors([0], count)
        for codes in (None, "0", b"0"):
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                active_robot_errors(codes, 1)

    def test_unknown_or_malformed_codes_are_not_silently_removed(self):
        unknown = ["", "unknown", "0.0", None, 0.0, False]
        self.assertEqual(active_robot_errors(unknown), unknown)

    def fake_sdk(self, state, ret=0):
        config = default_config()
        config["robot"].update(ip="192.168.1.18", udp_destination_ip="127.0.0.1")
        robot = RealMan(config, lambda *args: None, lambda reason: None)
        arm = MagicMock()
        arm.arm_dof, arm.robot_controller_version = 6, 3
        arm.rm_create_robot_arm.return_value = SimpleNamespace(id=1)
        arm.rm_get_arm_run_mode.return_value = (0, 1)
        arm.rm_get_current_tool_frame.return_value = (0, {"name": "tcp", "pose": [0] * 6})
        arm.rm_get_current_work_frame.return_value = (0, {"name": "Base", "pose": [0] * 6})
        arm.rm_get_current_arm_state.return_value = (ret, copy.deepcopy(state))
        arm.rm_get_realtime_push.return_value = (0, {})
        arm.rm_set_realtime_push.return_value = 0
        sdk = ModuleType("Robotic_Arm.rm_robot_interface")
        sdk.RoboticArm = MagicMock(return_value=arm)
        sdk.rm_thread_mode_e = SimpleNamespace(RM_TRIPLE_MODE_E=3)
        sdk.rm_realtime_arm_state_callback_ptr = lambda callback: callback
        sdk.rm_udp_custom_config_t = MagicMock()
        sdk.rm_realtime_push_config_t = MagicMock()
        package = ModuleType("Robotic_Arm")
        package.rm_robot_interface = sdk
        return robot, arm, {"Robotic_Arm": package, "Robotic_Arm.rm_robot_interface": sdk}

    def test_startup_accepts_user_zero_error_state_without_enabling_motion(self):
        robot, arm, modules = self.fake_sdk(USER_STATE)
        with patch.dict(sys.modules, modules), patch("rm65_collect.devices.socket.socket", side_effect=AssertionError("No network in tests")):
            robot.start()
        self.assertEqual(robot.metadata["initial_state"], USER_STATE)
        arm.rm_set_realtime_push.assert_called_once()
        arm.rm_set_movev_canfd_init.assert_not_called()
        arm.rm_movev_canfd.assert_not_called()
        self.assertFalse(robot.motion_initialized)

    def test_run_mode_readback_records_simulation_without_changing_mode(self):
        robot, arm, modules = self.fake_sdk(USER_STATE)
        arm.rm_get_arm_run_mode.return_value = (0, 0)
        with patch.dict(sys.modules, modules):
            robot.start()
        self.assertEqual(robot.metadata["run_mode"], {"return": 0, "mode": 0, "name": "simulation"})
        arm.rm_set_arm_run_mode.assert_not_called()
        arm.rm_set_movev_canfd_init.assert_not_called()

    def test_failed_mode_readback_remains_visible_for_observation_diagnostics(self):
        robot, arm, modules = self.fake_sdk(USER_STATE)
        arm.rm_get_arm_run_mode.return_value = (-2, 0)
        with patch.dict(sys.modules, modules):
            robot.start()
        self.assertEqual(robot.metadata["run_mode"]["return"], -2)
        arm.rm_set_arm_run_mode.assert_not_called()

    def test_startup_still_blocks_nonzero_errors_and_failed_queries(self):
        for ret, codes in ((0, ["4097"]), (0, ["0", "4098"]), (-2, ["0"])):
            state = copy.deepcopy(USER_STATE)
            state["err"] = {"err_len": len(codes), "err": codes}
            robot, arm, modules = self.fake_sdk(state, ret)
            with self.subTest(ret=ret, codes=codes), patch.dict(sys.modules, modules), \
                    patch("rm65_collect.devices.socket.socket", side_effect=AssertionError("No network in tests")):
                with self.assertRaisesRegex(RuntimeError, "Initial RM state invalid"):
                    robot.start()
            arm.rm_get_realtime_push.assert_not_called()
            arm.rm_set_movev_canfd_init.assert_not_called()
            arm.rm_movev_canfd.assert_not_called()

    def udp_state(self, codes=(0,), parse_error=0, joint_error=0):
        return SimpleNamespace(
            waypoint=SimpleNamespace(position=SimpleNamespace(x=0.4, y=0, z=0.3),
                                     quaternion=SimpleNamespace(w=1, x=0, y=0, z=0)),
            err=SimpleNamespace(err_len=len(codes), err=list(codes) + [0] * (24 - len(codes))),
            joint_status=SimpleNamespace(joint_err_code=[joint_error] + [0] * 5,
                                         joint_position=[0] * 6, joint_speed=[0] * 6,
                                         joint_en_flag=[True] * 6),
            errCode=parse_error, arm_current_status=0, arm_ip=b"192.168.1.18")

    def callback_robot(self):
        config = default_config()
        config["robot"]["ip"] = "192.168.1.18"
        emitted, reasons = [], []
        return RealMan(config, lambda *args: emitted.append(args), reasons.append), emitted, reasons

    def test_udp_zero_entry_is_accepted_and_raw_error_report_is_preserved(self):
        robot, emitted, reasons = self.callback_robot()
        robot._on_state(self.udp_state())
        self.assertFalse(reasons)
        self.assertIsNotNone(robot.poses.latest())
        row = emitted[0][1]
        self.assertEqual(row["errors"], [])
        self.assertEqual(row["reported_errors"], [0])
        self.assertEqual(row["reported_error_count"], 1)

    def test_udp_faults_parse_errors_and_joint_errors_still_block_feedback(self):
        cases = [self.udp_state(codes=(4097,)), self.udp_state(codes=(0, 4098)),
                 self.udp_state(parse_error=-3), self.udp_state(joint_error=4)]
        for state in cases:
            robot, emitted, reasons = self.callback_robot()
            robot._on_state(state)
            self.assertTrue(any(reason.startswith("robot_error_or_invalid_state:") for reason in reasons))
            self.assertIsNone(robot.poses.latest())
            self.assertEqual(emitted[0][1]["reported_error_count"], state.err.err_len)
