import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from rm65_collect.config import default_config, load_config, validate
from rm65_collect.control import SafetyFault
from rm65_collect.devices import RealMan
from rm65_collect.geometry import integrate_pose
from rm65_collect.offline import export_dataset
from rm65_collect.recording import write_json
from rm65_collect.runtime import FaultLatch, simulate, wait_velocity_ready


class FreshSessionTests(unittest.TestCase):
    def driver(self, position=(.55, .02, .35), high_follow=None):
        config = default_config()
        if high_follow is not None:
            config['robot']['velocity_high_follow'] = high_follow
        emitted, faults = [], []
        robot = RealMan(config, lambda *row: emitted.append(row), faults.append)
        robot.arm = MagicMock()
        robot.arm.rm_set_arm_stop.return_value = 0
        robot.arm.rm_set_movev_canfd_init.return_value = 0
        robot.arm.rm_movev_canfd.return_value = 0
        state = {'pose': list(position) + [0, 0, 0], 'joint': [1, 2, 3, 4, 5, 6],
                 'err': {'err_len': 1, 'err': ['0']}}
        robot.arm.rm_get_current_arm_state.return_value = (0, state)
        robot.metadata['initial_state'] = {'pose': [.1, .2, .3, 0, 0, 0]}
        self.publish(robot, list(position) + [1, 0, 0, 0], 9)
        return robot, emitted, faults

    def publish(self, robot, pose, status):
        now = time.perf_counter_ns()
        robot.poses.append({'pose': pose, 't_ns': now, 'rx_ns': now,
                            'arm_status': status, 'joint_enabled': [True]*6})

    def test_new_session_stops_then_reads_current_pose_without_restoring_old_pose(self):
        robot, _, _ = self.driver()
        robot.initialize_motion()
        np.testing.assert_allclose(robot.metadata['motion_session_anchor_pose'], [.55, .02, .35, 1, 0, 0, 0])
        self.assertEqual([call[0] for call in robot.arm.mock_calls],
                         ['rm_set_arm_stop', 'rm_get_current_arm_state', 'rm_set_movev_canfd_init'])
        robot.arm.rm_set_movev_canfd_init.assert_called_once_with(1, 1, 20)
        self.assertTrue(robot.metadata['velocity_stream_settings']['high_follow'])
        robot.arm.rm_set_arm_continue.assert_not_called()
        robot.arm.rm_movej.assert_not_called()
        robot.arm.rm_movep_canfd.assert_not_called()
        robot.arm.rm_set_arm_delete_trajectory.assert_not_called()
        robot.arm.rm_movev_canfd.assert_not_called()

    def test_stop_never_reenters_velocity_mode_with_either_explicit_follow_setting(self):
        for high_follow in (True, False):
            with self.subTest(high_follow=high_follow):
                robot, _, _ = self.driver(high_follow=high_follow)
                robot.initialize_motion()
                robot.send(np.zeros(6))
                self.publish(robot, [.55, .02, .35, 1, 0, 0, 0], 17)
                robot.confirm_motion_ready()
                robot.send([.001, 0, 0, 0, 0, 0])
                for call in robot.arm.rm_movev_canfd.call_args_list:
                    self.assertEqual(call.args[1:], (high_follow, 0, 0))
                count = robot.arm.rm_movev_canfd.call_count
                self.assertEqual(robot.stop(), 0)
                self.assertEqual(robot.arm.rm_movev_canfd.call_count, count)
                self.assertFalse(robot.motion_initialized)
                self.assertEqual(robot.metadata['last_stop']['policy'], 'direct_stop_without_velocity_reentry')

    def test_requested_high_follow_at_50_hz_is_accepted_and_boolean_validation_is_kept(self):
        config = default_config()
        self.assertIs(config['robot']['velocity_high_follow'], True)
        validate(config)
        config['controller']['rate_hz'] = 100
        validate(config)
        for invalid in (0, 1, 'false', None):
            config['robot']['velocity_high_follow'] = invalid
            with self.assertRaisesRegex(ValueError, 'velocity_high_follow must be a JSON boolean'):
                validate(config)
        config = default_config()
        config['robot'].pop('velocity_high_follow')
        config['safety'].pop('arming_max_translation_m')
        config['safety'].pop('arming_max_rotation_rad')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            write_json(path, config)
            loaded = load_config(path)
            self.assertIs(loaded['robot']['velocity_high_follow'], True)
            self.assertEqual(loaded['safety']['arming_max_translation_m'], .001)

    def test_stop_or_snapshot_failure_cannot_initialize_velocity(self):
        for error, reason in (('stop', 'new_session_stop_failed'), ('read', 'new_session_state_unavailable'),
                              ('robot', 'new_session_robot_errors')):
            with self.subTest(error=error):
                robot, _, _ = self.driver()
                if error == 'stop':
                    robot.arm.rm_set_arm_stop.return_value = -2
                elif error == 'read':
                    robot.arm.rm_get_current_arm_state.return_value = (-2, {})
                else:
                    state = robot.arm.rm_get_current_arm_state.return_value[1]
                    state['err'] = {'err_len': 1, 'err': ['4097']}
                with self.assertRaisesRegex(SafetyFault, reason):
                    robot.initialize_motion()
                robot.arm.rm_set_movev_canfd_init.assert_not_called()
                self.assertFalse(robot.motion_initialized)
                self.assertFalse(robot.motion_starting)

    def test_current_tcp_and_udp_disagreement_blocks_before_velocity_initialization(self):
        robot, _, _ = self.driver()
        robot.arm.rm_get_current_arm_state.return_value[1]['pose'][2] += .01
        with self.assertRaisesRegex(SafetyFault, 'new_session_tcp_udp_mismatch'):
            robot.initialize_motion()
        robot.arm.rm_set_movev_canfd_init.assert_not_called()

    def moving_zero_handshake(self, moved_pose):
        class Clock:
            seconds = 10.0
            def monotonic(self): return self.seconds
            def perf_counter_ns(self): return round(self.seconds * 1e9)
            def sleep(self, seconds): self.seconds += seconds
        clock = Clock()
        robot, writer, watchdog = MagicMock(), MagicMock(), MagicMock()
        watchdog.fault = threading.Event()
        writer.metadata = {}
        robot.poses.velocity.return_value = np.zeros(6)
        robot.send.return_value = 0
        anchor = [.4, 0, .3, 1, 0, 0, 0]
        def observe(now, *args):
            pose = moved_pose if robot.send.call_count else anchor
            return ({'pose': pose, 'arm_status': 17, 'joint_enabled': [True]*6, 'rx_ns': now}, {},
                    np.zeros(6), {})
        with patch('rm65_collect.runtime.time', clock), patch('rm65_collect.runtime.observation', observe), \
             patch('rm65_collect.runtime.terminal_key', return_value=None), patch('builtins.print'):
            with self.assertRaisesRegex(SafetyFault, 'zero_velocity_arming_motion'):
                wait_velocity_ready(default_config(), robot, SimpleNamespace(buffer=None), None,
                                    writer, FaultLatch(), watchdog, anchor_pose=anchor)
        robot.confirm_motion_ready.assert_not_called()
        self.assertEqual(robot.send.call_count, 1)
        np.testing.assert_array_equal(robot.send.call_args.args[0], np.zeros(6))

    def test_translation_during_zero_handshake_fails_without_waiting_for_contact(self):
        self.moving_zero_handshake([.4, 0, .302, 1, 0, 0, 0])

    def test_rotation_during_zero_handshake_fails_without_nonzero_commands(self):
        pose = integrate_pose([.4, 0, .3, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1], .02)
        self.moving_zero_handshake(pose)

    def test_position_step_fault_reports_exact_joints_and_keeps_the_fault_latched(self):
        robot, emitted, faults = self.driver()
        robot.motion_starting = robot.motion_initialized = True
        state = SimpleNamespace(
            waypoint=SimpleNamespace(position=SimpleNamespace(x=.55, y=.02, z=.35),
                                     quaternion=SimpleNamespace(w=1, x=0, y=0, z=0)),
            err=SimpleNamespace(err_len=1, err=[0]*24),
            joint_status=SimpleNamespace(joint_err_code=[0, 0, 0x4000, 0, 0x4004, 0],
                                         joint_position=[0]*6, joint_speed=[0]*6, joint_en_flag=[True]*6),
            errCode=0, arm_current_status=17, arm_ip=robot.config['robot']['ip'].encode())
        robot._on_state(state)
        self.assertIn('position_step_joints=[3, 5]', faults[0])
        self.assertEqual(robot.metadata['last_robot_fault']['joint_errors_hex'][4], '0x4004')
        self.assertEqual(robot.metadata['last_robot_fault']['phase'], 'velocity_arming')
        self.assertEqual(emitted[-1][1]['event'], 'robot_fault_feedback')

    def test_export_separates_old_high_follow_recordings_from_new_low_follow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for _ in range(3):
                config = default_config()
                config['robot']['velocity_high_follow'] = False
                path, outcome, _ = simulate(config, root / 'episodes', 3)
                self.assertEqual(outcome, 'completed')
                paths.append(path)
            metadata = json.loads((paths[0] / 'metadata.json').read_text())
            metadata['config']['robot'].pop('velocity_high_follow')
            write_json(paths[0] / 'metadata.json', metadata)
            with self.assertRaisesRegex(ValueError, 'velocity-follow'):
                export_dataset(root / 'episodes', root / 'dataset', allow_simulated=True)
            for path in paths[1:]:
                metadata = json.loads((path / 'metadata.json').read_text())
                metadata['config']['robot']['velocity_high_follow'] = True
                write_json(path / 'metadata.json', metadata)
            manifest = export_dataset(root / 'episodes', root / 'dataset', allow_simulated=True)
            self.assertIs(manifest['velocity_high_follow'], True)


if __name__ == '__main__':
    unittest.main()
