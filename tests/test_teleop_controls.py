"""Toggle input, speed limits, snapshot timing and soft workspace regression checks."""
import copy
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from rm65_collect.config import default_config, validate
from rm65_collect.control import AdmittanceController, SafetyFault
from rm65_collect.devices import SpaceMouse, decode_mouse_report
from rm65_collect.geometry import WrenchCompensator, integrate_pose, pose_error, quaternion
from rm65_collect.runtime import observation
from rm65_collect.timing import SampleBuffer


class TeleopInputTests(unittest.TestCase):
    def setUp(self):
        self.config = default_config()
        self.events, self.faults = [], []
        self.mouse = SpaceMouse(self.config, lambda *args: self.events.append(args), self.faults.append)
        self.mouse.reset_activation()
        self.now = 10_000_000_000

    def report(self, data, elapsed_ms=200):
        self.now += elapsed_ms * 1_000_000
        self.mouse.accept_report(data, self.now)

    def test_single_click_toggles_and_release_or_repeated_reports_do_not(self):
        self.assertFalse(self.mouse.control_state()["enabled"])
        self.report([3, 1])
        self.assertTrue(self.mouse.read(self.now)[1])
        self.report([3, 1])
        self.assertTrue(self.mouse.read(self.now)[1])
        self.report([3, 0])
        self.assertTrue(self.mouse.read(self.now)[1])
        self.report([3, 1])
        self.assertFalse(self.mouse.read(self.now)[1])
        self.assertFalse(self.faults)

    def test_holding_button_through_startup_cannot_auto_enable(self):
        self.report([3, 1])
        self.mouse.reset_activation()
        self.report([3, 1])
        self.assertFalse(self.mouse.read(self.now)[1])
        self.report([3, 0])
        self.report([3, 1])
        self.assertTrue(self.mouse.read(self.now)[1])

    def test_bounce_cannot_toggle_again_and_stop_has_priority(self):
        self.report([3, 1])
        self.report([3, 0], 10)
        self.report([3, 1], 10)
        self.assertTrue(self.mouse.read(self.now)[1])
        self.report([3, 3])
        self.assertFalse(self.mouse.read(self.now)[1])
        self.assertEqual(self.faults, ["spacemouse_stop_button"])

    def test_reader_stale_disables_toggle_and_stale_axes_do_not_keep_moving(self):
        self.report([1] + list(struct.pack('<3h', 350, 0, 0)))
        self.report([3, 1], 1)
        self.assertGreater(np.linalg.norm(self.mouse.read(self.now)[0]), 0)
        self.report([], 160)  # Reader healthy but axes have timed out.
        np.testing.assert_array_equal(self.mouse.read(self.now)[0], np.zeros(6))
        with self.assertRaisesRegex(SafetyFault, 'reader_stale'):
            self.mouse.read(self.now + 300_000_000)
        self.assertFalse(self.mouse.control_state()['enabled'])

    def test_speed_steps_raise_and_lower_twist_but_never_exceed_controller_limits(self):
        packet = [1] + list(struct.pack('<6h', 350, 350, 350, 350, 350, 350))
        self.report(packet)
        slow = self.mouse.adjust_speed(-1)
        slow_twist = self.mouse.read(self.now)[0]
        self.assertEqual(slow['speed_scale'], 0.75)
        for _ in range(20):
            self.mouse.adjust_speed(1)
        fast = self.mouse.control_state()
        fast_twist = self.mouse.read(self.now)[0]
        self.assertEqual(fast['speed_scale'], 1.5)
        self.assertGreater(np.linalg.norm(fast_twist[:3]), np.linalg.norm(slow_twist[:3]))
        self.assertLessEqual(np.linalg.norm(fast_twist[:3]), 0.015 + 1e-12)
        self.assertLessEqual(np.linalg.norm(fast_twist[3:]), 0.08 + 1e-12)
        for _ in range(20):
            self.mouse.adjust_speed(-1)
        self.assertEqual(self.mouse.control_state()['speed_scale'], 0.25)

    def test_button_payload_does_not_include_trailing_hid_padding(self):
        self.assertEqual(decode_mouse_report([3, 1, 255, 255, 255]), [('buttons', 1)])

    def test_invalid_modes_scales_buttons_and_soft_cages_are_rejected(self):
        changes = [('mouse', 'activation_mode', 'invalid'), ('mouse', 'speed_scale_min', 2),
                   ('mouse', 'deadman_bit', 1), ('safety', 'workspace_soft_margin_m', 0.06),
                   ('safety', 'workspace_rotation_soft_margin_rad', 0.3)]
        for group, key, value in changes:
            config = copy.deepcopy(self.config)
            config[group][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(config)


class ObservationSnapshotTests(unittest.TestCase):
    def setup_observation(self, timestamp):
        config = default_config()
        config['_hardware_collection'] = True
        comp = WrenchCompensator(config['frames'],
                                {'G_w': [0,0,-9], 'B': [0,0,9], 'r': [0,0,.06], 'T_bias': [0,0,0]})
        poses, forces = SampleBuffer(), SampleBuffer()
        pose = [0,0,0,1,0,0,0]
        poses.append({'t_ns': timestamp, 'rx_ns': timestamp, 'pose': pose})
        forces.append({'t_ns': timestamp, 'rx_ns': timestamp, 'raw_wrench': comp.predicted_raw_gravity(pose)})
        return config, poses, forces, comp

    def test_callback_sample_newer_than_loop_start_is_not_a_future_timestamp(self):
        config, poses, forces, comp = self.setup_observation(1_000_050_000)
        with patch('rm65_collect.runtime.time.perf_counter_ns', return_value=1_000_100_000):
            pose, force, wrench, timing = observation(1_000_000_000, config, poses, forces, comp)
        self.assertAlmostEqual(timing['robot_age_ms'], 0.05)
        self.assertEqual(pose['t_ns'], 1_000_050_000)
        self.assertEqual(force['t_ns'], 1_000_050_000)

    def test_real_future_and_stale_samples_still_fail(self):
        for timestamp, age_text in ((1_010_000_000, 'age_ms=-10.000'),
                                    (900_000_000, 'age_ms=100.000')):
            config, poses, forces, comp = self.setup_observation(timestamp)
            with self.subTest(timestamp=timestamp), \
                    patch('rm65_collect.runtime.time.perf_counter_ns', return_value=1_000_000_000), \
                    self.assertRaisesRegex(SafetyFault, age_text):
                observation(1_000_000_000, config, poses, forces, comp)


class WorkspaceMarginTests(unittest.TestCase):
    def setUp(self):
        self.config = default_config()
        self.origin = np.array([0.4, 0, 0.3, 1, 0, 0, 0.0])

    def test_rotation_stops_at_soft_cage_and_can_move_inward_again(self):
        core = AdmittanceController(self.config, self.origin)
        actual = integrate_pose(self.origin, [0,0,0,0,0,1], .235)
        core.step(actual, np.zeros(6), np.zeros(6), .02, True)
        core.velocity[5] = .05
        outward = core.step(actual, np.zeros(6), [0,0,0,0,0,.08], .02, True)
        self.assertLessEqual(outward['velocity'][5], 0)
        inward = core.step(actual, np.zeros(6), [0,0,0,0,0,-.08], .02, True)
        self.assertLess(inward['velocity'][5], 0)
        self.assertLessEqual(np.linalg.norm(pose_error(outward['effective_reference'], self.origin)[3:]), .23 + 1e-12)

    def test_soft_position_projection_never_creates_an_excessive_snapback_speed(self):
        core = AdmittanceController(self.config, self.origin)
        actual = self.origin.copy()
        actual[0] += .049
        core.step(actual, np.zeros(6), np.zeros(6), .02, True)
        result = core.step(actual, np.zeros(6), [.015,0,0,0,0,0], .02, True)
        self.assertLessEqual(result['velocity'][0], 0)
        self.assertLessEqual(np.linalg.norm(result['velocity'][:3]), .015 + 1e-12)

    def test_actual_hard_rotation_stop_is_preserved_and_reports_angle(self):
        core = AdmittanceController(self.config, self.origin)
        actual = integrate_pose(self.origin, [0,0,0,0,0,1], .250024)
        with self.assertRaisesRegex(SafetyFault, 'actual_orientation_limit: angle_rad=0.25002400'):
            core.step(actual, np.zeros(6), np.zeros(6), .02, True)

    def test_speed_above_old_mouse_base_limit_is_available_to_reference(self):
        core = AdmittanceController(self.config, self.origin)
        result = core.step(self.origin, np.zeros(6), [.015,0,0,0,0,0], .02, True)
        self.assertAlmostEqual(result['operator_twist'][0], .015)

    def test_pausing_zeroes_command_and_resuming_starts_new_segment_at_actual_pose(self):
        core = AdmittanceController(self.config, self.origin)
        first = core.step(self.origin, np.zeros(6), [.01,0,0,0,0,0], .02, True)
        paused = core.step(self.origin, np.zeros(6), np.zeros(6), .02, False)
        np.testing.assert_array_equal(paused['velocity'], np.zeros(6))
        actual = self.origin.copy()
        actual[0] += .002
        resumed = core.step(actual, np.zeros(6), np.zeros(6), .02, True)
        self.assertEqual(resumed['segment'], first['segment']+1)
        np.testing.assert_allclose(resumed['reference'], actual)

    def test_finite_bandwidth_plant_stays_inside_hard_cage_and_can_retract(self):
        core = AdmittanceController(self.config, self.origin)
        actual, velocity = self.origin.copy(), np.zeros(6)
        maximum_angle = maximum_offset = 0
        retraction_angles, retraction_offsets = [], []
        for index in range(1600):
            nominal = np.array([.015, 0, 0, 0, 0, .08]) * (1 if index < 1000 else -1)
            result = core.step(actual, [0, 0, 0, 0, 0, .035], nominal, .02, True)
            velocity += (result['velocity'] - velocity) * (.02/.06)
            actual = integrate_pose(actual, velocity, .02)
            maximum_angle = max(maximum_angle, np.linalg.norm(pose_error(actual, self.origin)[3:]))
            maximum_offset = max(maximum_offset, abs(actual[0]-self.origin[0]))
            if index >= 1000:
                retraction_angles.append(np.linalg.norm(pose_error(actual, self.origin)[3:]))
                retraction_offsets.append(abs(actual[0]-self.origin[0]))
        self.assertLess(maximum_angle, .25)
        self.assertLess(maximum_offset, .05)
        self.assertLess(min(retraction_offsets), .01)
        self.assertLess(min(retraction_angles), .05)
