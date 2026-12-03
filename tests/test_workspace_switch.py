import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rm65_collect.config import default_config, load_config, validate
from rm65_collect.control import AdmittanceController, SafetyFault
from rm65_collect.geometry import integrate_pose, pose_error
from rm65_collect.offline import export_dataset
from rm65_collect.recording import write_json
from rm65_collect.runtime import simulate


class WorkspaceSwitchTests(unittest.TestCase):
    def setUp(self):
        self.config = default_config()
        self.origin = np.array([0.4, 0, 0.3, 1, 0, 0, 0.0])

    def disabled_core(self):
        self.config['safety']['workspace_limits_enabled'] = False
        return AdmittanceController(self.config, self.origin)

    def test_old_config_defaults_to_enabled_and_json_false_is_loaded(self):
        self.assertIs(self.config['safety']['workspace_limits_enabled'], True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            del self.config['safety']['workspace_limits_enabled']
            write_json(path, self.config)
            self.assertIs(load_config(path)['safety']['workspace_limits_enabled'], True)
            self.config['safety']['workspace_limits_enabled'] = False
            write_json(path, self.config)
            self.assertIs(load_config(path)['safety']['workspace_limits_enabled'], False)

    def test_switch_requires_a_real_json_boolean(self):
        for invalid in (0, 1, 'false', 'true', None):
            with self.subTest(invalid=invalid):
                self.config['safety']['workspace_limits_enabled'] = invalid
                with self.assertRaisesRegex(ValueError, 'workspace_limits_enabled must be a JSON boolean'):
                    validate(self.config)
        for enabled in (False, True):
            self.config['safety']['workspace_limits_enabled'] = enabled
            validate(self.config)

    def test_enabled_switch_preserves_both_actual_hard_stops(self):
        for twist, reason in (([1, 0, 0, 0, 0, 0], 'actual_workspace_limit'),
                              ([0, 0, 0, 0, 0, 5], 'actual_orientation_limit')):
            with self.subTest(reason=reason):
                core = AdmittanceController(self.config, self.origin)
                actual = integrate_pose(self.origin, twist, .06)
                with self.assertRaisesRegex(SafetyFault, reason):
                    core.step(actual, np.zeros(6), np.zeros(6), .02, False)

    def test_disabled_switch_removes_reference_and_velocity_cage_as_well_as_hard_stops(self):
        core = self.disabled_core()
        actual = integrate_pose(self.origin, [.08, 0, 0, 0, 0, .4], 1)
        paused = core.step(actual, np.zeros(6), np.zeros(6), .02, False)
        self.assertIs(paused['workspace_limits_enabled'], False)
        result = core.step(actual, np.zeros(6), [.015, 0, 0, 0, 0, .08], .02, True)
        self.assertGreater(result['reference'][0], actual[0])
        self.assertGreater(result['effective_reference'][0], actual[0])
        self.assertGreater(np.linalg.norm(pose_error(result['reference'], self.origin)[3:]), .4)
        self.assertGreater(result['velocity'][0], 0)
        self.assertGreater(result['velocity'][5], 0)
        self.assertNotIn('workspace_clipped', result['flags'])
        self.assertIsNone(result['workspace_hard_angle_rad'])
        self.assertIsNone(result['workspace_soft_angle_rad'])

    def test_disabled_cage_preserves_fixed_anchor_and_reference_lead_limit(self):
        core = self.disabled_core()
        core.step(self.origin, np.zeros(6), np.zeros(6), .02, True)
        actual = self.origin.copy()
        actual[0] += .02
        result = core.step(actual, np.zeros(6), np.zeros(6), .02, True)
        np.testing.assert_array_equal(result['reference'], self.origin)
        self.assertAlmostEqual(np.linalg.norm(pose_error(result['effective_reference'], actual)[:3]), .008)
        self.assertLess(result['velocity'][0], 0)

    def test_disabled_cage_preserves_force_deadline_and_finite_input_protection(self):
        for wrench, dt, nominal, reason in (([10, 0, 0, 0, 0, 0], .02, [0]*6, 'hard_force_limit'),
                                           ([0]*6, .1, [0]*6, 'control_deadline'),
                                           ([0]*6, .02, [float('nan')]*6, 'nonfinite_pose_or_input')):
            with self.subTest(reason=reason):
                core = self.disabled_core()
                with self.assertRaisesRegex(SafetyFault, reason):
                    core.step(self.origin, wrench, nominal, dt, True)

    def test_disabled_cage_can_travel_past_old_bounds_with_speed_and_acceleration_limited(self):
        core = self.disabled_core()
        actual, previous = self.origin.copy(), np.zeros(6)
        for _ in range(600):
            result = core.step(actual, np.zeros(6), [.015, 0, 0, 0, 0, .08], .02, True)
            velocity = result['velocity']
            self.assertLessEqual(np.linalg.norm(velocity[:3]), .015 + 1e-10)
            self.assertLessEqual(np.linalg.norm(velocity[3:]), .08 + 1e-10)
            self.assertLessEqual(np.linalg.norm(velocity[:3] - previous[:3]), .05 * .02 + 1e-10)
            self.assertLessEqual(np.linalg.norm(velocity[3:] - previous[3:]), .3 * .02 + 1e-10)
            actual = integrate_pose(actual, velocity, .02)
            previous = velocity.copy()
        self.assertGreater(actual[0] - self.origin[0], .05)
        self.assertGreater(np.linalg.norm(pose_error(actual, self.origin)[3:]), .25)

    def test_export_separates_switch_states_and_treats_missing_legacy_flag_as_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for enabled in (True, True, False):
                config = copy.deepcopy(self.config)
                config['safety']['workspace_limits_enabled'] = enabled
                path, outcome, _ = simulate(config, root / 'episodes', 3)
                self.assertEqual(outcome, 'completed')
                paths.append(path)
            with self.assertRaisesRegex(ValueError, 'workspace-limit configurations'):
                export_dataset(root / 'episodes', root / 'dataset', allow_simulated=True)
            for index, path in enumerate(paths):
                metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
                if index == 0:
                    metadata['config']['safety'].pop('workspace_limits_enabled')
                else:
                    metadata['config']['safety']['workspace_limits_enabled'] = True
                write_json(path / 'metadata.json', metadata)
            manifest = export_dataset(root / 'episodes', root / 'dataset', allow_simulated=True)
            self.assertIs(manifest['workspace_limits_enabled'], True)


if __name__ == '__main__':
    unittest.main()
