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


class ReferenceSwitchTests(unittest.TestCase):
    def setUp(self):
        self.config = default_config()
        self.config['safety']['workspace_limits_enabled'] = False
        self.config['controller']['stiffness'] = [1000, 1000, 1000, 10, 10, 10]
        self.origin = np.array([0.4, 0, 0.3, 1, 0, 0, 0.0])

    def core(self, enabled):
        self.config['controller']['reference_limits_enabled'] = enabled
        core = AdmittanceController(self.config, self.origin)
        core.step(self.origin, np.zeros(6), np.zeros(6), .02, True)
        return core

    def test_legacy_json_defaults_on_and_explicit_false_loads(self):
        self.assertIs(self.config['controller']['reference_limits_enabled'], True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            del self.config['controller']['reference_limits_enabled']
            write_json(path, self.config)
            self.assertIs(load_config(path)['controller']['reference_limits_enabled'], True)
            self.config['controller']['reference_limits_enabled'] = False
            write_json(path, self.config)
            self.assertIs(load_config(path)['controller']['reference_limits_enabled'], False)

    def test_switch_accepts_only_json_booleans(self):
        for invalid in (0, 1, 'false', 'true', None):
            with self.subTest(invalid=invalid):
                self.config['controller']['reference_limits_enabled'] = invalid
                with self.assertRaisesRegex(ValueError, 'reference_limits_enabled must be a JSON boolean'):
                    validate(self.config)
        for enabled in (True, False):
            self.config['controller']['reference_limits_enabled'] = enabled
            validate(self.config)

    def test_enabled_retains_saturation_and_operator_advance_freeze(self):
        core = self.core(True)
        actual = self.origin.copy()
        actual[0] += .02
        result = core.step(actual, np.zeros(6), [-.01, 0, 0, 0, 0, 0], .02, True)
        self.assertIn('reference_advance_blocked', result['flags'])
        self.assertIn('reference_clipped', result['flags'])
        np.testing.assert_array_equal(result['reference'], self.origin)
        self.assertAlmostEqual(result['elastic_wrench'][0], -8)
        self.assertIs(result['reference_limits_enabled'], True)

    def test_disabled_spring_uses_full_translation_error_without_moving_the_anchor(self):
        for displacement in (.002, .008, .02, .04):
            with self.subTest(displacement=displacement):
                core = self.core(False)
                actual = self.origin.copy()
                actual[0] += displacement
                result = core.step(actual, np.zeros(6), np.zeros(6), .02, True)
                np.testing.assert_array_equal(result['reference'], self.origin)
                np.testing.assert_array_equal(result['effective_reference'], self.origin)
                self.assertAlmostEqual(result['elastic_wrench'][0], -1000 * displacement)
                self.assertNotIn('reference_clipped', result['flags'])
                self.assertIs(result['reference_limits_enabled'], False)
                self.assertLessEqual(np.linalg.norm(result['velocity'][:3]), self.config['controller']['speed_m_s'])
                self.assertLessEqual(np.linalg.norm(result['velocity'][:3]), self.config['controller']['accel_m_s2'] * .02 + 1e-12)

    def test_disabled_spring_uses_full_rotation_error(self):
        for enabled, expected in ((True, -.6), (False, -1.2)):
            with self.subTest(enabled=enabled):
                core = self.core(enabled)
                actual = integrate_pose(self.origin, [0, 0, 0, 0, 0, 1], .12)
                result = core.step(actual, np.zeros(6), np.zeros(6), .02, True)
                self.assertAlmostEqual(result['elastic_wrench'][5], expected)
                np.testing.assert_array_equal(result['reference'], self.origin)

    def test_disabled_reference_can_advance_beyond_the_old_lead(self):
        core = self.core(False)
        actual = self.origin.copy()
        actual[0] -= .012
        result = core.step(actual, np.zeros(6), [.01, 0, 0, 0, 0, 0], .02, True)
        self.assertAlmostEqual(result['reference'][0], self.origin[0] + .0002)
        self.assertAlmostEqual(result['elastic_wrench'][0], 12.2)
        self.assertNotIn('reference_advance_blocked', result['flags'])
        np.testing.assert_array_equal(result['reference'], result['effective_reference'])

    def test_disabled_reference_keeps_force_deadline_and_pause_behaviour(self):
        for wrench, dt, reason in (([10, 0, 0, 0, 0, 0], .02, 'hard_force_limit'),
                                   ([0, 0, 0, 1, 0, 0], .02, 'hard_torque_limit'),
                                   ([0]*6, .1, 'control_deadline')):
            with self.subTest(reason=reason), self.assertRaisesRegex(SafetyFault, reason):
                self.core(False).step(self.origin, wrench, np.zeros(6), dt, True)
        core = self.core(False)
        actual = self.origin.copy()
        actual[0] += .02
        paused = core.step(actual, np.zeros(6), np.zeros(6), .02, False)
        resumed = core.step(actual, np.zeros(6), np.zeros(6), .02, True)
        np.testing.assert_array_equal(paused['velocity'], np.zeros(6))
        np.testing.assert_array_equal(resumed['reference'], actual)
        self.assertIs(paused['reference_limits_enabled'], False)

    def test_workspace_and_soft_force_are_independent_of_reference_switch(self):
        self.config['safety']['workspace_limits_enabled'] = True
        core = self.core(False)
        outside = self.origin.copy()
        outside[0] += .051
        with self.assertRaisesRegex(SafetyFault, 'actual_workspace_limit'):
            core.step(outside, np.zeros(6), np.zeros(6), .02, True)
        self.config['safety']['workspace_limits_enabled'] = False
        core = self.core(False)
        actual = self.origin.copy()
        actual[0] += .007
        result = core.step(actual, [6, 0, 0, 0, 0, 0], np.zeros(6), .02, True)
        self.assertAlmostEqual(result['elastic_wrench'][0], -7)
        self.assertIn('soft_force', result['flags'])
        self.assertEqual(result['velocity'][0], 0)

    def test_export_separates_reference_states_but_normalizes_missing_legacy_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for enabled in (True, True, False):
                config = default_config()
                config['controller']['reference_limits_enabled'] = enabled
                path, outcome, _ = simulate(config, root / 'episodes', 3)
                self.assertEqual(outcome, 'completed')
                paths.append(path)
            with self.assertRaisesRegex(ValueError, 'reference-limit'):
                export_dataset(root / 'episodes', root / 'dataset', allow_simulated=True)
            for index, path in enumerate(paths):
                metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
                if index == 0:
                    metadata['config']['controller'].pop('reference_limits_enabled')
                else:
                    metadata['config']['controller']['reference_limits_enabled'] = True
                write_json(path / 'metadata.json', metadata)
            manifest = export_dataset(root / 'episodes', root / 'dataset', allow_simulated=True)
            self.assertIs(manifest['reference_limits_enabled'], True)


if __name__ == '__main__':
    unittest.main()
