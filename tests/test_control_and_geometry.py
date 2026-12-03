import copy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from rm65_collect.config import default_config, require_motion_configuration, validate
from rm65_collect.control import AdmittanceController, SafetyFault, check_wrench
from rm65_collect.geometry import (WrenchCompensator, elastic_wrench, integrate_pose,
                                  interpolate_pose, pose_error, quaternion)


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.config = default_config()
        self.pose = np.array([0.4, 0, 0.3, 1, 0, 0, 0.0])
        self.core = AdmittanceController(self.config, self.pose)

    def test_unverified_configuration_blocks_motion(self):
        with self.assertRaisesRegex(ValueError, "Motion preflight"):
            require_motion_configuration(self.config)

    def test_invalid_mass_and_thresholds_rejected(self):
        self.config["controller"]["mass"][0] = 0
        with self.assertRaises(ValueError):
            validate(self.config)
        self.config = default_config()
        self.config["safety"]["hard_force_N"] = 2
        with self.assertRaises(ValueError):
            validate(self.config)

    def test_force_holding_equilibrium_and_release(self):
        self.core.c["deadband"] = [0] * 6
        self.core.step(self.pose, np.zeros(6), np.zeros(6), 0.02, True)
        self.core.reference[0] += 0.004
        reaction = np.array([-1.2, 0, 0, 0, 0, 0])
        result = self.core.step(self.pose, reaction, np.zeros(6), 0.02, True)
        np.testing.assert_allclose(result["velocity"], 0, atol=1e-12)
        stopped = self.core.step(self.pose, reaction, np.zeros(6), 0.02, False)
        np.testing.assert_array_equal(stopped["velocity"], np.zeros(6))
        np.testing.assert_array_equal(stopped["reference"], self.pose)

    def test_absolute_damping_dissipates_existing_velocity(self):
        self.core.enabled = True
        self.core.velocity[0] = 0.005
        result = self.core.step(self.pose, np.zeros(6), np.zeros(6), 0.02, True)
        self.assertGreater(result["velocity"][0], 0)
        self.assertLess(result["velocity"][0], 0.005)

    def test_soft_contact_removes_inward_velocity_after_rate_limit(self):
        self.core.enabled = True
        self.core.velocity[0] = 0.012
        result = self.core.step(self.pose, np.array([-6, 0, 0, 0, 0, 0]),
                                np.array([0.01, 0, 0, 0, 0, 0]), 0.02, True)
        self.assertGreaterEqual(float(result["velocity"][:3] @ np.array([-6, 0, 0])), -1e-12)
        self.assertEqual(result["nominal_twist"][0], 0)
        self.assertIn("soft_force", result["flags"])

    def test_hard_force_torque_nan_and_deadline_faults(self):
        for wrench in ([10, 0, 0, 0, 0, 0], [0, 0, 0, 0.6, 0, 0], [np.nan, 0, 0, 0, 0, 0]):
            with self.assertRaises(SafetyFault):
                self.core.step(self.pose, wrench, np.zeros(6), 0.02, True)
        with self.assertRaisesRegex(SafetyFault, "deadline"):
            self.core.step(self.pose, np.zeros(6), np.zeros(6), 0.2, True)

    def test_reference_speed_acceleration_and_workspace_bounds(self):
        previous = np.zeros(6)
        for _ in range(150):
            result = self.core.step(self.pose, np.zeros(6), np.ones(6), 0.02, True)
            self.assertLessEqual(np.linalg.norm(result["velocity"][:3]), 0.015 + 1e-12)
            self.assertLessEqual(np.linalg.norm(result["velocity"][3:]), 0.08 + 1e-12)
            self.assertLessEqual(np.linalg.norm(result["velocity"][:3] - previous[:3]), 0.05 * 0.02 + 1e-12)
            self.assertLessEqual(np.linalg.norm(pose_error(result["effective_reference"], self.pose)[:3]), 0.008 + 1e-12)
            self.assertLessEqual(np.linalg.norm(pose_error(result["effective_reference"], self.pose)[3:]), 0.06 + 1e-12)
            previous = result["velocity"]
        outside = self.pose.copy()
        outside[0] += 0.051
        with self.assertRaisesRegex(SafetyFault, "workspace"):
            self.core.step(outside, np.zeros(6), np.zeros(6), 0.02, True)

    def test_deadman_reengagement_starts_new_segment(self):
        a = self.core.step(self.pose, np.zeros(6), np.zeros(6), 0.02, True)
        self.core.step(self.pose, np.zeros(6), np.zeros(6), 0.02, False)
        b = self.core.step(self.pose, np.zeros(6), np.zeros(6), 0.02, True)
        self.assertEqual(b["segment"], a["segment"] + 1)


class GeometryTests(unittest.TestCase):
    def test_empty_gripper_sensor_residual_and_tcp_transfer(self):
        frames = {"tcp_in_flange_pose_wxyz": [0, 0, 0.1505, 1, 0, 0, 0],
                  "sensor_in_flange_pose_wxyz": [0, 0, 0.008, 1, 0, 0, 0]}
        profile = {"G_w": [0, 0, -9], "B": [0.1, 0.2, 9.1],
                   "r": [0, 0, 0.06], "T_bias": [0.01, 0.02, 0.03]}
        comp = WrenchCompensator(frames, profile)
        pose = [0, 0, 0, 1, 0, 0, 0]
        # A +X pure force at TCP creates a +Y moment at the sensor.
        raw = comp.predicted_raw_gravity(pose) + [1, 0, 0, 0, 0.1425, 0]
        np.testing.assert_allclose(comp.compensate_sensor(raw, pose), [1, 0, 0, 0, 0.1425, 0], atol=1e-12)
        np.testing.assert_allclose(comp.compensate(raw, pose), [1, 0, 0, 0, 0, 0], atol=1e-12)
        couple = [0, 0, 0, 0.02, -0.03, 0.04]
        np.testing.assert_allclose(comp.compensate(comp.predicted_raw_gravity(pose) + couple, pose), couple, atol=1e-12)

    def test_unresolved_sensor_origin_never_produces_a_tcp_wrench(self):
        config = default_config()
        config["frames"]["sensor_in_flange_pose_wxyz"] = None
        validate(config)  # Draft configuration is readable, including by simulation.
        with self.assertRaisesRegex(ValueError, "HEX measuring origin is unresolved"):
            WrenchCompensator(config["frames"], {})
        config["frames"]["verified"] = True
        with self.assertRaisesRegex(ValueError, "Invalid frames.sensor_in_flange_pose_wxyz"):
            validate(config)

    def test_wrench_gravity_and_tcp_shift_with_nonidentity_mounts(self):
        frames = {
            "tcp_in_flange_pose_wxyz": np.r_[[0.01, 0.02, 0.2], quaternion(Rotation.from_euler("xyz", [0.2, 0, 0.3]))],
            "sensor_in_flange_pose_wxyz": np.r_[[0, 0, 0.01], quaternion(Rotation.from_euler("xyz", [0.1, 0.2, 0]))],
        }
        calibration = {"G_w": [0, 0, -9], "B": [0.1, 0.2, 8.9], "r": [0.001, 0.002, 0.06],
                       "T_bias": [0.01, 0.02, 0.03]}
        compensator = WrenchCompensator(frames, calibration)
        tcp_pose = np.r_[[0.4, 0, 0.3], quaternion(Rotation.from_euler("xyz", [0.4, -0.3, 0.5]))]
        raw = compensator.predicted_raw_gravity(tcp_pose)
        np.testing.assert_allclose(compensator.compensate(raw, tcp_pose), 0, atol=1e-12)
        force_s, torque_tcp_s = np.array([1, 2, 3]), np.array([0.04, 0.05, 0.06])
        raw += np.r_[force_s, torque_tcp_s + np.cross(compensator.r_sensor_tcp, force_s)]
        rotation_bs = compensator.sensor_rotation(tcp_pose)
        np.testing.assert_allclose(compensator.compensate(raw, tcp_pose),
                                   np.r_[rotation_bs.apply(force_s), rotation_bs.apply(torque_tcp_s)], atol=1e-12)

    def test_slerp_antipodal_and_spatial_rotation_composition(self):
        a = np.array([0, 0, 0, 1, 0, 0, 0.0])
        b = a.copy()
        b[3:] *= -1
        result = interpolate_pose(a, b, 0.5)
        np.testing.assert_allclose(pose_error(result, a), 0, atol=1e-12)
        result = integrate_pose(a, [0, 0, 0, 0, 0, np.pi / 2], 1)
        np.testing.assert_allclose(pose_error(result, a)[3:], [0, 0, np.pi / 2], atol=1e-12)

    def test_elastic_torque_is_energy_gradient(self):
        from rm65_collect.geometry import rotation
        actual = np.r_[[0, 0, 0], quaternion(Rotation.from_euler("xyz", [0.2, -0.1, 0.3]))]
        reference = integrate_pose(actual, [0, 0, 0, 0.08, 0.04, -0.05], 1)
        stiffness = np.array([1, 1, 1, 2, 3, 4])
        torque = elastic_wrench(reference, actual, stiffness)[3:]
        for axis in range(3):
            delta = np.zeros(6)
            delta[axis + 3] = 1e-6
            plus = pose_error(reference, integrate_pose(actual, delta, 1))[3:]
            minus = pose_error(reference, integrate_pose(actual, -delta, 1))[3:]
            derivative = (0.5 * plus @ (stiffness[3:] * plus) - 0.5 * minus @ (stiffness[3:] * minus)) / 2e-6
            self.assertAlmostEqual(derivative, -torque[axis], places=7)
