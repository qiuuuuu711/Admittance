import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def rotation(q_wxyz):
    q = np.asarray(q_wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("Invalid quaternion")
    if abs(np.linalg.norm(q) - 1) > 0.05:
        raise ValueError("Quaternion is not approximately unit length")
    return Rotation.from_quat(q[[1, 2, 3, 0]] / np.linalg.norm(q))


def quaternion(rot):
    return rot.as_quat()[[3, 0, 1, 2]]


def pose_from_rpy(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("Expected xyz in metres and extrinsic XYZ Euler angles in radians")
    return np.r_[values[:3], quaternion(Rotation.from_euler("xyz", values[3:]))]


def pose_error(reference, actual):
    return np.r_[np.asarray(reference[:3]) - actual[:3],
                 (rotation(reference[3:]) * rotation(actual[3:]).inv()).as_rotvec()]


def integrate_pose(pose, twist, dt):
    return np.r_[np.asarray(pose[:3]) + np.asarray(twist[:3]) * dt,
                 quaternion(Rotation.from_rotvec(np.asarray(twist[3:]) * dt) * rotation(pose[3:]))]


def interpolate_pose(a, b, fraction):
    fraction = float(np.clip(fraction, 0, 1))
    pair = Rotation.from_quat(np.stack([rotation(a[3:]).as_quat(), rotation(b[3:]).as_quat()]))
    return np.r_[(1 - fraction) * np.asarray(a[:3]) + fraction * np.asarray(b[:3]),
                 quaternion(Slerp([0, 1], pair)(fraction))]


def cap_norm(value, limit):
    value = np.asarray(value, dtype=float)
    size = np.linalg.norm(value)
    return value * min(1.0, limit / max(size, 1e-12))


def continuous_quaternions(poses):
    poses = np.array(poses, dtype=float, copy=True)
    if len(poses):
        poses[:, 3:] /= np.linalg.norm(poses[:, 3:], axis=1, keepdims=True)
    for i in range(1, len(poses)):
        if np.dot(poses[i - 1, 3:], poses[i, 3:]) < 0:
            poses[i, 3:] *= -1
    return poses


def elastic_wrench(reference, actual, stiffness):
    error = pose_error(reference, actual)
    # Right-Jacobian inverse transpose: gradient of 1/2 log(R_ref R^-1)^T K log(...).
    phi = error[3:]
    theta = np.linalg.norm(phi)
    skew = np.array([[0, -phi[2], phi[1]], [phi[2], 0, -phi[0]], [-phi[1], phi[0], 0]])
    coefficient = (1 / 12 + theta ** 2 / 720) if theta < 1e-4 else (
        1 / theta ** 2 - (1 + np.cos(theta)) / (2 * theta * np.sin(theta)))
    jac_inv = np.eye(3) + 0.5 * skew + coefficient * skew @ skew
    return np.r_[np.asarray(stiffness[:3]) * error[:3],
                 jac_inv.T @ (np.asarray(stiffness[3:]) * phi)]


class WrenchCompensator:
    def __init__(self, frames, calibration):
        if frames["sensor_in_flange_pose_wxyz"] is None:
            raise ValueError("HEX measuring origin is unresolved: set frames.sensor_in_flange_pose_wxyz "
                             "to the sensor output reference, not its mounting plane, before TCP wrench collection")
        self.tcp = np.asarray(frames["tcp_in_flange_pose_wxyz"], dtype=float)
        self.sensor = np.asarray(frames["sensor_in_flange_pose_wxyz"], dtype=float)
        self.gravity_base = np.asarray(calibration["G_w"], dtype=float)
        self.force_bias = np.asarray(calibration["B"], dtype=float)
        self.com_sensor = np.asarray(calibration["r"], dtype=float)
        self.torque_bias = np.asarray(calibration["T_bias"], dtype=float)
        for value in (self.gravity_base, self.force_bias, self.com_sensor, self.torque_bias):
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("Calibration needs finite G_w, B, r, T_bias vectors")
        self.r_sensor_tcp = rotation(self.sensor[3:]).inv().apply(self.tcp[:3] - self.sensor[:3])

    def sensor_rotation(self, tcp_pose):
        return rotation(tcp_pose[3:]) * rotation(self.tcp[3:]).inv() * rotation(self.sensor[3:])

    def _sensor_residual(self, raw_wrench, tcp_pose):
        raw = np.asarray(raw_wrench, dtype=float)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            raise ValueError("Invalid raw wrench")
        base_sensor = self.sensor_rotation(tcp_pose)
        gravity_sensor = base_sensor.inv().apply(self.gravity_base)
        force_sensor = raw[:3] - self.force_bias - gravity_sensor
        torque_sensor = raw[3:] - self.torque_bias - np.cross(self.com_sensor, gravity_sensor)
        return base_sensor, force_sensor, torque_sensor

    def compensate_sensor(self, raw_wrench, tcp_pose):
        """External wrench about the sensor output reference, in sensor axes."""
        _, force_sensor, torque_sensor = self._sensor_residual(raw_wrench, tcp_pose)
        return np.r_[force_sensor, torque_sensor]

    def compensate(self, raw_wrench, tcp_pose):
        """External wrench about active TCP, in base axes; units N and Nm."""
        base_sensor, force_sensor, torque_sensor = self._sensor_residual(raw_wrench, tcp_pose)
        torque_tcp_sensor = torque_sensor - np.cross(self.r_sensor_tcp, force_sensor)
        return np.r_[base_sensor.apply(force_sensor), base_sensor.apply(torque_tcp_sensor)]

    def predicted_raw_gravity(self, tcp_pose):
        force = self.sensor_rotation(tcp_pose).inv().apply(self.gravity_base)
        return np.r_[force + self.force_bias, np.cross(self.com_sensor, force) + self.torque_bias]
