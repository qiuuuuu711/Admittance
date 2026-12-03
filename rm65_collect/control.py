import numpy as np

from .geometry import cap_norm, elastic_wrench, integrate_pose, pose_error, quaternion, rotation


class SafetyFault(RuntimeError):
    pass


def check_wrench(wrench, safety, raw=False):
    wrench = np.asarray(wrench, dtype=float)
    if wrench.shape != (6,) or not np.isfinite(wrench).all():
        raise SafetyFault("nonfinite_wrench")
    force_key, torque_key = ("raw_force_N", "raw_torque_Nm") if raw else ("hard_force_N", "hard_torque_Nm")
    if np.linalg.norm(wrench[:3]) >= safety[force_key]:
        raise SafetyFault("raw_force_limit" if raw else "hard_force_limit")
    if np.linalg.norm(wrench[3:]) >= safety[torque_key]:
        raise SafetyFault("raw_torque_limit" if raw else "hard_torque_limit")


def remove_into_contact(vector, reaction):
    vector, reaction = np.asarray(vector), np.asarray(reaction)
    denominator = float(reaction @ reaction)
    product = float(vector @ reaction)
    return vector - reaction * product / denominator if denominator > 1e-12 and product < 0 else vector.copy()


class AdmittanceController:
    """Absolute-velocity damping; all twists/wrenches expressed at the TCP in base axes.

    M * d(v_virtual)/dt = elastic(X_effective, X_measured) + W_ext - B*v_virtual.
    X_nominal integrates accepted operator increments. Execution limits never
    overwrite that equilibrium when the operator input is zero.
    Actual motion is always read from robot feedback, not integrated from the command.
    """
    def __init__(self, config, initial_pose):
        self.config = config
        self.c, self.s = config["controller"], config["safety"]
        self.mass = np.asarray(self.c["mass"], dtype=float)
        self.damping = np.asarray(self.c["damping"], dtype=float)
        self.stiffness = np.asarray(self.c["stiffness"], dtype=float)
        self.origin = np.asarray(initial_pose, dtype=float).copy()
        self.reference = self.origin.copy()
        self.effective_reference = self.origin.copy()
        self.velocity = np.zeros(6)
        self.enabled = False
        self.segment = 0
        self.workspace_limits_enabled = self.s.get("workspace_limits_enabled", True)
        self.reference_limits_enabled = self.c.get("reference_limits_enabled", True)
        self.soft_extent = (np.asarray(self.s["workspace_half_extent_m"], dtype=float)
                            - self.s.get("workspace_soft_margin_m", 0.005))
        self.soft_rotation = self.s["workspace_rotation_rad"] - self.s.get("workspace_rotation_soft_margin_rad", 0.02)

    def _workspace_reference(self, pose):
        pose = pose.copy()
        if not self.workspace_limits_enabled:
            return pose
        extent = self.soft_extent
        pose[:3] = np.clip(pose[:3], self.origin[:3] - extent, self.origin[:3] + extent)
        delta = pose_error(pose, self.origin)[3:]
        from scipy.spatial.transform import Rotation
        pose[3:] = quaternion(Rotation.from_rotvec(cap_norm(delta, self.soft_rotation)) * rotation(self.origin[3:]))
        return pose

    def step(self, actual_pose, wrench, nominal_twist, dt, enabled):
        actual = np.asarray(actual_pose, dtype=float)
        wrench = np.asarray(wrench, dtype=float)
        nominal = np.asarray(nominal_twist, dtype=float)
        if actual.shape != (7,) or not np.isfinite(actual).all() or nominal.shape != (6,) or not np.isfinite(nominal).all():
            raise SafetyFault("nonfinite_pose_or_input")
        rotation(actual[3:])
        if not np.isfinite(dt) or not 0 < dt <= self.s["max_control_dt_s"]:
            raise SafetyFault(f"control_deadline: phase=controller_step elapsed_ms={dt * 1000:.3f} "
                              f"limit_ms={self.s['max_control_dt_s'] * 1000:.1f}")
        check_wrench(wrench, self.s)
        extent = np.asarray(self.s["workspace_half_extent_m"])
        if self.workspace_limits_enabled and (np.abs(actual[:3] - self.origin[:3]) > extent + 1e-6).any():
            raise SafetyFault(f"actual_workspace_limit: offset_m={(actual[:3] - self.origin[:3]).tolist()} "
                              f"hard_half_extent_m={extent.tolist()}")
        angle = float(np.linalg.norm(pose_error(actual, self.origin)[3:]))
        if self.workspace_limits_enabled and angle > self.s["workspace_rotation_rad"] + 1e-6:
            raise SafetyFault(f"actual_orientation_limit: angle_rad={angle:.8f} "
                              f"hard_limit_rad={self.s['workspace_rotation_rad']:.8f}")
        flags = []
        if not enabled:
            self.reference, self.velocity, self.enabled = actual.copy(), np.zeros(6), False
            self.effective_reference = actual.copy()
            return {"reference": self.reference.copy(), "effective_reference": self.effective_reference.copy(),
                    "requested_reference": self.reference.copy(),
                    "nominal_twist": np.zeros(6), "velocity": self.velocity.copy(), "flags": [],
                    "active": False, "segment": self.segment, "elastic_wrench": np.zeros(6),
                    "workspace_limits_enabled": self.workspace_limits_enabled,
                    "reference_limits_enabled": self.reference_limits_enabled,
                    "controlled_wrench": np.zeros(6)}
        if not self.enabled:
            self.reference, self.velocity = actual.copy(), np.zeros(6)
            self.segment += 1
        self.enabled = True
        nominal = np.r_[cap_norm(nominal[:3], self.c["speed_m_s"]),
                        cap_norm(nominal[3:], self.c["speed_rad_s"])]
        operator_twist = nominal.copy()
        unconstrained_reference = integrate_pose(self.reference, operator_twist, dt)
        soft_groups = [(slice(0, 3), "soft_force_N"), (slice(3, 6), "soft_torque_Nm")]
        for group, limit in soft_groups:
            if np.linalg.norm(wrench[group]) >= self.s[limit]:
                nominal[group] = remove_into_contact(nominal[group], wrench[group])
                flags.append("soft_force" if group.start == 0 else "soft_torque")
        requested = integrate_pose(self.reference, nominal, dt)
        previous_reference = self.reference.copy()
        nominal_reference = self._workspace_reference(requested)
        # An inactive operator axis must not move its equilibrium in response
        # to measured displacement or execution/workspace projections.
        for group in (slice(0, 3), slice(3, 7)):
            speed_group = slice(0, 3) if group.start == 0 else slice(3, 6)
            if not np.any(np.abs(nominal[speed_group]) > 1e-12):
                nominal_reference[group] = previous_reference[group]
        if self.reference_limits_enabled:
            old_error = pose_error(previous_reference, actual)
            proposed_error = pose_error(nominal_reference, actual)
            # Freeze an increment that increases an already excessive lead.
            # Zero input always retains the previous nominal equilibrium.
            for error_group, pose_group, limit in ((slice(0, 3), slice(0, 3), self.c["reference_lead_m"]),
                                                   (slice(3, 6), slice(3, 7), self.c["reference_lead_rad"])):
                proposed_size = np.linalg.norm(proposed_error[error_group])
                if proposed_size > limit and proposed_size > np.linalg.norm(old_error[error_group]) + 1e-12:
                    nominal_reference[pose_group] = previous_reference[pose_group]
                    flags.append("reference_advance_blocked")
        if np.linalg.norm(pose_error(nominal_reference, requested)) > 1e-9:
            flags.append("reference_clipped")
        self.reference = nominal_reference.copy()
        candidate = nominal_reference.copy()
        if self.reference_limits_enabled:
            error = pose_error(candidate, actual)
            clipped_error = np.r_[cap_norm(error[:3], self.c["reference_lead_m"]),
                                  cap_norm(error[3:], self.c["reference_lead_rad"])]
            candidate = integrate_pose(actual, clipped_error, 1.0)
        candidate = self._workspace_reference(candidate)
        if np.linalg.norm(pose_error(candidate, nominal_reference)) > 1e-9:
            flags.append("reference_clipped")
        self.effective_reference = candidate.copy()
        spring = elastic_wrench(candidate, actual, self.stiffness)
        # A continuous dead zone is used only in control; dataset wrench remains untouched.
        db = np.asarray(self.c["deadband"])
        controlled_wrench = np.sign(wrench) * np.maximum(np.abs(wrench) - db, 0)
        decay = np.exp(-self.damping * dt / self.mass)
        desired = decay * self.velocity + (1 - decay) * (spring + controlled_wrench) / self.damping
        speed_limited = np.r_[cap_norm(desired[:3], self.c["speed_m_s"]),
                              cap_norm(desired[3:], self.c["speed_rad_s"])]
        if not np.allclose(desired, speed_limited, atol=1e-10):
            flags.append("speed_clipped")
        change = speed_limited - self.velocity
        change = np.r_[cap_norm(change[:3], self.c["accel_m_s2"] * dt),
                       cap_norm(change[3:], self.c["accel_rad_s2"] * dt)]
        command = self.velocity + change
        if not np.allclose(command, speed_limited, atol=1e-10):
            flags.append("accel_clipped")
        # Safety projections run AFTER rate limits, so old inward velocity cannot leak through.
        for group, limit in soft_groups:
            if np.linalg.norm(wrench[group]) >= self.s[limit]:
                command[group] = remove_into_contact(command[group], wrench[group])
        if self.workspace_limits_enabled:
            # Outside the soft cage, permit bounded inward motion without snapping.
            lower_velocity = np.minimum(0, (self.origin[:3] - self.soft_extent - actual[:3]) / dt)
            upper_velocity = np.maximum(0, (self.origin[:3] + self.soft_extent - actual[:3]) / dt)
            constrained = np.clip(command[:3], lower_velocity, upper_velocity)
            if not np.allclose(command[:3], constrained, atol=1e-12):
                command[:3] = constrained
                flags.append("workspace_clipped")
            # Rotational look-ahead uses the same geometric cage as position.
            predicted_pose = integrate_pose(actual, command, dt)
            predicted_angle = np.linalg.norm(pose_error(predicted_pose, self.origin)[3:])
            if predicted_angle > self.soft_rotation and predicted_angle > angle:
                command[3:] = 0
                flags.append("workspace_clipped")
        if not np.isfinite(command).all():
            raise SafetyFault("nonfinite_command")
        self.velocity = command.copy()  # Anti-windup follows the actually transmitted limit.
        return {"reference": self.reference.copy(), "effective_reference": candidate.copy(),
                "requested_reference": requested,
                "controlled_wrench": controlled_wrench.copy(),
                "unconstrained_reference": unconstrained_reference, "operator_twist": operator_twist,
                "nominal_twist": nominal, "velocity": command, "flags": sorted(set(flags)),
                "workspace_limits_enabled": self.workspace_limits_enabled,
                "reference_limits_enabled": self.reference_limits_enabled,
                "workspace_angle_rad": angle,
                "workspace_soft_angle_rad": self.soft_rotation if self.workspace_limits_enabled else None,
                "workspace_hard_angle_rad": self.s["workspace_rotation_rad"] if self.workspace_limits_enabled else None,
                "active": True, "segment": self.segment, "elastic_wrench": spring}
