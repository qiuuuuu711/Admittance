import bisect
import threading
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .geometry import interpolate_pose, pose_error


class SampleBuffer:
    def __init__(self, size=4096):
        self.samples = deque(maxlen=size)
        self.lock = threading.Lock()

    def append(self, sample):
        with self.lock:
            if self.samples and sample["t_ns"] <= self.samples[-1]["t_ns"]:
                return False
            self.samples.append(sample)
        return True

    def latest(self):
        with self.lock:
            return self.samples[-1].copy() if self.samples else None

    def latest_pair(self, other):
        """Copy two caches under a common lock interval, without retiming data.

        The collection path always acquires robot then HEX. Producers acquire
        only one buffer lock at a time, so no producer can reverse that order.
        """
        if other is self:
            raise ValueError("A sample pair requires distinct buffers")
        with self.lock, other.lock:
            return (self.samples[-1].copy() if self.samples else None,
                    other.samples[-1].copy() if other.samples else None)

    def _nearest_locked(self, target_ns):
        best = None
        for sample in reversed(self.samples):
            if best is None or abs(sample["t_ns"] - target_ns) < abs(best["t_ns"] - target_ns):
                best = sample
            if sample["t_ns"] <= target_ns:
                break
        return best

    def aligned_pair(self, other, maximum_skew_ns):
        """Prefer latest samples; match history only if their skew is excessive.

        Timestamps remain unchanged. The caller must enforce BOTH latest-stream
        health and selected-sample age limits before using a historical pair.
        """
        if other is self:
            raise ValueError("A sample pair requires distinct buffers")
        with self.lock, other.lock:
            a = self.samples[-1] if self.samples else None
            b = other.samples[-1] if other.samples else None
            if a is None or b is None:
                return None, None, {}
            latest_a, latest_b = a, b
            latest_skew = abs(a["t_ns"] - b["t_ns"])
            mode = "latest"
            if latest_skew > maximum_skew_ns:
                if a["t_ns"] > b["t_ns"]:
                    a = self._nearest_locked(b["t_ns"])
                else:
                    b = other._nearest_locked(a["t_ns"])
                mode = "history_matched" if abs(a["t_ns"] - b["t_ns"]) <= maximum_skew_ns else "unmatched"
            return a.copy(), b.copy(), {
                "time_alignment_mode": mode,
                "latest_robot_sample_ns": latest_a["t_ns"], "latest_hex_sample_ns": latest_b["t_ns"],
                "latest_pose_force_skew_ms": latest_skew / 1e6,
                "robot_alignment_delay_ms": (latest_a["t_ns"] - a["t_ns"]) / 1e6,
                "hex_alignment_delay_ms": (latest_b["t_ns"] - b["t_ns"]) / 1e6}

    def snapshot(self):
        with self.lock:
            return list(self.samples)

    def pose_at(self, target_ns, max_gap_ns, allow_nearest=False):
        # Online queries normally need the last few packets. Avoid copying and
        # scanning up to 4096 rows on every HEX packet/control tick.
        with self.lock:
            values = []
            newer = None
            for sample in reversed(self.samples):
                if sample["t_ns"] <= target_ns:
                    values = [sample] + ([newer] if newer is not None else [])
                    break
                newer = sample
            if not values and newer is not None:
                values = [newer]
        if not values:
            return None
        return pose_at(values, target_ns, max_gap_ns, allow_nearest)

    def velocity(self, span_ns=40_000_000):
        with self.lock:
            if len(self.samples) < 2:
                return np.zeros(6)
            last = self.samples[-1]
            first = self.samples[0]
            for sample in reversed(self.samples):
                if sample["t_ns"] <= last["t_ns"] - span_ns:
                    first = sample
                    break
        dt = (last["t_ns"] - first["t_ns"]) / 1e9
        return pose_error(last["pose"], first["pose"]) / dt if dt > 0 else np.zeros(6)


def pose_at(values, target_ns, max_gap_ns, allow_nearest=False):
    times = [s["t_ns"] for s in values]
    right = bisect.bisect_left(times, target_ns)
    if right < len(times) and times[right] == target_ns:
        return np.asarray(values[right]["pose"]), {"gap_ns": 0, "nearest_ns": 0, "extrapolated": False}
    if 0 < right < len(times):
        a, b = values[right - 1], values[right]
        gap = b["t_ns"] - a["t_ns"]
        if gap <= max_gap_ns:
            fraction = (target_ns - a["t_ns"]) / gap
            return interpolate_pose(a["pose"], b["pose"], fraction), {
                "gap_ns": gap, "nearest_ns": min(target_ns - a["t_ns"], b["t_ns"] - target_ns),
                "extrapolated": False,
            }
    if allow_nearest:
        item = values[min(max(right, 0), len(values) - 1)] if right == 0 else values[right - 1]
        age = abs(target_ns - item["t_ns"])
        if age <= max_gap_ns:
            return np.asarray(item["pose"]), {"gap_ns": age, "nearest_ns": age, "extrapolated": True}
    return None


def percentile_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0}
    return {"count": int(len(values)), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)), "mean": float(np.mean(values))}


class PoseInterpolator:
    """Pre-index offline pose streams; avoid scanning all poses for every grid point."""
    def __init__(self, samples):
        if len(samples) < 2:
            raise ValueError("Need two poses")
        self.times = np.array([row["t_ns"] for row in samples], dtype=np.int64)
        self.poses = np.array([row["pose"] for row in samples], dtype=float)
        if (np.diff(self.times) <= 0).any() or not np.isfinite(self.poses).all():
            raise ValueError("Pose samples must be finite and strictly time ordered")
        self.origin = int(self.times[0])
        self.slerp = Slerp((self.times - self.origin) / 1e9,
                           Rotation.from_quat(self.poses[:, [4, 5, 6, 3]]))

    def many(self, timestamps, max_gap_ns):
        targets = np.asarray(timestamps, dtype=np.int64)
        right = np.searchsorted(self.times, targets, side="left")
        right_safe = np.minimum(right, len(self.times) - 1)
        exact = self.times[right_safe] == targets
        left_safe = np.maximum(right_safe - 1, 0)
        gap = self.times[right_safe] - self.times[left_safe]
        valid = exact | ((right > 0) & (right < len(self.times)) & (gap <= max_gap_ns))
        fraction = (targets - self.times[left_safe]) / np.maximum(gap, 1)
        poses = np.full((len(targets), 7), np.nan)
        poses[valid, :3] = ((1 - fraction[valid, None]) * self.poses[left_safe[valid], :3]
                            + fraction[valid, None] * self.poses[right_safe[valid], :3])
        if valid.any():
            q_xyzw = self.slerp((targets[valid] - self.origin) / 1e9).as_quat()
            poses[valid, 3:] = q_xyzw[:, [3, 0, 1, 2]]
        nearest = np.minimum(np.abs(targets - self.times[left_safe]), np.abs(self.times[right_safe] - targets))
        gap = np.where(exact, 0, gap)
        return poses, valid, gap, nearest
