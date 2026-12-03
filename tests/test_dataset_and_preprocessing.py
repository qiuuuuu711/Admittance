import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rm65_collect.config import default_config
from rm65_collect.dataset import WindowDataset
from rm65_collect.geometry import WrenchCompensator, quaternion
from rm65_collect.offline import align_episode, estimate_gravity_lag, export_dataset, window_starts
from rm65_collect.preprocessing import export_static_calibration, fit_legacy_calibration, pivot_tcp
from rm65_collect.recording import write_json
from rm65_collect.runtime import observation, simulate
from rm65_collect.timing import SampleBuffer


class DatasetTests(unittest.TestCase):
    def test_end_to_end_shapes_episode_split_and_train_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for _ in range(3):
                episode, outcome, _ = simulate(default_config(), root / "episodes", 5)
                self.assertEqual(outcome, "completed")
                aligned, quality = align_episode(episode)
                self.assertGreater(quality["valid_training_rows"], 20)
                self.assertIsNone(quality["physical_time_error_bound_ms"])
                self.assertFalse(quality["physical_capture_alignment_certified"])
                with np.load(aligned) as data:
                    self.assertEqual(data["actual_pose"].shape[1], 7)
                    self.assertEqual(data["wrench"].shape[1], 6)
                    np.testing.assert_allclose(np.linalg.norm(data["actual_pose"][data["valid"], 3:], axis=1), 1, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "No complete"):
                export_dataset(root / "episodes", root / "disallowed")
            manifest = export_dataset(root / "episodes", root / "dataset", allow_simulated=True)
            self.assertEqual({entry["split"] for entry in manifest["episodes"]}, {"train", "validation", "test"})
            self.assertEqual(len({entry["episode"] for entry in manifest["episodes"]}), 3)
            dataset = WindowDataset(root / "dataset")
            item = dataset[0]
            self.assertEqual(item["actual_pose"].shape, (16, 7))
            self.assertEqual(item["reference_pose"].shape, (16, 7))
            self.assertEqual(item["wrench"].shape, (16, 6))
            self.assertEqual(item["actual_pose"].dtype, np.float32)
            self.assertTrue(np.isfinite(item["wrench"]).all())
            self.assertEqual(np.diff(item["timestamp_ns"]).tolist(), [20_000_000] * 15)
            positions = []
            for entry in manifest["episodes"]:
                if entry["split"] == "train":
                    with np.load(root / "dataset" / entry["aligned_file"]) as data:
                        positions.extend([data["actual_pose"][data["valid"], :3], data["reference_pose"][data["valid"], :3]])
            np.testing.assert_allclose(dataset.stats["position_min"], np.concatenate(positions).min(axis=0))

    def test_windows_do_not_cross_deadman_or_invalid_frames(self):
        valid = np.ones(40, dtype=bool)
        segment = np.r_[np.ones(20, dtype=int), np.full(20, 2)]
        valid[3] = False
        starts = window_starts(valid, segment, 16, 1)
        self.assertTrue(all(not start <= 3 < start + 16 for start in starts))
        self.assertTrue(all(start + 16 <= 20 or start >= 20 for start in starts))

    def test_injected_stale_force_hard_force_and_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            for failure, expected in (("hex_stale", ("hex_stale", "time_skew")), ("hard_force", ("hard_force",)), ("deadline", ("deadline",))):
                episode, outcome, reason = simulate(default_config(), directory, 3, failure)
                self.assertEqual(outcome, "fault")
                self.assertTrue(any(text in reason for text in expected), reason)

    def test_relative_delay_diagnostic_with_known_synthetic_lag(self):
        config = default_config()
        calibration = {"G_w": [0, 0, -9], "B": [0.1, 0.2, 9], "r": [0, 0, 0.06], "T_bias": [0, 0, 0]}
        comp = WrenchCompensator(config["frames"], calibration)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "metadata.json", {"config": config, "calibration": calibration})
            base = 1_000_000_000_000
            def pose(t):
                return np.r_[[0.4, 0, 0.3], quaternion(Rotation.from_euler("xyz", [0.5*np.sin(1.1*t), 0.3*np.sin(0.7*t), 0]))]
            with (root / "robot.jsonl").open("w") as robot, (root / "hex.jsonl").open("w") as sensor:
                for index in range(601):
                    t = index * 0.01
                    now = base + index * 10_000_000
                    robot.write(json.dumps({"t_ns": now, "rx_ns": now, "pose": pose(t).tolist()}) + "\n")
                    sensor.write(json.dumps({"t_ns": now, "rx_ns": now, "status": 0, "accepted": True,
                                            "raw_wrench": comp.predicted_raw_gravity(pose(t - 0.03)).tolist()}) + "\n")
            result = estimate_gravity_lag(root, True)
            self.assertAlmostEqual(result["best"]["additional_hex_delay_ms"], 30, delta=2)
            self.assertFalse(result["configuration_modified"])
            with self.assertRaises(ValueError):
                estimate_gravity_lag(root, False)


class PivotTests(unittest.TestCase):
    def test_current_observation_to_calibration_fit(self):
        config = default_config()
        calibration = {"G_w": [0.05, -0.02, -9.2], "B": [0.1, 0.2, 9.0],
                       "r": [0.002, 0.001, 0.07], "T_bias": [0.01, -0.02, 0.03]}
        comp = WrenchCompensator(config["frames"], calibration)
        rng = np.random.default_rng(8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "metadata.json", {"config": config, "calibration": calibration})
            with (root / "robot.jsonl").open("w") as robot, (root / "hex.jsonl").open("w") as force, \
                    (root / "control.jsonl").open("w") as controls:
                for group in range(8):
                    pose = np.r_[[0.4, 0, 0.3], quaternion(Rotation.from_rotvec(rng.normal(0, 0.7, 3)))]
                    for j in range(80):
                        timestamp = 1_000_000_000_000 + (group * 80 + j) * 10_000_000
                        robot.write(json.dumps({"t_ns": timestamp, "pose": pose.tolist()}) + "\n")
                        force.write(json.dumps({"t_ns": timestamp, "status": 0, "seq": group * 80 + j,
                                                "raw_wrench": comp.predicted_raw_gravity(pose).tolist()}) + "\n")
                        controls.write(json.dumps({"t_ns": timestamp, "phase": f"calib_{group + 1}"}) + "\n")
            csv_path = root / "static.csv"
            with self.assertRaises(ValueError):
                export_static_calibration(root, csv_path, False, False)
            result = export_static_calibration(root, csv_path, True, True)
            self.assertEqual(result["static_segments"], 8)
            fitted = fit_legacy_calibration(csv_path, True)
            for key in ("G_w", "B", "r", "T_bias"):
                np.testing.assert_allclose(fitted[key], calibration[key], atol=1e-10)

    def test_pivot_recovers_translation_and_rejects_degenerate_poses(self):
        rng = np.random.default_rng(42)
        offset, point = np.array([0.01, 0.02, 0.25]), np.array([0.4, 0.1, 0.3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pivot.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["flange_x", "flange_y", "flange_z", "flange_qw", "flange_qx", "flange_qy", "flange_qz"])
                for _ in range(12):
                    rot = Rotation.from_rotvec(rng.normal(0, 0.3, 3))
                    writer.writerow(np.r_[point - rot.apply(offset), quaternion(rot)])
            result = pivot_tcp(path)
            np.testing.assert_allclose(result["tcp_translation_in_flange_m"], offset, atol=1e-12)
            self.assertFalse(result["tcp_orientation_solved"])
