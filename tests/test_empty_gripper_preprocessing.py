import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rm65_collect.config import default_config
from rm65_collect.geometry import WrenchCompensator, pose_from_rpy
from rm65_collect.preprocessing import process_empty_gripper


class EmptyGripperPipelineTests(unittest.TestCase):
    def configuration(self, root):
        config = default_config()
        config["frames"].update({
            "tcp_in_flange_pose_wxyz": [0, 0, 0.1505, 1, 0, 0, 0],
            "sensor_in_flange_pose_wxyz": [0, 0, 0.008, 1, 0, 0, 0],
            "sensor_origin_basis": "user_authorized_mounting_plane_assumption",
            "sensor_origin_assumption_authorized": True,
        })
        config["gripper"].update({"payload_state": "empty_gripper_no_pin", "pin_extension_m": 0.0})
        config["calibration"]["file"] = "payload_empty_gripper.json"
        path = root / "configs/collection.json"
        path.parent.mkdir()
        path.write_text(json.dumps(config), encoding="utf-8")
        return config, path

    def test_refit_deduplicate_compensate_and_export_six_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, path = self.configuration(root)
            expected = {"G_w": [0, 0, -9], "B": [0.1, 0.2, 9.1],
                        "r": [0.001, -0.002, 0.06], "T_bias": [0.01, 0.02, 0.03]}
            comp = WrenchCompensator(config["frames"], expected)
            angles = [(0, 0, 0), (0.4, 0, 0), (-0.4, 0, 0), (0, 0.4, 0),
                      (0, -0.4, 0), (0.3, 0.2, 0.6), (-0.3, -0.2, 0.3)]
            source = root / "raw.csv"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["segment", "label", "t", "seq_sensor", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "px", "py", "pz", "rx", "ry", "rz"])
                for segment, rpy in enumerate(angles):
                    raw = comp.predicted_raw_gravity(pose_from_rpy([0, 0, 0, *rpy]))
                    for seq in range(40):
                        row = [segment, "static", segment * 2 + seq / 100, seq, *raw, 0.3, 0.1, 0.4, *rpy]
                        writer.writerow(row)
                        if seq < 2:
                            writer.writerow(row)
            report = process_empty_gripper(source, path, root / "out", refit=True)
            self.assertEqual(report["source_rows"], 294)
            self.assertEqual(report["unique_segment_seq_rows"], 280)
            self.assertEqual(report["duplicate_rows_removed"], 14)
            self.assertTrue(report["tcp_transfer_complete"])
            self.assertFalse(report["sensor_origin_manufacturer_verified"])
            self.assertFalse(report["hardware_verified"])
            self.assertEqual(report["statics_sign_probes_passed"], 3)
            for name, values in expected.items():
                np.testing.assert_allclose(report["fit_parameters"][name], values, atol=1e-10)
            with np.load(root / "out/empty_gripper_compensated.npz") as data:
                self.assertEqual(data["wrench_tcp_base"].shape, (280, 6))
                np.testing.assert_allclose(data["wrench_sensor"], 0, atol=1e-10)
                np.testing.assert_allclose(data["wrench_tcp_base"], 0, atol=1e-10)
                self.assertNotIn("actual_pose", data.files)
            with (root / "out/empty_gripper_compensated.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 280)
            self.assertIn("external_tcp_base_Tz_Nm", rows[0])
            self.assertIn("raw_sensor_Tz_Nm", rows[0])

    def test_pin_profile_is_rejected_before_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, path = self.configuration(root)
            config["gripper"]["pin_extension_m"] = 0.01
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires d=0"):
                process_empty_gripper(root / "not_read.csv", path, root / "out", refit=True)
