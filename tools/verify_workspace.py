"""Reproducible offline checks, synthetic acquisition/export and machine-readable report."""
import hashlib
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rm65_collect.config import default_config
from rm65_collect.dataset import WindowDataset
from rm65_collect.offline import align_episode, export_dataset
from rm65_collect.recording import write_json
from rm65_collect.runtime import simulate


def main():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"verified_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "tests": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors),
              "offline_success": result.wasSuccessful(),
              "hardware_connections_performed": False,
              "real_motion_performed": False, "physical_stop_latency_measured": False,
              "checks": ["static force equilibrium", "geometric rotational spring gradient",
                         "gravity and sensor-to-TCP wrench transforms", "soft/hard thresholds",
                         "deadman and motion preflight", "zero-only velocity arming from STOP",
                         "fresh state feedback before nonzero commands; persistent STOP cannot arm",
                         "toggle activation, debounce, immediate stop and keyboard speed scaling",
                         "live observation snapshot clock race; real stale/future timestamps still rejected",
                         "paired robot/HEX snapshots and numeric skew failure diagnostics",
                         "fixed nominal equilibrium with limited execution reference; release returns to anchor",
                         "bounded historical pairing; stale/future data and every-packet force stops retained",
                         "per-axis residual dead zones preserve the spring and raw measured wrench",
                         "pre-send deadline and freshness guards; interpreter switch interval restored",
                         "balanced profile ratios, conditional braking margins and delayed synthetic return",
                         "inner workspace cage with unchanged hard limits; finite-bandwidth synthetic retraction",
                         "workspace switch disables reference/velocity cage and hard pose bounds together",
                         "workspace default/legacy enabled; other guards retained when off; export state separation",
                         "reference switch disables advance freeze and spring-error saturation together",
                         "full translation/rotation restoring spring; workspace/soft force independent; legacy export normalization",
                         "new session stop/current TCP snapshot before velocity entry; no saved pose restored",
                         "direct exit stop without velocity reentry; zero-arming translation/rotation drift stops",
                         "requested high-follow 50 Hz accepted; either follow mode retains fresh-session startup/direct stop",
                         "strict follow boolean validation, detailed joint errors and high/low export separation",
                         "source timestamps and stale data",
                         "unknown/rejected command stops without retry", "independent watchdog stop logic",
                         "CRC, sequence wrap, duplication, missing samples",
                         "episode-disjoint split and training-only normalization",
                         "static observation export and gravity regression", "TCP pivot identification",
                         "synthetic 30 ms relative delay recovery within 2 ms"]}
    if result.wasSuccessful():
        with tempfile.TemporaryDirectory(prefix="rm65_verify_") as directory:
            episodes = Path(directory) / "episodes"
            qualities = []
            for _ in range(3):
                path, outcome, _ = simulate(default_config(), episodes, 5)
                if outcome != "completed":
                    raise RuntimeError("Synthetic episode did not complete")
                _, quality = align_episode(path)
                qualities.append(quality)
            manifest = export_dataset(episodes, Path(directory) / "dataset", allow_simulated=True)
            dataset = WindowDataset(Path(directory) / "dataset")
            sample = dataset[0]
            report["synthetic_example"] = {"quality": qualities[0], "split_window_counts": manifest["split_counts"],
                                           "sample_shapes": {key: list(sample[key].shape)
                                                             for key in ("actual_pose", "reference_pose", "wrench")}}
            try:
                import torch
                batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
                report["torch_collation"] = {"version": torch.__version__,
                                              "actual_pose": list(batch["actual_pose"].shape),
                                              "reference_pose": list(batch["reference_pose"].shape),
                                              "wrench": list(batch["wrench"].shape)}
            except ImportError:
                report["torch_collation"] = "not checked; torch is not an acquisition dependency"
    report["source_sha256"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted((ROOT / "rm65_collect").glob("*.py"))}
    output = ROOT / "verification" / "offline_checks.json"
    output.parent.mkdir(exist_ok=True)
    write_json(output, report)
    print(json.dumps({"report": str(output), "tests": result.testsRun,
                      "passed": result.wasSuccessful()}, ensure_ascii=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
