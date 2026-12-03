import argparse
import json
from pathlib import Path

from .config import default_config, load_config
from .recording import json_value, write_json


def parser():
    root = argparse.ArgumentParser(description="RM65 contact dataset collection; defaults never enable robot motion")
    commands = root.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init-config", help="Write a new configuration with unverified frame/payload placeholders")
    init.add_argument("--output", default="configs/collection.json")
    for name in ("collect", "simulate"):
        command = commands.add_parser(name, help="Real devices (observe by default)" if name == "collect" else "No hardware imports or connections")
        command.add_argument("--config", default="configs/collection.json")
        command.add_argument("--output", default="episodes")
        command.add_argument("--seconds", type=float, default=30 if name == "collect" else 8)
        if name == "collect":
            command.add_argument("--enable-motion", action="store_true", help="Requires verified configuration; button 1 toggles motion by default")
            command.add_argument("--with-mouse", action="store_true", help="Also log HID in observation-only mode")
            command.add_argument("--quiet-status", action="store_true", help="Suppress periodic console output; keep complete disk logs")
        else:
            command.add_argument("--fault", choices=("hex_stale", "hard_force", "deadline"))
    align = commands.add_parser("align", help="Resample one episode and report alignment support/quality")
    align.add_argument("episode")
    align.add_argument("--output")
    export = commands.add_parser("export", help="Create episode-disjoint splits and train-only statistics")
    export.add_argument("source")
    export.add_argument("--output", required=True)
    export.add_argument("--seed", type=int, default=42)
    export.add_argument("--allow-simulated", action="store_true")
    export.add_argument("--train-only", action="store_true", help="Debug only; no validation/test claims")
    lag = commands.add_parser("estimate-lag", help="Offline relative gravity-response delay diagnostic")
    lag.add_argument("episode")
    lag.add_argument("--free-space", action="store_true", help="Confirm this was contact-free, low-speed excitation")
    calibration = commands.add_parser("fit-calibration", help="Offline static gravity/bias regression")
    calibration.add_argument("--csv", required=True)
    calibration.add_argument("--output", required=True)
    calibration.add_argument("--deduplicate", action="store_true")
    calibration.add_argument("--exclude", default="")
    tcp = commands.add_parser("fit-tcp", help="Offline stationary-tip pivot fit using FLANGE poses")
    tcp.add_argument("--csv", required=True)
    tcp.add_argument("--output", required=True)
    static = commands.add_parser("calibration-csv", help="Export C-marked quiet observation segments for gravity fitting")
    static.add_argument("episode")
    static.add_argument("--output", required=True)
    static.add_argument("--free-space", action="store_true")
    static.add_argument("--rotation-verified", action="store_true")
    empty = commands.add_parser("preprocess-empty-gripper", help="Offline six-axis gravity refit and TCP transfer for the empty gripper")
    empty.add_argument("--csv", required=True)
    empty.add_argument("--config", default="configs/collection.json")
    empty.add_argument("--output", default="预处理/results")
    empty.add_argument("--refit", action="store_true", help="Regenerate the configured empty-gripper calibration from the source CSV")
    return root


def main():
    args = parser().parse_args()
    try:
        if args.command == "init-config":
            path = Path(args.output)
            if path.exists():
                raise ValueError("Configuration already exists; refusing to overwrite")
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, default_config())
            result = {"configuration": str(path)}
        elif args.command in ("collect", "simulate"):
            from .runtime import collect, simulate
            config = load_config(args.config)
            if args.command == "simulate":
                path, outcome, reason = simulate(config, args.output, args.seconds, args.fault)
            else:
                path, outcome, reason = collect(config, args.output, args.seconds, args.enable_motion, args.with_mouse, args.quiet_status)
            result = {"episode": str(path), "outcome": outcome, "reason": reason}
            print(json.dumps(result, ensure_ascii=False, default=json_value))
            if outcome == "fault":
                raise SystemExit(2)
            return
        elif args.command == "align":
            from .offline import align_episode
            path, quality = align_episode(args.episode, args.output)
            result = {"aligned_file": str(path), "quality": quality}
        elif args.command == "export":
            from .offline import export_dataset
            result = export_dataset(args.source, args.output, args.allow_simulated, args.train_only, args.seed)
        elif args.command == "estimate-lag":
            from .offline import estimate_gravity_lag
            result = estimate_gravity_lag(args.episode, args.free_space)
        elif args.command == "fit-calibration":
            from .preprocessing import fit_legacy_calibration
            result = fit_legacy_calibration(args.csv, args.deduplicate,
                                            tuple(int(x) for x in args.exclude.split(",") if x.strip()))
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, result)
        elif args.command == "fit-tcp":
            from .preprocessing import pivot_tcp
            result = pivot_tcp(args.csv)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, result)
        elif args.command == "calibration-csv":
            from .preprocessing import export_static_calibration
            result = export_static_calibration(args.episode, args.output, args.free_space, args.rotation_verified)
        elif args.command == "preprocess-empty-gripper":
            from .preprocessing import process_empty_gripper
            report = process_empty_gripper(args.csv, args.config, args.output, args.refit)
            result = {"status": report["status"], "samples": report["unique_segment_seq_rows"],
                      "report": str(Path(args.output) / "empty_gripper_preprocessing_check.json"),
                      "exports": report["exports"], "hardware_verified": report["hardware_verified"]}
        print(json.dumps(result, ensure_ascii=False, default=json_value, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser().exit(2, f"ERROR: {exc}\n")
