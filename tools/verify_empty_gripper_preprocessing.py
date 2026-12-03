"""Offline empty-gripper refit, six-axis gravity compensation and TCP transfer."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rm65_collect.preprocessing import process_empty_gripper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/collection.json")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", default="预处理/results/empty_gripper_preprocessing_check.json")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    report_path = Path(args.output)
    result = process_empty_gripper(args.csv, args.config, report_path.parent, args.refit, report_path.name)
    print(json.dumps({"status": result["status"], "samples": result["unique_segment_seq_rows"],
                      "report": str(report_path), "exports": result["exports"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
