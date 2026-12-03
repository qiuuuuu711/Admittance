"""Numpy dataset; torch DataLoader can collate its dictionaries without a torch dependency here."""
import json
from pathlib import Path

import numpy as np


class WindowDataset:
    def __init__(self, directory, split="train", normalize=True):
        self.root = Path(directory)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.stats = json.loads((self.root / self.manifest["stats_file"]).read_text(encoding="utf-8"))
        self.normalize = normalize
        self.length = self.manifest["window"]
        self.index, self.cache = [], {}
        for entry in self.manifest["episodes"]:
            if entry["split"] == split:
                self.index.extend((entry["aligned_file"], start, entry["episode"]) for start in entry["window_starts"])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        filename, start, episode = self.index[index]
        if filename not in self.cache:
            with np.load(self.root / filename, allow_pickle=False) as source:
                self.cache[filename] = {key: source[key] for key in source.files}
        source = self.cache[filename]
        selection = slice(start, start + self.length)
        actual, reference, wrench = (source[key][selection].copy() for key in ("actual_pose", "reference_pose", "wrench"))
        effective = source.get("effective_reference_pose", source["reference_pose"])[selection].copy()
        if self.normalize:
            pmin, pmax = np.array(self.stats["position_min"]), np.array(self.stats["position_max"])
            wmin, wmax = np.array(self.stats["wrench_min"]), np.array(self.stats["wrench_max"])
            actual[:, :3] = (actual[:, :3] - pmin) / np.maximum(pmax - pmin, 1e-6)
            reference[:, :3] = (reference[:, :3] - pmin) / np.maximum(pmax - pmin, 1e-6)
            effective[:, :3] = (effective[:, :3] - pmin) / np.maximum(pmax - pmin, 1e-6)
            wrench = ((wrench - wmin) / np.maximum(wmax - wmin, 1e-6)).astype(np.float32)
        return {"actual_pose": actual, "reference_pose": reference, "effective_reference_pose": effective,
                "wrench": wrench,
                "timestamp_ns": source["timestamp_ns"][selection].copy(), "episode": episode}
