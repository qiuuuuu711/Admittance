import hashlib
import importlib.metadata
import json
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_value,
                                    allow_nan=False), encoding="utf-8")


def load_jsonl(path):
    rows = []
    if not Path(path).exists():
        return rows
    with Path(path).open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL {path}:{index}; do not silently repair training data") from exc
    return rows


class EpisodeWriter:
    """One writer owns all file handles. A full queue is a fault, never a silent drop."""
    def __init__(self, output, metadata, on_fault=lambda reason: None, capacity=16384):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.path = Path(output) / ("episode_" + stamp)
        self.path.mkdir(parents=True, exist_ok=False)
        self.metadata = dict(metadata)
        self.metadata.update({"schema_version": 1, "created_utc": stamp,
                              "clock_anchor": {"monotonic_ns": time.perf_counter_ns(), "unix_ns": time.time_ns()},
                              "complete": False})
        packages = {}
        for name in ("numpy", "scipy", "robotic-arm", "hidapi", "pyserial"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        code = {}
        for source in Path(__file__).parent.glob("*.py"):
            code[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        self.metadata.update({"packages": packages, "source_sha256": code})
        write_json(self.path / "metadata.json", self.metadata)
        self.queue = queue.Queue(maxsize=capacity)
        self.done = threading.Event()
        self.on_fault = on_fault
        self.failed = None
        self.counts = {}
        self.thread = threading.Thread(target=self._run, name="episode-writer", daemon=True)
        self.thread.start()

    def put(self, stream, row):
        if self.failed:
            return False
        try:
            self.queue.put_nowait((stream, row))
            return True
        except queue.Full:
            self.failed = "logger_queue_full"
            self.on_fault(self.failed)
            return False

    def _run(self):
        files = {}
        last_flush = time.monotonic()
        try:
            while not self.done.is_set() or not self.queue.empty():
                try:
                    stream, row = self.queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if stream not in files:
                    files[stream] = (self.path / f"{stream}.jsonl").open("x", encoding="utf-8")
                files[stream].write(json.dumps(row, default=json_value, allow_nan=False, separators=(",", ":")) + "\n")
                self.counts[stream] = self.counts.get(stream, 0) + 1
                if time.monotonic() - last_flush >= 0.25:
                    for handle in files.values():
                        handle.flush()
                    last_flush = time.monotonic()
        except Exception as exc:
            self.failed = f"logger_error:{type(exc).__name__}:{exc}"
            self.on_fault(self.failed)
        finally:
            for handle in files.values():
                handle.close()

    def close(self, outcome, reason=None):
        self.done.set()
        self.thread.join(timeout=8)
        if self.thread.is_alive():
            raise RuntimeError("Logger did not drain; episode remains incomplete")
        self.metadata.update({"complete": not bool(self.failed), "outcome": outcome,
                              "reason": reason or self.failed, "records": self.counts})
        write_json(self.path / "metadata.json", self.metadata)

