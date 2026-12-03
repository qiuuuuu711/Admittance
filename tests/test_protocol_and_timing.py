import json
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rm65_collect.devices import SequenceCounter, decode_mouse_report, parse_hex_packet
from rm65_collect.gripper import decode_status, modbus_crc
from rm65_collect.timing import SampleBuffer, pose_at
from rm65_collect.watchdog import _watch, stop_via_json


class ProtocolTests(unittest.TestCase):
    def test_hex_scaling_status_and_truncation(self):
        packet = struct.pack(">III6i", 12, 20, 4, 10000, -20000, 30000, 100000, -200000, 300000)
        seq, counter, status, wrench = parse_hex_packet(packet)
        self.assertEqual((seq, counter, status), (12, 20, 4))
        np.testing.assert_array_equal(wrench, [1, -2, 3, 1, -2, 3])
        with self.assertRaises(ValueError):
            parse_hex_packet(packet[:30])

    def test_hex_sequence_wrap_duplicates_and_old_packets(self):
        counter = SequenceCounter()
        self.assertTrue(counter.accept(0xFFFFFFFF))
        self.assertTrue(counter.accept(0))
        self.assertFalse(counter.accept(0))
        self.assertFalse(counter.accept(0xFFFFFFFF))
        self.assertTrue(counter.accept(3))
        self.assertEqual((counter.duplicates, counter.out_of_order, counter.lost), (1, 1, 2))

    def test_mouse_combined_split_and_button_reports(self):
        combined = bytes([1]) + struct.pack("<6h", 1, -2, 3, 4, -5, 6)
        self.assertEqual(decode_mouse_report(combined), [("translation", (1, -2, 3)), ("rotation", (4, -5, 6))])
        self.assertEqual(decode_mouse_report(bytes([2]) + struct.pack("<3h", -4, 5, 6)), [("rotation", (-4, 5, 6))])
        self.assertEqual(decode_mouse_report(bytes([3, 2])), [("buttons", 2)])

    def test_robotiq_status_crc_and_no_commands(self):
        body = bytes([9, 3, 6, 0xB9, 0, 0, 200, 150, 20])
        reply = body + struct.pack("<H", modbus_crc(body))
        status = decode_status(reply)
        self.assertEqual(status["position"], 150)
        self.assertEqual(status["current_mA"], 200)
        self.assertTrue(status["activated"])
        with self.assertRaises(ValueError):
            decode_status(reply[:-1] + bytes([reply[-1] ^ 1]))

    def test_cache_read_does_not_refresh_timestamp(self):
        buffer = SampleBuffer()
        row = {"t_ns": 10, "rx_ns": 10, "pose": [0, 0, 0, 1, 0, 0, 0]}
        self.assertTrue(buffer.append(row))
        self.assertFalse(buffer.append(row))
        for _ in range(5):
            self.assertEqual(buffer.latest()["rx_ns"], 10)

    def test_interpolation_gap_and_no_unbounded_extrapolation(self):
        values = [{"t_ns": 0, "pose": [0, 0, 0, 1, 0, 0, 0]},
                  {"t_ns": 20_000_000, "pose": [0.02, 0, 0, 1, 0, 0, 0]}]
        result = pose_at(values, 10_000_000, 30_000_000)
        self.assertAlmostEqual(result[0][0], 0.01)
        self.assertEqual(result[1]["nearest_ns"], 10_000_000)
        self.assertIsNone(pose_at(values, 10_000_000, 5_000_000))
        self.assertIsNone(pose_at(values, 80_000_000, 30_000_000, True))


class FakeSocket:
    def __init__(self):
        self.messages, self.closed = [], False
        self.chunks = [b'{"command":"set_arm_', b'stop","arm_stop":true}\r\n']

    def settimeout(self, value):
        pass

    def sendall(self, value):
        self.messages.append(value)

    def recv(self, value):
        return self.chunks.pop(0) if self.chunks else b""

    def close(self):
        self.closed = True


class WatchdogTests(unittest.TestCase):
    def test_independent_stop_acknowledgement(self):
        sock = FakeSocket()
        result = stop_via_json("unused", 8080, 0.2, sock)
        self.assertTrue(result["acknowledged"])
        self.assertEqual(json.loads(sock.messages[0]), {"command": "set_arm_stop"})
        self.assertTrue(sock.closed)

    def test_expired_heartbeat_stops_without_control_thread(self):
        sock = FakeSocket()
        heartbeat, armed = SimpleNamespace(value=0), SimpleNamespace(value=True)
        fault, done, ready = threading.Event(), threading.Event(), threading.Event()
        with tempfile.TemporaryDirectory() as directory, patch("rm65_collect.watchdog.socket.create_connection", return_value=sock):
            report = Path(directory) / "stop.json"
            _watch("unused", 8080, 0.12, 0.2, heartbeat, armed, fault, done, ready, str(report))
            self.assertTrue(fault.is_set())
            saved = json.loads(report.read_text())
            self.assertTrue(saved["tripped"])
            self.assertTrue(saved["stop_attempts"][0]["acknowledged"])
            self.assertFalse(saved["physical_stop_verified"])
