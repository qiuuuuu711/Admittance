"""Optional read-only Robotiq 2F Modbus RTU status. Never activates or moves fingers."""
import struct
import threading
import time


def modbus_crc(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def decode_status(frame, slave=9):
    if len(frame) != 11 or frame[:3] != bytes([slave, 3, 6]):
        raise ValueError("Invalid Robotiq status reply")
    if modbus_crc(frame[:-2]) != int.from_bytes(frame[-2:], "little"):
        raise ValueError("Robotiq CRC mismatch")
    status, reserved, fault, echo, position, current = frame[3:9]
    return {"activated": bool(status & 1), "go_to": bool(status & 8),
            "activation_status": (status >> 4) & 3, "object_detection": (status >> 6) & 3,
            "fault": fault & 15, "requested_position_echo": echo,
            "position": position, "current_mA": current * 10}


class GripperStatus:
    def __init__(self, config, emit, fault):
        self.c, self.emit, self.fault = config["gripper"], emit, fault
        self.done, self.lock = threading.Event(), threading.Lock()
        self.latest = None
        self.serial = self.thread = None
        self.initial_position = None

    def start(self):
        import serial
        if not self.c["serial_port"]:
            raise ValueError("Set gripper.serial_port for serial_status mode")
        self.serial = serial.Serial(self.c["serial_port"], self.c["baudrate"], timeout=0.08,
                                    write_timeout=0.08)
        self.thread = threading.Thread(target=self._run, name="robotiq-status-only", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            body = bytes([self.c["slave_id"], 3, 0x07, 0xD0, 0, 3])
            request = body + struct.pack("<H", modbus_crc(body))
            while not self.done.is_set():
                begin = time.perf_counter_ns()
                self.serial.reset_input_buffer()
                self.serial.write(request)
                reply = self.serial.read(11)
                end = time.perf_counter_ns()
                status = decode_status(reply, self.c["slave_id"])
                row = {"t_ns": (begin + end) // 2, "rx_ns": end, "request_ns": begin,
                       "round_trip_ns": end - begin, **status}
                self.emit("gripper", row)
                with self.lock:
                    self.latest = row
                if status["fault"] or not status["activated"] or status["activation_status"] != 3:
                    self.fault("gripper_fault_or_not_activated")
                if self.initial_position is None:
                    self.initial_position = status["position"]
                elif abs(status["position"] - self.initial_position) > 3:
                    self.fault("gripper_changed_fixed_payload_state")
                self.done.wait(max(0, 1 / self.c["status_hz"] - (end - begin) / 1e9))
        except Exception as exc:
            if not self.done.is_set():
                self.fault(f"gripper_status:{exc}")

    def read(self):
        with self.lock:
            return self.latest.copy() if self.latest else None

    def close(self):
        self.done.set()
        if self.thread:
            self.thread.join(timeout=1)
        if self.serial:
            self.serial.close()
