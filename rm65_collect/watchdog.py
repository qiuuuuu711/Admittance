"""A separate process can request a stop even if the SDK call/control thread hangs."""
import json
import multiprocessing as mp
import socket
import time
from pathlib import Path


class SharedFlag:
    """Lock-free flag: a killed parent must not strand a semaphore in the stop path."""
    def __init__(self, context):
        self.value = context.Value("b", False, lock=False)

    def set(self):
        self.value.value = True

    def is_set(self):
        return bool(self.value.value)

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while not self.is_set() and time.monotonic() < deadline:
            time.sleep(min(0.001, max(0, deadline - time.monotonic())))
        return self.is_set()


def stop_via_json(ip, port, timeout, existing_socket=None):
    sock = existing_socket
    try:
        if sock is None:
            sock = socket.create_connection((ip, port), timeout=timeout)
        sock.settimeout(timeout)
        sock.sendall(b'{"command":"set_arm_stop"}\r\n')
        received = b""
        while len(received) < 8192:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
            for line in received.splitlines():
                try:
                    result = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if result.get("command") == "set_arm_stop":
                    return {"requested": True, "acknowledged": result.get("arm_stop") is True,
                            "response": result}
        return {"requested": True, "acknowledged": False, "error": "missing_stop_ack"}
    except OSError as exc:
        return {"requested": True, "acknowledged": False, "error": repr(exc)}
    finally:
        if sock is not None:
            sock.close()


def _watch(ip, port, deadline_s, socket_timeout, heartbeat, armed, fault, finish, ready, path):
    # This connection is independent of the SDK handle. Opening it does not move the robot.
    connection = None
    report = {"startup_ok": False, "tripped": False, "physical_stop_verified": False}
    try:
        connection = socket.create_connection((ip, port), timeout=socket_timeout)
        report["startup_ok"] = True
        ready.set()
        while not finish.wait(0.005):
            if armed.value and (fault.is_set() or time.perf_counter_ns() - heartbeat.value > deadline_s * 1e9):
                report.update({"tripped": True, "trigger_ns": time.perf_counter_ns(),
                               "trigger": "fault_event" if fault.is_set() else "heartbeat_expired"})
                fault.set()
                break
        if armed.value:
            report["stop_attempts"] = []
            for attempt in range(3):
                result = stop_via_json(ip, port, socket_timeout, connection if attempt == 0 else None)
                connection = None
                report["stop_attempts"].append(result)
                if result["acknowledged"]:
                    break
    except Exception as exc:
        report["error"] = repr(exc)
        fault.set()
        ready.set()
    finally:
        if connection:
            connection.close()
        report["finished_ns"] = time.perf_counter_ns()
        Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")


class ProcessWatchdog:
    def __init__(self, config, episode_path):
        context = mp.get_context("spawn")
        self.heartbeat = context.Value("q", time.perf_counter_ns(), lock=False)
        self.armed = context.Value("b", False, lock=False)
        self.fault = SharedFlag(context)
        self.finish = SharedFlag(context)
        self.ready = context.Event()
        robot, safety = config["robot"], config["safety"]
        self.process = context.Process(
            target=_watch, args=(robot["ip"], robot["port"], safety["watchdog_timeout_s"],
                                 safety["stop_socket_timeout_s"], self.heartbeat, self.armed,
                                 self.fault, self.finish, self.ready,
                                 str(Path(episode_path) / "watchdog.json")),
            name="rm65-independent-stop-watchdog", daemon=False)

    def start(self):
        self.process.start()
        if not self.ready.wait(3) or self.fault.is_set():
            self.close()
            raise RuntimeError("Independent stop connection unavailable; motion remains disabled")

    def arm(self):
        self.beat()
        self.armed.value = True

    def beat(self):
        self.heartbeat.value = time.perf_counter_ns()

    def close(self):
        self.finish.set()
        if self.process.pid is not None:
            self.process.join(timeout=4)
            if self.process.is_alive():
                raise RuntimeError("Stop watchdog still running: use the physical emergency stop")
