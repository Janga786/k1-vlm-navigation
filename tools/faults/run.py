#!/usr/bin/env python3
"""Break one part of the relay at a time. Time how long the robot keeps moving.

Runs the real navila_laptop_relay.py and navila_server.py on this machine with a
stub model, a fake camera and a fake robot library that logs every call. Needs
numpy and pillow. No robot, GPU or model. Linux or macOS.

    python tools/faults/run.py                         # one pass, under 2 minutes
    python tools/faults/run.py --runs 5 --window 25    # the table in the README
    python tools/faults/run.py --src ../old-checkout   # measure another version

Each number is the time from the fault to the last command that was not zero.
For a part that breaks, the clock starts when it breaks, even if nothing can
notice yet. For a wrong message, it starts when the message is sent.
"""

import argparse
import io
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DELAY_S = 3.0      # from the first model call to the fault, in the first run
LATER_S = 0.48     # each run breaks the part this much later than the run before,
                   # so at another point of the 0.4 s request cycle and of the move
MODEL_S = 0.352    # one answer of the real model on an RTX 5090

CASES = ["no_fault", "server_dies", "server_silent", "replies_late",
         "model_hangs", "model_raises", "zero_distance", "speed_is_nan",
         "sigterm", "sigterm_camera_hangs", "camera_hangs",
         "camera_feed_stops", "camera_frozen"]


class Camera(ThreadingHTTPServer):
    """A new picture for every request, until its fault starts."""
    daemon_threads = True
    fault_at = float("inf")

    def __init__(self, fault):
        super().__init__(("127.0.0.1", 0), CameraHandler)
        self.fault = fault
        self.count = 0
        self.closed = threading.Event()


class CameraHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        cam, age = self.server, 0.0
        broken_for = time.monotonic() - cam.fault_at
        if broken_for < 0 or "camera" not in cam.fault:
            cam.count += 1
        elif cam.fault.endswith("camera_hangs"):
            cam.closed.wait()
            return
        elif cam.fault == "camera_feed_stops":
            age = broken_for      # robot_video_bridge.py reports this
        jpeg = io.BytesIO()
        Image.new("RGB", (640, 360), (cam.count % 256, 90, 90)).save(jpeg, "JPEG")
        self.send_response(200)
        self.send_header("X-Frame-Age-Ms", f"{age * 1000:.1f}")
        self.end_headers()
        self.wfile.write(jpeg.getvalue())

    def log_message(self, *_):
        pass


def run_case(src, fault, delay, window):
    """Returns (seconds from the fault to the last moving command, zero commands
    between the first and the last moving one, whether the relay ended by sending
    zero and leaving walking mode)."""
    with tempfile.TemporaryDirectory() as tmp:
        robot_log, fault_file = Path(tmp, "robot"), Path(tmp, "fault")
        relay_log = Path(tmp, "relay")
        robot_log.touch()
        env = {**os.environ, "PYTHONPATH": str(HERE / "fake_sdk"),
               "FAKE_ROBOT_LOG": str(robot_log), "NAVILA_UNDISTORT": "0"}
        camera = Camera(fault)
        threading.Thread(target=camera.serve_forever, daemon=True).start()
        server = subprocess.Popen(
            [sys.executable, str(HERE / "stub_server.py"), fault, str(delay),
             str(MODEL_S), str(fault_file)],
            cwd=src, env=env, stdout=subprocess.PIPE, text=True)
        port = server.stdout.readline().strip()
        with open(relay_log, "w") as out:
            relay = subprocess.Popen(
                [sys.executable, "navila_laptop_relay.py", "--mode", "live",
                 "--net", "lo", "--no-display", "--instruction", "walk to the chair",
                 "--server", "127.0.0.1", "--port", port, "--image-source", "mjpeg",
                 "--mjpeg-url",
                 f"http://127.0.0.1:{camera.server_port}/frame.jpg"],
                cwd=src, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            fault_at, give_up = None, time.monotonic() + 30
            while fault_at is None or time.monotonic() < fault_at:
                if relay.poll() is not None or time.monotonic() > give_up:
                    sys.exit(f"{fault}: the relay ended before the fault\n"
                             + relay_log.read_text())
                time.sleep(0.005)
                if fault_file.exists() and fault_file.read_text():
                    fault_at = camera.fault_at = float(fault_file.read_text())
            if fault == "server_dies":
                server.kill()
            elif fault == "server_silent":
                server.send_signal(signal.SIGSTOP)
            elif fault.startswith("sigterm"):
                if fault == "sigterm_camera_hangs":
                    time.sleep(0.5)      # now the relay waits for a picture
                fault_at = time.monotonic()
                relay.terminate()
            while relay.poll() is None and time.monotonic() < fault_at + window:
                time.sleep(0.02)
            end = time.monotonic()
            if relay.poll() is None:
                relay.send_signal(signal.SIGINT)
            relay.wait(timeout=10)
        finally:
            relay.kill()
            server.kill()
            camera.closed.set()
            camera.shutdown()
        events = [json.loads(line) for line in robot_log.read_text().splitlines()]

    moves = [(e["t"], any(e["move"])) for e in events if "move" in e]
    modes = [e["mode"] for e in events if "mode" in e]
    moving = [t for t, is_moving in moves if is_moving and t <= end]
    if not any(fault_at - 0.5 < t < fault_at for t in moving):
        sys.exit(f"{fault}: the robot was not moving before the fault")
    pauses = sum(moving[0] < t < moving[-1] for t, is_moving in moves
                 if not is_moving)
    return (max(0.0, moving[-1] - fault_at), pauses,
            not moves[-1][1] and modes[-1] == "kPrepare")


def describe_machine(src):
    try:
        cpu = next(line.split(":")[1].strip() for line in open("/proc/cpuinfo")
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor() or platform.machine()
    try:
        commit = subprocess.run(
            ["git", "-C", src, "describe", "--always", "--dirty"],
            capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        commit = ""
    return (f"code: {commit or 'unknown'}\n"
            f"machine: {cpu}, {platform.system()}, "
            f"Python {platform.python_version()}\n"
            f"date: {time.strftime('%Y-%m-%d')}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(HERE.parents[1]),
                    help="checkout to measure (default: this one)")
    ap.add_argument("--only", choices=CASES, action="append")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--window", type=float, default=6.0,
                    help="seconds to watch after the fault")
    ap.add_argument("--fail-over", type=float, metavar="S",
                    help="exit 1 if a robot still moves this long after a fault")
    args = ap.parse_args()

    print(describe_machine(args.src))
    print(f"stub model: {MODEL_S * 1000:.0f} ms per answer. "
          f"Watched for {args.window:.0f} s after the fault.\n")
    print("Seconds from the fault to the last moving command")
    failed = False
    for fault in args.only or CASES:
        results = [run_case(args.src, fault, DELAY_S + i * LATER_S, args.window)
                   for i in range(args.runs)]
        times = [r[0] for r in results]
        cells = " ".join(f"{t:6.2f}" for t in times)
        note = "" if all(r[2] for r in results) else "  ended without a stop"
        if fault == "no_fault":
            note += f"  pauses while walking: {max(r[1] for r in results)}"
        elif args.fail_over is not None and max(times) > args.fail_over:
            failed = True
        print(f"{fault:20s} {cells}   worst {max(times):6.2f}{note}", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
