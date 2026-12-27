"""navila_laptop_relay without a robot, a camera or a server."""

from __future__ import annotations

import os
import signal
import socket
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import navila_laptop_relay as relay  # noqa: E402
import navila_protocol as proto  # noqa: E402

FORWARD = {"type": "state", "vx": 0.4, "vy": 0.0, "vyaw": 0.0}


class BadReplyTests(unittest.TestCase):
    """One good reply, then a bad one: the session ends with a zero command."""

    def check(self, send_bad_reply):
        client = relay.RemoteVLMClient("unused", 0, "walk", {}, period=0.01)
        client.sock, server = socket.socketpair()
        self.addCleanup(server.close)
        self.addCleanup(client.shutdown)
        client.start_ticking()
        proto.recv_msg(server)
        proto.send_msg(server, FORWARD)
        proto.recv_msg(server)
        self.assertEqual(client.get_state().vx, 0.4)
        send_bad_reply(server)
        client._thread.join(timeout=2.0)
        state = client.get_state()
        self.assertTrue(state.connection_lost)
        self.assertEqual(state.vx, 0.0)

    def test_speed_is_not_a_number(self):
        self.check(lambda s: proto.send_msg(s, {**FORWARD, "vx": float("nan")}))

    def test_speed_is_missing(self):
        self.check(lambda s: proto.send_msg(s, {"type": "state"}))

    def test_reply_is_not_json(self):
        self.check(lambda s: s.sendall(struct.pack(">I", 5) + b"{bad}"
                                       + struct.pack(">I", 0)))

    def test_clip_never_passes_a_value_that_is_not_finite(self):
        for v in (float("nan"), float("inf"), float("-inf")):
            self.assertEqual(relay._clip(v, 0.4), 0.0)


class FakeActuator:
    def __init__(self):
        self.sent = []
        self.shut_down = False

    def init(self):
        pass

    def send(self, vx, vy, vyaw):
        self.sent.append((vx, vy, vyaw))

    def shutdown(self):
        self.shut_down = True


class AlwaysForward:
    """Stands in for RemoteVLMClient: a healthy link that says walk forward."""

    def __init__(self, **_):
        pass

    def _nothing(self, *_):
        pass

    connect_and_handshake = start_ticking = shutdown = _nothing
    set_frame_jpeg = set_pose = _nothing

    def get_state(self):
        return relay.RemoteState(vx=0.4, last_update_at=time.perf_counter())


class LateReply(relay.RemoteVLMClient):
    """The first answer takes 0.3 s. There is no second one."""
    answered = False

    def connect_and_handshake(self):
        self.sock, server = socket.socketpair()
        self.sock.settimeout(0.5)
        threading.Thread(target=self.answer, args=(server,), daemon=True).start()

    def answer(self, server):
        with server:
            proto.recv_msg(server)
            time.sleep(0.3)
            proto.send_msg(server, FORWARD)
            proto.recv_msg(server)       # the second request: 0.3 s was enough
            type(self).answered = True
            try:
                proto.recv_msg(server)
            except ConnectionError:
                pass


class FakeCamera:
    def __call__(self):
        return Image.new("RGB", (64, 48))

    def close(self):
        pass


class MainLoopTests(unittest.TestCase):

    def run_main(self, actuator, camera=None, *args, link=AlwaysForward):
        argv = ["navila_laptop_relay.py", "--server", "unused", "--no-display",
                "--instruction", "walk", "--max-seconds", "0.5", *args]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(relay, "RemoteVLMClient", link), \
                mock.patch.object(relay, "make_actuator", lambda _: actuator), \
                mock.patch.object(relay, "make_image_source",
                                  lambda _: camera or FakeCamera()):
            relay.main()

    def setUp(self):
        # main() replaces both handlers. This one also shows a signal that
        # main() did not handle.
        self.missed = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            old = signal.signal(sig, lambda s, _: self.missed.append(s))
            self.addCleanup(signal.signal, sig, old)

    def test_sigterm_during_init_still_shuts_the_robot_down(self):
        actuator = FakeActuator()
        actuator.init = lambda: os.kill(os.getpid(), signal.SIGTERM)
        self.run_main(actuator)
        self.assertEqual(self.missed, [])
        self.assertEqual(actuator.sent, [(0.0, 0.0, 0.0)])
        self.assertTrue(actuator.shut_down)

    def test_failure_after_init_still_shuts_the_robot_down(self):
        actuator = FakeActuator()
        with mock.patch.object(relay, "make_pose_source",
                               side_effect=RuntimeError("no odometry")):
            try:
                self.run_main(actuator)
            except RuntimeError:
                pass
        self.assertTrue(actuator.shut_down)

    def test_time_spent_in_a_hung_camera_fetch_counts(self):
        class HangingCamera(FakeCamera):
            fetches = 0

            def __call__(self):
                self.fetches += 1
                if self.fetches > 1:      # the first is the start-up frame
                    time.sleep(0.4)
                    raise TimeoutError("camera")
                return super().__call__()

        actuator = FakeActuator()
        self.run_main(actuator, HangingCamera(), "--image-source", "mjpeg",
                      "--camera-stale-seconds", "0.2")
        self.assertEqual(actuator.sent[0], (0.0, 0.0, 0.0))

    def test_no_moving_command_after_a_stop_during_the_camera_fetch(self):
        class KilledDuringFetch(FakeCamera):
            fetches = 0

            def __call__(self):
                self.fetches += 1
                if self.fetches > 1:      # the first is the start-up frame
                    os.kill(os.getpid(), signal.SIGTERM)
                return super().__call__()

        actuator = FakeActuator()
        self.run_main(actuator, KilledDuringFetch())
        self.assertEqual(actuator.sent, [(0.0, 0.0, 0.0)])

    def test_a_reply_that_took_too_long_does_not_move_the_robot(self):
        actuator = FakeActuator()
        self.run_main(actuator, None, "--watchdog-seconds", "0.2",
                      link=LateReply)
        self.assertTrue(LateReply.answered)
        self.assertEqual(set(actuator.sent), {(0.0, 0.0, 0.0)})


if __name__ == "__main__":
    unittest.main()
