"""navila_laptop_relay without a robot, a camera or a server."""

from __future__ import annotations

import socket
import struct
import sys
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
