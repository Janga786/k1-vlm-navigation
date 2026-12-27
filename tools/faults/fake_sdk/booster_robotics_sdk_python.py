"""Stand-in for the Booster SDK. Moves nothing and logs every call to a file."""

import json
import os
import time

_log = open(os.environ["FAKE_ROBOT_LOG"], "a", buffering=1)


def _write(**event):
    _log.write(json.dumps({"t": time.monotonic(), **event}) + "\n")


class RobotMode:
    kPrepare = "kPrepare"
    kWalking = "kWalking"


class ChannelFactory:
    @classmethod
    def Instance(cls):
        return cls()

    def Init(self, *args):
        pass


class GetModeResponse:
    mode = None


class B1LocoClient:
    mode = RobotMode.kPrepare

    def Init(self):
        pass

    def ChangeMode(self, mode):
        self.mode = mode
        _write(mode=mode)
        return 0

    def GetMode(self, response):
        response.mode = self.mode
        return 0

    def Move(self, vx, vy, vyaw):
        _write(move=[vx, vy, vyaw])
        return 0
