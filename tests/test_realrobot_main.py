"""navila_k1_realrobot.main() in print mode with a stub model."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import navila_k1_realrobot as realrobot  # noqa: E402


class EndOfPlanTests(unittest.TestCase):

    def test_plan_ends_without_an_exception(self):
        with tempfile.TemporaryDirectory() as d:
            frame = Path(d) / "frame.jpg"
            Image.new("RGB", (64, 48)).save(frame)
            argv = ["navila_k1_realrobot.py", "--mode", "print",
                    "--image-source", "static", "--image-path", str(frame),
                    "--instruction", "walk forward", "--per-step-time", "0.2"]

            def load_stub(runner, **_):
                runner.set_inference_fn(lambda frames, ins: "move forward 25 cm")

            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(realrobot.VLMRunner, "load_model", load_stub):
                realrobot.main()


if __name__ == "__main__":
    unittest.main()
