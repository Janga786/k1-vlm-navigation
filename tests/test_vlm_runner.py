"""VLMRunner with an injected inference function: no model, no GPU."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navila_k1_core import VLMRunner  # noqa: E402

ZERO = (0.0, 0.0, 0.0)


class VLMRunnerTests(unittest.TestCase):

    def setUp(self):
        self.release = threading.Event()   # frees a model call that hangs

    def start(self, model, instruction):
        vlm = VLMRunner(Path("unused"), action_duration=0.2)
        vlm.set_inference_fn(model)
        vlm.bootstrap_buffer(Image.new("RGB", (64, 48)))
        vlm.set_instruction(instruction)
        vlm.start()
        self.addCleanup(vlm.shutdown)
        self.addCleanup(self.release.set)
        return vlm

    def test_command_expires_when_the_model_hangs(self):
        calls = []

        def model(frames, instruction):
            calls.append(instruction)
            if len(calls) > 1:
                self.release.wait()
            return "move forward 4 cm"     # 0.2 m/s for 0.2 s

        vlm = self.start(model, "walk")
        deadline = time.perf_counter() + 2.0
        while vlm.get_command() == ZERO and time.perf_counter() < deadline:
            time.sleep(0.01)
        # Valid for the 0.2 s hold plus 1.5 s of grace.
        time.sleep(0.8)
        self.assertNotEqual(vlm.get_command(), ZERO)
        time.sleep(1.7)
        self.assertEqual(vlm.get_command(), ZERO)

    def test_answer_to_the_old_instruction_is_dropped(self):
        first_asked, second_asked = threading.Event(), threading.Event()

        def model(frames, instruction):
            if instruction == "first":
                first_asked.set()
                self.release.wait()
                return "stop"
            second_asked.set()
            return "move forward 4 cm"

        vlm = self.start(model, "first")
        self.assertTrue(first_asked.wait(2.0))
        vlm.clear_stop()                   # what the planner does between steps
        vlm.set_instruction("second")
        self.release.set()                 # only now does "stop" come back
        self.assertTrue(second_asked.wait(2.0))
        self.assertFalse(vlm.stop_event.is_set())


if __name__ == "__main__":
    unittest.main()
