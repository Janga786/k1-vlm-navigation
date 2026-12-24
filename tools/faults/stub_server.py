"""The real navila_server code with a stub model and one injected fault.

Started by run.py, in the checkout under test:
stub_server.py FAULT DELAY_S MODEL_S FAULT_FILE
"""

import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
import navila_protocol as proto  # noqa: E402
import navila_server  # noqa: E402
from navila_k1_core import VLMRunner  # noqa: E402

FAULT = sys.argv[1]
DELAY_S, MODEL_S = float(sys.argv[2]), float(sys.argv[3])
FAULT_FILE = Path(sys.argv[4])     # run.py reads the time of the fault here
WRONG_MESSAGE = FAULT in ("zero_distance", "speed_is_nan")
LATE_S = 2.2                       # longer than the relay's 1.5 s limit

fault_at = float("inf")


def wrong_message():
    if not FAULT_FILE.exists():
        FAULT_FILE.write_text(repr(time.monotonic()))


def model(frames, instruction):
    global fault_at
    if fault_at == float("inf"):
        fault_at = time.monotonic() + DELAY_S
        if not WRONG_MESSAGE:
            FAULT_FILE.write_text(repr(fault_at))
    time.sleep(MODEL_S)
    if time.monotonic() >= fault_at:
        if FAULT == "model_hangs":
            threading.Event().wait()
        if FAULT == "model_raises":
            raise RuntimeError("injected")
        if FAULT == "zero_distance":
            wrong_message()
            return "The next action is move forward 0 cm."
    return "The next action is move forward 75 cm."


real_send_msg = proto.send_msg


def send_msg(sock, header, blob=b""):
    if header["type"] == "state" and time.monotonic() >= fault_at:
        if FAULT == "replies_late":
            time.sleep(LATE_S)
        if FAULT == "speed_is_nan":
            wrong_message()
            header["vx"] = float("nan")
    real_send_msg(sock, header, blob)


proto.send_msg = send_msg

vlm = VLMRunner(Path("unused"))
vlm.set_inference_fn(model)
vlm.start()
listener = proto.listen("127.0.0.1", 0)
print(listener.getsockname()[1], flush=True)   # run.py reads the port
sys.stdout = open(os.devnull, "w")
conn, addr = listener.accept()
navila_server.handle_client(conn, addr, vlm)
