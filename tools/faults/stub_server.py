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
FAULT_FILE = Path(sys.argv[4])

first_call = None


def active(*names):
    """True if FAULT is one of these and its time has come."""
    if (FAULT not in names or first_call is None
            or time.monotonic() < first_call + DELAY_S):
        return False
    if not FAULT_FILE.exists():
        FAULT_FILE.write_text(repr(time.monotonic()))
    return True


def model(frames, instruction):
    global first_call
    first_call = first_call or time.monotonic()
    if active("model_hangs"):
        threading.Event().wait()
    if active("model_raises"):
        raise RuntimeError("injected")
    time.sleep(MODEL_S)
    if active("zero_distance"):
        return "The next action is move forward 0 cm."
    return "The next action is move forward 75 cm."


real_send_msg = proto.send_msg


def send_msg(sock, header, blob=b""):
    if header["type"] == "state":
        active("no_fault", "sigterm")     # only notes the time for run.py
        if active("server_dies"):
            os._exit(1)
        if active("server_silent"):
            threading.Event().wait()
        if active("speed_is_nan"):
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
