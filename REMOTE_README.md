# NaVILA Remote Deployment — Desktop-server / Laptop-relay

Two-process split for running NaVILA on the K1 when your GPU lives at home
and your robot lives at the lab.

```
   home                                     lab
 ┌─────────────────────────┐          ┌────────────────────────────┐
 │      DESKTOP            │          │         LAPTOP             │
 │  RTX 5090 + NaVILA      │          │  no GPU, ZED + cv2 HUD     │
 │                         │          │                            │
 │  navila_server.py       │  TCP     │  navila_laptop_relay.py    │
 │  port 5555  ◀──────────────────────────  socket client          │
 │  ▲                      │ Tailscale│                            │
 │  │ frames+pose          │          │  ▲    ▼                    │
 │  │ vx,vy,vyaw + text    │          │  │    │  B1LocoClient.Move │
 │  ▼                      │          │  │    ▼                    │
 │  NaVILA + 8-frame buf   │          │  ZED   ┌─────────────┐     │
 │  multi-step planner     │          │  cam   │   K1 ROBOT  │     │
 │  controllers            │          │  ────► │ <robot-ip>        │
 └─────────────────────────┘          └────────────────────────────┘
```

**No torch, no llava, no NaVILA weights on the laptop.** Only the
Booster SDK, OpenCV, and Pillow.

## Files

| file | runs on | what it does |
|---|---|---|
| `navila_server.py` | desktop | loads NaVILA once, TCP-listens on 5555, runs inference + multi-step planner per session |
| `navila_laptop_relay.py` | laptop | grabs head-cam frames, ships JPEGs to the server, drives the K1 via `B1LocoClient.Move`, displays the HUD |
| `navila_protocol.py` | both | length-prefixed JSON-+-blob framing |
| `setup_laptop.sh` | laptop | installs minimal deps + Booster SDK |

## 1. Bootstrap the laptop (once)

```bash
# On the laptop:
mkdir -p ~/Projects/k1_research/experiments/navila
# Either rsync directly from the desktop ...
rsync -av <user>@<desktop-host>:~/Projects/k1_research/experiments/navila/ \
    ~/Projects/k1_research/experiments/navila/
# ... or use the bundled script with --rsync-from:
cd ~/Projects/k1_research/experiments/navila
./setup_laptop.sh --rsync-from <user>@<desktop-host>
```

The setup script:
- creates `$K1RES_DIR/.venv-relay` (pass `--no-venv` to skip)
- `apt install`s the SDK build deps (cmake, asio, tinyxml2, etc.)
- `pip install`s `numpy`, `pillow`, `opencv-python`, `booster_robotics_sdk_python`
- falls back to building the SDK from source if the pip wheel isn't available
- verifies the imports

If you don't want it touching apt or pip, pass `--skip-sdk` and/or
`--skip-pip` and install by hand.

## 2. Start the desktop server

```bash
# On the desktop (with the navila conda env or wherever NaVILA can import):
cd ~/Projects/k1_research/experiments/navila
python navila_server.py --bind 0.0.0.0 --port 5555
```

It loads the model from
`~/Projects/k1_research/booster/NaVILA/checkpoints/navila-llama3-8b-8f`
(override with `--model-path`).

Expected output:

```
[server] loading NaVILA from ~/Projects/k1_research/booster/NaVILA/checkpoints/navila-llama3-8b-8f (this is slow)...
[VLM] loading NaVILA from .../navila-llama3-8b-8f ...
[VLM] NaVILA ready.
[server] model loaded and inference thread running.
[server] listening on 0.0.0.0:5555 — Ctrl-C to exit.
```

If you only want Tailscale-side access, replace `0.0.0.0` with your
desktop's Tailscale IP and let your firewall reject the rest.

## 3. Start the laptop relay

The relay mirrors the three-mode progression of `navila_k1_realrobot.py`:
**print → dry → live**.  Walk up the ladder.

```bash
# On the laptop (venv active if you used one):
source ~/Projects/k1_research/.venv-relay/bin/activate
cd ~/Projects/k1_research/experiments/navila

DESKTOP_IP=100.x.y.z   # your desktop's Tailscale IP

# (a) PRINT mode — no SDK at all. End-to-end network + planner smoke test.
python navila_laptop_relay.py --mode print \
    --image-source static \
    --image-path ~/Projects/k1_research/experiments/vla/test_image.jpg \
    --server "$DESKTOP_IP" \
    --instruction "walk forward 3 meters"

# (b) DRY mode — SDK init + connect to K1, Move() is logged not sent.
python navila_laptop_relay.py --mode dry \
    --image-source mjpeg \
    --mjpeg-url http://<robot-ip>:8080/frame.jpg \
    --server "$DESKTOP_IP" \
    --net eno1 \
    --instruction "walk forward 3 meters | turn left 90 deg"

# (c) LIVE mode — floor cleared, K1 IS WALKING. Emergency-stop: 'q' or Ctrl-C.
python navila_laptop_relay.py --mode live \
    --image-source mjpeg \
    --mjpeg-url http://<robot-ip>:8080/frame.jpg \
    --server "$DESKTOP_IP" \
    --net eno1 \
    --instruction "walk to the chair | turn right 90 deg | walk forward"
```

While the HUD is up:
- press **`q`** for an emergency stop (zeros `Move`, then returns K1 to `kPrepare` so it
  stays standing — it does NOT go limp; `kDamping` is never sent. Closes the socket, exits)
- **Ctrl-C** and `kill` do the same. While a camera fetch hangs, all three can
  take up to 2 s
- if the connection drops, the relay sends zero and ends the session
- if the server stops answering, or its replies are late, the relay sends zero
  once the latest answer belongs to a request older than 1.5 s
  (`--watchdog-seconds`). After 2.5 s without a reply it ends the session
  (`--io-timeout`)
- if the model hangs, the server still answers. It answers zero once the last
  command has expired: the length of the move plus 1.5 s
- if the camera goes quiet, `robot_video_bridge.py` serves its last picture and
  reports how old it is. The relay rejects a picture older than 2 s, and sends
  zero 3 s after the last good one (`--camera-stale-seconds`), so after about
  5 s. A bridge that sends no `X-Frame-Age-Ms` header skips this check
- **a camera that keeps sending one old picture is not noticed.** The age counts
  from when the picture reached the bridge, so it also misses pictures that
  arrive there late
- all of this is tested against a fake robot only, see [README.md](README.md)

## HUD layout

```
┌──────────────────────────────────────────────────────────────┐
│ [LIVE] walk to the chair | turn right 90 deg | walk forward  │
│ step 1/3: walk to the chair                                  │
│ NaVILA: 'move forward 75 cm'                                 │
│                                                              │
│                                                              │
│                  (live camera feed)                          │
│                                                              │
│                                                              │
│                                                              │
│ out: vx=+0.40 vy=+0.00 vyaw=+0.00 [VLM ]                     │
│ vlm: inf#17 412ms  buf=8  stop=False  link_age=0.31s  grab=8ms │
│ press 'q' to emergency-stop                                  │
└──────────────────────────────────────────────────────────────┘
```

- `link_age` is the time since the relay sent the request that the latest answer
  belongs to. If it climbs above 1 s, the link or the server is slow. It says
  nothing about the model.
- `inf#` is the cumulative NaVILA inference count. It goes up once per move, so
  every 2 to 6.5 s. If it stops, NaVILA is wedged.

## Image-source decision tree

The laptop doesn't have the ZED plugged in — it's on the K1.  Two options:

1. **MJPEG stream from the K1 onboard PC.**  Run a tiny ZED→MJPEG bridge
   on the K1's onboard computer (the K1 SDK examples don't include one
   out of the box; the Stereolabs SDK's ZED_SVO_Recorder or a 50-line
   gst-launch pipeline both work).  Then on the laptop pass
   `--image-source mjpeg --mjpeg-url http://<robot-ip>:8080/frame.jpg`.
2. **Plug the ZED into the laptop directly** (e.g. for bench tests
   without the robot).  Install pyzed on the laptop and pass
   `--image-source zed`.  Pyzed is not installed by `setup_laptop.sh` —
   grab it from Stereolabs's release page when you need it.
   NOTE: with `--image-source zed`, ALSO set `NAVILA_UNDISTORT=0`. `prep_frame()`
   undistorts using the BoosterMipi head-cam intrinsics, which are WRONG for ZED
   optics and corrupt the geometry NaVILA sees. The ZED SDK already
   rectifies its own frames. The BoosterMipi (default deploy cam) keeps `NAVILA_UNDISTORT=1`.

For end-to-end smoke testing without any camera, use
`--image-source static --image-path some.jpg` or
`--image-source dir --image-dir recorded_frames/`.

## Latency budget

These are estimates, not measurements, except the NaVILA row. That one comes
from the May 2026 recording, which shows 352 to 355 ms per answer.

| stage | budget | notes |
|---|---|---|
| ZED grab | ~10 ms | VGA / 30 fps |
| JPEG encode (laptop) | ~5 ms | quality 80, ~30 KB at VGA |
| Tailscale RTT | 20–80 ms | depends on routing; direct = lower |
| NaVILA inference | 350–500 ms | on a 5090, batched 8 frames |
| planner + parse | <1 ms | trivial |
| K1 `Move()` send | 1–2 ms | over Ethernet |

The relay's `--tick-period` defaults to 0.4 s — that's how often a fresh
frame is pushed to the server.  Anything between 0.3 and 0.6 s is fine;
go lower only if your link is fast.

NaVILA starts a new answer only when the last move has finished. Extra frames
just refresh the 8-frame buffer, which then covers less time.

## Pre-flight pyramid (before going live)

Climb each rung — don't skip:

1. **Unit tests on the desktop:**
   `cd experiments/navila && python -m unittest discover tests -v`
   (87 tests, ~11 s. Needs `requirements-test.txt`.)
2. **Server boots:**  start `navila_server.py`; confirm the "NaVILA ready"
   line shows up.  This catches checkpoint / CUDA / torch issues.
3. **Print-mode smoke test (laptop, no robot):**  `--mode print
   --image-source static`.  Confirm sub-step transitions in the HUD;
   you should see `step 1/N: ...` etc.
4. **Dry-mode on the powered K1 (laptop, robot in a safe stance):**
   `--mode dry --image-source mjpeg`.  Confirm the K1 SDK init succeeds
   ("[actuator/dry] B1LocoClient initialised") and `Move()` calls are
   logged but never sent.
5. **Live deploy, floor cleared, hand on kill switch:**  `--mode live`.
   Test instruction: `"walk forward 1 meter"`.  Verify it stops within
   1.5 s of `q` press.
6. **Then** try the multi-step instructions.

## Smaller limits

- A move runs on while the model works on the next answer. At 0.4 m/s and 352 ms
  that is about 0.14 m too far.
- If odometry freezes, the turn controller keeps turning until the step's time
  limit. Both are off by default.
- The relay does not check the return code of `Move()`.
- On a slow link the robot pauses between answers. That starts when request and
  reply together take more than about 0.75 s: a command is used until the next
  reply comes, so it gets about two round trips old, and the limit is 1.5 s.
- When a camera fetch hangs, the robot is stopped within 2 s, told to walk once
  more, and stopped for good within 4 s.
- If two steps in a row have the same text and the first one ends in the middle
  of a move, the robot stands still for the rest of that move, up to 6 s.

## Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| `[remote] connecting to ...` hangs | desktop firewall, wrong IP, or server not running | check `ss -tlnp` on desktop, `tailscale ping <desktop>` on laptop |
| `connection refused` | server not started | bring `navila_server.py` up first |
| `[remote] network error: timed out` | server process hung, Tailscale exit-node issue | restart server; check `--io-timeout`; `tailscale status` |
| HUD says "buf=0" forever | the laptop is sending frames but the server isn't decoding | check JPEG quality / corrupted JPEGs; pass `--jpeg-quality 90` |
| robot drifts left/right on "walk forward" | known NaVILA bias; no heading assist without pose | acceptable for short distances; needed a `PoseSource` for assist |
| robot keeps turning on a "turn left N deg" | `--turn-controller` is on and the odometry is wrong or has stopped updating | turn it off (`--no-turn-controller`, the default) |
| `import booster_robotics_sdk_python: No module named ...` | SDK wheel not available for your arch | run `./setup_laptop.sh` again with the source-build fallback, or `--mode print` |
| HUD window doesn't appear | running headless / X forward not set | pass `--no-display` to fall back to console |

## What stays on the desktop

- NaVILA weights (`~/Projects/k1_research/booster/NaVILA/checkpoints/`)
- The conda env with torch / llava / mujoco
- All sim work (`navila_k1_walking_loop.py`)
- This server (`navila_server.py`)

## What needs to live on the laptop

- `navila_protocol.py`, `navila_laptop_relay.py`
- `navila_k1_realrobot.py` (imported by the relay for `ImageSource` / `Actuator` classes)
- `navila_k1_core.py`, `navila_k1_bridge.py` (transitive imports — neither
  triggers torch at module load)
- Booster SDK + Python bindings
- numpy + Pillow + opencv-python

Total laptop footprint: ~30 MB Python deps + the SDK.  No GPU, no model.
