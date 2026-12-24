# NaVILA → K1: VLM-driven humanoid navigation

A pretrained vision-language navigation model (NaVILA, 8B parameters) looks through the Booster
K1 humanoid's head camera, emits natural-language navigation actions at about 1 Hz, and a
multi-step planner plus two small classical controllers turn those actions into velocity
commands. The same "brain" drives either a simulated K1 in MuJoCo or the real K1.

**What I built:** the shared planner and controllers (`navila_k1_core.py`), the MuJoCo closed loop
around my trained walking policy, the real-robot actuator with print/dry/live modes, the
desktop-server / laptop-relay split used on the physical robot, and the 73 offline unit tests.
Fort Lewis College, summer 2026 (advisor: Dr. Yiyan Li).

## Demo (simulation)

Both clips are **MuJoCo simulation**, not real hardware: NaVILA commanding the walking policy I
trained.

| third-person view | head camera (what NaVILA sees) |
|---|---|
| [`docs/demo_third_person.mp4`](docs/demo_third_person.mp4) | [`docs/demo_head_camera.mp4`](docs/demo_head_camera.mp4) |

## Results and scope

| where | what ran | walker |
|---|---|---|
| MuJoCo (sim2sim) | NaVILA + planner commanding my PPO velocity-tracking policy (235→12 MLP, 50 Hz, trained in Isaac Lab) | my trained policy |
| Real K1, May 2026 | NaVILA live for **two natural-language episodes** (the recorded one: "walk to the volley ball and turn 90 degrees") with zero teleoperation, through the relay in this repo (`navila_server.py` on an RTX 5090, ~350 ms per inference; `navila_laptop_relay.py` sending Booster SDK velocity commands) | Booster's built-in walker (`B1LocoClient.Move`) |

- **My trained walking policy has only worked in simulation.** It has not walked the real robot;
  both live episodes used Booster's built-in walker.
- No navigation score is claimed for the live episodes or for the MuJoCo demos in this repo.
- In the MuJoCo demos, the proximity check and heading assist use privileged information: the
  target's known world coordinates and the robot's true pose from the simulator. NaVILA itself
  sees only camera frames. On the real robot both are off by default, so a sub-step ends on
  NaVILA's own "stop" or the time limit.
- Recordings of the live session (relay screen capture and a third-person clip) and the
  1,077-episode simulated benchmark (VLN-CE-Isaac, Isaac Sim) are linked from
  [k1-navila-research](https://github.com/Janga786/k1-navila-research); see its
  `receipts/media/LIVE_EPISODE_RECEIPT.md` for the claim boundary.

## Quick start

```bash
# offline unit tests (no NaVILA, no MuJoCo, no SDK needed; ~5 s)
pip install -r requirements-test.txt
python -m unittest discover tests -v

# MuJoCo closed loop (needs the setup in "Setup notes" below)
python navila_k1_walking_loop.py --instruction "walk to the red box | turn right 90 deg" --save-video out
```

Real-robot use goes print → dry → live; see [Real-robot path](#real-robot-path-navila_k1_realrobotpy),
[`REMOTE_README.md`](REMOTE_README.md) for the server/relay split, and
[`VALIDATION.md`](VALIDATION.md) for the pre-flight checklist.

## Two execution paths

| script | who walks the K1 | use case |
|---|---|---|
| `navila_k1_walking_loop.py` | **trained PPO velocity policy** in MuJoCo | sim2sim development; harder NaVILA test (synthetic renders) |
| `navila_k1_realrobot.py` | **K1's built-in walker** (`B1LocoClient.Move`) | real-robot path (also imported by the laptop relay) |

## Architecture (shared between both paths)

```
                ┌──────────────────────────────────────┐
                │           ImageSource                │
                │  zed | mjpeg | dir | static | mujoco │
                └──────────────────┬───────────────────┘
                                   │ PIL.Image
                ┌──────────────────▼───────────────────┐
                │         VLMRunner (thread)           │
                │   - 8-frame ring buffer              │
                │   - NaVILA generate() ~350-500 ms    │
                │   - parse_action regex               │
                └──────────────────┬───────────────────┘
                                   │ (vx, vy, vyaw)
                                   │ + stop_event
                ┌──────────────────▼───────────────────┐
                │       Multi-step planner             │
                │   - parse_substeps                   │
                │   - check_termination per tick       │
                │     (yaw target | proximity |        │
                │      closest approach | stop |       │
                │      time)                           │
                │   - apply_controllers                │
                │     (TURN | HEAD | VLM passthrough)  │
                └──────────────────┬───────────────────┘
                                   │ (vx, vy, vyaw)
                ┌──────────────────▼───────────────────┐
                │             Actuator                 │
                │   trained policy (sim) | print       │
                │   | dry SDK | live SDK               │
                └──────────────────────────────────────┘
```

The shared brain — VLMRunner, planner, controllers — lives in
**[`navila_k1_core.py`](navila_k1_core.py)** and is covered by 73 offline unit tests
in **[`tests/`](tests/)**.

## Multi-step instructions

Chain sub-steps with `|`, `;`, or `then`. Each sub-step terminates on the
**first** of:

| trigger | when | how it's detected |
|---|---|---|
| **yaw target** | turn complete (±5° tolerance) | auto-parsed from `turn (left\|right) N (deg\|rad)` |
| **proximity** | K1 within 1 m of a known target | auto-detected from `red box`/`blue box`/`green box` |
| **closest approach** | K1 has gotten ≥1.5 m close and now retreating | tracks `min_distance` |
| **NaVILA "stop"** | NaVILA emits stop | `parse_action()` |
| **time limit** | per-sub-step backstop (default 25 s) | wall-clock |

Examples:

```
"navigate to the red box"
"walk to the red box | turn right 90 deg | walk forward"
"walk to the red box; turn left 45 degrees; walk to the blue box"
"walk forward until reaching the red box, then turn right 90 deg, then walk forward"
```

## Inner-loop controllers

NaVILA's atomic actions are coarse and biased toward "move forward". Two
classical controllers ride underneath, both gated by the parsed sub-step type:

- **Heading assist** — proximity sub-steps overlay
  `vyaw = K_p · (target_bearing − robot_yaw)` on top of NaVILA's command.
  Cancels the slow gait drift NaVILA cannot compensate for. In informal sim
  checks, the K1 drifted roughly 1.5 m off-axis per 8 s of walking without
  assist, and stayed within a few tenths of a meter with it.
- **Open-loop turn controller** — pure-turn sub-steps **bypass NaVILA**
  entirely (NaVILA stubbornly emits "move forward" most of the time).
  Drives `vx = vy = 0, vyaw = clip(K_p · (yaw_target − yaw_unwrap))`
  with a `--turn-min-vyaw` floor and ±5° termination tolerance. A 90°
  turn takes ~2 s instead of timing out at 25 s.

The active controller is shown in the on-frame HUD and in the console:
`applied[TURN] / [HEAD] / [VLM ]`.

## Real-robot path (`navila_k1_realrobot.py`)

Three modes, three image sources, **conservative defaults for hardware**:

```bash
# offline NaVILA-on-recorded-frames sanity (no SDK, no robot):
python navila_k1_realrobot.py --mode print \
    --image-source dir --image-dir ./recorded_zed_frames \
    --instruction "navigate to the red chair"

# all-up dry-run on the actual robot, NO MOTION:
python navila_k1_realrobot.py --mode dry \
    --image-source zed --net eno1 \
    --instruction "walk forward 3 meters | turn left 90 deg | walk forward"

# live deploy (REQUIRES the floor cleared):
python navila_k1_realrobot.py --mode live \
    --image-source zed --net eno1 \
    --instruction "walk to the chair | turn right 90 deg | walk forward"
```

**Mode behaviour**:

| mode | SDK init | Move() sent | mode change | use |
|---|---|---|---|---|
| `print` | none | logged only | none | NaVILA validation, offline replay |
| `dry`   | yes  | logged only | **none** (stays in kPrepare) | pre-flight on the real robot |
| `live`  | yes  | yes at SEND_HZ | kWalking → kPrepare (stays standing) | actual deploy |

The LiveActuator runs a background sender at 20 Hz. If the main loop stops
updating the command for 1.5 s, the sender sends zero. **This does not cover a
hung model.** The loop keeps repeating the model's last command, so the robot
keeps moving until the step's time limit, 25 s by default.

On a normal exit and on Ctrl-C the K1 goes back to **kPrepare** (standing;
kDamping would make a biped collapse), even if the zero-Move() call fails.
`kill` skips that step and leaves the robot in walking mode.

Default velocity caps for `realrobot` are conservative (`vx_max=0.4`,
`vy_max=0.15`, `vyaw_max=0.4`); the MuJoCo loop uses `0.6/0.3/0.6`. Override
with `--vx-max` etc.

See **[VALIDATION.md](VALIDATION.md)** for the pre-flight pyramid before
going live.

## MuJoCo path (`navila_k1_walking_loop.py`)

```bash
python navila_k1_walking_loop.py \
  --instruction "walk to the red box | turn right 90 deg | walk forward" \
  --per-step-time 25 --save-video out
```

Output: `out/scene_view.mp4` + `out/head_view.mp4` at 30 fps with a live
HUD. For pipeline debugging without burning the VLM:

```bash
python navila_k1_walking_loop.py --no-vlm --debug-vx 0.4 --max-sim-seconds 6 --save-video out
```

The walking policy is the K1 velocity-tracking policy (Booster-Gym /
NaVILA observation layout): 235→12 MLP, 50 Hz inference, scattered into
the K1's 22-DoF default pose. Lives at `booster_deploy/tasks/locomotion/k1_velocity.py`.

### Key flags (both scripts share most of these)

| flag | default | what it does |
|---|---|---|
| `--instruction <str>` | required | Multi-step instruction; `\|` / `;` / `then` split sub-steps |
| `--per-step-time <s>` | 25 | Per-sub-step time-limit backstop |
| `--proximity-threshold <m>` | 1.0 | Sub-step done within this distance of target |
| `--heading-assist / --no-heading-assist` | sim:on, real:off | Yaw P-controller toward target (needs pose) |
| `--heading-kp <r/s per r>` | 1.5 | Heading-assist gain |
| `--turn-controller / --no-turn-controller` | on | Bypass NaVILA for pure-turn sub-steps |
| `--turn-kp <r/s per r>` | 2.0 | Turn-controller gain |
| `--turn-min-vyaw <r/s>` | 0.30 | Floor on \|vyaw\| so the gait actually rotates |
| `--turn-tolerance-deg <°>` | 5.0 | Yaw target ±tolerance for sub-step done |
| `--vx-max / --vyaw-max` | sim:0.6/0.6, real:0.4/0.4 | Hard caps on commanded velocity |
| `--save-video <dir>` | — | (sim only) write `scene_view.mp4` + `head_view.mp4` |
| `--no-vlm --debug-vx <m/s>` | — | (sim only) bypass NaVILA, hold a constant cmd |
| `--mode {print,dry,live}` | print | (real only) actuator backend |
| `--image-source {zed,mjpeg,dir,static}` | static | (real only) image input |

## Validation

```bash
# 73 unit tests: parser regex, sub-step splitter, termination logic,
# closest-approach, controller dispatch, helpers, mocked SDK actuators.
# No NaVILA, no MuJoCo, no SDK required.
python -m unittest discover tests -v
```

Pass criterion: `Ran 73 tests in ~5s. OK`.

For everything beyond the unit tests (sim end-to-end, real-robot dry-run,
real-robot live), see **[VALIDATION.md](VALIDATION.md)** — climbs the
pyramid from offline tests all the way to a kill-switch-ready live deploy.

## Files

| file | purpose |
|---|---|
| [`navila_k1_core.py`](navila_k1_core.py) | shared brain: SubStep, parse_substeps, VLMRunner, controllers, helpers |
| [`navila_k1_walking_loop.py`](navila_k1_walking_loop.py) | MuJoCo + trained velocity policy (sim2sim) |
| [`navila_k1_realrobot.py`](navila_k1_realrobot.py) | K1 SDK (B1LocoClient) — print / dry / live modes |
| [`navila_k1_bridge.py`](navila_k1_bridge.py) | NaVILA loader, prompt builder, action regex parser |
| [`navila_mujoco_loop.py`](navila_mujoco_loop.py) | older sliding demo (kinematic, no walker) |
| [`test_navila.py`](test_navila.py) | manual NaVILA smoke test on a single image |
| [`tests/`](tests/) | 73 unit tests — runnable in any Python 3.10+ env |
| [`VALIDATION.md`](VALIDATION.md) | pre-flight pyramid for real-robot deploy |
| [`docs/`](docs/) | demo MP4s |

## Setup notes

This script is the **glue** for several upstream pieces. To run end-to-end
you need:

1. The `navila` conda env (Python 3.10, torch 2.7+, mujoco 3.x, NaVILA's
   `llava` package installed editable).
2. **NaVILA repo + checkpoint** at
   `<NAVILA_ROOT>/checkpoints/navila-llama3-8b-8f`.
   See [NaVILA on GitHub](https://github.com/AnjieCheng/NaVILA).
3. **Booster K1 assets** at `<BOOSTER_ASSETS>/`
   (sim path only).
4. **Booster K1 velocity-tracking policy** registered in `booster_deploy`
   as the `k1_velocity` task (sim path only).
5. **`booster_robotics_sdk_python`** for `--mode dry/live` of the real-robot
   path (skip if you only want the offline / sim flow).

`MUJOCO_GL=egl` is set automatically before mujoco import — GLFW conflicts
with torch's CUDA init.

## License

MIT. See [`LICENSE`](LICENSE).
