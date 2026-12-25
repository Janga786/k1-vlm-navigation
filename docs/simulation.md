# The simulation path and the planner

The same step splitter, action parser and model thread also drive a simulated K1 in MuJoCo.
`navila_k1_walking_loop.py` has its own copy of the step-ending rules and controllers described
below. The relay and `navila_k1_realrobot.py` use the ones in `navila_k1_core.py`.

**You can't run the simulation from this repo alone.** It needs the NaVILA checkpoint, a CUDA GPU,
Booster's K1 assets, and a `k1_velocity` task for `booster_deploy`. The assets and the task are not
in this repo.

- My trained walking policy moves the legs here: 235 inputs, 12 outputs, 50 Hz, trained in Isaac Lab.
  It has not yet worked outside simulation.
- No navigation score is claimed for these demos.
- The proximity check and the heading assist use the target's known position and the robot's true
  pose from the simulator. NaVILA sees only camera frames.
- The simulation has not been run again since the command expiry was added in December 2026.

| Third-person view | Head camera, what NaVILA sees |
|---|---|
| [demo_third_person.mp4](demo_third_person.mp4) | [demo_head_camera.mp4](demo_head_camera.mp4) |

```bash
python navila_k1_walking_loop.py \
  --instruction "walk to the red box | turn right 90 deg | walk forward" \
  --per-step-time 25 --save-video out

# the walking policy alone, without the model
python navila_k1_walking_loop.py --no-vlm --debug-vx 0.4 --max-sim-seconds 6 --save-video out
```

The first writes `out/scene_view.mp4` and `out/head_view.mp4` at 30 fps.

## Steps

An instruction is split into steps at `|`, `;` or `then`. A step ends on the first of these:

| Trigger | When |
|---|---|
| Yaw target | a turn is within 5° of the angle in "turn left 90 deg". Needs a pose |
| Proximity | the robot is within 1 m of a target with a known position. Needs a pose |
| Closest approach | the robot came within 1.5 m of the target and is moving away. Needs a pose |
| Stall | under 0.25 m and under 30° of progress in 10 s of commanded motion. Needs a pose. Not in the simulation loop |
| Stop | the model says stop |
| Time limit | 25 s by default |

On the real robot no pose is used by default, so a step ends on the model's "stop" or the time limit.

## Controllers

- **Heading assist** adds `K · (bearing to target − yaw)` to the model's turn rate in steps that have
  a known target. In informal simulation checks the robot drifted about 1.5 m sideways in 8 s of
  walking without it, and a few tenths of a meter with it.
- **Turn controller** ignores the model in a step that is only a turn, because the model mostly
  answers "move forward". It drives `clip(K · (target − turned so far))` with a minimum turn rate.
  Without a pose it stays out of the way and the model decides.

## Flags

| Flag | Default |
|---|---|
| `--per-step-time` | 25 s |
| `--proximity-threshold` | 1.0 m |
| `--heading-assist` | on in simulation, off on the robot |
| `--turn-controller` | on in simulation and in `navila_k1_realrobot.py`, off in the relay |
| `--vx-max`, `--vyaw-max` | 0.6 m/s and 0.6 rad/s in simulation, 0.4 and 0.4 on the robot |

`--help` lists the rest.
