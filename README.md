# Relay between a walking robot and a model server

A navigation model runs on a GPU. The robot is somewhere else on the network. This relay sends the robot's camera pictures to the model and brings the speed commands back. This page is mostly about what happens when one part stops.

I built the relay and the planner that splits an instruction into steps. The model is [NaVILA](https://github.com/AnjieCheng/NaVILA), which is pretrained and not mine. Booster's built-in walker moves the legs.

In May 2026 an early version ran on a real Booster K1 humanoid, on a safety and power tether, for two episodes with nobody steering. They were not scored. [One of them is on video](https://janga786.github.io/media/k1-relay-live.mp4). **The code of that month stopped the robot when the connection broke or its own loop stalled for 1.5 s, but not when the model hung. The fixes from December 2026 have not run on the robot.**

| From the side | The relay's window |
| --- | --- |
| ![A small humanoid robot on a tether walks through a lab toward a volleyball](docs/media/k1_walk.gif) | ![The relay's window: the instruction, the model's next move, the robot's camera view and the speed command](docs/media/relay_window.gif) |

*The instruction was "walk to the volley ball and turn 90 degrees". Both clips are from May 2026, before the fixes.*

## What stops the robot

A script breaks one part of the running system and records how long the robot is still told to walk.

| What fails | Before | Now | What notices |
| --- | --- | --- | --- |
| Server process dies | 0.4 s | 0.3 s | the socket |
| Server freezes | 1.5 s | 1.4 s | a 1.5 s timer in the relay |
| Every reply is 2.2 s late | 24.1 s | 1.5 s | the same timer |
| Model hangs | 21.8 s | 3.5 s | the command expires |
| Model raises an error | 21.8 s | 3.5 s | the command expires |
| Model says "move forward 0 cm" | 19.9 s | 0.3 s | the parser |
| Speed is not a number | 23.2 s | 0.0 s | the reply check |
| Relay gets `kill` | no stop sent | 0.0 s | a signal handler |
| `kill` while the camera hangs | no stop sent | 1.3 s | a 1.5 s timer in the sender |
| Camera fetch hangs | 5.9 s | 3.9 s | a 3 s timer |
| Camera goes quiet | 5.0 s | 4.9 s | the picture's age |
| Camera repeats one picture | 21.8 s | 21.8 s | **nothing** |

- Each number is the worst of five runs. The clock starts when the part breaks, at a different point of the walk in every run. Differences of 0.1 s are chance.
- About 20 s or more means that nothing noticed. The robot was told to walk until its 25 s step ran out.
- When the camera fetch hangs, the robot is stopped within 2 s, told to walk once more, and then stopped for good.
- This is one desktop with a stub model (352 ms per answer), a fake camera and a fake robot library. There is no real network in it: the late replies are delayed inside the server program.
- **What a real robot does after the last moving command is not measured.**
- "Before" is commit `10680b9`, "now" is `bd0fb9e`, both on 24 December 2026 in a container with 2 cores of a Ryzen 9 9950X3D. [Raw output](tools/faults/results/).

## The watchdog that could not see a hung model

The relay stops the robot if the server is silent for 1.5 s. This README used to say that a hung model therefore could not carry the robot into a wall. That was wrong. The model runs in its own thread, so when it hung, the server kept answering on time with the last command.

Each command now expires: after the length of its move, plus 1.5 s for the model to answer again. **A hung model can still move the robot for up to about 3.8 s. That is 1.5 m at the 0.4 m/s limit.** It adds up from 1.9 s for a 75 cm move, the 1.5 s, and up to 0.4 s until the relay asks again. The worst of the five runs was 3.5 s. With the longest move the code allows, 6 s, it would be about 8 s, or 3 m.

The extra 1.5 s is there because without it the robot pauses before every answer, and each pause resets the check that notices a robot stuck against a wall. That check needs odometry, which is off by default.

## Why there are three timers

```mermaid
flowchart TB
  subgraph laptop [Laptop next to the robot]
    main["main loop, about 20 Hz<br/>camera, checks, limits"]
    net["network thread<br/>one request every 0.4 s"]
    sender["sender thread, 20 Hz"]
  end
  subgraph gpu [Desktop with the GPU]
    server["request loop<br/>planner, command expiry"]
    model["model thread<br/>352 ms per answer"]
  end
  main -->|newest picture| net
  net -->|JPEG over TCP| server
  server -->|speed| net
  net -->|latest speed| main
  main --> sender
  sender -->|Move| robot(["Booster's walker"])
  server -->|last 8 pictures| model
  model -->|command and expiry| server
```

Each part can look alive while the one behind it is stuck.

- **The sender** sends zero if the main loop stops for 1.5 s, for example in a hung camera fetch (`LiveActuator` in [navila_k1_realrobot.py](navila_k1_realrobot.py)).
- **The main loop** sends zero if the latest answer belongs to a request older than 1.5 s ([navila_laptop_relay.py](navila_laptop_relay.py)). It counts from its own request, so a reply that was held up is already old when it arrives.
- **The server** sends zero if the model is overdue (`VLMRunner` in [navila_k1_core.py](navila_k1_core.py)). Only the server can tell, because its replies still arrive on time.

The relay keeps only the newest picture. On a slow network pictures are lost, but the model never works through a backlog of old ones. The message format is in [navila_protocol.py](navila_protocol.py), 153 lines.

## Try it without a robot

You need Python 3.10 or newer. No GPU and no model.

```bash
git clone https://github.com/Janga786/k1-vlm-navigation
cd k1-vlm-navigation
pip install -r requirements-test.txt
python -m unittest discover tests     # 87 tests, about 11 s
python tools/faults/run.py            # one pass over the table, about 2 minutes
```

The fault script starts the real relay and the real server code. The unit tests never run the two together, so CI also runs the hung-model case. The table came from `--runs 5 --window 25`, with `--src` pointing at an old checkout for "before".

## On the robot

`--mode print` needs no robot, `dry` connects but only prints the commands, and `live` sends them. When a live session ends, the relay sends zero and puts the robot back in its standing mode. [REMOTE_README.md](REMOTE_README.md) has the setup, the commands and the smaller limits. [VALIDATION.md](VALIDATION.md) is the checklist before the robot moves.

`navila_k1_realrobot.py` runs everything on one machine. It has the command expiry but does not handle `kill`, which leaves the robot in walking mode.

The MuJoCo simulation ([clip](docs/demo_third_person.mp4), [details](docs/simulation.md)) uses the same step splitter, action parser and model thread, and its own copy of the rules that end a step. The legs there run a walking policy I trained. **That policy has not yet worked outside simulation.**

## What still isn't caught

- **A camera that keeps sending one old picture.** The age check only sees a camera that goes quiet, because the age counts from when the picture reached the program on the robot.
- **`kill -9`, a closed terminal, a dead laptop or a pulled cable.** No stop is sent.
- **`q`, Ctrl-C and `kill` wait for a hung camera fetch**, up to 2 s.
- **A model slower than 1.5 s per answer.** The robot pauses between moves, and the check for a stuck robot starts over each time.
- **A speed command the robot refuses.** The relay does not check what `Move()` returns. The table above counts commands sent.
- **Strangers on the network.** The link has no login and no encryption. Run it over a VPN.

## Credits and license

Built at Fort Lewis College from May to August 2026, advisor Dr. Yiyan Li. NaVILA, its weights and the Booster SDK have their own licenses and are not in this repo. The [receipt for the live run](https://github.com/Janga786/k1-navila-research/blob/main/receipts/media/LIVE_EPISODE_RECEIPT.md) is in [k1-navila-research](https://github.com/Janga786/k1-navila-research), with a simulated benchmark of the same model.

My code is under the MIT license, see [LICENSE](LICENSE).
