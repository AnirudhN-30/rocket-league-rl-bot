# Ball Follower RL V2

A sequential reinforcement-learning Rocket League project. The
`stage-2b-moving-ball` branch implements moving-ball interception from the
[development roadmap](STAGES.md), building on Stage 2A's expanded ground
controls.

Its checkpoints and RLBot identity are isolated from the working V1 bot.

## Action space

The policy has exactly nine discrete actions:

0. Forward
1. Reverse
2. Forward + steer left
3. Forward + steer right
4. Coast
5. Reverse + steer left
6. Reverse + steer right
7. Forward + steer left + powerslide
8. Forward + steer right + powerslide

There is no boost, jump, or aerial control yet. An action is held for eight
simulation ticks, giving the policy approximately 15 decisions per simulated
second at 120 Hz.

## Training setup

- One upright car and no opponent.
- The car and ground ball are randomized every episode.
- Stage 2B can mix stationary balls with configurable random planar velocity.
- Episodes end on the first ball touch or after 20 simulated seconds.
- Reward is distance progress toward the ball, a small time penalty, and a
  large first-touch reward.
- PPO uses a 15-input, two-layer `(256, 256)` policy network with nine outputs.

## Set up and train

From this directory in PowerShell:

```powershell
..\..\Python311\python.exe -m venv .venv-training
.\.venv-training\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv-training\Scripts\python.exe training\smoke_test.py
.\.venv-training\Scripts\python.exe training\train.py --timesteps 5000000 --processes 8
```

Training resumes the latest checkpoint by default. Use `--no-resume` to start
from scratch. RLBot loads the newest checkpoint when the bot starts. Until a
checkpoint exists, it uses a simple heuristic fallback.

## Evaluate learning

First measure what random actions achieve:

```powershell
.\.venv-training\Scripts\python.exe training\evaluate.py --random --episodes 100
```

Then evaluate the newest trained checkpoint on the same seeded random starts:

```powershell
.\.venv-training\Scripts\python.exe training\evaluate.py --episodes 100
```

V2 checkpoints are stored under `training/checkpoints/ball-follower-v2-ppo`.
`touch_success_rate` is the main score (1.0 means every episode succeeded).
Lower `average_seconds_to_touch` is better. Compare against the random baseline,
and check that action usage is not stuck at 100% on one action.

The Stage 2A checkpoint at approximately five million timesteps achieved a
98.1% touch success rate over 1,000 evaluation episodes. Coast and powerslide
were not selected by the deterministic policy in this stationary-ball task;
reverse-steering actions accounted for part of its behavior. Stage 2B will
introduce moving balls to test interception and the expanded controls under
more demanding conditions.

## Stage 2B scenarios

The evaluator provides four scenario groups:

| Scenario | Ball speed |
|---|---:|
| `stationary` | 0 uu/s |
| `slow` | 1–300 uu/s |
| `medium` | 300–700 uu/s |
| `fast` | 700–1,200 uu/s |
| `high_speed` | 1,200–2,000 uu/s, 10 s timeout |
| `escaping` | 700–1,600 uu/s, moving away, distant start, 8 s timeout |
| `adverse_momentum` | Car starts moving away at 800–1,600 uu/s |
| `combined_challenge` | Achievable escaping ball and adverse car momentum |
| `extreme` | Combined stress test with a 5 s timeout |

Evaluate a saved Stage 2A checkpoint on any group:

```powershell
..\rocket\.venv-training\Scripts\python.exe training\evaluate.py --scenario slow --episodes 1000 --checkpoint-dir training/checkpoints/ball-follower-v2-ppo
```

Stage 2B training uses an isolated checkpoint directory and retains stationary
episodes to reduce forgetting:

```powershell
..\rocket\.venv-training\Scripts\python.exe training\train.py --timesteps 8000000 --processes 8 --minimum-ball-speed 0 --maximum-ball-speed 300 --stationary-probability 0.25 --checkpoint-dir training/checkpoints/stage-02b-moving-ball
```

The Stage 2A checkpoint at 5,000,129 timesteps already generalized strongly in
the Stage 2B evaluation suite: 97.9% stationary, 98.1% slow, 98.2% medium, and
98.1% fast interception success over 1,000 episodes per group. This means
further Stage 2B training should be justified by a harder metric or scenario,
not success rate alone.

The harder evaluation suite provides that distinction:

| Scenario | Success | Mean interception time |
|---|---:|---:|
| `high_speed` | 98.1% | 4.47 s |
| `escaping` | 94.0% | 5.35 s |
| `adverse_momentum` | 94.0% | 4.68 s |
| `combined_challenge` | 91.5% | 5.81 s |
| `extreme` | 2.5% | 4.58 s among successes |

`combined_challenge` is the useful next training target because its ball speed
remains below the unboosted car's approximate maximum throttle speed. The
`extreme` scenario is diagnostic only: balls can exceed the car's speed, making
some episodes physically infeasible without boost.

Add `src/bot.cfg` to RLBot GUI to play the bot.
