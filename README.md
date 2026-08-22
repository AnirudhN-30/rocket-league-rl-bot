# Ball Follower RL V2

A sequential reinforcement-learning Rocket League project. V2 currently
implements Stage 2A of the [development roadmap](STAGES.md): expanded ground
controls for reaching a randomly positioned stationary ball.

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
- The car and stationary ground ball are randomized every episode.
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

Add `src/bot.cfg` to RLBot GUI to play the bot.
