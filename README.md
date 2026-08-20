# Ball Follower RL V2

A separate learning copy of Ball Follower RL. Change this project freely;
its checkpoints and RLBot identity are isolated from the working V1 bot.

## Action space

The policy has exactly four discrete actions:

0. Forward
1. Reverse
2. Forward + steer left
3. Forward + steer right

There is no boost, jump, powerslide, aerial control, or reverse steering.

## Training setup

- One upright car and no opponent.
- The car and stationary ground ball are randomized every episode.
- Episodes end on the first ball touch or after 20 simulated seconds.
- Reward is distance progress toward the ball, plus a large first-touch reward.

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
checkpoint exists, it uses a four-action heuristic fallback.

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

Add `src/bot.cfg` to RLBot GUI to play the bot.
