# Ball Follower RL V2

> **Conclusion: this gentle-steering model is not the best current policy.**
> It learned the new actions but reversed steering more frequently and became
> slower. Use Stage 2C transfer checkpoint `5000444` as the preferred policy;
> preserve gentle checkpoint `4000380` as an informative experiment.

A sequential reinforcement-learning Rocket League project. The
`stage-2c-gentle-steering` branch tests whether partial steering reduces
zigzagging in the boosted moving-ball policy from the
[development roadmap](STAGES.md).

Its checkpoints and RLBot identity are isolated from the working V1 bot.

## Action space

The experimental policy has 16 discrete actions:

0. Forward
1. Reverse
2. Forward + steer left
3. Forward + steer right
4. Coast
5. Reverse + steer left
6. Reverse + steer right
7. Forward + steer left + powerslide
8. Forward + steer right + powerslide
9. Forward + boost
10. Forward + steer left + boost
11. Forward + steer right + boost
12. Forward + gentle left (`-0.35`)
13. Forward + gentle right (`+0.35`)
14. Forward + gentle left + boost
15. Forward + gentle right + boost

There is no jump or aerial control yet. An action is held for eight
simulation ticks, giving the policy approximately 15 decisions per simulated
second at 120 Hz.

## Training setup

- One upright car and no opponent.
- The car and ground ball are randomized every episode.
- Stage 2B can mix stationary balls with configurable random planar velocity.
- Episodes end on the first ball touch or after a configurable timeout.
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
reverse-steering actions accounted for part of its behavior.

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
episodes to reduce forgetting. The final curriculum used 16 simulator
processes, ball speeds up to 1,200 uu/s, varied spawn distances, adverse car
momentum, and eight-second episodes. Training resumed the Stage 2A policy and
reached approximately 10 million total timesteps.

Run the complete reproducible evaluation suite with:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\Evaluate Stage 2B.ps1" -Episodes 1000
```

The script selects one checkpoint at startup so concurrent training cannot
change the policy between scenarios. It writes raw output plus CSV and JSON
summaries under `results/stage-2b/<timestamp>`.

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

## Stage 2B final results

The main curriculum scenarios passed comfortably. The three harder challenge
scenarios finished marginally below the deliberately strict 95% target:

| Scenario | Stage 2A baseline | 8M checkpoint | 10M checkpoint |
|---|---:|---:|---:|
| `stationary` | 97.9% | 97.8% | 97.8% |
| `slow` | 98.1% | 98.2% | 98.2% |
| `medium` | 98.2% | 98.2% | 98.2% |
| `fast` | 98.1% | 98.2% | 98.2% |
| `escaping` | 94.0% | 94.3% | 93.9% |
| `adverse_momentum` | 94.0% | 94.4% | 94.4% |
| `combined_challenge` | 91.5% | 94.0% | 94.2% |

The 10M run preserved ordinary interception performance and substantially
improved the combined challenge relative to Stage 2A, but it plateaued between
8M and 10M. Preserve the 8M checkpoint for its best escaping-ball result and
the 10M checkpoint for its best combined-challenge result. Coast and powerslide
remain unused by the deterministic policy. More identical Stage 2B training is
not justified without first categorizing the remaining timeout states.

Development now proceeds to Stage 2C, where boost makes previously marginal or
physically unreachable long-distance interceptions possible. Stage 2C changes
both the observation and action dimensions, so its policy cannot be resumed
normally from a Stage 2B checkpoint.

## Visualize the Stage 2B to Stage 2C network change

Install the updated training dependencies, export both computation graphs, and
start TensorBoard:

```powershell
..\rocket\.venv-training\Scripts\python.exe -m pip install -r requirements-training.txt
..\rocket\.venv-training\Scripts\python.exe training\visualize_networks.py
..\rocket\.venv-training\Scripts\python.exe -m tensorboard.main --logdir training/logs/network-comparison
```

Open `http://localhost:6006` and compare the `stage_2b` and `stage_2c` runs.
The **Graphs** tab displays the two policy networks. The **Text** tab provides a
layer-by-layer shape table, while **Time Series** shows observation count,
action count, and total parameter count. Stage 2B is `15 -> 256 -> 256 -> 9`;
Stage 2C is `16 -> 256 -> 256 -> 12`.

## Compare Stage 2C from scratch with weight transfer

Use separate checkpoint directories and otherwise identical settings. First
train a randomly initialized Stage 2C policy:

```powershell
..\rocket\.venv-training\Scripts\python.exe training\train.py `
  --no-resume `
  --checkpoint-dir training/checkpoints/stage-02c-scratch `
  --timesteps 5000000 `
  --processes 16
```

Then train a policy initialized from the final Stage 2B checkpoint:

```powershell
..\rocket\.venv-training\Scripts\python.exe training\train.py `
  --no-resume `
  --transfer-from training/checkpoints/stage-02b-moving-ball/10000583 `
  --checkpoint-dir training/checkpoints/stage-02c-transfer `
  --timesteps 5000000 `
  --processes 16
```

`--no-resume` is required for the transfer run. Compatible policy and critic
weights are copied, while PPO optimizer state and Stage 2C timestep counters
start fresh. The new boost input initially has zero weight. Each new boost
action is initialized from its matching non-boost action so PPO can explore the
new control without discarding learned steering.

Evaluate both runs with the same scenarios and episode count. Compare success
rate, average interception time, boost-action usage, and how many timesteps each
approach needs to reach its best result. One run per approach is educational,
but several runs with different random seeds are required before concluding
that one initialization method is generally better.

## Gentle-steering experiment conclusion

This branch appended four `+/-0.35` steering actions without changing the
indices of the original 12 actions. Checkpoint `4000380` was initialized from
the transfer baseline and evaluated over 1,000 seeded stationary-ball episodes:

| Metric | Transfer `5000444` | Gentle `4000380` | Result |
|---|---:|---:|---|
| Success | 97.4% | 97.4% | unchanged |
| Mean interception time | 1.864 s | 1.926 s | 3.3% slower |
| Steering reversals/second | 0.880 | 1.392 | 58.2% worse |
| Centered reversals/second | 0.720 | 1.278 | 77.5% worse |
| Steering variation/second | 2.924 | 2.815 | 3.7% better |
| Full-steer usage | 61.15% | 61.68% | unchanged |
| Gentle-steer usage | 0% | 19.86% | learned |

The new actions reduced steering-change magnitude slightly but increased how
often the policy switched direction. Difficult-scenario success improved by
only 0.2 to 0.5 percentage points, while every scenario became slower. The
experiment therefore does not replace the transfer baseline. A future attempt
should measure lateral trajectory amplitude and expose yaw/angular velocity to
the policy so it can recognize existing rotation.

Add `src/bot.cfg` to RLBot GUI to play the bot.
