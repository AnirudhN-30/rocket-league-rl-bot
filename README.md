# Ball Follower RL V2

A sequential reinforcement-learning Rocket League project. The
`stage-3b-jump-recovery` branch introduces a factorized controller on top of
Stage 3A's 3D awareness from the [development roadmap](STAGES.md).

Its checkpoints and RLBot identity are isolated from the working V1 bot.

## Action space

The policy makes eight simultaneous categorical decisions:

| Head | Choices |
|---|---|
| Throttle | reverse, coast, forward |
| Steer | left, neutral, right |
| Yaw | left, neutral, right |
| Pitch | down, neutral, up |
| Roll | left, neutral, right |
| Jump | off, on |
| Boost | off, on |
| Handbrake | off, on |

This is `MultiDiscrete([3,3,3,3,3,2,2,2])`: 21 logits represent 1,944
possible combinations. During ground parity, yaw, pitch, roll, and jump are
forced to neutral after selection. An action is held for eight
simulation ticks, giving the policy approximately 15 decisions per simulated
second at 120 Hz.

## Training setup

- One upright car and no opponent.
- The car and ground ball are randomized every episode.
- Stage 2B can mix stationary balls with configurable random planar velocity.
- Episodes end on the first ball touch or after a configurable timeout.
- Reward is distance progress toward the ball, a small time penalty, and a
  large first-touch reward.
- PPO uses a 31-input, two-layer `(256, 256)` policy network with 21 logits
  split into eight categorical distributions.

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

## Stage 3A: full 3D observations

Stage 3A preserves observations 0-15 from Stage 2C and appends 15 values:

| Index | Observation | Normalization |
|---:|---|---:|
| 16 | Ball height relative to car | `/ 2044` |
| 17 | Car height | `/ 2044` |
| 18 | Ball height | `/ 2044` |
| 19 | Car vertical velocity | `/ 2300` |
| 20 | Ball vertical velocity | `/ 6000` |
| 21 | Car forward Z | unit vector |
| 22-24 | Car up X, Y, Z | unit vector |
| 25-27 | Car angular velocity X, Y, Z | `/ pi` |
| 28 | On ground | `0` or `1` |
| 29 | Jump used | `0` or `1` |
| 30 | Double jump used | `0` or `1` |

The actor is `31 -> 256 -> 256 -> 12`; the critic is
`31 -> 256 -> 256 -> 1`. Transfer copies the original 16 input columns and all
later layers from Stage 2C checkpoint `5000444`. The 15 new input columns start
at zero, so the actor initially produces exactly the Stage 2C behavior. PPO
optimizers and timestep counters start fresh.

Train Stage 3A with the same ground curriculum used for the transfer baseline:

```powershell
..\rocket\.venv-training\Scripts\python.exe training\train.py `
  --no-resume `
  --transfer-from training/checkpoints/stage-02c-transfer/5000444 `
  --checkpoint-dir training/checkpoints/stage-03a-3d-observations `
  --timesteps 2000000 `
  --processes 16 `
  --minimum-ball-speed 0 `
  --maximum-ball-speed 1200 `
  --stationary-probability 0.15 `
  --minimum-spawn-distance 1500 `
  --maximum-spawn-distance 4500 `
  --ball-away-probability 0.7 `
  --minimum-car-speed 0 `
  --maximum-car-speed 1400 `
  --car-away-probability 0.7 `
  --timeout-seconds 8
```

Evaluate all ground scenarios with:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\Evaluate Stage 3B Ground.ps1" `
  -CheckpointDirectory training/checkpoints/stage-03a-3d-observations `
  -Episodes 1000
```

Stage 3A passes if success remains within one percentage point of Stage 2C,
mean interception time remains within 5%, and all 31 values stay finite. Stage
3A does not add jumping; that belongs to Stage 3B after representation parity.

### Stage 3A graduation result

Checkpoint `2000188` completed 2,000,188 timesteps and passed Stage 3A. It has
a `(256, 31)` actor input layer and a `(12, 256)` output layer.

| Scenario | Stage 2C success/time | Stage 3A success/time |
|---|---:|---:|
| `stationary` | 97.4% / 1.864 s | 97.5% / 1.850 s |
| `slow` | 97.8% / 1.879 s | 97.9% / 1.869 s |
| `medium` | 98.2% / 2.009 s | 98.2% / 1.989 s |
| `fast` | 98.2% / 2.374 s | 98.2% / 2.340 s |
| `escaping` | 94.5% / 3.351 s | 94.4% / 3.352 s |
| `adverse_momentum` | 94.2% / 3.387 s | 94.6% / 3.307 s |
| `combined_challenge` | 94.6% / 3.940 s | 94.2% / 3.831 s |

Success stayed within one percentage point in every scenario and interception
time generally improved. Boost usage also stayed close to the Stage 2C policy,
showing that the representation expansion did not erase learned driving. The
height, vertical-velocity, orientation, angular-velocity, and ground-contact
columns developed nonzero weights. Jump and double-jump columns remained zero
because those flags never change in the ground-only Stage 3A environment.

The hard challenge scenarios remain diagnostic and slightly below their strict
95% thresholds; Stage 3A graduation measures parity with Stage 2C. Preserve
checkpoint `2000188` as the input to Stage 3B.

## Stage 3B-0: MultiDiscrete ground parity

The actor changes from one 12-way categorical distribution to eight control
heads containing 21 total logits:

```text
Stage 3A: 31 -> 256 -> 256 -> 12 actions
Stage 3B: 31 -> 256 -> 256 -> 21 branch logits
```

The two actor feature layers and complete critic transfer from Stage 3A. The
new output layer and both optimizers start fresh because the old and new output
semantics are incompatible. A project-owned Gym wrapper supplies the
`MultiDiscrete` action space missing from the installed RLGym compatibility
wrapper. One shared decoder is used by training, evaluation, and RLBot.

Train the ground-parity policy without `--enable-air-actions`:

```powershell
..\rocket\.venv-training\Scripts\python.exe training\train.py `
  --no-resume `
  --transfer-from training/checkpoints/stage-03a-3d-observations/2000188 `
  --checkpoint-dir training/checkpoints/stage-03b-multidiscrete-ground `
  --timesteps 3000000 `
  --processes 16 `
  --entropy 0.0035 `
  --minimum-ball-speed 0 `
  --maximum-ball-speed 1200 `
  --stationary-probability 0.15 `
  --minimum-spawn-distance 1500 `
  --maximum-spawn-distance 4500 `
  --ball-away-probability 0.7 `
  --minimum-car-speed 0 `
  --maximum-car-speed 1400 `
  --car-away-probability 0.7 `
  --timeout-seconds 8
```

Eight branch entropies are summed by PPO, so `0.0035` keeps the maximum entropy
bonus close to the earlier single-head `0.01` setting. Evaluation reports
per-head usage, reverse-plus-boost rate, control changes, steering reversals,
unique combinations, and requests for masked controls:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File ".\Evaluate Stage 3B Ground.ps1" `
  -Episodes 1000
```

Ground parity requires success within one percentage point of Stage 3A,
interception time within 5%, applied jump usage exactly zero, and no persistent
reverse-plus-boost behavior. Only after parity do we enable jump and introduce
elevated-ball scenarios.

Add `src/bot.cfg` to RLBot GUI to play the bot.
