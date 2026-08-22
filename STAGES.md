# Roadmap to a Champion-Level 1v1 Bot

This roadmap develops the bot sequentially. Each stage introduces a limited
number of new concepts so failed learning can be diagnosed. Do not advance
only because training reward increased. Advance when the policy passes the
stage's evaluation tests on unseen randomized episodes.

> RLBot bots are for offline and private RLBot matches, not online ranked play.
> "Champion-level" in this roadmap means comparable play in controlled 1v1
> tests against appropriately selected offline opponents.

## Rules for Every Stage

- Preserve the best checkpoint from every completed stage.
- Store each stage in a separate checkpoint directory.
- Change one major source of difficulty at a time.
- Measure behavior with evaluation episodes that do not update the model.
- Compare every new policy with the previous stage and a random baseline.
- Keep goals and match results more valuable than shaped rewards.
- Never reward a control button directly; reward the useful outcome it creates.
- Use at least 100 episodes for development checks and 1,000 for graduation.
- Visually inspect failures in RLBot in addition to reading metrics.
- Record configuration, timesteps, metrics, and observations for each experiment.

## Stage 1 — Stationary Ball Follower

- **Purpose:** Learn the complete reinforcement-learning pipeline.
- **Environment:** One upright car, no opponent, and one stationary ground ball.
- **Starting state:** Random car position, car orientation, and ball position.
- **Actions:** Forward, reverse, forward-left, and forward-right.
- **Observations:** Planar relative ball position, distance, alignment, velocities,
  car direction, and car position.
- **Rewards:** Distance progress, a small time penalty, and a large touch bonus.
- **Episode end:** First ball touch or a 20-second timeout.
- **Primary metrics:** Touch success rate and average seconds to touch.
- **Graduation target:** At least 95% success over 1,000 episodes.
- **Status:** Completed by V1; approximately 99% success in the initial test.

## Stage 2A — Expanded Ground Controls

- **Purpose:** Learn a complete low-speed ground-driving action set.
- **Environment:** Keep the Stage 1 stationary-ball task unchanged.
- **Actions:**
  - Forward
  - Reverse
  - Forward-left
  - Forward-right
  - Coast
  - Reverse-left
  - Reverse-right
  - Forward-left plus powerslide
  - Forward-right plus powerslide
- **Observations:** Keep the same 15 observations as Stage 1.
- **Rewards:** Keep the Stage 1 reward unchanged for a controlled experiment.
- **What to analyze:** Whether new actions are used appropriately and whether the
  larger action space slows learning.
- **Graduation target:** At least 95% stationary-ball success and an average touch
  time no worse than the Stage 1 policy.
- **Checkpoint compatibility:** The hidden layers may be transferred, but a new
  nine-output policy head is required. A normal four-action resume will fail.

## Stage 2B — Moving-Ball Interception

- **Purpose:** Predict and intercept a target instead of chasing its old position.
- **Environment:** Retain the nine ground actions and introduce ball velocity.
- **Curriculum:**
  - Slow rolling balls from 0 to 300 uu/s
  - Medium rolling balls from 300 to 700 uu/s
  - Fast rolling balls from 700 to 1,200 uu/s
  - Increasingly varied directions and starting distances
- **Observations:** Existing ball velocity observations are already available.
- **Rewards:** Keep touch and distance progress dominant; optionally add small
  rewards for speed toward the ball and useful facing alignment.
- **Evaluation groups:** Stationary, slow, medium, and fast moving balls.
- **Primary metrics:** Interception success and average interception time by group.
- **Graduation target:** At least 95% stationary, 90% slow, and 80% medium-speed
  success without losing Stage 2A performance.
- **Checkpoint compatibility:** Resume the best Stage 2A nine-action checkpoint.
- **Status:** Completed for the core curriculum. At 10M timesteps the policy
  achieved 97.8% stationary, 98.2% slow, 98.2% medium, and 98.2% fast success
  over 1,000 episodes each. Hard challenge results were 93.9% escaping, 94.4%
  adverse momentum, and 94.2% combined challenge. Performance plateaued from
  8M to 10M, while combined challenge improved from the 91.5% Stage 2A baseline.
- **Challenge suite after graduation:** Evaluate shorter timeouts, distant starts,
  escaping balls, and adverse initial car momentum. Treat scenarios where the
  ball exceeds the unboosted car's speed as diagnostic rather than fair training
  targets.

## Stage 2C — Boosted Ground Driving

- **Purpose:** Learn when boost makes an interception faster and when it is wasteful.
- **Environment:** Randomize available boost and retain moving-ball scenarios.
- **New actions:** Forward plus boost, forward-left plus boost, and forward-right
  plus boost.
- **New observations:** Boost amount and optionally supersonic status.
- **Rewards:** Reward faster successful interception and apply only a very small
  boost-consumption cost.
- **Failure to watch:** Holding boost constantly, depleting boost before it matters,
  or avoiding boost entirely.
- **Primary metrics:** Interception success, time to touch, and boost consumed per
  successful touch.
- **Graduation target:** Equal or better success than Stage 2B with a meaningful
  improvement in touch time on distant starts.
- **Checkpoint compatibility:** The input and output layers change. Transfer of
  compatible hidden weights requires a migration script; normal resume is invalid.
- **Status:** Next stage. Preserve both the 8M and 10M Stage 2B checkpoints before
  changing observations or actions.

## Stage 3A — Full 3D Car Awareness

- **Purpose:** Give the policy enough state information for jumping and recovery.
- **Environment:** Begin with ground situations before enabling new mechanics.
- **New observations:**
  - Full 3D car and ball positions
  - Full linear velocities
  - Car angular velocity
  - Car forward and up vectors
  - Ground-contact status
  - Jump and flip availability
  - Boost amount
- **Actions:** Initially retain the Stage 2C controls.
- **Rewards:** Retain interception rewards.
- **Graduation target:** Match Stage 2C ground performance with the expanded
  observation representation.
- **Reason for this stage:** Separate the observation change from the jump-action
  change so representation problems are easier to detect.
- **Status:** Completed at checkpoint `2000188` after 2,000,188 timesteps.
  Success remained within one percentage point of Stage 2C in every evaluation
  scenario and interception time generally improved. The 31-input policy
  preserved boost behavior and is the graduation checkpoint for Stage 3B.

## Stage 3B — Jumping, Flipping, and Recovery

- **Purpose:** Learn basic mechanical movement beyond driving.
- **Controller:** Replace the curated lookup table with eight categorical heads
  for throttle, steer, yaw, pitch, roll, jump, boost, and handbrake. The 21
  logits compactly represent 1,944 simultaneous control combinations.
- **Ground-parity phase:** Transfer Stage 3A feature layers and critic, initialize
  the factorized output, and mask yaw, pitch, roll, and jump until the new
  controller matches Stage 3A ground performance.
- **Training scenarios:**
  - Low bouncing balls
  - Balls above hood height
  - Flip-for-speed exercises
  - Cars spawned slightly airborne or awkwardly rotated
  - Landing and recovery exercises
- **Rewards:** Ball touch remains the objective; add small recovery rewards for
  landing wheels-down with useful velocity.
- **Failure to watch:** Constant jumping, flipping away from the target, and farming
  recovery rewards instead of touching the ball.
- **Primary metrics:** Low-aerial touch rate, time saved by flipping, landing success,
  and unnecessary jump frequency.
- **Graduation target:** Reliable low-ball touches, at least 90% useful landings, and
  faster long-distance interceptions than Stage 3A.
- **Status:** MultiDiscrete ground-parity implementation complete; training and
  evaluation remain before jump is enabled.

## Stage 4A — Open-Net Shooting

- **Purpose:** Replace indiscriminate touching with purposeful scoring.
- **Environment:** Add an opponent goal but no defending opponent.
- **Starting states:** Stationary, rolling, angled, and slowly bouncing shots from
  different parts of the attacking half.
- **Observations:** Add vectors from the car and ball to both goals.
- **Rewards:**
  - Large positive reward for scoring
  - Large negative reward for an own goal
  - Ball velocity toward the correct goal
  - Small reward for a useful touch
  - Small time penalty
- **Failure to watch:** Touching the ball away from goal, camping near the goal, or
  repeatedly touching without finishing.
- **Primary metrics:** Goal rate, shot conversion, shot speed, time to goal, and
  own-goal rate.
- **Graduation target:** At least 90% open-net scoring across the scenario suite.

## Stage 4B — Controlled Touches and Shot Placement

- **Purpose:** Learn that touch direction and strength matter.
- **Environment:** Narrow and wide shooting angles, near-post and far-post targets,
  and balls requiring an approach from behind.
- **Rewards:** Emphasize goals and correct ball progress; reduce generic touch reward.
- **New evaluations:** Target zones within the goal, shot speed bands, and recovery
  time after a missed shot.
- **Failure to watch:** Maximum-power touches from every position and shots that are
  easily saved.
- **Graduation target:** Reliable scoring from both sides with low own-goal and miss
  rates.

## Stage 5A — Goal-Line Defense

- **Purpose:** Learn saves and safe clears.
- **Environment:** Spawn incoming shots of gradually increasing speed and height.
- **Observations:** Include own-goal danger and predicted ball trajectory features.
- **Rewards:**
  - Strong penalty for conceding
  - Reward for saves
  - Reward for reducing danger after contact
  - Small reward for clearing toward safe areas
- **Failure to watch:** Touching every shot without clearing it, own goals, and moving
  away from the goal too early.
- **Primary metrics:** Save rate, conceded-goal rate, own-goal rate, and clear quality.
- **Graduation target:** High save rate across a fixed shot suite without sacrificing
  basic recovery.

## Stage 5B — Shadow Defense and Challenges

- **Purpose:** Learn positioning before a shot reaches the goal line.
- **Environment:** Add a scripted attacker or predefined dribbling trajectories.
- **Skills:** Stay goal-side, match the play's speed, choose challenge timing, fake
  challenges, and retreat after losing possession.
- **Rewards:** Conceding and match outcome dominate; positional shaping must remain
  small to avoid passive goal camping.
- **Primary metrics:** Goals conceded, successful challenge rate, recovery time, and
  distance maintained from the play.
- **Graduation target:** Consistently outperform pure goal-line defense against the
  same attacking suite.

## Stage 6A — Scripted 1v1 Opponents

- **Purpose:** Combine mechanics, shooting, and defense in full matches.
- **Opponents:** Begin with predictable scripted bots and increase their difficulty.
- **Observations:** Add opponent position, velocity, orientation, grounded state, and
  estimated boost.
- **Rewards:** Goals, concessions, and wins dominate. Keep only small mechanical and
  positioning rewards.
- **Skills:** Possession recognition, challenges, retreating, boost decisions, and
  choosing between shooting and defending.
- **Primary metrics:** Win rate, goal differential, shot conversion, save rate, boost
  efficiency, and own goals.
- **Graduation target:** At least 70% win rate against every bot in the fixed scripted
  evaluation pool.

## Stage 6B — Kickoffs and Boost Pads

- **Purpose:** Add repeatable kickoff play and resource collection.
- **Environment:** Standard kickoffs plus full-match boost-pad availability.
- **Observations:** Boost-pad locations, active states, and timers where appropriate.
- **Skills:** Fast kickoff movement, kickoff recovery, choosing pads without leaving
  the play, and routing through small pads.
- **Rewards:** Kickoff possession and goals matter; boost collection itself should
  not receive a large reward.
- **Primary metrics:** Kickoff win rate, kickoff goals conceded, useful boost gained,
  and time spent away from the play.
- **Graduation target:** Stable kickoff outcomes and improved match win rate without
  boost-detour behavior.

## Stage 7 — Historical Self-Play

- **Purpose:** Learn tactics that scripted scenarios cannot cover.
- **Opponent pool:** Current policy, older checkpoints, scripted opponents, and
  policies with different styles and strength levels.
- **Sampling:** Do not train exclusively against the newest policy; retain historical
  opponents to reduce forgetting and strategy cycles.
- **Rewards:** Gradually reduce shaping and emphasize goals, concessions, and wins.
- **Evaluation:** Run fixed match series against opponents that are never updated
  during the evaluation period.
- **Rating:** Maintain an Elo-style rating and promote a checkpoint only after enough
  matches to reduce luck.
- **Failure to watch:** Exploiting one opponent, forgetting old skills, unstable
  strategies, and reward hacking.
- **Graduation target:** Consistent improvement against the full historical pool and
  no major regression on earlier mechanical scenario suites.

## Stage 8 — Champion-Level Validation

- **Purpose:** Determine whether the finished 1v1 bot meets the target standard.
- **Test pool:** Strong fixed RLBot opponents, frozen historical agents, and diverse
  play styles.
- **Evaluation volume:** Thousands of games with controlled seeds and balanced spawn
  conditions.
- **Primary metrics:** Elo rating, win rate by opponent, goal differential, kickoff
  performance, shot conversion, save rate, own goals, and boost efficiency.
- **Regression suite:** Re-run every earlier stage's tests to ensure advanced training
  did not erase basic mechanics.
- **Visual review:** Categorize losses into mechanical, tactical, positioning,
  resource-management, and observation failures.
- **Champion criterion:** Define the target against a named, frozen offline opponent
  pool before training. Do not infer rank from training reward alone.

## Suggested Checkpoint Layout

```text
training/checkpoints/
  stage-01-stationary/
  stage-02a-ground-actions/
  stage-02b-moving-ball/
  stage-02c-boost/
  stage-03a-3d-observations/
  stage-03b-jump-recovery/
  stage-04a-open-net/
  stage-04b-shot-control/
  stage-05a-goal-line-defense/
  stage-05b-shadow-defense/
  stage-06a-scripted-1v1/
  stage-06b-kickoff-boost-pads/
  stage-07-self-play/
  stage-08-validation/
```

## Experiment Log Template

For every run, record:

```text
Stage:
Experiment name:
Checkpoint:
Starting checkpoint:
Timesteps:
Actions:
Observations:
Reward weights:
Scenario distribution:
Learning rate:
Entropy coefficient:
Batch size:
Evaluation episodes:
Success or win rate:
Average completion time:
Action usage:
Observed failures:
Next change:
```
