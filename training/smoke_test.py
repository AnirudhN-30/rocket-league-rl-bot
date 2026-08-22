import numpy as np
import sys
from pathlib import Path

from environment import OBS_SIZE, build_env

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from control_scheme import BRANCH_SIZES, NEUTRAL_GROUND_ACTION, decode_multidiscrete


def current_ball_speed(env) -> float:
    velocity = env.rlgym_env.state.ball.linear_velocity[:2]
    return float(np.linalg.norm(velocity))


stationary_env = build_env(
    minimum_ball_speed=0.0,
    maximum_ball_speed=0.0,
    stationary_probability=1.0,
)
observations = stationary_env.reset()
assert OBS_SIZE == 31, OBS_SIZE
assert np.array_equal(stationary_env.action_space.nvec, BRANCH_SIZES)
assert observations.shape == (1, OBS_SIZE), observations.shape
assert observations[0, 15] == 1.0, observations[0, 15]
assert np.all(np.isfinite(observations)), observations
assert np.allclose(observations[0, 22:25], [0.0, 0.0, 1.0]), observations[0, 22:25]
assert np.allclose(observations[0, 25:28], 0.0), observations[0, 25:28]
assert np.array_equal(observations[0, 28:31], [1.0, 0.0, 0.0]), observations[0, 28:31]
assert current_ball_speed(stationary_env) == 0.0

for branch, branch_size in enumerate(BRANCH_SIZES):
    for choice in range(int(branch_size)):
        action = NEUTRAL_GROUND_ACTION.copy()
        action[branch] = choice
        observations, rewards, terminated, truncated, info = stationary_env.step(
            action[np.newaxis, :]
        )
        assert observations.shape == (1, OBS_SIZE)
        if terminated or truncated:
            observations = stationary_env.reset()

air_request = np.asarray([2, 2, 2, 2, 2, 1, 1, 1])
ground_controls = decode_multidiscrete(air_request, enable_air_actions=False)
air_controls = decode_multidiscrete(air_request, enable_air_actions=True)
assert np.array_equal(ground_controls, [1, 1, 0, 0, 0, 0, 1, 1])
assert np.array_equal(air_controls, [1, 1, 1, 1, 1, 1, 1, 1])

for invalid in (np.full(8, -1), BRANCH_SIZES.copy()):
    try:
        decode_multidiscrete(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(f"invalid action was accepted: {invalid}")

for action in (NEUTRAL_GROUND_ACTION, BRANCH_SIZES - 1):
    observations, rewards, terminated, truncated, info = stationary_env.step(
        np.asarray([action])
    )
    assert observations.shape == (1, OBS_SIZE)
    if terminated or truncated:
        observations = stationary_env.reset()
stationary_env.close()

slow_env = build_env(
    minimum_ball_speed=100.0,
    maximum_ball_speed=300.0,
    stationary_probability=0.0,
)
slow_env.reset()
for _ in range(20):
    speed = current_ball_speed(slow_env)
    assert 100.0 <= speed <= 300.0, speed
    slow_env.reset()
slow_env.close()

challenge_env = build_env(
    minimum_ball_speed=1000.0,
    maximum_ball_speed=1000.0,
    stationary_probability=0.0,
    minimum_spawn_distance=1500.0,
    maximum_spawn_distance=1500.0,
    ball_away_probability=1.0,
    minimum_car_speed=800.0,
    maximum_car_speed=800.0,
    car_away_probability=1.0,
    timeout_seconds=5.0,
)
challenge_env.reset()
state = challenge_env.rlgym_env.state
car = next(iter(state.cars.values())).physics
ball = state.ball
car_to_ball = ball.position[:2] - car.position[:2]
assert np.isclose(np.linalg.norm(ball.linear_velocity[:2]), 1000.0)
assert np.isclose(np.linalg.norm(car.linear_velocity[:2]), 800.0)
assert np.dot(ball.linear_velocity[:2], car_to_ball) > 0
assert np.dot(car.linear_velocity[:2], -car_to_ball) > 0
challenge_env.close()

print(
    f"Smoke test passed: observation size {OBS_SIZE}, "
    f"MultiDiscrete branches {BRANCH_SIZES.tolist()}, masking, and scenario states are valid."
)
