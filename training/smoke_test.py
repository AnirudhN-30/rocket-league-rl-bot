import numpy as np

from environment import ACTIONS, OBS_SIZE, build_env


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
assert len(ACTIONS) == 12, len(ACTIONS)
assert observations.shape == (1, OBS_SIZE), observations.shape
assert observations[0, 15] == 1.0, observations[0, 15]
assert np.all(np.isfinite(observations)), observations
assert np.allclose(observations[0, 22:25], [0.0, 0.0, 1.0]), observations[0, 22:25]
assert np.allclose(observations[0, 25:28], 0.0), observations[0, 25:28]
assert np.array_equal(observations[0, 28:31], [1.0, 0.0, 0.0]), observations[0, 28:31]
assert current_ball_speed(stationary_env) == 0.0

for action in range(len(ACTIONS)):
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
    f"exactly {len(ACTIONS)} discrete actions, and valid stationary/slow/challenge states."
)
