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
assert observations.shape == (1, OBS_SIZE), observations.shape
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

print(
    f"Smoke test passed: observation size {OBS_SIZE}, "
    f"exactly {len(ACTIONS)} discrete actions, and valid stationary/slow ball speeds."
)
