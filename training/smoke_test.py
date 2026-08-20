import numpy as np

from environment import ACTIONS, OBS_SIZE, build_env


env = build_env()
observations = env.reset()
assert observations.shape == (1, OBS_SIZE), observations.shape
for action in range(len(ACTIONS)):
    observations, rewards, terminated, truncated, info = env.step(np.asarray([action]))
    assert observations.shape == (1, OBS_SIZE)
    if terminated or truncated:
        observations = env.reset()
env.close()
print(
    f"Smoke test passed: observation size {OBS_SIZE} "
    f"and exactly {len(ACTIONS)} discrete actions."
)
