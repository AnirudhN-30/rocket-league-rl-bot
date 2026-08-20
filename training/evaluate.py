import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from rlgym_ppo.ppo.discrete_policy import DiscreteFF

from environment import ACTIONS, OBS_SIZE, build_env


POLICY_LAYERS = (256, 256)
SECONDS_PER_STEP = 8 / 120


def latest_checkpoint(root: Path) -> Path:
    if not root.exists():
        raise FileNotFoundError("No checkpoints exist yet. Run training first.")
    candidates = [
        path for path in root.iterdir()
        if path.is_dir() and path.name.isdigit() and (path / "PPO_POLICY.pt").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No PPO_POLICY.pt checkpoint found under {root}")
    return max(candidates, key=lambda path: int(path.name))


def evaluate(episodes: int, random_policy: bool = False, seed: int = 12345) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    checkpoint = None
    policy = None

    if not random_policy:
        checkpoint = latest_checkpoint(Path("training/checkpoints/ball-follower-v2-ppo"))
        policy = DiscreteFF(OBS_SIZE, len(ACTIONS), POLICY_LAYERS, "cpu")
        policy.load_state_dict(torch.load(checkpoint / "PPO_POLICY.pt", map_location="cpu", weights_only=True))
        policy.eval()

    env = build_env()
    successes = 0
    total_success_steps = 0
    action_counts = np.zeros(len(ACTIONS), dtype=np.int64)

    for _ in range(episodes):
        observation = env.reset()
        for step in range(300):  # 300 * 8 ticks / 120 Hz = 20 seconds
            if random_policy:
                actions = np.asarray([np.random.randint(len(ACTIONS))], dtype=np.int32)
            else:
                with torch.no_grad():
                    probabilities = policy.model(torch.as_tensor(observation, dtype=torch.float32))
                    actions = torch.argmax(probabilities, dim=-1).cpu().numpy()
            action_counts[int(actions[0])] += 1
            observation, _, terminated, truncated, _ = env.step(actions)
            if terminated:
                successes += 1
                total_success_steps += step + 1
                break
            if truncated:
                break

    env.close()
    success_rate = successes / max(episodes, 1)
    action_total = max(int(action_counts.sum()), 1)
    return {
        "policy": "random baseline" if random_policy else f"checkpoint {checkpoint.name}",
        "episodes": episodes,
        "touch_success_rate": success_rate,
        "timeout_rate": 1.0 - success_rate,
        "average_seconds_to_touch": (
            total_success_steps / successes * SECONDS_PER_STEP if successes else None
        ),
        "action_usage": {
            "forward": float(action_counts[0] / action_total),
            "reverse": float(action_counts[1] / action_total),
            "forward_left": float(action_counts[2] / action_total),
            "forward_right": float(action_counts[3] / action_total),
            "coast": float(action_counts[4] / action_total),
            "reverse_left": float(action_counts[5] / action_total),
            "reverse_right": float(action_counts[6] / action_total),
            "powerslide_left": float(action_counts[7] / action_total),
            "powerslide_right": float(action_counts[8] / action_total),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Measure ball-touch performance on unseen random starts.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--random", action="store_true", help="evaluate random actions as a baseline")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.episodes, args.random), indent=2))


if __name__ == "__main__":
    main()
