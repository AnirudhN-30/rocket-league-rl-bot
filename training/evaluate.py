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
SCENARIOS = {
    "stationary": {
        "minimum_ball_speed": 0.0,
        "maximum_ball_speed": 0.0,
        "stationary_probability": 1.0,
    },
    "slow": {
        "minimum_ball_speed": 1.0,
        "maximum_ball_speed": 300.0,
        "stationary_probability": 0.0,
    },
    "medium": {
        "minimum_ball_speed": 300.0,
        "maximum_ball_speed": 700.0,
        "stationary_probability": 0.0,
    },
    "fast": {
        "minimum_ball_speed": 700.0,
        "maximum_ball_speed": 1200.0,
        "stationary_probability": 0.0,
    },
    "high_speed": {
        "minimum_ball_speed": 1200.0,
        "maximum_ball_speed": 2000.0,
        "stationary_probability": 0.0,
        "timeout_seconds": 10.0,
    },
    "escaping": {
        "minimum_ball_speed": 700.0,
        "maximum_ball_speed": 1600.0,
        "stationary_probability": 0.0,
        "minimum_spawn_distance": 2500.0,
        "maximum_spawn_distance": 4500.0,
        "ball_away_probability": 1.0,
        "timeout_seconds": 8.0,
    },
    "adverse_momentum": {
        "minimum_ball_speed": 300.0,
        "maximum_ball_speed": 1200.0,
        "stationary_probability": 0.0,
        "minimum_spawn_distance": 2000.0,
        "maximum_spawn_distance": 4500.0,
        "minimum_car_speed": 800.0,
        "maximum_car_speed": 1600.0,
        "car_away_probability": 1.0,
        "timeout_seconds": 8.0,
    },
    "combined_challenge": {
        "minimum_ball_speed": 300.0,
        "maximum_ball_speed": 1200.0,
        "stationary_probability": 0.0,
        "minimum_spawn_distance": 2500.0,
        "maximum_spawn_distance": 4500.0,
        "ball_away_probability": 1.0,
        "minimum_car_speed": 800.0,
        "maximum_car_speed": 1400.0,
        "car_away_probability": 1.0,
        "timeout_seconds": 8.0,
    },
    "extreme": {
        "minimum_ball_speed": 1000.0,
        "maximum_ball_speed": 2000.0,
        "stationary_probability": 0.0,
        "minimum_spawn_distance": 3000.0,
        "maximum_spawn_distance": 5000.0,
        "ball_away_probability": 1.0,
        "minimum_car_speed": 800.0,
        "maximum_car_speed": 1600.0,
        "car_away_probability": 1.0,
        "timeout_seconds": 5.0,
    },
}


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


def evaluate(
    episodes: int,
    scenario: str,
    checkpoint_dir: Path,
    checkpoint: Path | None = None,
    random_policy: bool = False,
    seed: int = 12345,
) -> dict:
    scenario_settings = SCENARIOS[scenario]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    checkpoint = None
    policy = None

    if not random_policy:
        checkpoint = checkpoint or latest_checkpoint(checkpoint_dir)
        if not (checkpoint / "PPO_POLICY.pt").is_file():
            raise FileNotFoundError(f"No PPO_POLICY.pt found in checkpoint {checkpoint}")
        state_dict = torch.load(checkpoint / "PPO_POLICY.pt", map_location="cpu", weights_only=True)
        policy_action_count = int(state_dict["model.4.weight"].shape[0])
        if policy_action_count > len(ACTIONS):
            raise ValueError(
                f"checkpoint requires {policy_action_count} actions, but only {len(ACTIONS)} are defined"
            )
        policy = DiscreteFF(OBS_SIZE, policy_action_count, POLICY_LAYERS, "cpu")
        policy.load_state_dict(state_dict)
        policy.eval()

    env = build_env(**scenario_settings)
    successes = 0
    total_success_steps = 0
    action_counts = np.zeros(len(ACTIONS), dtype=np.int64)
    steering_reversals = 0
    centered_steering_reversals = 0
    steering_total_variation = 0.0
    total_steps = 0

    for _ in range(episodes):
        observation = env.reset()
        previous_steer = 0.0
        previous_nonzero_direction = 0
        for step in range(300):  # 300 * 8 ticks / 120 Hz = 20 seconds
            if random_policy:
                actions = np.asarray([np.random.randint(len(ACTIONS))], dtype=np.int32)
            else:
                with torch.no_grad():
                    probabilities = policy.model(torch.as_tensor(observation, dtype=torch.float32))
                    actions = torch.argmax(probabilities, dim=-1).cpu().numpy()
            action_index = int(actions[0])
            action_counts[action_index] += 1
            steer = float(ACTIONS[action_index][1])
            direction = int(np.sign(steer))
            reversed_direction = (
                direction != 0
                and previous_nonzero_direction != 0
                and direction != previous_nonzero_direction
            )
            if reversed_direction:
                steering_reversals += 1
                if float(observation[0, 3]) > 0.8 and abs(float(observation[0, 4])) < 0.2:
                    centered_steering_reversals += 1
            if direction != 0:
                previous_nonzero_direction = direction
            steering_total_variation += abs(steer - previous_steer)
            previous_steer = steer
            total_steps += 1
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
    total_seconds = max(total_steps * SECONDS_PER_STEP, SECONDS_PER_STEP)
    full_steer_actions = sum(
        int(action_counts[index])
        for index, action in enumerate(ACTIONS)
        if abs(float(action[1])) >= 0.99
    )
    gentle_steer_actions = sum(
        int(action_counts[index])
        for index, action in enumerate(ACTIONS)
        if np.isclose(abs(float(action[1])), 0.35)
    )
    return {
        "policy": "random baseline" if random_policy else f"checkpoint {checkpoint.name}",
        "scenario": scenario,
        "scenario_settings": scenario_settings,
        "minimum_ball_speed": scenario_settings["minimum_ball_speed"],
        "maximum_ball_speed": scenario_settings["maximum_ball_speed"],
        "episodes": episodes,
        "interception_success_rate": success_rate,
        "touch_success_rate": success_rate,
        "timeout_rate": 1.0 - success_rate,
        "average_seconds_to_interception": (
            total_success_steps / successes * SECONDS_PER_STEP if successes else None
        ),
        "average_seconds_to_touch": (
            total_success_steps / successes * SECONDS_PER_STEP if successes else None
        ),
        "steering_reversals_per_second": steering_reversals / total_seconds,
        "centered_steering_reversals_per_second": centered_steering_reversals / total_seconds,
        "steering_total_variation_per_second": steering_total_variation / total_seconds,
        "full_steer_usage": full_steer_actions / action_total,
        "gentle_steer_usage": gentle_steer_actions / action_total,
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
            "boost_forward": float(action_counts[9] / action_total),
            "boost_forward_left": float(action_counts[10] / action_total),
            "boost_forward_right": float(action_counts[11] / action_total),
            "gentle_forward_left": float(action_counts[12] / action_total),
            "gentle_forward_right": float(action_counts[13] / action_total),
            "gentle_boost_left": float(action_counts[14] / action_total),
            "gentle_boost_right": float(action_counts[15] / action_total),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Measure ball-touch performance on unseen random starts.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--random", action="store_true", help="evaluate random actions as a baseline")
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS.keys(),
        default="stationary",
        help="ball-speed scenario to evaluate",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("training/checkpoints/stage-02b-moving-ball"),
        help="directory containing numeric PPO checkpoint folders",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="specific numeric checkpoint folder to evaluate (prevents it changing during a run)",
    )
    args = parser.parse_args()
    metrics = evaluate(
        episodes=args.episodes,
        scenario=args.scenario,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint=args.checkpoint,
        random_policy=args.random,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
