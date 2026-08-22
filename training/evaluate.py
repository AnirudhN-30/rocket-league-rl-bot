import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from rlgym_ppo.ppo.discrete_policy import DiscreteFF
from rlgym_ppo.ppo.multi_discrete_policy import MultiDiscreteFF

from environment import OBS_SIZE, build_env

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from control_scheme import (
    BRANCH_SIZES,
    decode_multidiscrete,
    legacy_index_to_multidiscrete,
    logits_to_multidiscrete,
)


POLICY_LAYERS = (256, 256)
SECONDS_PER_STEP = 8 / 120
CONTROL_LABELS = (
    ("reverse", "coast", "forward"),
    ("left", "neutral", "right"),
    ("left", "neutral", "right"),
    ("down", "neutral", "up"),
    ("left", "neutral", "right"),
    ("off", "on"),
    ("off", "on"),
    ("off", "on"),
)
CONTROL_NAMES = ("throttle", "steer", "yaw", "pitch", "roll", "jump", "boost", "handbrake")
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
    multidiscrete_policy = True

    if not random_policy:
        checkpoint = checkpoint or latest_checkpoint(checkpoint_dir)
        if not (checkpoint / "PPO_POLICY.pt").is_file():
            raise FileNotFoundError(f"No PPO_POLICY.pt found in checkpoint {checkpoint}")
        state_dict = torch.load(checkpoint / "PPO_POLICY.pt", map_location="cpu", weights_only=True)
        policy_observation_count = int(state_dict["model.0.weight"].shape[1])
        policy_output_count = int(state_dict["model.4.weight"].shape[0])
        if policy_observation_count > OBS_SIZE or policy_output_count not in (12, 21):
            raise ValueError(
                f"checkpoint requires {policy_observation_count} observations and {policy_output_count} outputs"
            )
        multidiscrete_policy = policy_output_count == 21
        if multidiscrete_policy:
            policy = MultiDiscreteFF(policy_observation_count, POLICY_LAYERS, "cpu")
        else:
            policy = DiscreteFF(policy_observation_count, policy_output_count, POLICY_LAYERS, "cpu")
        policy.load_state_dict(state_dict)
        policy.eval()

    env = build_env(**scenario_settings)
    successes = 0
    total_success_steps = 0
    control_counts = [np.zeros(int(size), dtype=np.int64) for size in BRANCH_SIZES]
    unique_combinations = set()
    reverse_boost_steps = 0
    control_changes = 0
    steering_reversals = 0
    requested_masked_controls = 0
    total_steps = 0

    for _ in range(episodes):
        observation = env.reset()
        previous_action = None
        previous_steer_direction = 0
        for step in range(300):  # 300 * 8 ticks / 120 Hz = 20 seconds
            if random_policy:
                action = np.asarray(
                    [np.random.randint(int(size)) for size in BRANCH_SIZES],
                    dtype=np.int64,
                )
            else:
                with torch.no_grad():
                    output = policy.model(
                        torch.as_tensor(
                            observation[:, :policy_observation_count],
                            dtype=torch.float32,
                        )
                    )
                if multidiscrete_policy:
                    action = logits_to_multidiscrete(output[0].cpu().numpy())
                else:
                    action = legacy_index_to_multidiscrete(int(torch.argmax(output[0]).item()))

            for branch, choice in enumerate(action):
                control_counts[branch][int(choice)] += 1
            unique_combinations.add(tuple(int(choice) for choice in action))
            controls = decode_multidiscrete(action, enable_air_actions=False)
            if controls[0] < 0 and controls[6] > 0:
                reverse_boost_steps += 1
            requested_masked_controls += int(
                action[2] != 1 or action[3] != 1 or action[4] != 1 or action[5] != 0
            )
            if previous_action is not None and not np.array_equal(action, previous_action):
                control_changes += 1
            steer_direction = int(np.sign(controls[1]))
            if (
                steer_direction != 0
                and previous_steer_direction != 0
                and steer_direction != previous_steer_direction
            ):
                steering_reversals += 1
            if steer_direction != 0:
                previous_steer_direction = steer_direction
            previous_action = action.copy()
            total_steps += 1
            actions = action[np.newaxis, :]
            observation, _, terminated, truncated, _ = env.step(actions)
            if terminated:
                successes += 1
                total_success_steps += step + 1
                break
            if truncated:
                break

    env.close()
    success_rate = successes / max(episodes, 1)
    action_total = max(total_steps, 1)
    total_seconds = max(total_steps * SECONDS_PER_STEP, SECONDS_PER_STEP)
    usage = {
        name: {
            label: float(control_counts[index][choice] / action_total)
            for choice, label in enumerate(CONTROL_LABELS[index])
        }
        for index, name in enumerate(CONTROL_NAMES)
    }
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
        "control_usage": usage,
        "reverse_plus_boost_rate": reverse_boost_steps / action_total,
        "control_changes_per_second": control_changes / total_seconds,
        "steering_reversals_per_second": steering_reversals / total_seconds,
        "unique_control_combinations": len(unique_combinations),
        "requested_masked_control_rate": requested_masked_controls / action_total,
        "applied_jump_rate": 0.0,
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
        default=Path("training/checkpoints/stage-03b-multidiscrete-ground"),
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
