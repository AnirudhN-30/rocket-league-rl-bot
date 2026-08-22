from pathlib import Path

import torch


OLD_ACTION_COUNT = 12
NEW_ACTION_COUNT = 16
GENTLE_ACTION_SOURCES = {
    12: 2,   # gentle left <- full left
    13: 3,   # gentle right <- full right
    14: 10,  # gentle boost left <- full boost left
    15: 11,  # gentle boost right <- full boost right
}


def migrate_policy(old_policy, new_policy):
    old_output = old_policy["model.4.weight"]
    new_output = new_policy["model.4.weight"]
    if tuple(old_output.shape) != (OLD_ACTION_COUNT, 256):
        raise ValueError(f"source policy output has shape {tuple(old_output.shape)}; expected (12, 256)")
    if tuple(new_output.shape) != (NEW_ACTION_COUNT, 256):
        raise ValueError(f"target policy output has shape {tuple(new_output.shape)}; expected (16, 256)")

    for key in ("model.0.weight", "model.0.bias", "model.2.weight", "model.2.bias"):
        new_policy[key] = old_policy[key].clone()
    new_policy["model.4.weight"][:OLD_ACTION_COUNT] = old_policy["model.4.weight"]
    new_policy["model.4.bias"][:OLD_ACTION_COUNT] = old_policy["model.4.bias"]
    for target, source in GENTLE_ACTION_SOURCES.items():
        new_policy["model.4.weight"][target] = old_policy["model.4.weight"][source]
        new_policy["model.4.bias"][target] = old_policy["model.4.bias"][source]
    return new_policy


def transfer_gentle_steering_weights(learner, checkpoint: Path) -> None:
    checkpoint = checkpoint.resolve()
    policy_path = checkpoint / "PPO_POLICY.pt"
    value_path = checkpoint / "PPO_VALUE_NET.pt"
    if not policy_path.is_file() or not value_path.is_file():
        raise FileNotFoundError(f"Stage 2C policy/value files were not found in {checkpoint}")

    old_policy = torch.load(policy_path, map_location="cpu", weights_only=True)
    old_value = torch.load(value_path, map_location="cpu", weights_only=True)
    policy = learner.ppo_learner.policy
    value = learner.ppo_learner.value_net
    policy.load_state_dict(migrate_policy(old_policy, policy.state_dict()))
    value.load_state_dict(old_value)
    print(f"Transferred 12-action Stage 2C weights from {checkpoint}")
    print("Initialized four gentle actions from their full-steering equivalents.")
    print("Optimizers and timestep counters remain fresh.")
