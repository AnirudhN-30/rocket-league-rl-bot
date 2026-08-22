from pathlib import Path

import torch


OLD_OBSERVATION_SIZE = 16
NEW_OBSERVATION_SIZE = 31
ACTION_COUNT = 12


def _migrate_network(old_state, new_state, output_count):
    expected_old_input = (256, OLD_OBSERVATION_SIZE)
    expected_new_input = (256, NEW_OBSERVATION_SIZE)
    if tuple(old_state["model.0.weight"].shape) != expected_old_input:
        raise ValueError("source checkpoint is not a 16-observation Stage 2C network")
    if tuple(new_state["model.0.weight"].shape) != expected_new_input:
        raise ValueError("target learner is not a 31-observation Stage 3A network")
    if tuple(old_state["model.4.weight"].shape) != (output_count, 256):
        raise ValueError(f"source output does not contain {output_count} values")

    new_state["model.0.weight"][:, :OLD_OBSERVATION_SIZE] = old_state["model.0.weight"]
    new_state["model.0.weight"][:, OLD_OBSERVATION_SIZE:] = 0
    for key in ("model.0.bias", "model.2.weight", "model.2.bias", "model.4.weight", "model.4.bias"):
        new_state[key] = old_state[key].clone()
    return new_state


def migrate_state_dicts(old_policy, old_value, new_policy, new_value):
    return (
        _migrate_network(old_policy, new_policy, ACTION_COUNT),
        _migrate_network(old_value, new_value, 1),
    )


def transfer_stage_2c_to_3a_weights(learner, checkpoint: Path) -> None:
    checkpoint = checkpoint.resolve()
    policy_path = checkpoint / "PPO_POLICY.pt"
    value_path = checkpoint / "PPO_VALUE_NET.pt"
    if not policy_path.is_file() or not value_path.is_file():
        raise FileNotFoundError(f"Stage 2C policy/value files were not found in {checkpoint}")

    old_policy = torch.load(policy_path, map_location="cpu", weights_only=True)
    old_value = torch.load(value_path, map_location="cpu", weights_only=True)
    policy = learner.ppo_learner.policy
    value = learner.ppo_learner.value_net
    new_policy, new_value = migrate_state_dicts(
        old_policy,
        old_value,
        policy.state_dict(),
        value.state_dict(),
    )
    policy.load_state_dict(new_policy)
    value.load_state_dict(new_value)
    print(f"Transferred Stage 2C actor and critic from {checkpoint}")
    print("The 15 new Stage 3A input columns start at zero; optimizers remain fresh.")
