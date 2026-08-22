from pathlib import Path

import torch


OBSERVATION_SIZE = 31
OLD_ACTION_OUTPUTS = 12
NEW_CONTROL_LOGITS = 21


def migrate_state_dicts(old_policy, old_value, new_policy, new_value):
    if tuple(old_policy["model.0.weight"].shape) != (256, OBSERVATION_SIZE):
        raise ValueError("source policy is not a 31-observation Stage 3A network")
    if tuple(old_policy["model.4.weight"].shape) != (OLD_ACTION_OUTPUTS, 256):
        raise ValueError("source policy is not a 12-action Stage 3A network")
    if tuple(new_policy["model.4.weight"].shape) != (NEW_CONTROL_LOGITS, 256):
        raise ValueError("target policy is not a 21-logit MultiDiscrete network")

    # The learned representation transfers; the semantically different output does not.
    for key in ("model.0.weight", "model.0.bias", "model.2.weight", "model.2.bias"):
        new_policy[key] = old_policy[key].clone()

    # The critic architecture and meaning are unchanged.
    for key in old_value:
        if tuple(old_value[key].shape) != tuple(new_value[key].shape):
            raise ValueError(f"critic tensor {key} is incompatible")
        new_value[key] = old_value[key].clone()

    return new_policy, new_value


def transfer_stage_3a_to_3b_weights(learner, checkpoint: Path) -> None:
    checkpoint = checkpoint.resolve()
    policy_path = checkpoint / "PPO_POLICY.pt"
    value_path = checkpoint / "PPO_VALUE_NET.pt"
    if not policy_path.is_file() or not value_path.is_file():
        raise FileNotFoundError(f"Stage 3A policy/value files were not found in {checkpoint}")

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
    print(f"Transferred Stage 3A hidden representation and full critic from {checkpoint}")
    print("The 21-logit MultiDiscrete output and both PPO optimizers remain fresh.")
