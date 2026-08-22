from pathlib import Path

import torch


OLD_OBSERVATION_SIZE = 15
NEW_OBSERVATION_SIZE = 16
OLD_ACTION_COUNT = 9
NEW_ACTION_COUNT = 16

# Each new boost action begins with the behavior of its non-boost equivalent.
BOOST_ACTION_SOURCES = {
    9: 0,   # forward + boost <- forward
    10: 2,  # forward-left + boost <- forward-left
    11: 3,  # forward-right + boost <- forward-right
    12: 2,  # gentle left <- forward-left
    13: 3,  # gentle right <- forward-right
    14: 2,  # gentle boost left <- forward-left
    15: 3,  # gentle boost right <- forward-right
}


def _require_shape(tensor, expected, name):
    if tuple(tensor.shape) != expected:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}; expected {expected}")


def migrate_state_dicts(old_policy, old_value, new_policy, new_value):
    """Copy compatible Stage 2B tensors into initialized Stage 2C tensors."""
    _require_shape(old_policy["model.0.weight"], (256, OLD_OBSERVATION_SIZE), "old policy input")
    _require_shape(new_policy["model.0.weight"], (256, NEW_OBSERVATION_SIZE), "new policy input")
    _require_shape(old_policy["model.4.weight"], (OLD_ACTION_COUNT, 256), "old policy output")
    _require_shape(new_policy["model.4.weight"], (NEW_ACTION_COUNT, 256), "new policy output")
    _require_shape(old_value["model.0.weight"], (256, OLD_OBSERVATION_SIZE), "old critic input")
    _require_shape(new_value["model.0.weight"], (256, NEW_OBSERVATION_SIZE), "new critic input")

    # Make initial behavior independent of the newly added boost observation.
    new_policy["model.0.weight"][:, :OLD_OBSERVATION_SIZE] = old_policy["model.0.weight"]
    new_policy["model.0.weight"][:, OLD_OBSERVATION_SIZE] = 0
    new_policy["model.0.bias"] = old_policy["model.0.bias"].clone()
    new_policy["model.2.weight"] = old_policy["model.2.weight"].clone()
    new_policy["model.2.bias"] = old_policy["model.2.bias"].clone()
    new_policy["model.4.weight"][:OLD_ACTION_COUNT] = old_policy["model.4.weight"]
    new_policy["model.4.bias"][:OLD_ACTION_COUNT] = old_policy["model.4.bias"]

    # Initialize each boost action from the corresponding learned driving action.
    for target, source in BOOST_ACTION_SOURCES.items():
        new_policy["model.4.weight"][target] = old_policy["model.4.weight"][source]
        new_policy["model.4.bias"][target] = old_policy["model.4.bias"][source]

    new_value["model.0.weight"][:, :OLD_OBSERVATION_SIZE] = old_value["model.0.weight"]
    new_value["model.0.weight"][:, OLD_OBSERVATION_SIZE] = 0
    for key in ("model.0.bias", "model.2.weight", "model.2.bias", "model.4.weight", "model.4.bias"):
        new_value[key] = old_value[key].clone()

    return new_policy, new_value


def transfer_stage_2b_weights(learner, checkpoint: Path) -> None:
    checkpoint = checkpoint.resolve()
    policy_path = checkpoint / "PPO_POLICY.pt"
    value_path = checkpoint / "PPO_VALUE_NET.pt"
    if not policy_path.is_file() or not value_path.is_file():
        raise FileNotFoundError(f"Stage 2B policy/value files were not found in {checkpoint}")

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
    print(f"Transferred Stage 2B policy and critic weights from {checkpoint}")
    print("Stage 2C optimizers and timestep counters remain fresh.")
