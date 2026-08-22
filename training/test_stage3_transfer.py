import torch

from transfer_stage_2c_to_3a import migrate_state_dicts


def state_dict(observation_count, output_count):
    return {
        "model.0.weight": torch.randn(256, observation_count),
        "model.0.bias": torch.randn(256),
        "model.2.weight": torch.randn(256, 256),
        "model.2.bias": torch.randn(256),
        "model.4.weight": torch.randn(output_count, 256),
        "model.4.bias": torch.randn(output_count),
    }


old_policy = state_dict(16, 12)
old_value = state_dict(16, 1)
new_policy, new_value = migrate_state_dicts(
    old_policy,
    old_value,
    state_dict(31, 12),
    state_dict(31, 1),
)

assert torch.equal(new_policy["model.0.weight"][:, :16], old_policy["model.0.weight"])
assert torch.count_nonzero(new_policy["model.0.weight"][:, 16:]) == 0
assert torch.equal(new_policy["model.4.weight"], old_policy["model.4.weight"])
assert torch.equal(new_value["model.0.weight"][:, :16], old_value["model.0.weight"])
assert torch.count_nonzero(new_value["model.0.weight"][:, 16:]) == 0
assert torch.equal(new_value["model.4.weight"], old_value["model.4.weight"])

print("Stage 3A transfer test passed: 16 old inputs copied and 15 new inputs zeroed.")
