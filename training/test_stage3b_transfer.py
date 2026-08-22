import torch

from transfer_stage_3a_to_3b import migrate_state_dicts


def state_dict(output_count):
    return {
        "model.0.weight": torch.randn(256, 31),
        "model.0.bias": torch.randn(256),
        "model.2.weight": torch.randn(256, 256),
        "model.2.bias": torch.randn(256),
        "model.4.weight": torch.randn(output_count, 256),
        "model.4.bias": torch.randn(output_count),
    }


old_policy = state_dict(12)
old_value = state_dict(1)
initial_new_policy = state_dict(21)
new_output_weight = initial_new_policy["model.4.weight"].clone()
new_output_bias = initial_new_policy["model.4.bias"].clone()
new_policy, new_value = migrate_state_dicts(
    old_policy,
    old_value,
    initial_new_policy,
    state_dict(1),
)

for key in ("model.0.weight", "model.0.bias", "model.2.weight", "model.2.bias"):
    assert torch.equal(new_policy[key], old_policy[key])
assert torch.equal(new_policy["model.4.weight"], new_output_weight)
assert torch.equal(new_policy["model.4.bias"], new_output_bias)
for key in old_value:
    assert torch.equal(new_value[key], old_value[key])

print("Stage 3B transfer test passed: actor features and full critic copied; output remains fresh.")
