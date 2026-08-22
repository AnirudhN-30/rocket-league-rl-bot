import torch

from transfer_stage_2b import BOOST_ACTION_SOURCES, migrate_state_dicts


def state_dict(observation_size, action_count):
    return {
        "model.0.weight": torch.randn(256, observation_size),
        "model.0.bias": torch.randn(256),
        "model.2.weight": torch.randn(256, 256),
        "model.2.bias": torch.randn(256),
        "model.4.weight": torch.randn(action_count, 256),
        "model.4.bias": torch.randn(action_count),
    }


old_policy = state_dict(15, 9)
old_value = state_dict(15, 1)
new_policy = state_dict(16, 12)
new_value = state_dict(16, 1)

migrate_state_dicts(old_policy, old_value, new_policy, new_value)

assert torch.equal(new_policy["model.0.weight"][:, :15], old_policy["model.0.weight"])
assert torch.count_nonzero(new_policy["model.0.weight"][:, 15]) == 0
assert torch.equal(new_policy["model.2.weight"], old_policy["model.2.weight"])
assert torch.equal(new_policy["model.4.weight"][:9], old_policy["model.4.weight"])
for target, source in BOOST_ACTION_SOURCES.items():
    assert torch.equal(new_policy["model.4.weight"][target], old_policy["model.4.weight"][source])
    assert torch.equal(new_policy["model.4.bias"][target], old_policy["model.4.bias"][source])

assert torch.equal(new_value["model.0.weight"][:, :15], old_value["model.0.weight"])
assert torch.count_nonzero(new_value["model.0.weight"][:, 15]) == 0
assert torch.equal(new_value["model.4.weight"], old_value["model.4.weight"])

test_observation = torch.zeros(1, 16)
policy_logits = torch.nn.functional.linear(
    torch.zeros(1, 256), new_policy["model.4.weight"], new_policy["model.4.bias"]
)
assert test_observation.shape == (1, 16)
assert policy_logits.shape == (1, 12)

print("Transfer test passed: copied Stage 2B tensors and valid 16-input/12-output shapes.")
