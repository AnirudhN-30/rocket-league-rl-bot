import torch

from transfer_gentle_steering import GENTLE_ACTION_SOURCES, migrate_policy


def state_dict(action_count):
    return {
        "model.0.weight": torch.randn(256, 16),
        "model.0.bias": torch.randn(256),
        "model.2.weight": torch.randn(256, 256),
        "model.2.bias": torch.randn(256),
        "model.4.weight": torch.randn(action_count, 256),
        "model.4.bias": torch.randn(action_count),
    }


old_policy = state_dict(12)
new_policy = migrate_policy(old_policy, state_dict(16))

assert torch.equal(new_policy["model.0.weight"], old_policy["model.0.weight"])
assert torch.equal(new_policy["model.2.weight"], old_policy["model.2.weight"])
assert torch.equal(new_policy["model.4.weight"][:12], old_policy["model.4.weight"])
for target, source in GENTLE_ACTION_SOURCES.items():
    assert torch.equal(new_policy["model.4.weight"][target], old_policy["model.4.weight"][source])
    assert torch.equal(new_policy["model.4.bias"][target], old_policy["model.4.bias"][source])

print("Gentle-transfer test passed: 12 learned actions copied and 4 gentle actions initialized.")
