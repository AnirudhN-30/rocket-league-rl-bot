import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from control_scheme import (
    BRANCH_SIZES,
    LEGACY_ACTIONS,
    controls_to_multidiscrete,
    decode_multidiscrete,
    legacy_index_to_multidiscrete,
    logits_to_multidiscrete,
)


combinations = set()
for action in itertools.product(*(range(int(size)) for size in BRANCH_SIZES)):
    action = np.asarray(action, dtype=np.int64)
    controls = decode_multidiscrete(action, enable_air_actions=True)
    assert np.all(controls >= -1) and np.all(controls <= 1)
    assert np.array_equal(controls_to_multidiscrete(controls), action)
    combinations.add(tuple(controls))
assert len(combinations) == 1944

for index, legacy in enumerate(LEGACY_ACTIONS):
    encoded = legacy_index_to_multidiscrete(index)
    assert np.array_equal(decode_multidiscrete(encoded, True), legacy)

logits = np.concatenate([
    np.eye(int(size), dtype=np.float32)[int(size) - 1]
    for size in BRANCH_SIZES
])
assert np.array_equal(logits_to_multidiscrete(logits), BRANCH_SIZES - 1)

print("Control-scheme test passed: all 1,944 combinations round-trip and legacy actions match.")
