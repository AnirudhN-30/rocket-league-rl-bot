import numpy as np


# Controller order required by RLGym/RocketSim and RLBot:
# throttle, steer, yaw, pitch, roll, jump, boost, handbrake
BRANCH_SIZES = np.asarray([3, 3, 3, 3, 3, 2, 2, 2], dtype=np.int64)
CONTROL_NAMES = (
    "throttle", "steer", "yaw", "pitch", "roll", "jump", "boost", "handbrake"
)
TERNARY_VALUES = np.asarray([-1.0, 0.0, 1.0], dtype=np.float32)

LEGACY_ACTIONS = np.asarray([
    [1, 0, 0, 0, 0, 0, 0, 0],
    [-1, 0, 0, 0, 0, 0, 0, 0],
    [1, -1, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [-1, -1, 0, 0, 0, 0, 0, 0],
    [-1, 1, 0, 0, 0, 0, 0, 0],
    [1, -1, 0, 0, 0, 0, 0, 1],
    [1, 1, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 1, 0],
    [1, -1, 0, 0, 0, 0, 1, 0],
    [1, 1, 0, 0, 0, 0, 1, 0],
], dtype=np.float32)


def decode_multidiscrete(action, enable_air_actions=False):
    indices = np.asarray(action, dtype=np.int64)
    if indices.shape != (8,):
        raise ValueError(f"MultiDiscrete action must have shape (8,), got {indices.shape}")
    if np.any(indices < 0) or np.any(indices >= BRANCH_SIZES):
        raise ValueError(f"MultiDiscrete indices are outside branch bounds: {indices}")

    controls = np.empty(8, dtype=np.float32)
    controls[:5] = TERNARY_VALUES[indices[:5]]
    controls[5:] = indices[5:]
    if not enable_air_actions:
        controls[2:6] = 0  # yaw, pitch, roll, and jump
    return controls


def controls_to_multidiscrete(controls):
    values = np.asarray(controls, dtype=np.float32)
    if values.shape != (8,):
        raise ValueError(f"Controller vector must have shape (8,), got {values.shape}")
    indices = np.empty(8, dtype=np.int64)
    indices[:5] = np.rint(values[:5]).astype(np.int64) + 1
    indices[5:] = (values[5:] > 0.5).astype(np.int64)
    return indices


def legacy_index_to_multidiscrete(action_index):
    return controls_to_multidiscrete(LEGACY_ACTIONS[int(action_index)])


def logits_to_multidiscrete(logits):
    values = np.asarray(logits, dtype=np.float32)
    if values.shape != (int(BRANCH_SIZES.sum()),):
        raise ValueError(f"Logits must have shape (21,), got {values.shape}")
    action = []
    start = 0
    for size in BRANCH_SIZES:
        stop = start + int(size)
        action.append(int(np.argmax(values[start:stop])))
        start = stop
    return np.asarray(action, dtype=np.int64)


NEUTRAL_GROUND_ACTION = controls_to_multidiscrete(LEGACY_ACTIONS[4])
