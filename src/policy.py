from pathlib import Path

import numpy as np
from rlbot.agents.base_agent import SimpleControllerState


OBS_SIZE = 31
ACTION_REPEAT_TICKS = 8
POLICY_LAYERS = (256, 256)

# RLGym/RocketSim controller order:
# throttle, steer, yaw, pitch, roll, jump, boost, handbrake
ACTIONS = np.asarray([
    [1, 0, 0, 0, 0, 0, 0, 0],    # forward
    [-1, 0, 0, 0, 0, 0, 0, 0],   # reverse
    [1, -1, 0, 0, 0, 0, 0, 0],   # forward + left
    [1, 1, 0, 0, 0, 0, 0, 0],    # forward + right
    [0, 0, 0, 0, 0, 0, 0, 0],    # coast
    [-1, -1, 0, 0, 0, 0, 0, 0],   # reverse + left
    [-1, 1, 0, 0, 0, 0, 0, 0],   # reverse + right
    [1, -1, 0, 0, 0, 0, 0, 1],   # forward + left + powerslide
    [1, 1, 0, 0, 0, 0, 0, 1],    # forward + right + powerslide
    [1, 0, 0, 0, 0, 0, 1, 0],   # forward + boost
    [1, -1, 0, 0, 0, 0, 1, 0],   # forward + left + boost
    [1, 1, 0, 0, 0, 0, 1, 0],   # forward + right + boost
], dtype=np.float32)


def build_obs(car, ball) -> np.ndarray:
    pitch = float(car.physics.rotation.pitch)
    yaw = float(car.physics.rotation.yaw)
    roll = float(car.physics.rotation.roll)
    forward = np.asarray([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
    right = np.asarray([-np.sin(yaw), np.cos(yaw)], dtype=np.float32)
    car_pos = np.asarray([car.physics.location.x, car.physics.location.y], dtype=np.float32)
    ball_pos = np.asarray([ball.physics.location.x, ball.physics.location.y], dtype=np.float32)
    car_vel = np.asarray([car.physics.velocity.x, car.physics.velocity.y], dtype=np.float32)
    ball_vel = np.asarray([ball.physics.velocity.x, ball.physics.velocity.y], dtype=np.float32)
    relative = ball_pos - car_pos
    distance = float(np.linalg.norm(relative))
    direction = relative / max(distance, 1e-6)
    # RLBot's live PlayerInfo packet calls this field `boost` (0 to 100).
    car_boost = car.boost / 100.0
    full_forward = np.asarray([
        np.cos(pitch) * np.cos(yaw),
        np.cos(pitch) * np.sin(yaw),
        np.sin(pitch),
    ], dtype=np.float32)
    up = np.asarray([
        -np.cos(yaw) * np.sin(pitch) * np.cos(roll) - np.sin(yaw) * np.sin(roll),
        -np.sin(yaw) * np.sin(pitch) * np.cos(roll) + np.cos(yaw) * np.sin(roll),
        np.cos(pitch) * np.cos(roll),
    ], dtype=np.float32)
    relative_z = float(ball.physics.location.z - car.physics.location.z)

    return np.asarray([
        relative[0] / 4096,
        relative[1] / 5120,
        distance / 6500,
        float(np.dot(direction, forward)),
        float(np.dot(direction, right)),
        car_vel[0] / 2300,
        car_vel[1] / 2300,
        float(np.dot(car_vel, forward)) / 2300,
        float(np.dot(car_vel, right)) / 2300,
        ball_vel[0] / 6000,
        ball_vel[1] / 6000,
        forward[0],
        forward[1],
        car_pos[0] / 4096,
        car_pos[1] / 5120,
        car_boost,
        relative_z / 2044,
        car.physics.location.z / 2044,
        ball.physics.location.z / 2044,
        car.physics.velocity.z / 2300,
        ball.physics.velocity.z / 6000,
        full_forward[2],
        up[0], up[1], up[2],
        car.physics.angular_velocity.x / np.pi,
        car.physics.angular_velocity.y / np.pi,
        car.physics.angular_velocity.z / np.pi,
        float(car.has_wheel_contact),
        float(car.jumped),
        float(car.double_jumped),
    ], dtype=np.float32)


def controls_from_action(action: int) -> SimpleControllerState:
    values = ACTIONS[int(action)]

    controls = SimpleControllerState()
    controls.throttle = float(values[0])
    controls.steer = float(values[1])
    controls.yaw = float(values[2])
    controls.pitch = float(values[3])
    controls.roll = float(values[4])
    controls.jump = bool(values[5])
    controls.boost = bool(values[6])
    controls.handbrake = bool(values[7])

    return controls


class PolicyRunner:
    def __init__(self, root: Path, checkpoint_folder: str):
        self.root = root
        self.checkpoint_folder = checkpoint_folder
        self.policy = None
        self.checkpoint = None
        self.error = None
        self._load()

    def _find_checkpoint(self):
        checkpoint_root = self.root / "training" / "checkpoints"
        base = checkpoint_root / self.checkpoint_folder
        if not base.exists():
            return None
        candidates = [
            path
            for path in base.iterdir()
            if path.is_dir()
            and path.name.isdigit()
            and (path / "PPO_POLICY.pt").exists()
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda path: int(path.name))

    def _load(self):
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            self.error = f"no trained checkpoint found in {self.checkpoint_folder}"
            return
        try:
            import torch
            import torch.nn as nn

            state_dict = torch.load(
                checkpoint / "PPO_POLICY.pt",
                map_location="cpu",
                weights_only=True,
            )
            input_count = int(state_dict["model.0.weight"].shape[1])
            action_count = int(state_dict["model.4.weight"].shape[0])
            if input_count > OBS_SIZE or action_count > len(ACTIONS):
                raise ValueError(
                    f"checkpoint requires {input_count} observations and {action_count} actions"
                )

            class DiscretePolicy(nn.Module):
                def __init__(self, observation_count, output_count):
                    super().__init__()
                    layers = []
                    previous = observation_count
                    for width in POLICY_LAYERS:
                        layers += [nn.Linear(previous, width), nn.ReLU()]
                        previous = width
                    layers += [
                        nn.Linear(previous, output_count),
                        nn.Softmax(dim=-1),
                    ]
                    self.model = nn.Sequential(*layers)

            self.policy = DiscretePolicy(input_count, action_count)
            self.policy.load_state_dict(state_dict)
            self.policy.eval()
            self.checkpoint = checkpoint
            self.input_count = input_count
        except Exception as exc:
            self.policy = None
            self.error = str(exc)

    def act(self, observation: np.ndarray) -> int:
        import torch
        with torch.no_grad():
            probabilities = self.policy.model(
                torch.as_tensor(observation[:self.input_count], dtype=torch.float32)
            )
        return int(torch.argmax(probabilities).item())
