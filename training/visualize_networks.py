import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter


HIDDEN_LAYERS = (256, 256)


class PolicyNetwork(nn.Module):
    def __init__(self, observation_size: int, action_count: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(observation_size, HIDDEN_LAYERS[0]),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYERS[0], HIDDEN_LAYERS[1]),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYERS[1], action_count),
            nn.Softmax(dim=-1),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.model(observation)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def architecture_markdown(stage: str, observation_size: int, action_count: int, model: nn.Module) -> str:
    return "\n".join(
        [
            f"# {stage} policy network",
            "",
            "| Layer | Input | Output |",
            "|---|---:|---:|",
            f"| Observation | {observation_size} | {observation_size} |",
            f"| Linear + ReLU | {observation_size} | 256 |",
            "| Linear + ReLU | 256 | 256 |",
            f"| Linear + Softmax | 256 | {action_count} |",
            "",
            f"Total trainable parameters: **{parameter_count(model):,}**",
        ]
    )


def write_run(log_dir: Path, stage: str, observation_size: int, action_count: int) -> None:
    model = PolicyNetwork(observation_size, action_count)
    example = torch.zeros(1, observation_size)

    with SummaryWriter(log_dir=str(log_dir / stage)) as writer:
        writer.add_graph(model, example)
        writer.add_text(
            "architecture/layer_shapes",
            architecture_markdown(stage, observation_size, action_count, model),
            global_step=0,
        )
        writer.add_scalar("architecture/observation_size", observation_size, 0)
        writer.add_scalar("architecture/action_count", action_count, 0)
        writer.add_scalar("architecture/parameter_count", parameter_count(model), 0)
        for name, parameter in model.named_parameters():
            writer.add_histogram(f"initial_parameters/{name}", parameter, 0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the Stage 2B and Stage 2C policy graphs for TensorBoard."
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("training/logs/network-comparison"),
    )
    args = parser.parse_args()

    write_run(args.log_dir, "stage_2b", observation_size=15, action_count=9)
    write_run(args.log_dir, "stage_2c_baseline", observation_size=16, action_count=12)
    write_run(args.log_dir, "stage_2c_gentle", observation_size=16, action_count=16)

    print(f"TensorBoard network logs written to: {args.log_dir.resolve()}")
    print("Compare the stage_2b and stage_2c runs in the GRAPHS and TEXT tabs.")


if __name__ == "__main__":
    main()
