import argparse
from functools import partial
from pathlib import Path

from environment import build_env
from transfer_stage_2b import transfer_stage_2b_weights
from transfer_gentle_steering import transfer_gentle_steering_weights


def main():
    parser = argparse.ArgumentParser(description="Train the 16-action boosted ball follower with PPO.")
    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--transfer-from",
        type=Path,
        help="Stage 2B numeric checkpoint folder used only to initialize Stage 2C weights",
    )
    parser.add_argument(
        "--transfer-gentle-from",
        type=Path,
        help="12-action Stage 2C checkpoint used to initialize the 16-action gentle-steering policy",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--minimum-ball-speed", type=float, default=0.0)
    parser.add_argument("--maximum-ball-speed", type=float, default=300.0)
    parser.add_argument("--stationary-probability", type=float, default=0.25)
    parser.add_argument("--minimum-spawn-distance", type=float, default=900.0)
    parser.add_argument("--maximum-spawn-distance", type=float, default=3500.0)
    parser.add_argument("--ball-away-probability", type=float, default=0.0)
    parser.add_argument("--minimum-car-speed", type=float, default=0.0)
    parser.add_argument("--maximum-car-speed", type=float, default=0.0)
    parser.add_argument("--car-away-probability", type=float, default=0.0)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument(
        "--checkpoint-dir",
        default="training/checkpoints/stage-02c-boost",
    )
    args = parser.parse_args()
    if args.transfer_from is not None and args.transfer_gentle_from is not None:
        parser.error("choose only one transfer source")
    if args.transfer_from is not None and not args.no_resume:
        parser.error("--transfer-from requires --no-resume so incompatible optimizers are not loaded")
    if args.transfer_gentle_from is not None and not args.no_resume:
        parser.error("--transfer-gentle-from requires --no-resume so incompatible optimizers are not loaded")

    from rlgym_ppo import Learner
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env_factory = partial(
        build_env,
        minimum_ball_speed=args.minimum_ball_speed,
        maximum_ball_speed=args.maximum_ball_speed,
        stationary_probability=args.stationary_probability,
        minimum_spawn_distance=args.minimum_spawn_distance,
        maximum_spawn_distance=args.maximum_spawn_distance,
        ball_away_probability=args.ball_away_probability,
        minimum_car_speed=args.minimum_car_speed,
        maximum_car_speed=args.maximum_car_speed,
        car_away_probability=args.car_away_probability,
        timeout_seconds=args.timeout_seconds,
    )
    learner = Learner(
        env_factory,
        n_proc=args.processes,
        min_inference_size=max(1, args.processes // 2),
        checkpoints_save_folder=str(checkpoint_dir),
        add_unix_timestamp=False,
        checkpoint_load_folder=None if args.no_resume else "latest",
        n_checkpoints_to_keep=5,
        timestep_limit=args.timesteps,
        save_every_ts=max(100_000, args.batch_size),
        ts_per_iteration=args.batch_size,
        exp_buffer_size=args.batch_size * 3,
        ppo_batch_size=args.batch_size,
        ppo_minibatch_size=min(10_000, args.batch_size),
        ppo_epochs=3,
        policy_lr=args.learning_rate,
        critic_lr=args.learning_rate,
        ppo_ent_coef=args.entropy,
        policy_layer_sizes=(256, 256),
        critic_layer_sizes=(256, 256),
        standardize_returns=True,
        standardize_obs=False,
        log_to_wandb=False,
    )
    if args.transfer_from is not None:
        transfer_stage_2b_weights(learner, args.transfer_from)
    if args.transfer_gentle_from is not None:
        transfer_gentle_steering_weights(learner, args.transfer_gentle_from)
    learner.learn()


if __name__ == "__main__":
    main()
